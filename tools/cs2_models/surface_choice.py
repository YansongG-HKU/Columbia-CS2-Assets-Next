"""Plan coplanar opaque edits with coherent trim priorities and explicit costs."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
import numpy as np
from depth_check import correspondence
from lod import planar_ids
from surface_split import PrecisionError
from pack import require


@dataclass
class Choice:
    order: list
    parts: list
    score: int
    declined: int

    @property
    def cost(self):
        return sum(p.cost for p in self.parts)


def components(edges):
    graph = defaultdict(set)
    for a, b in edges:
        graph[a].add(b)
        graph[b].add(a)
    while graph:
        start = next(iter(graph))
        stack = [start]
        found = {}
        while stack:
            u = stack.pop()
            if u not in found:
                found[u] = graph.pop(u)
                stack.extend(sorted(found[u], reverse=True))
        yield sorted(found)


def distinct_panels(body, pairs):
    """Split a non-manifold ring if it includes both sides of a contact.

    Restrict connectivity there to edges shared by just two oppositely
    directed traversals. Any remaining self-contact is handled per face.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ring = planar_ids(body.mesh)
    x, y = pairs.T
    same = ring[x] == ring[y]
    if not same.any():
        return ring
    ids = np.flatnonzero(np.isin(ring, ring[x[same]]))
    corners = body.tri[ids]
    first = corners.ravel()
    second = np.roll(corners, 1, axis=1).ravel()
    order = np.lexsort((np.maximum(first, second), np.minimum(first, second)))
    edges = np.sort(np.column_stack([first[order], second[order]]), axis=1)
    unique = np.r_[0, np.flatnonzero(np.any(edges[1:] != edges[:-1], axis=1)) + 1, len(edges)]
    sites = unique[:-1][np.diff(unique) == 2]
    a, b = order[sites], order[sites + 1]
    i, j = a // 3, b // 3
    ok = (first[a] == second[b]) & (ring[ids[i]] == ring[ids[j]])
    ok &= (body.normal[ids[i]] * body.normal[ids[j]]).sum(-1) > 0.99999999
    graph = coo_matrix((np.ones(ok.sum(), np.uint8), (i[ok], j[ok])), shape=(len(ids), len(ids)))
    ring[ids] = ring.max() + 1 + connected_components(graph, directed=False)[1]
    same = ring[x] == ring[y]
    if same.any():
        ids = np.flatnonzero(np.isin(ring, ring[x[same]]))
        ring[ids] = ring.max() + 1 + np.arange(len(ids))
    return np.unique(ring, return_inverse=True)[1].ravel()


class Contact:
    def __init__(self, body, shown, same, weights):
        self.body = body
        self.refine = False
        physical = correspondence(body.mesh, shown)
        self.complete = np.zeros(len(body.tri), bool)
        self.complete[physical[physical >= 0]] = True
        pairs = physical[same[:, :2].astype(int)]
        self.opaque = np.flatnonzero((pairs >= 0).all(1))
        self.pairs = pairs[self.opaque]
        self.ring = distinct_panels(body, self.pairs)
        self.size = np.bincount(self.ring, weights=body.area)
        self.order = np.argsort(self.ring, kind="stable")
        self.start = np.r_[0, np.cumsum(np.bincount(self.ring))]
        self.same = same[self.opaque]
        self.w = weights[self.opaque]
        a, b = self.ring[self.pairs].T
        self.key = np.sort([a, b], axis=0).T
        self.contacts = defaultdict(list)
        for i, (x, y) in enumerate(self.key):
            if x != y:
                self.contacts[int(x), int(y)].append(i)
        self.counts = self.w[:, 1:].max(1)
        self.visible = self.w[:, 0]
        self.cache = {}

    def members(self, r):
        return self.order[self.start[r] : self.start[r + 1]]

    def conflict(self, all_visible=False):
        counts = self.visible if all_visible else self.counts
        return {k: rows for k, rows in self.contacts.items() if counts[rows].any()}

    def preference(self, r):
        primary = self.members(r)[0]
        horizontal = abs(self.body.normal[primary, 1]) > 0.9999
        # Give horizontal caps and continuous roof planes a single finish.
        # In elevation prioritise slender trim over wall and gable backgrounds.
        area = self.size[r]
        return (-area if horizontal else area, r)

    def cut_charts(self, targets, ids, rows):
        """Search small adjacent subsets when one wall spans several affine charts.

        On a far mesh a single trim strip may cross only part of a large
        planar wall. Recombining the two triangles of that strip can keep
        the original face budget without projecting across a UV seam.
        """
        tested = {}
        active = set(np.unique(ids[:, 0]))
        weights = self.counts[np.asarray(rows)]

        def lookup(group):
            if group in tested:
                return tested[group]
            if not group:
                return (0, 0, 0, [])
            lead = min(group)
            options = []
            others = tuple(i for i in group if i != lead)
            if lead not in active:
                options.append(lookup(others))
            for k in range(len(others) + 1):
                for subset in combinations(others, k):
                    parents = (lead, *subset)
                    if not active.intersection(parents):
                        continue
                    tris = self.body.tri[list(parents)]
                    # A shared control edge, not only a shared plane.
                    if k and len(np.unique(tris)) > len(tris) + 2:
                        continue
                    mask = np.isin(ids[:, 0], parents)
                    value = int(weights[mask].sum())
                    try:
                        edit = self.body.cut(parents, np.unique(ids[mask, 1]))
                    except PrecisionError:
                        if k == 0:
                            rejected, cost, score, parts = lookup(others)
                            options.append((rejected + value, cost, score, parts))
                        continue
                    rest = tuple(i for i in others if i not in subset)
                    rejected, cost, score, parts = lookup(rest)
                    options.append((rejected, cost + edit.cost, score + value, [edit, *parts]))
            result = min(options, key=lambda r: (r[0], r[1], -r[2], len(r[3])))
            tested[group] = result
            return result

        skipped, cost, covered, items = lookup(tuple(map(int, targets)))
        return items, covered, skipped

    def cut(self, loser, winners):
        key = (int(loser), tuple(sorted(winners)))
        if key in self.cache:
            return self.cache[key]
        rows = sum((self.contacts[min(loser, w), max(loser, w)] for w in winners), [])
        ids = self.pairs[rows].copy()
        flip = self.ring[ids[:, 0]] != loser
        ids[flip] = ids[flip, ::-1]
        require(np.all(self.ring[ids[:, 0]] == loser), "Unexpected occluder")
        targets = self.members(loser)
        targets = targets[self.complete[targets]]
        require(np.isin(ids[:, 0], targets).all(), "Clipped a virtual panel")
        if self.refine and 2 < len(targets) <= 6:
            self.cache[key] = self.cut_charts(targets, ids, rows)
            return self.cache[key]
        if self.refine and len(targets) > 6:
            # A long colonnade can have only two short stretches under
            # the gable. Search each connected run of affected triangles,
            # keeping distinct UV charts and disjoint openings separate.
            active = np.unique(ids[:, 0])
            edges = defaultdict(list)
            for face in active:
                t = self.body.tri[face]
                for i in range(3):
                    edges[tuple(sorted((t[i - 1], t[i])))].append(face)
            joined = [(t, t) for t in active] + [tuple(x) for x in edges.values() if len(x) == 2]
            groups = list(components(joined))
            if all(len(group) <= 6 for group in groups):
                edits = []
                score = declined = 0
                for group in groups:
                    selected = np.isin(ids[:, 0], group)
                    subset, weight, skip = self.cut_charts(group, ids[selected], np.asarray(rows)[selected])
                    edits += subset
                    score += weight
                    declined += skip
                self.cache[key] = edits, score, declined
                return self.cache[key]
        above = np.unique(ids[:, 1])
        # Complex or curved charts are clipped one original triangle at a time.
        parts = []
        skip = 0
        score = 0
        if 1 < len(targets) <= 8:
            try:
                parts.append(self.body.cut(targets, above))
                score = int(self.counts[rows].sum())
            except PrecisionError:
                pass
        if not parts:
            for parent in np.unique(ids[:, 0]):
                mask = ids[:, 0] == parent
                local = int(self.counts[np.asarray(rows)[mask]].sum())
                try:
                    parts.append(self.body.cut([parent], ids[mask, 1]))
                    score += local
                except PrecisionError:
                    skip += local
        self.cache[key] = parts, score, skip
        return self.cache[key]

    def choose(self, order, edges):
        rank = {r: i for i, r in enumerate(order)}
        operations = defaultdict(list)
        for a, b in edges:
            if a in rank:
                require(b in rank, "Incomplete component")
                if rank[a] > rank[b]:
                    a, b = b, a
                operations[b].append(a)
        parts = []
        score = declined = 0
        for loser, winners in operations.items():
            local, covered, skipped = self.cut(loser, winners)
            parts.extend(local)
            score += covered
            declined += skipped
        return Choice(order, parts, score, declined)

    def plan(self, alternate=False, all_visible=False):
        edges = self.conflict(all_visible)
        incident = defaultdict(list)
        for a, b in edges:
            incident[a].append((a, b))
        for members in components(edges):
            group = [edge for r in members for edge in incident[r]]
            order = sorted(members, key=self.preference)
            default = self.choose(order, group)
            options = [default]
            if alternate or default.declined:
                options.append(self.choose(order[::-1], group))
            if len(order) > 2 and (alternate or min(v.declined for v in options)):
                options.extend(self.choose(v, group) for v in (members, members[::-1]))
            if self.refine and 3 <= len(order) <= 5:
                seen = {tuple(v.order) for v in options}
                options.extend(self.choose(seq, group) for seq in permutations(members) if seq not in seen)
            yield options
