"""Lossless node reader for project static meshes, plus a bounded FBX 7.5 writer.

Adapted from the campus LosslessFBX reader. Never edits a header in isolation.
Arrays are opaque unless an explicit geometry operation replaces them. ufbx,
not this codec, measures delivered world positions, corner normals and UVs.
"""

from dataclasses import dataclass, field
from collections import Counter
import re
from struct import Struct, unpack_from, pack
import zlib
import numpy as np

from pack import require

MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
FOOT = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
END = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
FORMAT = {"Y": "h", "C": "?", "B": "b", "Z": "b", "I": "i", "F": "f", "D": "d", "L": "q"}
SIZE = {k: Struct("<" + v).size for k, v in FORMAT.items()}
ARRAY = {"f": "<f4", "d": "<f8", "i": "<i4", "l": "<i8", "b": "i1", "c": "i1"}
SUB = re.compile(r"_(Win|Wim|Gls|Gra|Wat|WinTrans|WinLit|WinDark)$")


def scalar(b):
    if b[0] == 83:
        return b[5:].decode("utf-8")
    return unpack_from("<" + FORMAT[chr(b[0])], b, 1)[0]


def prop(x, kind="I"):
    if isinstance(x, str):
        b = x.encode("utf-8")
        return b"S" + pack("<I", len(b)) + b
    return kind.encode() + pack("<" + FORMAT[kind], x)


@dataclass
class Node:
    name: str
    raw: list = field(default_factory=list)
    children: list = field(default_factory=list)
    closing: bool = False

    def get(self, i=0):
        return scalar(self.raw[i])

    def all(self, name):
        return [x for x in self.children if x.name == name]

    def one(self, name):
        found = self.all(name)
        require(len(found) == 1, f"Expected one {name}, got {len(found)}")
        return found[0]

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def array(self):
        (b,) = self.raw
        dtype = np.dtype(ARRAY[chr(b[0])])
        count, encoding, length = unpack_from("<III", b, 1)
        require(length == len(b) - 13 and count * dtype.itemsize <= 256 * 1024**2, self.name)
        if encoding == 1:
            dec = zlib.decompressobj()
            data = dec.decompress(b[13:], count * dtype.itemsize + 1)
            require(dec.eof and not dec.unused_data and not dec.unconsumed_tail, self.name)
        else:
            require(encoding == 0, self.name)
            data = b[13:]
        require(len(data) == count * dtype.itemsize, self.name)
        return np.frombuffer(data, dtype=dtype)

    def put(self, values):
        kind = self.raw[0][:1]
        values = np.asarray(values, dtype=ARRAY[kind.decode()])
        block = zlib.compress(values.tobytes(), 6)
        self.raw = [kind + pack("<III", values.size, 1, len(block)) + block]


def header(version):
    require(version in (7300, 7400, 7500, 7600, 7700), f"Unknown FBX version {version}")
    return Struct("<QQQB" if version >= 7500 else "<IIIB")


def parse_fbx(data):
    require(data.startswith(MAGIC), "Binary FBX expected")
    version = unpack_from("<I", data, 23)[0]
    fmt = header(version)

    def block(pos, limit, depth):
        require(depth < 96, "FBX nesting")
        nodes = []
        while pos < limit:
            require(pos + fmt.size <= limit, "Unexpected end of FBX")
            end, count, length, n = fmt.unpack_from(data, pos)
            pos += fmt.size
            if not end:
                require(not (count or length or n), "Invalid closing record")
                return nodes, pos, True
            require(pos + n + length <= end <= limit, "Invalid record size")
            node = Node(data[pos : pos + n].decode("utf-8"))
            pos += n
            boundary = pos + length
            for _ in range(count):
                require(pos < boundary, "Truncated property")
                start = pos
                tag = chr(data[pos])
                pos += 1
                if tag in SIZE:
                    pos += SIZE[tag]
                elif tag in "SR":
                    pos += 4 + unpack_from("<I", data, pos)[0]
                elif tag in ARRAY:
                    pos += 12 + unpack_from("<I", data, pos + 8)[0]
                else:
                    raise ValueError(f"Unknown FBX tag {tag}")
                require(pos <= boundary, "Property overflow")
                node.raw.append(data[start:pos])
            require(pos == boundary, "Property size mismatch")
            if pos < end:
                node.children, pos, node.closing = block(pos, end, depth + 1)
                require(pos == end, "Trailing child data")
            nodes.append(node)
        return nodes, pos, False

    nodes, pos, closed = block(27, len(data), 0)
    require(closed and data[-16:] == END, "Bad FBX footer")
    pad = len(data) - pos - 156
    require(
        0 <= pad <= 20
        and data[pos + 16 : pos + 16 + pad] == bytes(pad)
        and data[-140:-136] == pack("<I", version)
        and data[-136:-16] == bytes(120),
        "Unknown footer fields",
    )
    root = Node("", children=nodes)
    require(root.one("FBXHeaderExtension").one("FBXVersion").get() == version, "Inconsistent version")
    return root, version


def encode_fbx(root, version=7500):
    fmt = header(version)
    out = bytearray(MAGIC + pack("<I", version))

    def write(n):
        name = n.name.encode("utf-8")
        start = len(out)
        out.extend(bytes(fmt.size))
        out.extend(name)
        size = len(out)
        for b in n.raw:
            out.extend(b)
        size = len(out) - size
        for c in n.children:
            write(c)
        if n.closing or n.children:
            out.extend(bytes(fmt.size))
        fmt.pack_into(out, start, len(out), len(n.raw), size, len(name))

    root.one("FBXHeaderExtension").one("FBXVersion").raw = [prop(version)]
    for item in root.children:
        write(item)
    out.extend(bytes(fmt.size))
    out.extend(FOOT + bytes(4))
    out.extend(bytes(16 - len(out) % 16))
    out.extend(pack("<I", version) + bytes(120) + END)
    return bytes(out)


def normalize(root, stem):
    """Exporter-preview materials do not belong on CS2 shader submeshes."""
    require(re.fullmatch(r"[A-Za-z0-9_-]+", stem), f"Review asset name {stem}")
    sub = bool(SUB.search(stem))
    objects = root.one("Objects")
    links = root.one("Connections")
    defs = root.one("Definitions")
    geo = objects.one("Geometry")
    model = objects.one("Model")
    require(geo.get(2) == model.get(2) == "Mesh", "Single static mesh expected")
    require(
        all(c.name in {"Geometry", "Model", "Material", "Texture", "Video"} for c in objects.children),
        "Unsupported scene data",
    )
    require(len(objects.all("Material")) <= 1 or sub, "Ambiguous body materials")
    require(not any(x.name == "Content" and x.raw for x in objects.walk()), "Embedded media")
    for n in (geo, model):
        n.raw[1] = prop(stem + "\x00\x01" + n.name)

    # FBX preview image links are unreliable after relocation. The importer reads
    # the PNGs and settings.json beside the FBX. The editable source is unchanged.
    drop = {"Video", "Texture"}
    if sub:
        drop.add("Material")
        geo.children = [n for n in geo.children if n.name != "LayerElementMaterial"]
        for layer in geo.all("Layer"):
            layer.children = [
                x
                for x in layer.children
                if not (x.name == "LayerElement" and x.one("Type").get() == "LayerElementMaterial")
            ]
    elif not objects.all("Material"):
        used = {n.get() for n in objects.children}
        oid = max(used) + 1
        objects.children.append(
            Node(
                "Material",
                [prop(oid, "L"), prop(stem + "_Mtl\x00\x01Material"), prop("")],
                [
                    Node("Version", [prop(102)]),
                    Node("ShadingModel", [prop("lambert")]),
                    Node("MultiLayer", [prop(False, "C")]),
                ],
            )
        )
        links.children.append(Node("C", [prop("OO"), prop(oid, "L"), prop(model.get(), "L")]))
        if not defs.all("ObjectType") or "Material" not in {d.get() for d in defs.all("ObjectType")}:
            defs.children.append(Node("ObjectType", [prop("Material")], [Node("Count", [prop(1)])]))
    else:
        objects.one("Material").raw[1] = prop(stem + "_Mtl\x00\x01Material")
    ids = {c.get() for c in objects.children if c.name in drop}
    objects.children = [n for n in objects.children if n.name not in drop]
    links.children = [n for n in links.children if n.get(1) not in ids and n.get(2) not in ids]
    counts = Counter(n.name for n in objects.children)
    counts["GlobalSettings"] = 1
    defs.children = [n for n in defs.children if n.name != "ObjectType" or counts[n.get()]]
    for typ in defs.all("ObjectType"):
        typ.one("Count").raw = [prop(counts[typ.get()])]
    defs.one("Count").raw = [prop(sum(counts.values()))]
    for node in root.walk():
        if (
            node.name == "P"
            and node.raw
            and node.get().split("|")[-1] in {"DocumentUrl", "SrcDocumentUrl", "FileName", "Filename", "URL"}
        ):
            if node.raw[-1].startswith(b"S"):
                node.raw[-1] = prop(stem + ".fbx")
    return root
