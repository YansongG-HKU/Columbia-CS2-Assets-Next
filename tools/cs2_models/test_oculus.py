"""Small synthetic proof fixtures use no engine or proprietary files."""

from copy import deepcopy
from unittest import TestCase
from oculus import ASSET, MAIN_WIN, MID_WIN, CUTS, STAGES, verify_delivery


def example(project):
    index = dict(project=project, files={})

    def attach(level, digest):
        index["files"]["example/" + ASSET + level + ".fbx"] = {"sha256": digest}

    attach("_Win", MAIN_WIN)
    attach("_LOD1_Win", MID_WIN)
    rows = {}
    for level, change in (("", 0), ("_LOD1", 120), ("_LOD2", 0), ("_LOD2_Win", 18)):
        far = level == "_LOD2"
        first, last = STAGES[project if far else level]
        final = CUTS.get(level, last)
        attach(level, final)
        row = rows[ASSET + level] = dict(before=first, after=last, output=final, change=change)
        if level != "_LOD2_Win":
            row["aperture"] = dict(
                faces=list(range(682, 700)) if far else [16, *range(166, 183)],
                open_faces=18,
                probes=774,
                body_crossings=0,
                min_support_m=0.02,
                max_support_m=0.05,
                front_clear_lower_m2=2.96,
                pane_m2=3.09017,
            )
    return index, rows


class ApertureProof(TestCase):
    def test_two_lineages_and_legacy(self):
        for p in ["Next", "Columbia"]:
            index, rows = example(p)
            verify_delivery(index, rows)
            with self.assertRaises(ValueError):
                verify_delivery(index, {})
            index["project"] = "Columbia" if p == "Next" else "Next"
            with self.assertRaises(ValueError):
                verify_delivery(index, rows)
        verify_delivery(dict(project="Next", files={"old.fbx": {"sha256": "a" * 64}}), {})

    def test_changed_output_or_missing_record(self):
        index, rows = example("Next")
        for name in index["files"]:
            altered = deepcopy(index)
            altered["files"][name]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_delivery(altered, rows)
        for stem in rows:
            altered = deepcopy(rows)
            altered[stem]["change"] -= 1
            with self.assertRaises(ValueError):
                verify_delivery(index, altered)
            del altered[stem]
            with self.assertRaises(ValueError):
                verify_delivery(index, altered)

    def test_fail_closed_on_lost_visibility(self):
        index, rows = example("Columbia")
        for field, value in [
            ("open_faces", 17),
            ("faces", [16] * 18),
            ("probes", 773),
            ("body_crossings", 1),
            ("min_support_m", 0),
            ("max_support_m", 0.15),
            ("front_clear_lower_m2", 2.9),
        ]:
            altered = deepcopy(rows)
            altered[ASSET]["aperture"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_delivery(index, altered)
