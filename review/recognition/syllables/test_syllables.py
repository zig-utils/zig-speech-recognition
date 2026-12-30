"""Verify the original speech, reply controls, search evidence and edit counts."""

import unittest

from syllables import HERE, REPLIES, SOURCES, compare, turns


def results(cp):
    return turns.table(HERE / f"{cp}.csv")


def originals(rows):
    return [r for r in rows if r["group"] not in ("reply", "soft")]


class TestSyllables(unittest.TestCase):
    def test_baseline(self):
        for cp, count in (("q8", 31), ("q5", 37)):
            archive = {}
            for stem in (
                "phrases/",
                "overlap/",
                "overlap/lead-",
                "splits/",
                "clause_runs/",
                "displaced/",
                "displaced/wider-",
            ):
                for r in turns.table(HERE.parent / f"{stem}{cp}.csv"):
                    archive[r["group"], r["id"]] = r
            selected = originals(results(cp))
            self.assertEqual(len(selected), count)
            self.assertEqual(len({r["sha"] for r in selected}), count)
            for r in selected:
                prior = archive[r["group"], r["id"]]
                for k in ("sha", "words"):
                    self.assertEqual(prior[k], r[k])
                for k in ("sub", "ins", "del", "failed"):
                    self.assertEqual(prior["after_" + k], r["before_" + k])

    def test_reply_audio_and_labels(self):
        baseline = turns.table(HERE.parent / "phrases" / "q8.csv")
        counts = {r["id"]: int(r["words"]) for r in baseline if r["id"] in SOURCES}
        self.assertEqual(len(REPLIES), 2)
        controls = []
        for cp in ("q8", "q5"):
            selected = [r for r in results(cp) if r["group"] in ("reply", "soft")]
            self.assertEqual(len(selected), 48)
            self.assertEqual(len({r["sha"] for r in selected}), 48)
            controls.append({r["id"]: (r["sha"], r["group"], int(r["words"])) for r in selected})
        self.assertEqual(controls[0], controls[1])
        for key in SOURCES:
            for word in ("ah", "dark"):
                for gap in (0, 100):
                    for db in (0, 24):
                        _, group, n = controls[0][f"{key}-{word}-{gap}-{db}"]
                        self.assertEqual(group, "soft" if db else "reply")
                        self.assertEqual(n, counts[key] + 1)

    def test_totals(self):
        for cp, original, normal, soft in (
            ("q8", (75, 68, 5, 6, 10), (30, 30, 0, 3, 3), (45, 45, 0, 1, 1)),
            ("q5", (84, 79, 4, 8, 11), (24, 24, 0, 7, 7), (41, 39, 2, 1, 2)),
        ):
            rows = results(cp)
            for group, expected in (("original", original), ("reply", normal), ("soft", soft)):
                selected = (
                    originals(rows)
                    if group == "original"
                    else [r for r in rows if r["group"] == group]
                )
                stats = turns.summarize(selected)
                self.assertEqual(
                    tuple(
                        stats[k]
                        for k in (
                            "before_errors",
                            "after_errors",
                            "better",
                            "before_exact",
                            "after_exact",
                        )
                    ),
                    expected,
                )
                self.assertEqual(
                    tuple(stats[k] for k in ("worse", "before_failed", "after_failed")), (0, 0, 0)
                )

    def test_genuine_replies(self):
        for cp, normal, soft in (("q8", 11, 3), ("q5", 14, 5)):
            for group, expected in (("reply", normal), ("soft", soft)):
                rows = [r for r in results(cp) if r["group"] == group]
                self.assertEqual(sum(int(r["after_last"]) for r in rows), expected)
                for r in rows:
                    self.assertEqual(r["before_last"], r["after_last"])
                    if group == "reply":
                        self.assertEqual(r["reviewed"], "0")

    def test_which_endings_changed(self):
        for cp, other in (
            ("q8", {"2094-142345-0026", "1089-134686-0010"}),
            ("q5", {"8463-294825-0005"}),
        ):
            rows = results(cp)
            revised = {r["id"] for r in originals(rows) if int(r["changed"])}
            self.assertEqual(
                revised, other | {"237-134500-0019", "5105-28241-0009", "4446-2273-0028"}
            )
            self.assertEqual(sum(int(r["changed"]) for r in rows if r["group"] == "soft"), 5)
            for r in rows:
                self.assertEqual(r["changed"], r["retimed"])
                self.assertEqual(
                    int(r["after_context_revisions"]) - int(r["before_context_revisions"]),
                    int(r["changed"]),
                )
                if int(r["changed"]):
                    self.assertGreater(int(r["after_warnings"]), 0)
                    self.assertGreaterEqual(int(r["after_boundary_checks"]), 2)
                    self.assertGreaterEqual(int(r["after_context_checks"]), 1)
                else:
                    self.assertEqual(r["before_warnings"], r["after_warnings"])

    def test_existing_search_can_confirm_a_new_end(self):
        clip = ("cut", "This is my hat.", None, "digest")
        old = {
            "id": clip[0],
            "sha": clip[3],
            "words": 4,
            "output": "This is my hat. At.",
            "failed": 0,
            "warning": 1,
            "boundary_checks": 2,
            "continued_endings": 0,
            "context_checks": 1,
            "context_revisions": 0,
            "duration_ms": 2000,
            "segments": [[0, 1.6, -0.3, 0], [1.6, 2, -0.8, 1]],
        }
        new = dict(
            old,
            output=clip[1],
            segments=[[0, 1.9, -0.3, 2]],
            context_revisions=1,
            continued_endings=1,
        )
        self.assertEqual(compare("test", clip, old, new)["after_last"], 1)
        for change in (
            {"boundary_checks": 1},
            {"context_checks": 0},
            {"context_revisions": 0},
            {"warning": 0},
            {"segments": [[0, 1.9, -0.3, 1]]},
            {"output": "", "failed": 1},
        ):
            with self.assertRaises(ValueError):
                compare("test", clip, old, dict(new, **change))


if __name__ == "__main__":
    unittest.main()
