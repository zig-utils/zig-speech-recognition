"""Verify the paired measurements without a model or audio downloads."""

import unittest
from collections import Counter
from copy import deepcopy

from overlap import CONTROLS, HERE, compare, summarize, table

PRIOR = HERE.parent / "phrases"


def read(cp):
    return table(HERE / f"{cp}.csv")


def identity(r):
    return r["group"], r["id"], r["sha"], r["words"]


def lost_alerts(rows):
    """Track incorrect transcripts that lost their only remaining warning."""
    return {
        (r["group"], r["id"])
        for r in rows
        if int(r["before_warnings"]) > 0
        and int(r["after_warnings"]) == 0
        and any(int(r["after_" + k]) for k in ("sub", "del", "ins"))
    }


class EndingReview(unittest.TestCase):
    def test_warning_coverage(self):
        self.assertEqual(lost_alerts(read("q8")), set())
        self.assertEqual(lost_alerts(read("q5")), {("hold", "5639-40744-0022")})

    def test_inputs_and_baseline(self):
        self.assertEqual(list(map(identity, read("q8"))), list(map(identity, read("q5"))))
        for cp in ("q8", "q5"):
            rows = read(cp)
            prior = {identity(r): r for r in table(PRIOR / f"{cp}.csv")}
            self.assertEqual(len(rows), len({(r["group"], r["id"]) for r in rows}))
            self.assertEqual(
                Counter(r["group"] for r in rows if r["group"] in CONTROLS),
                Counter(pairs=32, controls=168, answers=120, challenges=96, thanks=64),
            )
            for row in rows:
                old = prior[identity(row)]
                for field in ("failed", "sub", "del", "ins", "warnings"):
                    self.assertEqual(row["before_" + field], old["after_" + field])

    def test_changes_have_confirmation(self):
        for cp in ("q8", "q5"):
            for r in read(cp):
                for side in ("before_", "after_"):
                    self.assertGreaterEqual(
                        int(r[side + "boundary_checks"]), 2 * int(r[side + "continued_endings"])
                    )
                    self.assertGreaterEqual(
                        int(r[side + "context_checks"]), int(r[side + "context_revisions"])
                    )
                if int(r["changed"]) or int(r["retimed"]):
                    self.assertTrue(
                        int(r["after_continued_endings"]) or int(r["after_context_revisions"])
                    )
                    self.assertEqual(int(r["after_failed"]), 0)

    def test_error_counts(self):
        for cp, control, expected in [
            ("q8", False, (380, 6937, 566, 555, 5, 6)),
            ("q5", False, (380, 6937, 555, 552, 2, 3)),
            ("q8", True, (480, 6084, 1130, 1127, 2, 2)),
            ("q5", True, (480, 6084, 1220, 1215, 3, 3)),
        ]:
            rows = [r for r in read(cp) if (r["group"] in CONTROLS) == control]
            stats = summarize(rows)
            counts = tuple(
                stats[field]
                for field in ("clips", "words", "before_errors", "after_errors", "better")
            )
            self.assertEqual((*counts, sum(int(r["retimed"]) for r in rows)), expected)
            self.assertEqual((stats["worse"], stats["after_failed"]), (0, 0))

    def test_protected_phrases(self):
        for cp in ("q8", "q5"):
            for row in read(cp):
                if row["group"] == "thanks":
                    self.assertEqual(row["reference_thanks"], "1")
                    self.assertEqual(row["before_thanks"], row["after_thanks"])
                if row["group"] == "challenges" and row["id"] == "1-1-36" and cp == "q8":
                    self.assertGreater(int(row["after_warnings"]), 0)
                    self.assertEqual(row["after_del"], "2")
                if row["group"] == "additional" and row["id"] == "237-134500-0033" and cp == "q8":
                    self.assertEqual((row["before_ins"], row["after_ins"]), ("3", "0"))
                    self.assertEqual(row["after_context_revisions"], "1")
                    self.assertGreater(int(row["after_warnings"]), 0)

    def test_bad_measurements(self):
        clips = [("1", "Hello again", None, "sha")]
        base = {
            "id": "1",
            "output": "Hello again",
            "words": 2,
            "sha": "sha",
            "failed": 0,
            "duration_ms": 1200,
            "segments": [[0, 1.0, -0.2, 0]],
            "decoded": 19200,
        }
        for updates in (
            {"sha": "wrong"},
            {"output": "Hello"},
            {"boundary_checks": 1, "continued_endings": 1},
            {"context_revisions": 1},
            {"segments": [[0, 1.3, -0.2, 0]]},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                result = deepcopy(base)
                result.update(updates)
                list(compare("group", clips, [base], [result]))


class QuietOpenings(unittest.TestCase):
    def test_quiet_word_recall_and_warnings(self):
        for cp, pairs, soft, by_level in (
            ("q8", 44, 52, (5, 3, 1)),
            ("q5", 41, 74, (3, 2, 0)),
        ):
            rows = read(f"lead-{cp}")
            self.assertEqual(lost_alerts(rows), {("extra", "7021-79740-0006")})
            self.assertEqual(sum(int(r["retimed"]) for r in rows), 9)
            for group, errors in (("pairs", pairs), ("soft", soft)):
                controls = [r for r in rows if r["group"] == group]
                counts = summarize(controls)
                for side in ("before_", "after_"):
                    self.assertEqual(counts[side + "errors"], errors)
                    self.assertEqual(counts[side + "failed"], 0)
                for row in controls:
                    for key in ("first", "warnings", "samples", "sub", "del", "ins"):
                        self.assertEqual(row["before_" + key], row["after_" + key])
                    self.assertEqual((row["retimed"], row["changed"]), ("0", "0"))
            for db, expected in zip((36, 42, 48), by_level, strict=True):
                matches = sum(
                    int(r["after_first"])
                    for r in rows
                    if r["group"] == "soft" and r["id"].endswith(f"-{db}")
                )
                self.assertEqual(matches, expected)

    def test_matches_and_controls(self):
        a, b = [table(HERE / f"lead-{cp}.csv") for cp in ("q8", "q5")]
        self.assertEqual(list(map(identity, a)), list(map(identity, b)))
        self.assertEqual(len({(r["group"], r["id"]) for r in a}), 101)
        for cp, rows, before, after, improved in (("q8", a, 38, 31, 6), ("q5", b, 44, 37, 7)):
            recordings = [r for r in rows if r["group"] not in ("soft", "pairs")]
            controls = [r for r in rows if r["group"] in ("soft", "pairs")]
            self.assertEqual(Counter(r["group"] for r in controls), Counter(pairs=32, soft=48))
            self.assertFalse(any(int(r["reviewed"]) for r in controls))
            self.assertEqual(
                Counter(r["id"].split("-")[-1] for r in controls if r["group"] == "soft"),
                Counter({"36": 16, "42": 16, "48": 16}),
            )
            stats = summarize(recordings)
            self.assertEqual(
                (stats["clips"], stats["words"], stats["before_errors"], stats["after_errors"]),
                (21, 324, before, after),
            )
            self.assertEqual(
                (stats["before_exact"], stats["after_exact"], stats["better"], stats["worse"]),
                (5, 10, improved, 0),
            )
            ending = {identity(r): r for r in read(cp)}
            prior = {identity(r): r for r in table(PRIOR / f"{cp}.csv")}
            for row in rows:
                if row["group"] != "soft":
                    key = identity(row)
                    baseline = ending.get(key, prior[key])
                    for name in ("failed", "sub", "del", "ins", "warnings"):
                        self.assertEqual(row["before_" + name], baseline["after_" + name])
                if int(row["changed"]):
                    self.assertEqual((row["before_first"], row["after_first"]), ("0", "1"))
                    self.assertEqual(row["retimed"], "1")


if __name__ == "__main__":
    unittest.main()
