"""Recompute word errors and verify that revised readings remain flagged."""

import unittest

from splits import HERE, compare, turns


def rows(cp):
    return turns.table(HERE / f"{cp}.csv")


def subset(data, group):
    return [r for r in data if category(r) == group]


def category(row):
    group = row["group"]
    if group in ("recorded", "soft", "commands"):
        return group
    return "controls" if group in turns.CONTROLS else "recordings"


class SplitStudy(unittest.TestCase):
    def test_inputs(self):
        for cp, count in (("q8", 245), ("q5", 234)):
            old = {}
            for prefix in ("phrases/", "overlap/", "overlap/lead-", "quiet_turns/"):
                file = HERE.parent / f"{prefix}{cp}.csv"
                for r in turns.table(file):
                    old[r["group"], r["id"]] = r
            data = rows(cp)
            self.assertEqual(len(data), count + 148)
            self.assertEqual(len({(r["group"], r["id"]) for r in data}), len(data))
            for r in data:
                ref = old[r["group"], r["id"]]
                for field in ("sha", "words"):
                    self.assertEqual(r[field], ref[field])
                for field in ("failed", "sub", "del", "ins", "warnings"):
                    self.assertEqual(r["before_" + field], ref["after_" + field])

    def test_reused_audio(self):
        # Count the underlying sentence once, even when several replies
        # or quiet turns have been paired with it.
        target = "6829-68769-0013"
        for cp, occurrences, changed in (("q8", 47, 17), ("q5", 43, 21)):
            source = {}
            for prefix in ("tails/thanks-", "tails/challenges-", "quiet_turns/"):
                for r in turns.table(HERE.parent / f"{prefix}{cp}.csv"):
                    source[r["group"], r["id"]] = r["source"]
            data = rows(cp)
            matching = [r for r in data if source.get((r["group"], r["id"]), r["id"]) == target]
            self.assertEqual(len(matching), occurrences)
            self.assertEqual(sum(int(r["changed"]) for r in matching), changed)
            self.assertEqual(sum(int(r["changed"]) for r in data), changed)
            (original,) = [r for r in matching if r["group"] == "short"]
            self.assertEqual((original["before_sub"], original["before_del"]), ("3", "2"))
            self.assertEqual((original["after_sub"], original["after_del"]), ("2", "1"))

    def test_error_counts(self):
        for cp, group, size, before, after, improved in (
            ("q8", "recordings", 148, 272, 270, 1),
            ("q5", "recordings", 150, 306, 304, 1),
            ("q8", "controls", 97, 405, 393, 6),
            ("q5", "controls", 84, 347, 335, 6),
            ("q8", "recorded", 76, 246, 226, 10),
            ("q5", "recorded", 76, 250, 222, 14),
            ("q8", "soft", 48, 44, 44, 0),
            ("q5", "soft", 48, 47, 47, 0),
            ("q8", "commands", 24, 32, 32, 0),
            ("q5", "commands", 24, 33, 33, 0),
        ):
            stats = turns.summarize(subset(rows(cp), group))
            self.assertEqual(
                (stats["clips"], stats["before_errors"], stats["after_errors"]),
                (size, before, after),
            )
            self.assertEqual(
                (stats["better"], stats["worse"], stats["after_failed"]), (improved, 0, 0)
            )

    def test_timing_and_warnings(self):
        for cp, moved, before, after in (("q8", 17, 337, 352), ("q5", 6, 323, 342)):
            data = rows(cp)
            self.assertEqual(sum(int(r["retimed"]) for r in data), moved)
            self.assertEqual(max(int(r["extension_ms"]) for r in data), 60)
            self.assertEqual(sum(int(r["before_warnings"]) for r in data), before)
            self.assertEqual(sum(int(r["after_warnings"]) for r in data), after)
            for r in data:
                self.assertEqual(r["before_first"], r["after_first"])
                self.assertLessEqual(int(r["before_warnings"]), int(r["after_warnings"]))

    def test_review_accounting(self):
        for cp in ("q8", "q5"):
            for r in rows(cp):
                checks = int(r["after_context_checks"]) - int(r["before_context_checks"])
                revisions = int(r["after_context_revisions"]) - int(r["before_context_revisions"])
                self.assertTrue(0 <= revisions <= checks)
                self.assertEqual(int(r["reviewed"]), int(checks > 0))
                self.assertEqual(int(r["changed"]), int(revisions > 0))
                self.assertTrue(0 <= int(r["extension_ms"]) <= 120 * revisions)
                self.assertEqual(int(r["retimed"]), int(int(r["extension_ms"]) > 0))
                samples = int(r["after_samples"]) - int(r["before_samples"])
                self.assertTrue(28800 * checks <= samples <= 80015 * checks)
                if revisions:
                    self.assertGreater(int(r["after_warnings"]), 0)
                    self.assertEqual(r["after_failed"], "0")
                else:
                    self.assertEqual(r["retimed"], "0")
                    for field in ("first", "warnings", "sub", "del", "ins", "failed"):
                        self.assertEqual(r["after_" + field], r["before_" + field])

    def test_invalid_pairs(self):
        clip = ("1", "We will pick up the books after class.", None, "digest")
        base = {
            "id": "1",
            "sha": "digest",
            "words": 8,
            "duration_ms": 2500,
            "output": "We will pickup the books after class.",
            "segments": [[0, 2.4, -0.4, 0]],
            "warning": 0,
            "failed": 0,
            "decoded": 40000,
            "context_checks": 0,
            "context_revisions": 0,
        }
        candidate = dict(
            base,
            output=clip[1],
            context_checks=1,
            context_revisions=1,
            decoded=80000,
            warning=1,
            segments=[[0, 2.4, -0.3, 2]],
        )
        (row,) = compare("short", [clip], [base], [candidate])
        self.assertEqual(row["changed"], 1)
        for changes in (
            {"warning": 0},
            {"segments": base["segments"]},
            {"segments": [[0, 2.2, -0.3, 2]]},
            {"segments": [[0.1, 2.4, -0.3, 2]]},
            {"segments": [[0, 2.4, -0.3, 128]]},
            {"output": "We should collect the books after class."},
            {"decoded": 40000},
            {"context_revisions": 0},
            {"context_checks": 0},
            {"output": base["output"]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                list(compare("short", [clip], [base], [dict(candidate, **changes)]))
        with self.assertRaises(ValueError):
            list(compare("short", [clip], [base], [dict(base, warning=1)]))


if __name__ == "__main__":
    unittest.main()
