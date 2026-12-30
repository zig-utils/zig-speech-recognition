"""Offline checks for the split-syllable replay."""

import unittest
from collections import Counter

from crossing import HERE, ROOT, check_correction, turns


class TestCorrections(unittest.TestCase):
    def test_retiming_or_one_word_with_a_stable_reply(self):
        first = {"text": "They moved the cart through the gate.", "start": 0, "end": 3}
        copy = {"text": "Gate.", "start": 3, "end": 3.45}
        reply = {"text": "Yes.", "start": 3.5, "end": 4, "warning_flags": 1, "id": 2}
        before = {"segments": [first, copy, reply]}
        after = {"segments": [dict(first, end=3.46, warning_flags=2), dict(reply, id=1)]}
        old = {"context_revisions": 0}
        new = {"context_revisions": 0, "warning": 1, "boundary_checks": 4, "context_checks": 1}
        check_correction(before, after, old, new)
        after["segments"][0]["text"] = "They moved the caret through the gate."
        with self.assertRaises(ValueError):
            check_correction(before, after, old, new)
        new["context_revisions"] = 1
        check_correction(before, after, old, new)
        with self.assertRaises(ValueError):
            check_correction(
                {"segments": [first, dict(copy, text="Stop."), reply]}, after, old, new
            )
        for delta in ({"boundary_checks": 3}, {"context_checks": 0}, {"warning": 0}):
            with self.assertRaises(ValueError):
                check_correction(before, after, old, {**new, **delta})
        for delta in ({"warning_flags": 0}, {"end": 4.1}, {"text": "No."}):
            with self.assertRaises(ValueError):
                check_correction(
                    before, {"segments": [after["segments"][0], {**reply, **delta}]}, old, new
                )
        for delta in (
            {"start": 0.01},
            {"end": 3},
            {"end": 3.51},
            {"end": 4},
            {"warning_flags": 1},
            {"text": "They moved a caret through the gate."},
            {"text": "They moved the caret through the fence."},
            {"text": "They moved the caret through the gate again."},
        ):
            with self.assertRaises(ValueError):
                check_correction(
                    before, {"segments": [{**after["segments"][0], **delta}, reply]}, old, new
                )


class TestStudy(unittest.TestCase):
    def test_outcomes(self):
        common = {
            "fresh": (13, 13, 4, 4, 0),
            "change": (9, 9, 1, 1, 0),
            "repeat": (17, 17, 3, 3, 0),
        }
        for cp, original, reply, literal in (
            ("q8", (48, 46, 10, 11, 1), (52, 16, 0, 15, 21), 1),
            ("q5", (63, 63, 11, 11, 0), (15, 15, 15, 15, 0), 3),
        ):
            rows = turns.table(HERE / f"{cp}.csv")
            outcomes = dict(
                common, original=original, reply=reply, literal=(literal, literal, 1, 1, 0)
            )
            for group, expected in outcomes.items():
                stats = turns.summarize([r for r in rows if r["group"] == group])
                fields = ("before_errors", "after_errors", "before_exact", "after_exact", "better")
                self.assertEqual(tuple(stats[k] for k in fields), expected, (cp, group))
                self.assertEqual(stats["worse"] + stats["before_failed"] + stats["after_failed"], 0)
            changes = [r for r in rows if int(r["changed"])]
            self.assertEqual(len(changes), 23 if cp == "q8" else 0)
            for r in rows:
                self.assertEqual(r["reviewed"], r["changed"])
                self.assertEqual(r["retimed"], r["changed"])
                if not int(r["changed"]):
                    self.assertEqual(r["before_samples"], r["after_samples"])
                    continue
                self.assertIn(r["group"], ("original", "reply"))
                self.assertTrue(r["id"].startswith("8463-294825-0005"))
                self.assertLess(int(r["after_samples"]), int(r["before_samples"]))
                self.assertEqual(
                    (r["before_boundary_checks"], r["after_boundary_checks"]), ("2", "4")
                )
                self.assertEqual(r["after_context_checks"], "1")
                self.assertEqual(
                    int(r["after_context_revisions"]), int(not r["id"].endswith("-dark-0-24"))
                )
                self.assertGreater(int(r["after_warnings"]), 0)

    def test_selection(self):
        for cp, count in (("q8", 28), ("q5", 34)):
            rows = turns.table(HERE / f"{cp}.csv")
            self.assertEqual(
                Counter(r["group"] for r in rows),
                {
                    "original": count,
                    "fresh": 10,
                    "change": 4,
                    "repeat": 8,
                    "reply": 28,
                    "literal": 2,
                },
            )
            self.assertEqual(len({r["sha"] for r in rows}), len(rows))
            source = turns.table(ROOT / "syllables" / f"{cp}.csv")
            original = {r["id"]: r for r in source if r["group"] not in ("read", "reply", "soft")}
            self.assertEqual(set(original), {r["id"] for r in rows if r["group"] == "original"})
            for row in rows:
                if row["group"] == "original":
                    prior = original[row["id"]]
                    self.assertEqual(row["sha"], prior["sha"])
                    for k in ("sub", "del", "ins", "samples", "warnings"):
                        self.assertEqual(row["before_" + k], prior["after_" + k])
            prior_ids = {r["id"] for r in turns.table(ROOT / "phrases" / f"{cp}.csv")}
            fresh = {r["id"] for r in rows if r["group"] == "fresh"}
            self.assertFalse(fresh & prior_ids)
            self.assertEqual(len({key.split("-")[0] for key in fresh}), 10)
            prior = {
                r["id"]: r["sha"]
                for r in turns.table(ROOT / "displaced" / f"{cp}.csv")
                if r["group"] in ("repeat", "change")
            }
            self.assertEqual(
                prior, {r["id"]: r["sha"] for r in rows if r["group"] in ("repeat", "change")}
            )
            earlier = {}
            for name in (cp, "pauses-" + cp):
                earlier.update(
                    {
                        r["id"]: r["sha"]
                        for r in turns.table(ROOT / "answers" / f"{name}.csv")
                        if r["id"].startswith("8463-294825-0005-")
                    }
                )
            self.assertEqual(earlier, {r["id"]: r["sha"] for r in rows if r["group"] == "reply"})


if __name__ == "__main__":
    unittest.main()
