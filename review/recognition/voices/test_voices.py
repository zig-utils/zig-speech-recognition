"""Offline checks for the speaker scoring rules and published tables."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from score import assign, errors, pattern, read_trials

ROOT = Path(__file__).resolve().parent


class SpeakerTests(unittest.TestCase):
    def test_turn_labels(self):
        self.assertEqual(pattern([8, None, 8, 3, 1, 3]), "0-0121")
        segments = [
            {"start": 0.0, "end": 0.15, "speaker": 4},
            {"start": 0.15, "end": 0.4, "speaker": 9},
            {"start": 0.6, "end": 0.9, "speaker": 4},
        ]
        parts = [(0, 0, 100), (1, 100, 400), (2, 400, 600), (0, 600, 900)]
        self.assertEqual(assign(segments, parts), "01-0")
        self.assertEqual(assign([], parts), "----")

    def test_unknown_pairs(self):
        self.assertEqual(errors("0101", "01-0"), [0, 1, 1, 3])
        self.assertEqual(errors("0101", "0123"), [0, 2, 0, 0])
        self.assertEqual(errors("0101", "0101"), [1, 0, 0, 0])

    def test_invalid_trials(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "trial.csv"
            row = "0,0,1,0,0,0,0\n"
            for data in (row, row * 2, "0,0,1,0,1,0,0", "0,0,1,0,0,2,0"):
                source.write_text(data)
                with self.assertRaises(ValueError):
                    read_trials(source)

    def test_replies(self):
        report = json.loads((ROOT / "replies.json").read_text())
        self.assertEqual(set(report), {"tune", "hold"})
        changed = 0
        for group in report.values():
            self.assertEqual(set(group), {"return", "new", "choice"})
            for mode in group.values():
                counts = mode["transitions"]
                self.assertEqual(sum(counts.values()), 1120)
                changes = sum(n for key, n in counts.items() if len(set(key.split("_to_"))) > 1)
                self.assertEqual(changes, mode["changed"])
                self.assertEqual(changes, mode["changed_and_flagged"])
                self.assertLessEqual(changes, mode["flagged_after"])
                changed += changes
        self.assertEqual(changed, 275)
        for mode, expected in [
            ("return", [133, 262]),
            ("new", [2169, 2158]),
            ("choice", [128, 253]),
        ]:
            totals = [0, 0]
            for group in report.values():
                for transition, n in group[mode]["transitions"].items():
                    for i, outcome in enumerate(transition.split("_to_")):
                        if outcome == "correct":
                            totals[i] += n
            self.assertEqual(totals, expected)

    def test_recordings(self):
        seen = set()
        for name, size, old, new in [
            ("mixtures", 60, [15, 37, 82, 0], [15, 30, 85, 0]),
            ("repeated", 5, [2, 25, 0, 0], [2, 9, 4, 0]),
        ]:
            with (ROOT / (name + ".csv")).open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["clip"] for r in rows}), size)
            for row in rows:
                self.assertNotIn(row["wav"], seen)
                self.assertRegex(row["wav"], r"^[0-9a-f]{64}$")
                seen.add(row["wav"])
                self.assertEqual(row["text_changed"], "0")
                self.assertEqual(len(row["reference"]), len(row["before"]))
                self.assertEqual(len(row["reference"]), len(row["after"]))
            for key, counts in [("before", old), ("after", new)]:
                scores = [errors(row["reference"], row[key]) for row in rows]
                self.assertEqual([sum(values) for values in zip(*scores)], counts)


if __name__ == "__main__":
    unittest.main()
