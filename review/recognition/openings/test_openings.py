"""Verify the stored recognition tables and the input checks offline."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fixtures import plans, singles, transfer
from rhythm import verify
from score import edit, measure, read_side, sides, totals, words

here = Path(__file__).resolve().parent


class OpeningTests(unittest.TestCase):
    def test_failures_are_scored(self):
        scored = measure(None, ["yes", "yes", "no"])
        self.assertEqual((scored["failed"], scored["delete"], scored["edits"]), (1, 3, 3))
        self.assertEqual(scored["warned"], "")

    def test_only_explicit_failures_count(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "base").mkdir()
            trace = root / "base.trace"
            for text in ("", "case001.wav (transcribe) OutOfMemory"):
                trace.write_text(text)
                with self.assertRaises(ValueError):
                    read_side(root, "base", {"case001"})
            trace.write_text("case001.wav (transcribe) LowQualityTranscript")
            self.assertEqual(read_side(root, "base", {"case001"}), {"case001": None})
            (root / "base/case001.json").write_text(json.dumps({"text": "unexpected"}))
            with self.assertRaises(ValueError):
                read_side(root, "base", {"case001"})

    def test_alignment(self):
        word = dict(start=0.0, end=0.5, word="Stay.")
        caption = dict(start=0.0, end=0.5, text="Stay.", words=[word])
        data = dict(
            text="Stay.", duration=0.5, segments=[caption], timings={"low_confidence_windows": 0}
        )
        self.assertEqual(measure(data, ["stay"])["edits"], 0)
        for bad in (dict(start=-0.1), dict(end=0.6), dict(word="other")):
            caption["words"] = [dict(word, **bad)]
            with self.assertRaises(ValueError):
                measure(data, ["stay"])

    def test_tables(self):
        seen = set()
        for name, plan, size in [
            ("cases", plans, 270),
            ("transfer", transfer, 54),
            ("singles", singles, 64),
        ]:
            with (here / (name + ".csv")).open() as src:
                rows = list(csv.DictReader(src))
            self.assertEqual(len(rows), size)
            for i, (row, ref) in enumerate(zip(rows, plan(), strict=True)):
                self.assertEqual(row["name"], f"case{i:03}")
                self.assertEqual(
                    (row["voice"], row["word"], int(row["count"]), row["kind"], row["text"]), ref
                )
                self.assertRegex(row["sha"], r"^[0-9a-f]{64}$")
                self.assertNotIn(row["sha"], seen)
                seen.add(row["sha"])
                for side in sides:
                    failure = row[side + "_failed"]
                    self.assertIn(failure, ("0", "1"))
                    self.assertIn(row[side + "_warned"], ("",) if failure == "1" else ("0", "1"))
                    if failure == "1":
                        self.assertEqual(row[side + "_text"], "")
                    self.assertEqual(
                        edit(words(row["text"]), words(row[side + "_text"])),
                        tuple(
                            int(row[side + "_" + k]) for k in ["edits", "sub", "delete", "insert"]
                        ),
                    )

    def test_single_word_controls(self):
        with (here / "singles.csv").open() as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(totals(rows, "base"), (42, 22, 0, 1))
        self.assertEqual(totals(rows, "final"), (43, 21, 0, 1))
        changed = [r for r in rows if words(r["base_text"]) != words(r["final_text"])]
        self.assertEqual(
            [(r["voice"], r["text"], r["final_warned"]) for r in changed],
            [("Daniel", "Help.", "1")],
        )
        self.assertEqual(words(changed[0]["final_text"]), ["help"])

    def test_rhythm(self):
        with (here / "rhythm.csv").open() as src:
            rows = list(csv.DictReader(src))
        counts = verify(rows)
        self.assertEqual((counts["ordinary_exact"], counts["stress_exact"]), (40, 170))
        self.assertEqual(counts["ordinary_unwarned"] + counts["stress_unwarned"], 0)
        # A matching transcript cannot hide a violation of the search cap.
        trial = next(r for r in rows if r["cap"] == "1")
        trial["beam"] = "2"
        with self.assertRaisesRegex(ValueError, "Exceeded search cap"):
            verify(rows)

    def test_key_cases(self):
        with (here / "cases.csv").open() as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(totals(rows, "base"), (107, 415, 4, 18))
        self.assertEqual(totals(rows, "final"), (148, 333, 0, 9))
        with (here / "transfer.csv").open() as src:
            extra = list(csv.DictReader(src))
        self.assertEqual(totals(extra, "base"), (29, 50, 0, 2))
        self.assertEqual(totals(extra, "final"), (36, 41, 0, 1))
        for group, regressions in [(rows, {"case051"}), (extra, {"case004"})]:
            self.assertEqual(
                {r["name"] for r in group if int(r["base_edits"]) < int(r["final_edits"])},
                regressions,
            )
            self.assertFalse(any(not int(r["base_edits"]) and int(r["final_edits"]) for r in group))
        self.assertEqual(
            {r["name"] for r in rows if int(r["base_failed"])},
            {"case070", "case071", "case088", "case089"},
        )
        for i in [0, 3, 6, 70, 71, 88, 89, 90]:
            self.assertGreater(int(rows[i]["base_edits"]), 0)
            self.assertEqual(rows[i]["final_edits"], "0")


if __name__ == "__main__":
    unittest.main()
