"""Audit the paired counts without the recordings or checkpoint."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from quiet import compare, totals, unchanged
from noise import fixtures
from compare_search import table

ROOT = Path(__file__).resolve().parent


def batch(name, db):
    return [r for r in table(ROOT / f"{name}.csv") if int(r["attenuation_db"]) == db]


class QuietTests(unittest.TestCase):
    def test_mismatched_audio_or_control(self):
        clip = ("sample", "one", None, "sha")
        record = dict(
            id="sample",
            sha="sha",
            words=1,
            output="",
            duration_ms=1000,
            segments=[],
            active_frames=3,
            faint_frames=2,
            failed=0,
        )
        self.assertEqual(unchanged([clip], [record], [record]), 1)
        for altered in (
            dict(record, sha="bad"),
            dict(record, words=3),
            dict(record, faint_frames=4),
            dict(record, segments=[[0, 1.2, -0.3, 0]]),
        ):
            with self.assertRaises(ValueError):
                list(compare("tune", 58, [clip], [record], [altered]))
            with self.assertRaises(ValueError):
                unchanged([clip], [record], [altered])
        with self.assertRaises(ValueError):
            list(compare("tune", 58, [clip], [], [record]))

    def test_reference_integrity(self):
        for cp, n in (("q8", 560), ("q5", 160), ("normalized", 80)):
            rows = table(ROOT / f"{cp}.csv")
            self.assertEqual(len(rows), n)
            self.assertEqual(len({r["sha"] for r in rows}), n)
            for r in rows:
                for side in ("before", "after"):
                    self.assertEqual(r[side + "_failed"], "0")
                    self.assertTrue(0 <= int(r[side + "_faint"]) <= int(r[side + "_active"]))
                    self.assertIn(r[side + "_empty"], ("0", "1"))
                    if int(r[side + "_empty"]):
                        self.assertEqual(r[side + "_del"], r["words"])
                        self.assertEqual(r[side + "_ins"], "0")
        for cp in ("q8", "q5"):
            reference = [
                r
                for r in table(ROOT.parent / f"confidence/{cp}.csv")
                if r["attenuation_db"] == "50"
            ]
            for a, b, c in zip(reference, batch(cp, 50), batch(cp, 58), strict=True):
                for k in ("group", "id", "words"):
                    self.assertEqual(a[k], b[k])
                    self.assertEqual(a[k], c[k])
                self.assertEqual(a["sha"], b["sha"])
                self.assertNotEqual(a["sha"], c["sha"])
                for k, d in (("sub", "sub"), ("del", "delete"), ("ins", "insert")):
                    self.assertEqual(a[d], b["before_" + k])
        prev = [r for r in table(ROOT.parent / "normalize/q8.csv") if r["attenuation_db"] == "58"]
        for a, b, c in zip(prev, batch("q8", 58)[:80], batch("normalized", 58), strict=True):
            self.assertEqual(a["sha"], b["sha"])
            self.assertEqual(a["sha"], c["sha"])
            for k in ("sub", "del", "ins", "empty", "warned"):
                self.assertEqual(a["default_" + k], b["before_" + k])
                self.assertEqual(a["after_" + k], c["before_" + k])

    def test_additional_recordings(self):
        rows = batch("q8", 56)
        reference = [r for r in table(ROOT.parent / "selection/q8.csv") if r["group"] == "extra"][
            :80
        ]
        self.assertEqual(len({r["id"].split("-")[0] for r in rows}), 40)
        self.assertFalse({r["id"] for r in rows} & {r["id"] for r in batch("q8", 58)})
        for a, b in zip(reference, rows, strict=True):
            self.assertEqual((a["id"], a["words"]), (b["id"], b["words"]))
            self.assertNotEqual(a["sha"], b["sha"])

    def test_noise_inputs(self):
        rows = table(ROOT / "noise.csv")
        self.assertEqual(len(rows), 116)
        with tempfile.TemporaryDirectory() as out:
            for f, r in zip(fixtures(Path(out)), rows, strict=True):
                self.assertEqual(f.stem, r["level"] + "-" + r["signal"])
                self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), r["sha"])
                for tag in ("before", "after"):
                    self.assertTrue(0 <= int(r[tag + "_active"]) <= 298)
                    self.assertIn(r[tag + "_text"], ("0", "1"))
                    if int(r[tag + "_words"]):
                        self.assertGreater(int(r[tag + "_decoded"]), 0)
                        self.assertEqual(r[tag + "_text"], "1")

    def test_noise_counts(self):
        rows = table(ROOT / "noise.csv")
        for group, expected in {
            "development": (60, 32, 20, 18, 0),
            "additional": (32, 29, 9, 9, 2),
            "reserved": (24, 21, 13, 13, 0),
        }.items():
            batch = [r for r in rows if r["group"] == group]
            keys = ("before_decoded", "before_text", "before_words", "after_decoded")
            self.assertEqual(
                (len(batch), *(sum(int(r[k]) > 0 for r in batch) for k in keys)), expected
            )
        self.assertTrue(all(r["after_text"] == "0" and r["after_words"] == "0" for r in rows))

    def test_error_counts(self):
        keys = (
            "words",
            "before_errors",
            "after_errors",
            "before_exact",
            "after_exact",
            "better",
            "worse",
            "before_del",
            "after_del",
            "before_empty",
            "after_empty",
        )
        expected = {
            ("q8", 50): (5233, 474, 456, 80, 82, 7, 3, 69, 46, 1, 0),
            ("q8", 58): (5233, 2346, 680, 28, 56, 162, 11, 1852, 94, 31, 0),
            ("q8", 56): (1614, 354, 158, 25, 31, 29, 2, 221, 19, 6, 0),
            ("q5", 50): (1914, 206, 199, 19, 19, 1, 1, 39, 23, 0, 0),
            ("q5", 58): (1914, 918, 292, 10, 16, 49, 4, 743, 48, 11, 0),
            ("normalized", 58): (1914, 495, 378, 12, 14, 17, 1, 231, 118, 3, 0),
        }
        for (name, db), counts in expected.items():
            s = totals(batch(name, db))
            self.assertEqual(tuple(s[k] for k in keys), counts, (name, db))


if __name__ == "__main__":
    unittest.main()
