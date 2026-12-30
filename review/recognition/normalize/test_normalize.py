"""Check normalization trial integrity without audio or weights."""

from pathlib import Path
import unittest

from normalize import compare, totals
from compare_search import table

ROOT = Path(__file__).resolve().parent


class NormalizeTests(unittest.TestCase):
    def test_trial_identity(self):
        item = ("clip", "one", None, "sha")
        record = dict(
            id="clip",
            output="",
            failed=0,
            sha="sha",
            duration_ms=1000,
            words=1,
            segments=[],
            warning=0,
        )

        def batch(c, a, b):
            return list(compare("tune", 50, [item], c, a, b))

        rows = batch([record], [record], [record])
        self.assertEqual(totals(rows)["after_del"], 1)
        for group in range(3):
            for bad in (
                [],
                [dict(record, sha="other")],
                [dict(record, words=2)],
                [dict(record, segments=[[0, 1.5, -0.2, 0]])],
            ):
                inputs = [[record], [record], [record]]
                inputs[group] = bad
                with self.assertRaises(ValueError):
                    batch(*inputs)

    def test_inputs(self):
        for cp, n in (("q8", 320), ("q5", 80)):
            rows = table(ROOT / f"{cp}.csv")
            self.assertEqual(len(rows), n)
            self.assertEqual(len({r["sha"] for r in rows}), n)
            prev = [
                r
                for r in table(ROOT.parent / f"confidence/{cp}.csv")
                if r["attenuation_db"] == "50"
            ]
            for r, old in zip([r for r in rows if r["attenuation_db"] == "50"], prev, strict=True):
                for k in ("group", "id", "sha", "words"):
                    self.assertEqual(r[k], old[k])
                for k, source in (
                    ("sub", "sub"),
                    ("del", "delete"),
                    ("ins", "insert"),
                    ("warned", "after_warned"),
                ):
                    self.assertEqual(r["default_" + k], old[source])
            if cp == "q8":
                for r, old in zip(rows[240:], prev[:80], strict=True):
                    self.assertEqual(r["attenuation_db"], "58")
                    self.assertNotEqual(r["sha"], old["sha"])
                    for k in ("id", "group", "words"):
                        self.assertEqual(r[k], old[k])
            for r in rows:
                for side in ("default", "before", "after"):
                    self.assertEqual(r[side + "_failed"], "0")
                    self.assertIn(r[side + "_empty"], ("0", "1"))
                    if r[side + "_empty"] == "1":
                        self.assertEqual(r[side + "_del"], r["words"])
                        self.assertEqual(r[side + "_ins"], "0")

    def test_counts(self):
        expected = {
            ("q8", "50"): (5233, 474, 650, 495, 54, 73, 63, 17, 1, 0, 186, 72),
            ("q8", "58"): (1914, 934, 935, 495, 6, 12, 56, 10, 10, 3, 739, 231),
            ("q5", "50"): (1914, 206, 273, 231, 17, 19, 19, 4, 0, 0, 75, 42),
        }
        for (cp, db), counts in expected.items():
            stats = totals([r for r in table(ROOT / f"{cp}.csv") if r["attenuation_db"] == db])
            keys = (
                "words",
                "default_errors",
                "before_errors",
                "after_errors",
                "before_exact",
                "after_exact",
                "better",
                "worse",
                "before_empty",
                "after_empty",
                "before_del",
                "after_del",
            )
            self.assertEqual(tuple(stats[k] for k in keys), counts)


if __name__ == "__main__":
    unittest.main()
