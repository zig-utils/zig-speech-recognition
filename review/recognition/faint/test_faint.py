"""Audit quiet trials without needing the recordings or weights."""

import csv
from pathlib import Path
import unittest

from faint import DB, GROUPS, summarize, unchanged

ROOT = Path(__file__).resolve().parent


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def totals(rows):
    stats = summarize(rows)
    return (
        stats["words"],
        stats["before_errors"],
        stats["after_errors"],
        stats["before_exact"],
        stats["after_exact"],
        stats["better"],
        stats["worse"],
        sum(int(r["recovered"]) > 0 for r in rows),
        sum(int(r["changed"]) for r in rows),
        sum(int(r["retimed"]) for r in rows),
    )


class FaintTests(unittest.TestCase):
    def test_q8_pairs(self):
        rows = table(ROOT / "q8.csv")
        previous = table(ROOT.parent / "levels/offline.csv")
        extra = table(ROOT.parent / "sentences/fresh-auto.csv")
        self.assertEqual(len(rows), 400)
        self.assertEqual(len({r["sha"] for r in rows}), 400)
        for old, r in zip(previous, rows[:240], strict=True):
            for field in ("id", "group", "attenuation_db", "sha", "words"):
                self.assertEqual(old[field], r[field])
            for field in ("sub", "del", "ins", "failed"):
                self.assertEqual(old["after_" + field], r["before_" + field])
        for old, r in zip(extra, rows[240:], strict=True):
            self.assertEqual((r["id"], r["words"]), (old["id"], old["words"]))
            self.assertEqual((r["group"], r["attenuation_db"]), ("fresh", "50"))
            self.assertNotEqual(r["sha"], old["sha"])
        self.assertEqual(len({r["id"] for r in rows}), 240)
        self.assertEqual(len({r["id"].split("-")[0] for r in rows[240:]}), 40)

    def test_q8_changes(self):
        rows = table(ROOT / "q8.csv")
        expected = {
            24: (1914, 140, 140, 27, 27, 0, 0, 0, 0, 0),
            40: (1914, 157, 155, 26, 26, 1, 2, 53, 5, 24),
            50: (1914, 279, 209, 16, 19, 19, 8, 80, 31, 72),
        }
        for db in DB:
            batch = [r for r in rows if r["group"] in GROUPS and int(r["attenuation_db"]) == db]
            self.assertEqual(totals(batch), expected[db])
        self.assertEqual(totals(rows[240:]), (3319, 299, 265, 56, 61, 31, 19, 159, 58, 148))

    def test_q5_pairs(self):
        rows = table(ROOT / "q5.csv")
        controls = [
            r
            for r in table(ROOT / "q8.csv")
            if r["group"] in GROUPS and r["attenuation_db"] == "50"
        ]
        for x, y in zip(rows, controls, strict=True):
            for key in ("id", "group", "words", "sha", "attenuation_db", "recovered", "active"):
                self.assertEqual(x[key], y[key])
        self.assertEqual(totals(rows), (1914, 274, 206, 17, 19, 22, 8, 80, 34, 72))
        self.assertEqual(sum(int(r["before_del"]) for r in rows), 102)
        self.assertEqual(sum(int(r["after_del"]) for r in rows), 39)

    def test_warning_coverage(self):
        rows = [r for r in table(ROOT / "q8.csv") if r["attenuation_db"] == "50"]

        def errors(row, side):
            return sum(int(row[side + "_" + k]) for k in ("sub", "del", "ins"))

        misses = [r for r in rows if errors(r, "after")]
        regressions = [r for r in misses if errors(r, "after") > errors(r, "before")]
        self.assertEqual(len(rows), 240)
        self.assertEqual(len(misses), 160)
        self.assertEqual(len(regressions), 27)
        self.assertEqual(sum(int(r["after_warned"]) > 0 for r in rows), 25)
        self.assertEqual(sum(int(r["after_warned"]) > 0 for r in misses), 22)
        self.assertEqual(sum(int(r["after_warned"]) > 0 for r in regressions), 6)

    def test_fixed_comparison(self):
        a = dict(id="a", time=1, output="a", decoded=16000, warning=0, segments=[[0, 1]])
        self.assertTrue(unchanged(a, dict(a, time=2, faint_frames=0)))
        for k, value in (("output", "b"), ("warning", 1), ("decoded", 16320), ("segments", [])):
            self.assertFalse(unchanged(a, dict(a, **{k: value})))

    def test_activity_accounting(self):
        for name in ("q8.csv", "q5.csv"):
            for r in table(ROOT / name):
                self.assertRegex(r["sha"], "^[a-f0-9]{64}$")
                self.assertTrue(0 <= int(r["recovered"]) <= int(r["active"]))
                self.assertEqual((r["before_failed"], r["after_failed"]), ("0", "0"))
                self.assertIn(r["retimed"], ("0", "1"))
                if not int(r["recovered"]):
                    self.assertEqual((r["retimed"], r["changed"]), ("0", "0"))


if __name__ == "__main__":
    unittest.main()
