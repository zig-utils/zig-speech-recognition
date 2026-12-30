"""Audit paired spelling measurements without downloading a checkpoint."""

from pathlib import Path
import unittest

from names import compare, occurrences, report, NAMES
from compare_search import table

ROOT = Path(__file__).resolve().parent


class NamesTests(unittest.TestCase):
    def test_words(self):
        self.assertEqual(
            occurrences("read", "Quilter’s, QUILTER'S… quilters and Brion's Brionette"),
            {"quilter": 2, "brion": 1},
        )
        self.assertEqual(occurrences("read", "Man Troze"), {})
        self.assertEqual(occurrences("hold", "Montrose"), {"montrose": 1})

    def test_validation(self):
        ref = ("test", "Mr Quilter and Brion", None, "hash")
        row = dict(
            id="test",
            words=4,
            sha="hash",
            failed=0,
            duration_ms=1000,
            segments=[],
            output="Mr Quilter and Quilter",
        )
        result = list(compare("read", [ref], [row], [row]))[0]
        self.assertEqual((result["names"], result["after_hits"], result["after_extra"]), (2, 1, 1))
        for extra in [
            dict(sha="wrong"),
            dict(spelling_revisions=1),
            dict(spelling_revisions=2, spelling_checks=1, warning=1),
        ]:
            with self.assertRaises(ValueError):
                list(compare("read", [ref], [row], [dict(row, **extra)]))

    def test_manifest(self):
        expected = [
            (g, r["id"], r["sha"], r["words"])
            for g in NAMES
            for r in table(ROOT.parent / "context" / f"{g}.csv")
        ]
        self.assertEqual(len({r[1] for r in expected}), 393)
        self.assertEqual(len({r[2] for r in expected}), 393)
        self.assertEqual(len({r[1].split("-")[0] for r in expected}), 41)
        for cp in ("q8", "q5"):
            rows = table(ROOT / f"{cp}.csv")
            self.assertEqual([(r["group"], r["id"], r["sha"], r["words"]) for r in rows], expected)
            for r in rows:
                self.assertLessEqual(int(r["revisions"]), int(r["searches"]))
                if int(r["revisions"]):
                    self.assertGreater(int(r["after_warned"]), 0)
                for side in ("before", "after"):
                    self.assertTrue(0 <= int(r[side + "_hits"]) <= int(r["names"]))
                    self.assertGreaterEqual(int(r[side + "_extra"]), 0)
            stats = report(rows)
            self.assertEqual(
                (stats["words"], stats["names"], stats["before_failed"], stats["after_failed"]),
                (8448, 73, 0, 0),
            )
            self.assertEqual(sum(int(r["names"]) == 0 for r in rows), 326)
            totals = tuple(
                stats[k]
                for k in (
                    "before_errors",
                    "after_errors",
                    "before_hits",
                    "after_hits",
                    "better",
                    "worse",
                    "searches",
                    "revisions",
                )
            )
            self.assertEqual(
                totals,
                {
                    "q8": (610, 569, 46, 45, 23, 5, 404, 11),
                    "q5": (626, 601, 48, 46, 21, 6, 396, 12),
                }[cp],
            )
            self.assertEqual((stats["before_extra"], stats["after_extra"]), (0, 0))
            absent = report([r for r in rows if not int(r["names"])])
            self.assertEqual(
                (absent["before_errors"], absent["after_errors"]),
                {"q8": (435, 397), "q5": (463, 436)}[cp],
            )

    def test_transfer(self):
        speakers = {r["id"].split("-")[0]: r["group"] for r in table(ROOT / "q8.csv")}
        original = table(ROOT.parent / "sentences" / "fresh-auto.csv")
        rows = table(ROOT / "transfer.csv")
        actual = {r["id"]: (r["sha"], r["words"], r["group"]) for r in rows}
        expected = {
            r["id"]: (r["sha"], r["words"], speakers[r["id"].split("-")[0]]) for r in original
        }
        self.assertEqual(actual, expected)
        stats = report(rows)
        self.assertEqual((stats["clips"], stats["words"]), (160, 3319))
        self.assertEqual(
            tuple(
                stats[k]
                for k in (
                    "before_errors",
                    "after_errors",
                    "names",
                    "before_hits",
                    "after_hits",
                    "better",
                    "worse",
                )
            ),
            (216, 204, 6, 4, 3, 9, 1),
        )
        self.assertTrue(set(actual).isdisjoint(r["id"] for r in table(ROOT / "q8.csv")))

    def test_cost(self):
        sample = table(ROOT / "timing.csv")
        self.assertEqual([r["build"] for r in sample], ["before", "after", "after", "before"])
        self.assertEqual({float(r["duration_ms"]) for r in sample}, {373875.0})
        for r in sample:
            self.assertGreater(int(r["time"]), 0)
            self.assertGreater(int(r["cpu_ms"]), 0)
        for k in ("edits", "spelling_checks", "spelling_revisions"):
            self.assertEqual(sample[0][k], sample[3][k])
            self.assertEqual(sample[1][k], sample[2][k])


if __name__ == "__main__":
    unittest.main()
