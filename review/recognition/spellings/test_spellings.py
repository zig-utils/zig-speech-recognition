"""Cross-check the spelling comparison against the preceding measurements."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, "review/recognition/continuity")
from names import report, occurrences
from compare_search import table

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "continuity"


def index(rows):
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or len({r["sha"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording")
    return by_id


class SpellingTests(unittest.TestCase):
    def check_group(self, tag, baseline, expected):
        result = table(ROOT / f"{tag}.csv")
        prior = index(baseline)
        self.assertEqual(set(index(result)), set(prior))
        for row in result:
            old = prior[row["id"]]
            for key in ("group", "sha", "words", "names"):
                self.assertEqual(row[key], old[key])
            for key in ("failed", "hits", "extra", "sub", "del", "ins", "warned"):
                self.assertEqual(row["before_" + key], old["after_" + key])
            self.assertLessEqual(int(row["revisions"]), int(row["searches"]))
            if int(row["revisions"]):
                self.assertGreater(int(row["after_warned"]), 0)
        totals = report(result)
        self.assertEqual(
            tuple(
                totals[k]
                for k in ("after_errors", "after_hits", "better", "worse", "searches", "revisions")
            ),
            expected,
        )
        self.assertEqual(totals["after_extra"], 0)
        self.assertEqual(totals["after_failed"], 0)

    def test_primary(self):
        for cp, expected in {
            "q8": (563, 50, 5, 0, 183, 16),
            "q5": (596, 50, 4, 0, 183, 16),
        }.items():
            self.check_group(cp, table(PREVIOUS / f"{cp}.csv"), expected)

    def test_additional(self):
        self.check_group("transfer", table(PREVIOUS / "transfer.csv"), (201, 4, 1, 0, 74, 1))
        speakers = {r["id"].split("-")[0]: r["group"] for r in table(ROOT / "q8.csv")}
        other = table(ROOT / "extra.csv")
        source = index(table(ROOT.parent / "context" / "extra.csv"))
        self.assertEqual(set(index(other)), set(source))
        for row in other:
            self.assertEqual(row["group"], speakers[row["id"].split("-")[0]])
            for k in ("words", "sha"):
                self.assertEqual(row[k], source[row["id"]][k])
        stats = report(other)
        self.assertEqual(
            tuple(
                stats[k]
                for k in (
                    "clips",
                    "words",
                    "before_errors",
                    "after_errors",
                    "names",
                    "before_hits",
                    "after_hits",
                    "after_extra",
                )
            ),
            (320, 7033, 510, 509, 20, 12, 13, 0),
        )
        combined = [r for g in ("q8", "transfer", "extra") for r in table(ROOT / f"{g}.csv")]
        self.assertEqual(len(index(combined)), 873)
        totals = report(combined)
        self.assertEqual(
            tuple(
                totals[k]
                for k in (
                    "words",
                    "before_errors",
                    "after_errors",
                    "before_hits",
                    "after_hits",
                    "names",
                    "better",
                    "worse",
                )
            ),
            (18800, 1283, 1273, 60, 67, 99, 7, 0),
        )
        absent = [r for r in combined if not int(r["names"])]
        self.assertEqual(len(absent), 781)
        self.assertFalse(any(int(r["changed"]) for r in absent))

    def test_misleading(self):
        self.assertEqual(occurrences("read", "Quilter and Harry", "Harry,Barry"), {"harry": 1})
        self.assertEqual(occurrences("read", "Quilter and Harry"), {"quilter": 1})
        sample = table(ROOT / "distractors.csv")
        reference = index(table(ROOT / "q8.csv"))
        for key, row in index(sample).items():
            self.assertEqual(row["sha"], reference[key]["sha"])
        stats = report(sample)
        self.assertEqual(
            tuple(
                stats[k]
                for k in ("clips", "names", "before_extra", "after_extra", "better", "worse")
            ),
            (37, 0, 2, 2, 0, 0),
        )

    def test_other_misleading(self):
        other = table(ROOT / "additional.csv")
        reference = index(table(ROOT / "extra.csv") + table(ROOT / "transfer.csv"))
        for key, row in index(other).items():
            self.assertEqual(row["sha"], reference[key]["sha"])
        totals = report(other)
        self.assertEqual(
            tuple(
                totals[k]
                for k in ("clips", "words", "names", "before_extra", "after_extra", "changed")
            ),
            (13, 388, 0, 0, 0, 0),
        )

    def test_order(self):
        results = table(ROOT / "timing.csv")
        self.assertEqual([r["build"] for r in results], ["before", "after", "after", "before"])
        for r in results:
            self.assertEqual(float(r["duration_ms"]), 373875)
            self.assertGreater(float(r["cpu_ms"]), 0)
        for key in ("edits", "spelling_checks", "spelling_revisions"):
            self.assertEqual(results[0][key], results[3][key])
            self.assertEqual(results[1][key], results[2][key])


if __name__ == "__main__":
    unittest.main()
