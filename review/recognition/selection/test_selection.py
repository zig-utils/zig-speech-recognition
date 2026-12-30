"""Audit the paired search tables without installing audio or model files."""

import unittest
from pathlib import Path

from compare_search import HERE, SAMPLES, summarize, table

ROOT = Path(__file__).resolve().parent


def audited(rows):
    for r in rows:
        checks, revisions, warned = [int(r[name]) for name in ("searches", "revisions", "warned")]
        if (
            not 0 <= 2 * revisions <= checks
            or warned < 0
            or (revisions and not warned)
            or (int(r["changed"]) and not int(r["after_failed"]) and not revisions)
        ):
            raise ValueError(r["id"])
    return summarize(rows)


class SelectionTests(unittest.TestCase):
    def test_search_accounting(self):
        row = dict(
            id="clip",
            words=8,
            before_failed=0,
            after_failed=0,
            checks=0,
            confirmed=0,
            quality_checks=0,
            recoveries=0,
            changed=1,
            searches=2,
            revisions=1,
            warned=1,
            before_sub=1,
            before_del=0,
            before_ins=0,
            after_sub=0,
            after_ins=0,
            after_del=0,
        )
        self.assertEqual(audited([row])["better"], 1)
        for bad in (dict(row, searches=1), dict(row, revisions=0), dict(row, warned=0)):
            with self.assertRaises(ValueError):
                audited([bad])

    def test_comparison(self):
        # The last 160 examples were excluded during threshold selection.
        for name, expected, last in [
            ("q8", (1319, 1295, 359, 362, 11, 0, 106, 134, 15), (209, 204, 2, 0)),
            ("q5", (1373, 1357, 340, 341, 10, 1, 116, 144, 15), (210, 201, 4, 0)),
        ]:
            rows = table(ROOT / (name + ".csv"))
            stats = audited(rows)
            self.assertEqual(stats["before_failed"] + stats["after_failed"], 0)
            self.assertEqual(
                (
                    stats["before_errors"],
                    stats["after_errors"],
                    stats["before_exact"],
                    stats["after_exact"],
                    stats["better"],
                    stats["worse"],
                    sum(int(r["searches"]) > 0 for r in rows),
                    sum(int(r["searches"]) for r in rows),
                    sum(int(r["revisions"]) for r in rows),
                ),
                expected,
            )
            subset = audited([r for r in rows if r["group"] == "fresh"])
            self.assertEqual(
                (
                    subset["before_errors"],
                    subset["after_errors"],
                    subset["better"],
                    subset["worse"],
                ),
                last,
            )

    def test_inputs(self):
        prior = table(HERE / "auto.csv") + table(HERE / "fresh-auto.csv")
        expected = [
            (g, r["id"], r["sha"], r["words"])
            for g in SAMPLES
            for r in table(
                HERE / "fresh-auto.csv" if g == "fresh" else HERE.parent / "context" / f"{g}.csv"
            )
        ]
        self.assertEqual(len({r[1] for r in expected}), 873)
        self.assertEqual(len({r[2] for r in expected}), 873)
        for name in ("q5", "q8"):
            rows = table(ROOT / (name + ".csv"))
            for match, old, row in zip(expected, prior, rows, strict=True):
                self.assertEqual(match, tuple(row[k] for k in ("group", "id", "sha", "words")))
                if name == "q8":
                    for k in ("failed", "sub", "del", "ins"):
                        self.assertEqual(old["after_" + k], row["before_" + k])
            stats = audited(rows)
            self.assertEqual(stats["words"], 18800)
            self.assertTrue(any(int(r["revisions"]) for r in rows))
            self.assertTrue(any(int(r["searches"]) == 0 for r in rows))


if __name__ == "__main__":
    unittest.main()
