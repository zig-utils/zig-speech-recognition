"""Recalculate the quiet-turn study from its paired measurements."""

import unittest
from collections import Counter

from turns import HERE, compare, summarize, table


def rows(cp):
    return table(HERE / f"{cp}.csv")


def identity(r):
    return tuple(
        r[k]
        for k in (
            "group",
            "id",
            "sha",
            "source",
            "words",
            "gap_ms",
            "attenuation_db",
            "prefix_words",
        )
    )


class QuietTurnStudy(unittest.TestCase):
    def test_inputs(self):
        a, b = rows("q8"), rows("q5")
        self.assertEqual(list(map(identity, a)), list(map(identity, b)))
        self.assertEqual(len({(r["group"], r["id"]) for r in a}), 148)
        self.assertEqual(Counter(r["group"] for r in a), Counter(soft=48, recorded=76, commands=24))
        for r in a:
            self.assertEqual(r["attenuation_db"], r["id"].split("-")[-1])
            self.assertTrue(1 <= int(r["prefix_words"]) <= 2)
            self.assertEqual(len(bytes.fromhex(r["sha"])), 32)
        recorded = [r for r in a if r["group"] == "recorded"]
        self.assertEqual(Counter(r["gap_ms"] for r in recorded), {"100": 38, "200": 38})
        ids = {r["id"].rsplit("-", 1)[0] for r in recorded}
        self.assertEqual(len(ids), 19)
        for name in ids:
            subset = [r for r in recorded if r["id"].startswith(name + "-")]
            self.assertEqual({r["attenuation_db"] for r in subset}, {"36", "42", "48", "54"})
            self.assertEqual(len({r["source"] for r in subset}), 4)

    def test_historical_inputs(self):
        for cp in ("q8", "q5"):
            previous = table(HERE.parent / "overlap" / f"lead-{cp}.csv")
            frozen = {r["id"]: r for r in previous if r["group"] == "soft"}
            for row in rows(cp):
                if row["group"] != "soft":
                    continue
                old = frozen[row["id"]]
                self.assertEqual(row["sha"], old["sha"])
                for k in ("sub", "del", "ins", "failed", "warnings", "first", "samples"):
                    self.assertEqual(row["before_" + k], old["after_" + k])

    def test_error_and_opening_counts(self):
        for cp, group, before, after, improved, first, last in (
            ("q8", "soft", 52, 44, 5, 9, 13),
            ("q5", "soft", 74, 47, 9, 5, 9),
            ("q8", "recorded", 250, 246, 2, 27, 29),
            ("q5", "recorded", 254, 250, 2, 27, 29),
            ("q8", "commands", 32, 32, 0, 12, 12),
            ("q5", "commands", 33, 33, 0, 12, 12),
        ):
            subset = [r for r in rows(cp) if r["group"] == group]
            stats = summarize(subset)
            self.assertEqual(
                (stats["before_errors"], stats["after_errors"], stats["better"]),
                (before, after, improved),
            )
            self.assertEqual((stats["worse"], stats["after_failed"]), (0, 0))
            self.assertEqual(
                [sum(int(r[side + "_prefix"]) for r in subset) for side in ("before", "after")],
                [first, last],
            )
            self.assertFalse(any(int(r["before_prefix"]) > int(r["after_prefix"]) for r in subset))

    def test_change_and_warning_coverage(self):
        for cp in ("q8", "q5"):
            data = rows(cp)
            self.assertEqual(
                Counter(r["group"] for r in data if int(r["reviewed"])),
                Counter(soft=12, recorded=8),
            )
            self.assertEqual(
                Counter(r["group"] for r in data if int(r["retimed"])), Counter(soft=12, recorded=4)
            )
            self.assertEqual(
                {
                    r["id"]
                    for r in data
                    if int(r["before_warnings"]) and not int(r["after_warnings"])
                },
                {"260-123440-0001-48"},
            )
            for row in data:
                self.assertEqual(
                    int(row["after_quiet"]) - int(row["before_quiet"]), int(row["reviewed"])
                )
                if not int(row["reviewed"]):
                    self.assertEqual((row["changed"], row["retimed"]), ("0", "0"))
                    for field in ("first", "prefix", "warnings", "samples", "sub", "del", "ins"):
                        self.assertEqual(row["before_" + field], row["after_" + field])
                if row["id"] == "260-123440-0001-48":
                    self.assertEqual((row["before_prefix"], row["after_prefix"]), ("0", "1"))
                    self.assertEqual((row["after_sub"], row["after_del"]), ("3", "2"))

    def test_invalid_pairs(self):
        clip = ("1-42", "Turn now", None, "digest")
        item = (clip, ("Turn", "source", 100))
        base = {
            "id": "1-42",
            "words": 2,
            "sha": "digest",
            "duration_ms": 1200,
            "output": "Turn now",
            "segments": [[0, 1.0, -0.2, 0]],
            "failed": 0,
            "decoded": 19200,
        }
        for changes in (
            {"sha": "wrong"},
            {"quiet_regions": 2},
            {"output": "Go now"},
            {"segments": [[0, 1.4, -0.2, 0]]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                list(compare("recorded", [item], [base], [dict(base, **changes)]))
        with self.assertRaises(ValueError):
            list(compare("recorded", [(clip, ("Stay", "source", 100))], [base], [base]))


if __name__ == "__main__":
    unittest.main()
