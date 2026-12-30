"""Offline checks for the source identity, counters and before/after evidence."""

from pathlib import Path
import unittest

from boundaries import PREVIOUS, compare, table, totals

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "q8": (1528, 1524, 523, 524, 4, 0, 13, 4, 1, 4, 5),
    "q5": (1619, 1609, 485, 486, 6, 0, 19, 6, 1, 6, 7),
}


class BoundaryTests(unittest.TestCase):
    def test_accounting(self):
        clip = ("clip", "one two", None, "hash")
        a = dict(
            id="clip",
            words=2,
            sha="hash",
            segments=[],
            decoded=80000,
            duration_ms=5000,
            output="one",
            warning=0,
            failed=0,
        )

        def check(**changes):
            return list(compare("test", [clip], [a], [dict(a, **changes)]))

        self.assertEqual(totals(check())["before_errors"], 1)
        self.assertEqual(
            totals(check(boundary_checks=2, continued_endings=1, decoded=72000))[
                "continued_endings"
            ],
            1,
        )
        self.assertEqual(
            totals(check(boundary_checks=1, resumed_phrases=1, warning=1, output="one two"))[
                "better"
            ],
            1,
        )
        for kwargs in [
            dict(output="one two"),
            dict(decoded=123),
            dict(warning=1),
            dict(sha="other"),
            dict(continued_endings=1, boundary_checks=1),
            dict(continued_endings=1, resumed_phrases=1, boundary_checks=2, warning=1),
            dict(resumed_phrases=1, boundary_checks=1),
            dict(continued_endings=-1),
            dict(boundary_checks=2, output="one two"),
        ]:
            with self.assertRaises(ValueError):
                check(**kwargs)

    def test_audio_and_baseline(self):
        for cp in EXPECTED:
            old = table(PREVIOUS / f"{cp}.csv") + table(PREVIOUS / f"short-{cp}.csv")
            rows = table(ROOT / f"{cp}.csv")
            self.assertEqual(len({r["sha"] for r in rows}), 1145)
            self.assertEqual(len({r["id"].split("-")[0] for r in rows}), 41)
            for a, b in zip(old, rows, strict=True):
                for k in ("group", "id", "sha", "words"):
                    self.assertEqual(a[k], b[k])
                for k in ("sub", "del", "ins", "failed", "samples", "warnings"):
                    self.assertEqual(a["after_" + k], b["before_" + k])

    def test_outcomes(self):
        fields = (
            "before_errors",
            "after_errors",
            "before_exact",
            "after_exact",
            "better",
            "worse",
            "boundary_checks",
            "continued_endings",
            "resumed_phrases",
            "changed",
            "retimed",
        )
        for cp, expected in EXPECTED.items():
            rows = table(ROOT / f"{cp}.csv")
            summary = totals(rows)
            self.assertEqual((summary["clips"], summary["words"]), (1145, 21353))
            self.assertEqual(summary["before_failed"] + summary["after_failed"], 0)
            self.assertEqual(tuple(summary[k] for k in fields), expected)
            unwarned = tuple(
                sum(
                    int(r[tag + "_warnings"]) == 0
                    and any(int(r[tag + "_" + k]) for k in ("sub", "del", "ins"))
                    for r in rows
                )
                for tag in ("before", "after")
            )
            self.assertEqual(unwarned, {"q8": (347, 349), "q5": (351, 354)}[cp])
            for r in rows:
                held = int(r["continued_endings"])
                resumed = int(r["resumed_phrases"])
                self.assertTrue(
                    0 <= held and 0 <= resumed and 2 * held + resumed <= int(r["boundary_checks"])
                )
                if resumed:
                    self.assertGreater(int(r["after_warnings"]), 0)
                if not (held or resumed):
                    self.assertEqual((r["changed"], r["retimed"]), ("0", "0"))
                    for k in ("samples", "warnings"):
                        self.assertEqual(r["before_" + k], r["after_" + k])
            recovered = next(r for r in rows if r["id"] == "672-122797-0012")
            self.assertEqual(recovered["resumed_phrases"], "1")
            self.assertEqual(recovered["after_del"], "0")
            self.assertEqual(recovered["after_ins"], "0")
            repeated = next(r for r in rows if r["id"] == "6930-81414-0008")
            self.assertEqual(repeated["continued_endings"], "1")
            self.assertEqual(repeated["after_ins"], "0")

    def test_replies(self):
        cases = {
            "q8": [(96, 984, 137, 130, 7, 0, 77), (24, 420, 43, 41, 2, 0, 9)],
            "q5": [(96, 984, 151, 140, 11, 0, 77), (24, 420, 44, 42, 2, 0, 9)],
        }
        hashes = {}
        for cp, expected in cases.items():
            rows = table(ROOT / f"replies-{cp}.csv")
            self.assertEqual(len({r["sha"] for r in rows}), 120)
            self.assertEqual(len(rows), 120)
            keys = set()
            for r in rows:
                key = (r["source"], r["reply"], r["pause_ms"], r["attenuation_db"])
                keys.add(key)
                self.assertEqual(hashes.setdefault(key, r["sha"]), r["sha"])
                self.assertLessEqual(int(r["before_suffix"]), int(r["after_suffix"]))
            self.assertEqual(len(keys), 120)
            self.assertEqual(len(hashes), 120)
            self.assertEqual({r["pause_ms"] for r in rows}, {"0", "100", "300"})
            self.assertEqual({r["attenuation_db"] for r in rows}, {"0", "18"})
            for repeated, outcome in zip((False, True), expected, strict=True):
                group = [r for r in rows if (r["source"] == r["reply"]) == repeated]
                summary = totals(group)
                self.assertEqual(summary["before_failed"] + summary["after_failed"], 0)
                self.assertEqual(
                    (
                        summary["clips"],
                        summary["words"],
                        summary["before_errors"],
                        summary["after_errors"],
                        summary["better"],
                        summary["worse"],
                        sum(int(r["after_suffix"]) for r in group),
                    ),
                    outcome,
                )

    def test_levels(self):
        hashes = {}
        for cp, expected in [("q8", (44, 24, 13, 0)), ("q5", (54, 26, 12, 0))]:
            rows = table(ROOT / f"levels-{cp}.csv")
            originals = {r["id"]: r for r in table(ROOT / f"{cp}.csv")}
            self.assertEqual(len({r["sha"] for r in rows}), 16)
            self.assertEqual(
                {(r["id"], int(r["attenuation_db"])) for r in rows},
                {
                    (key, db)
                    for key in ("672-122797-0012", "6930-81414-0008")
                    for db in (0, 6, 12, 18, 24, 36, 48, 58)
                },
            )
            for r in rows:
                key, db = r["id"], int(r["attenuation_db"])
                self.assertEqual(hashes.setdefault((key, db), r["sha"]), r["sha"])
                if not db:
                    for k, value in originals[key].items():
                        if k != "group":
                            self.assertEqual(r[k], value, (cp, key, k))
                if db == 58:
                    self.assertEqual(r["boundary_checks"], "0")
            summary = totals(rows)
            self.assertEqual((summary["clips"], summary["words"]), (16, 280))
            self.assertEqual(summary["before_failed"] + summary["after_failed"], 0)
            self.assertEqual(
                tuple(summary[k] for k in ("before_errors", "after_errors", "better", "worse")),
                expected,
            )


if __name__ == "__main__":
    unittest.main()
