"""Offline checks for decoder warning scope and paired speech results."""

import copy
from pathlib import Path
import unittest

from agreement import EDITED, PRIOR, compare, table

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "speech-q8": (25, 338, 32, 17, 7, 7, 0, 17),
    "edited-q8": (38, 520, 60, 33, 3, 3, 0, 18),
    "next-q8": (120, 1997, 154, 0, 0, 0, 0, 0),
    "speech-q5": (28, 392, 36, 20, 8, 8, 0, 13),
    "edited-q5": (39, 572, 60, 34, 2, 2, 0, 11),
    "next-q5": (120, 1997, 138, 0, 0, 0, 0, 0),
}
LOST = {
    "q8": {"4970-29095-0010", "1188-133604-0027", "4446-2275-0011"},
    "q5": {"4970-29095-0010", "6829-68771-0017"},
}


def summary(rows):
    def flagged(row, side):
        return int(row[side + "_low_confidence_windows"]) > 0

    new = [r for r in rows if flagged(r, "after") and not flagged(r, "before")]
    return (
        len(rows),
        sum(int(r["words"]) for r in rows),
        sum(int(r["errors"]) for r in rows),
        sum(int(r["continued"]) > 0 for r in rows),
        sum(int(r["added"]) for r in rows),
        sum(int(r["errors"]) > 0 for r in new),
        sum(int(r["errors"]) == 0 for r in new),
        sum(int(r["errors"]) for r in new),
    )


class AgreementTests(unittest.TestCase):
    def test_pairing(self):
        raw = dict(
            text="They know this",
            segments=[
                dict(
                    text="They know this",
                    start=0,
                    end=1,
                    words=[dict(word="They", start=0, end=0.3)],
                    warning_flags=0,
                )
            ],
            timings=dict(
                low_confidence_windows=0,
                windows=dict(
                    warning_events=0, warned_ms=0, decoded_samples=16000, continued_endings=1
                ),
            ),
        )
        clip = ("sample", "we know this", None, "hash")
        prior = dict(
            group="short",
            after_continued_endings=1,
            after_warnings=0,
            after_sub=1,
            after_del=0,
            after_ins=0,
            after_samples=16000,
        )

        def check(b):
            return compare(clip, prior, raw, b)

        self.assertEqual(check(raw)["added"], 0)
        accepted = copy.deepcopy(raw)
        accepted["segments"][0]["warning_flags"] = 128
        accepted["timings"]["low_confidence_windows"] = 1
        accepted["timings"]["windows"].update(warned_ms=1000, warning_events=1)
        self.assertEqual(check(accepted)["added"], 1)
        for field, value in (
            ("warning_flags", 2),
            ("end", 1.01),
            ("words", []),
            ("text", "We know this"),
        ):
            changed = copy.deepcopy(accepted)
            changed["segments"][0][field] = value
            with self.assertRaises(ValueError):
                check(changed)
        for field, value in (
            ("warned_ms", 900),
            ("warning_events", 0),
            ("continued_endings", 0),
            ("decoded_samples", 100),
        ):
            changed = copy.deepcopy(accepted)
            changed["timings"]["windows"][field] = value
            with self.assertRaises(ValueError):
                check(changed)
        changed = copy.deepcopy(accepted)
        changed["timings"]["low_confidence_windows"] = 2
        with self.assertRaises(ValueError):
            check(changed)

    def test_all_extensions(self):
        for cp in LOST:
            prior = [
                r
                for prefix in ("", "additional-", *(g + "-" for g in EDITED))
                for r in table(PRIOR / f"{prefix}{cp}.csv")
            ]
            self.assertEqual(len(prior), 1865)
            expected = {
                (r["group"], r["id"]): r for r in prior if int(r["after_continued_endings"])
            }
            picked = table(ROOT / f"{cp}.csv")
            actual = {(r["group"], r["id"]): r for r in picked if int(r["continued"])}
            self.assertEqual(set(expected), set(actual))
            groups = {r["group"] for r in prior}
            negatives = [r for r in picked if not int(r["continued"])]
            self.assertEqual(len(negatives), len(groups))
            for g in groups:
                key = min(
                    r["sha"]
                    for r in prior
                    if r["group"] == g and not int(r["after_continued_endings"])
                )
                self.assertEqual([r["sha"] for r in negatives if r["group"] == g], [key])
            for k, row in actual.items():
                old = expected[k]
                for field in ("sha", "id", "words"):
                    self.assertEqual(row[field], old[field])
                self.assertEqual(row["continued"], old["after_continued_endings"])
                self.assertEqual(row["before_low_confidence_windows"], old["after_warnings"])
                self.assertEqual(
                    int(row["errors"]), sum(int(old["after_" + f]) for f in ("sub", "del", "ins"))
                )

    def test_lost_warnings_restored(self):
        for cp, ids in LOST.items():
            rows = table(ROOT / f"{cp}.csv")
            by_id = {r["id"]: r for r in rows if r["group"] not in EDITED}
            for key in ids:
                r = by_id[key]
                self.assertGreater(int(r["errors"]), 0)
                self.assertEqual(r["before_low_confidence_windows"], "0")
                self.assertEqual(r["after_low_confidence_windows"], "1")
                self.assertGreater(int(r["after_warned_ms"]), 0)
            for key in ("5142-36586-0002", "6829-68769-0041"):
                r = by_id[key]
                self.assertEqual((r["errors"], r["added"]), ("0", "0"))

    def test_additional(self):
        a, b = (table(ROOT / f"next-{cp}.csv") for cp in LOST)
        self.assertEqual(len(a), 120)
        self.assertEqual(len({r["id"].split("-")[0] for r in a}), 35)
        prior = table(PRIOR / "q8.csv") + table(PRIOR / "additional-q8.csv")
        for field in ("sha", "id"):
            self.assertEqual(len({r[field] for r in a}), 120)
            self.assertTrue({r[field] for r in a}.isdisjoint(r[field] for r in prior))
        for x, y in zip(a, b, strict=True):
            for field in ("sha", "group", "id", "words"):
                self.assertEqual(x[field], y[field])

    def test_totals_and_warnings(self):
        self.assertEqual(
            set(EXPECTED), {g + cp for g in ("speech-", "edited-", "next-") for cp in LOST}
        )
        for cp in LOST:
            original = table(ROOT / f"{cp}.csv")
            for group, rows in (
                ("speech-", [r for r in original if r["group"] not in EDITED]),
                ("edited-", [r for r in original if r["group"] in EDITED]),
                ("next-", table(ROOT / f"next-{cp}.csv")),
            ):
                self.assertEqual(summary(rows), EXPECTED[group + cp])
                for r in rows:
                    added = int(r["added"])
                    self.assertTrue(0 <= added <= int(r["continued"]))
                    self.assertTrue(
                        0
                        <= int(r["after_low_confidence_windows"])
                        - int(r["before_low_confidence_windows"])
                        <= added
                    )
                    self.assertLessEqual(int(r["before_warned_ms"]), int(r["after_warned_ms"]))
                    if not added:
                        for k in ("low_confidence_windows", "warning_events", "warned_ms"):
                            self.assertEqual(r["before_" + k], r["after_" + k])


if __name__ == "__main__":
    unittest.main()
