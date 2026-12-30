"""Check recording identity, new searches, caption repairs and reply coverage."""

import array
from pathlib import Path
import unittest

from tails import FIELDS, compare, totals
from boundaries import table
from challenges import REPLIES, SOURCES, bounds
from pairs import PAIRS, VOICES
from thanks import THANKS, count_thanks

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "clauses"
GROUPS = ("", "additional-", "answers-", "controls-", "challenges-", "pairs-", "thanks-")
CHECKPOINTS = ("q8", "q5")
OUTCOMES = "clips words before_errors after_errors before_exact after_exact better worse changed retimed reviewed".split()
EXPECTED = {
    "q8": (1265, 22424, 1607, 1593, 600, 603, 8, 0, 8, 9, 19),
    "additional-q8": (120, 2011, 138, 136, 54, 55, 1, 0, 1, 1, 2),
    "answers-q8": (120, 1404, 165, 111, 42, 50, 16, 0, 16, 15, 18),
    "controls-q8": (168, 3000, 499, 497, 59, 61, 2, 0, 2, 2, 2),
    "challenges-q8": (96, 768, 305, 300, 11, 11, 4, 0, 7, 7, 8),
    "pairs-q8": (32, 64, 44, 44, 8, 8, 0, 0, 0, 0, 2),
    "thanks-q8": (64, 848, 187, 178, 18, 21, 5, 0, 5, 5, 9),
    "q5": (1265, 22424, 1693, 1670, 558, 563, 9, 0, 9, 11, 21),
    "additional-q5": (120, 2011, 129, 129, 54, 54, 0, 0, 0, 0, 0),
    "answers-q5": (120, 1404, 176, 148, 22, 25, 12, 0, 12, 12, 17),
    "controls-q5": (168, 3000, 564, 563, 51, 52, 1, 0, 1, 1, 2),
    "challenges-q5": (96, 768, 302, 299, 11, 12, 2, 0, 4, 4, 4),
    "pairs-q5": (32, 64, 41, 41, 9, 9, 0, 0, 0, 0, 2),
    "thanks-q5": (64, 848, 177, 169, 17, 19, 5, 0, 5, 5, 9),
}
SUFFIXES = {
    "answers-q8": (77, 91),
    "challenges-q8": (39, 39),
    "answers-q5": (77, 89),
    "challenges-q5": (40, 40),
}


class TailTests(unittest.TestCase):
    def test_accounting(self):
        clip = ("id", "we go", None, "digest")
        record = dict(
            id="id",
            words=2,
            sha="digest",
            duration_ms=2000,
            segments=[[0, 1]],
            decoded=32000,
            output="we go we go",
            warning=0,
            failed=0,
            time=1,
        )

        def check(**kwargs):
            return list(compare("test", [clip], [record], [dict(record, **kwargs)], {}))[0]

        self.assertEqual(check(time=10)["reviewed"], 0)
        self.assertEqual(check(context_checks=1, decoded=64000)["reviewed"], 1)
        self.assertEqual(check(boundary_checks=1)["changed"], 0)
        accepted = check(output="we go", context_checks=1, context_revisions=1, warning=1)
        self.assertEqual(totals([accepted])["before_errors"], 2)
        self.assertEqual(totals([accepted])["after_errors"], 0)
        self.assertEqual(
            check(segments=[[0, 2]], boundary_checks=2, continued_endings=1)["retimed"], 1
        )
        for change in (
            dict(sha="wrong"),
            dict(words=1),
            dict(output="we go"),
            dict(segments=[[0, 3]]),
            dict(segments=[[0, 2]]),
            dict(context_revisions=1, warning=1),
            dict(context_checks=1, context_revisions=1),
            dict(continued_endings=-1),
            dict(resumed_phrases=-1),
            dict(continued_endings=1, boundary_checks=1),
            dict(boundary_checks=-1),
        ):
            with self.assertRaises(ValueError, msg=str(change)):
                check(**change)

    def test_trim(self):
        for raw in (b"", bytes(3200)):
            with self.assertRaises(ValueError):
                bounds(raw)
        # Keep 100 ms at each edge. A brief dip inside speech must not split it.
        raw = array.array("h", [0] * 3200 + [300] * 160 + [0] * 160 + [100] * 160 + [0] * 3200)
        self.assertEqual(bounds(raw.tobytes()), (1600, 5280))
        self.assertEqual(bounds(array.array("h", [500] * 80).tobytes()), (0, 80))

    def test_same_audio(self):
        for group in GROUPS:
            a, b = (table(ROOT / f"{group}{cp}.csv") for cp in CHECKPOINTS)
            self.assertEqual(len({r["sha"] for r in a}), len(a))
            self.assertEqual(len({r["id"] for r in a}), len(a))
            for x, y in zip(a, b, strict=True):
                for k in (
                    "group",
                    "id",
                    "words",
                    "sha",
                    "source",
                    "reply",
                    "pause_ms",
                    "attenuation_db",
                    "rate_pct",
                    "gap_ms",
                    "copies",
                ):
                    self.assertEqual(x.get(k), y.get(k))
        speech = table(ROOT / "q8.csv")
        extra = table(ROOT / "additional-q8.csv")
        for k in ("id", "sha"):
            self.assertTrue({r[k] for r in speech}.isdisjoint({r[k] for r in extra}))
        self.assertEqual(len({r["id"].split("-")[0] for r in extra}), 40)

    def test_baselines(self):
        for cp in CHECKPOINTS:
            for group in ("", "controls-", "answers-"):
                prior = table(PRIOR / f"{group}{cp}.csv")
                if not group:
                    prior += table(PRIOR / f"unseen-{cp}.csv")
                current = table(ROOT / f"{group}{cp}.csv")
                for x, y in zip(prior, current, strict=True):
                    for k in (
                        "group",
                        "id",
                        "sha",
                        "words",
                        "source",
                        "reply",
                        "pause_ms",
                        "attenuation_db",
                        "rate_pct",
                        "gap_ms",
                        "copies",
                    ):
                        self.assertEqual(x.get(k), y.get(k))
                    for k in ("sub", "del", "ins", "failed", "warnings", "samples", *FIELDS):
                        self.assertEqual(x["after_" + k], y["before_" + k])
                    if group == "answers-":
                        self.assertEqual(x["after_suffix"], y["before_suffix"])

    def test_replies(self):
        for cp in CHECKPOINTS:
            for group in ("answers", "challenges"):
                rows = table(ROOT / f"{group}-{cp}.csv")
                if group == "challenges":
                    self.assertEqual(
                        {
                            (r["source"], r["reply"], int(r["pause_ms"]), int(r["attenuation_db"]))
                            for r in rows
                        },
                        {
                            (s, r, g, d)
                            for s in SOURCES
                            for r in REPLIES
                            for g in (0, 200)
                            for d in (0, 18, 36)
                        },
                    )
                distinct = [r for r in rows if r["source"] != r["reply"]]
                self.assertEqual(len(distinct), 96)
                self.assertEqual(
                    tuple(
                        sum(int(r[t + "_suffix"]) for r in distinct) for t in ("before", "after")
                    ),
                    SUFFIXES[group + "-" + cp],
                )
                for r in distinct:
                    self.assertLessEqual(int(r["before_suffix"]), int(r["after_suffix"]))
                    if group == "answers" and r["before_suffix"] != r["after_suffix"]:
                        self.assertEqual(r["reply"], "672-122797-0049")

    def test_thanks(self):
        self.assertEqual(count_thanks("Thank you. THANK YOU!"), 2)
        self.assertEqual(count_thanks("Thank your friend"), 0)
        self.assertEqual(count_thanks("Thank all of you"), 0)
        for cp in CHECKPOINTS:
            rows = table(ROOT / f"thanks-{cp}.csv")
            self.assertEqual(
                {
                    (r["source"], r["reply"], int(r["pause_ms"]), int(r["attenuation_db"]))
                    for r in rows
                },
                {(s, r, g, d) for s in SOURCES for r in THANKS for g in (0, 200) for d in (0, 18)},
            )
            for row in rows:
                before, after = int(row["before_thanks"]), int(row["after_thanks"])
                if before:
                    self.assertGreater(after, 0, row["id"])
                self.assertLessEqual(abs(after - 1), abs(before - 1))
                self.assertLessEqual(int(row["before_suffix"]), int(row["after_suffix"]))

    def test_pairs(self):
        for cp in CHECKPOINTS:
            rows = table(ROOT / f"pairs-{cp}.csv")
            self.assertEqual(
                [r["id"] for r in rows],
                [f"{v + 1}-{p + 1}" for v in range(len(VOICES)) for p in range(len(PAIRS))],
            )
            for r in rows:
                self.assertEqual((r["words"], r["changed"], r["retimed"]), ("2", "0", "0"))
                if r["id"] in ("2-7", "2-8"):
                    self.assertEqual((r["reviewed"], r["after_context_revisions"]), ("1", "0"))

    def test_early_endings(self):
        for cp in CHECKPOINTS:
            by_id = {r["id"]: r for r in table(ROOT / f"{cp}.csv")}
            for key in ("3570-5694-0013", "4992-41797-0003", "5142-36586-0002", "6829-68769-0041"):
                r = by_id[key]
                self.assertEqual((r["before_segments"], r["after_segments"]), ("2", "1"), key)
                self.assertEqual(totals([r])["after_errors"], 3 if key == "4992-41797-0003" else 0)
                if key == "3570-5694-0013":
                    self.assertEqual(r["after_context_revisions"], "1")
                    self.assertGreater(int(r["after_warnings"]), 0)
                else:
                    self.assertEqual(r["after_continued_endings"], "1")

    def test_warning_tradeoffs(self):
        for cp, expected in {
            "q8": {"1188-133604-0027", "4970-29095-0010", "4446-2275-0011"},
            "q5": {"4970-29095-0010", "6829-68771-0017"},
        }.items():
            rows = table(ROOT / f"{cp}.csv")
            lost = {
                r["id"]
                for r in rows
                if int(r["before_warnings"])
                and not int(r["after_warnings"])
                and any(int(r["after_" + k]) for k in ("sub", "del", "ins"))
            }
            self.assertEqual(lost, expected)

    def test_independent_recordings(self):
        for cp in CHECKPOINTS:
            rows = table(ROOT / f"additional-{cp}.csv")
            improved = [r for r in rows if int(r["changed"])]
            if cp == "q8":
                self.assertEqual([r["id"] for r in improved], ["4446-2275-0012"])
                self.assertEqual(improved[0]["before_ins"], "2")
                self.assertEqual(totals(improved)["after_errors"], 0)
            else:
                self.assertFalse(improved)

    def test_outcomes(self):
        self.assertEqual(set(EXPECTED), {g + cp for g in GROUPS for cp in CHECKPOINTS})
        for name, expected in EXPECTED.items():
            rows = table(ROOT / f"{name}.csv")
            counts = totals(rows)
            self.assertEqual(tuple(counts[k] for k in OUTCOMES), expected, name)
            self.assertEqual(counts["before_failed"] + counts["after_failed"], 0)
            for r in rows:
                if r["reviewed"] == "0":
                    self.assertEqual((r["changed"], r["retimed"]), ("0", "0"))
                    for k in (*FIELDS, "warnings", "samples", "segments"):
                        self.assertEqual(r["before_" + k], r["after_" + k])
                for tag in ("before_", "after_"):
                    revisions = int(r[tag + "context_revisions"])
                    self.assertLessEqual(revisions, int(r[tag + "context_checks"]))
                    self.assertLessEqual(
                        2 * int(r[tag + "continued_endings"]), int(r[tag + "boundary_checks"])
                    )
                    if revisions:
                        self.assertGreater(int(r[tag + "warnings"]), 0)


if __name__ == "__main__":
    unittest.main()
