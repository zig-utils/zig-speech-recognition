"""Check provenance, edit accounting and repeat behavior without running the models."""

from pathlib import Path
import unittest

from clauses import compare, totals
from controls import CASES, FOCUS, SOURCES
from boundaries import table


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "omissions"
EXPECTED = {
    "q8": (1145, 21353, 1524, 1513, 524, 526, 2, 0, 3, 3, 5),
    "q5": (1145, 21353, 1609, 1593, 486, 489, 3, 0, 4, 5, 8),
    "controls-q8": (168, 3000, 523, 499, 56, 59, 3, 0, 3, 2, 3),
    "controls-q5": (168, 3000, 584, 564, 49, 51, 2, 0, 2, 2, 3),
    "unseen-q8": (120, 1071, 94, 94, 74, 74, 0, 0, 0, 0, 2),
    "unseen-q5": (120, 1071, 100, 100, 69, 69, 0, 0, 0, 0, 0),
    "answers-q8": (120, 1404, 171, 165, 38, 42, 6, 0, 6, 6, 7),
    "answers-q5": (120, 1404, 182, 176, 19, 22, 6, 0, 6, 6, 6),
}
FIELDS = (
    "clips",
    "words",
    "before_errors",
    "after_errors",
    "before_exact",
    "after_exact",
    "better",
    "worse",
    "changed",
    "retimed",
    "reviewed",
)


class ClauseTests(unittest.TestCase):
    def test_accounting(self):
        clip = ("id", "we go", None, "digest")
        a = dict(
            id="id",
            words=2,
            sha="digest",
            duration_ms=2000,
            segments=[],
            decoded=32000,
            output="we go we go",
            warning=0,
            failed=0,
        )

        def check(**kwargs):
            return list(compare("a", [clip], [a], [dict(a, **kwargs)]))

        self.assertEqual(totals(check())["before_errors"], 2)
        accepted = check(output="we go", context_checks=1, context_revisions=1, warning=1)
        self.assertEqual(totals(accepted)["after_errors"], 0)
        self.assertEqual(totals(accepted)["reviewed"], 1)
        self.assertEqual(totals(check(context_checks=1, decoded=64000))["changed"], 0)
        for change in [
            dict(output="we go"),
            dict(sha="bad"),
            dict(warning=1),
            dict(decoded=48000),
            dict(context_checks=1, context_revisions=1),
            dict(context_revisions=1, warning=1),
            dict(continued_endings=1, boundary_checks=1),
            dict(boundary_checks=-1),
            dict(context_checks=1, output="we go"),
        ]:
            with self.assertRaises(ValueError):
                check(**change)

    def test_same_inputs(self):
        before_ids = set()
        before_hashes = set()
        for group in ("", "controls-", "answers-", "unseen-"):
            a, b = (table(ROOT / f"{group}{cp}.csv") for cp in ("q8", "q5"))
            self.assertEqual(len({r["sha"] for r in a}), len(a))
            self.assertEqual(len({r["id"] for r in a}), len(a))
            for x, y in zip(a, b, strict=True):
                for k in ("group", "id", "sha", "words"):
                    self.assertEqual(x[k], y[k])
                if not group:
                    before_ids.add(x["id"])
                    before_hashes.add(x["sha"])
                if group == "unseen-":
                    self.assertNotIn(x["id"], before_ids)
                    self.assertNotIn(x["sha"], before_hashes)
            if group == "unseen-":
                self.assertEqual(len({r["id"].split("-")[0] for r in a}), 29)
                self.assertEqual(len(a), 120)
        for cp in ("q8", "q5"):
            a = table(PREVIOUS / f"{cp}.csv")
            b = table(ROOT / f"{cp}.csv")
            self.assertEqual(len(b), 1145)
            for x, y in zip(a, b, strict=True):
                for k in ("group", "id", "sha", "words"):
                    self.assertEqual(x[k], y[k])
                for k in ("sub", "del", "ins", "warnings", "samples", "failed"):
                    self.assertEqual(x["after_" + k], y["before_" + k])
                for k in ("boundary_checks", "continued_endings"):
                    self.assertEqual(x[k], y["before_" + k])

    def test_repeat_controls(self):
        for cp in ("q8", "q5"):
            sources = {r["id"]: int(r["words"]) for r in table(ROOT / f"{cp}.csv")}
            rows = table(ROOT / f"controls-{cp}.csv")
            self.assertEqual(len(rows), 168)
            self.assertEqual(
                {
                    (r["source"], int(r["rate_pct"]), int(r["gap_ms"]), int(r["attenuation_db"]))
                    for r in rows
                },
                {(key, *case) for key in SOURCES for case in CASES},
            )
            for r in rows:
                count = 1 + int(int(r["gap_ms"]) >= 0)
                self.assertEqual(int(r["copies"]), count)
                self.assertEqual(int(r["words"]), sources[r["source"]] * count)
            doubled = [r for r in rows if r["copies"] == "2"]
            self.assertEqual(len(doubled), 112)
            self.assertEqual(totals(doubled)["worse"], 0)
            for i in (4, 5):
                repeated = next(r for r in doubled if r["id"] == f"{FOCUS[0]}-{i}")
                self.assertEqual((repeated["before_ins"], repeated["after_ins"]), ("10", "0"))
                self.assertEqual(totals([repeated])["after_exact"], 1)

    def test_answers(self):
        for cp in ("q8", "q5"):
            prior = table(PREVIOUS / f"replies-{cp}.csv")
            rows = table(ROOT / f"answers-{cp}.csv")
            distinct = [r for r in rows if r["source"] != r["reply"]]
            self.assertEqual(len(distinct), 96)
            self.assertEqual(sum(int(r["after_suffix"]) for r in distinct), 77)
            for a, b in zip(prior, rows, strict=True):
                for k in ("id", "sha", "source", "reply", "pause_ms", "attenuation_db", "words"):
                    self.assertEqual(a[k], b[k])
                for k in ("sub", "del", "ins", "suffix", "warnings", "samples"):
                    self.assertEqual(a["after_" + k], b["before_" + k])
                self.assertLessEqual(int(b["before_suffix"]), int(b["after_suffix"]))

    def test_recoveries(self):
        for cp in ("q8", "q5"):
            by_id = {r["id"]: r for r in table(ROOT / f"{cp}.csv")}
            for key in FOCUS[:1] if cp == "q8" else FOCUS:
                r = by_id[key]
                self.assertGreater(int(r["before_ins"]), 0)
                self.assertEqual(totals([r])["after_errors"], 0)
                self.assertEqual(r["after_context_revisions"], "1")
                self.assertGreater(int(r["after_warnings"]), 0)
            for key in ("2094-142345-0031", "2300-131720-0041"):
                self.assertEqual(by_id[key]["after_warnings"], "0")
                self.assertEqual(by_id[key]["changed"], "0")
                self.assertEqual(by_id[key]["retimed"], "0")
            tail = by_id["4970-29095-0000"]
            self.assertEqual(tail["after_continued_endings"], "1")
            self.assertEqual(totals([tail])["after_errors"], 0)
            late = by_id["5683-32866-0000"]
            self.assertEqual((late["changed"], late["retimed"]), ("1", "1"))
            self.assertEqual(totals([late])["after_errors"], 2)

    def test_additional_recordings(self):
        for cp in ("q8", "q5"):
            rows = table(ROOT / f"unseen-{cp}.csv")
            changes = [r for r in rows if r["before_warnings"] != r["after_warnings"]]
            self.assertEqual([r["id"] for r in changes], ["1580-141083-0046"] if cp == "q8" else [])
            for r in changes:
                self.assertEqual(totals([r])["after_errors"], 0)
                self.assertEqual((r["before_warnings"], r["after_warnings"]), ("0", "1"))
                self.assertEqual(r["after_context_revisions"], "1")

    def test_timing(self):
        for cp in ("q8", "q5"):
            selected = [r for r in table(ROOT / f"{cp}.csv") if int(r["reviewed"])]
            expected = totals(selected)
            runs = table(ROOT / f"timing-{cp}.csv")
            self.assertEqual(len(runs), 8)
            self.assertEqual(len({r["audio_ms"] for r in runs}), 1)
            for i, run in enumerate(runs):
                trial = i // 2
                build = ("before", "after")[(trial + i) % 2]
                self.assertEqual((int(run["trial"]), run["build"]), (trial, build))
                self.assertEqual(int(run["clips"]), len(selected))
                self.assertEqual(int(run["errors"]), expected[build + "_errors"])
                for field in ("cpu_ms", "elapsed_ms", "audio_ms"):
                    self.assertGreater(float(run[field]), 0)

    def test_outcomes(self):
        self.assertEqual(len(EXPECTED), 8)
        for name, expected in EXPECTED.items():
            rows = table(ROOT / f"{name}.csv")
            s = totals(rows)
            self.assertEqual(tuple(s[k] for k in FIELDS), expected, name)
            self.assertEqual(s["before_failed"] + s["after_failed"], 0)
            if name in ("q8", "q5"):
                for side in ("before", "after"):
                    missed = sum(
                        int(r[side + "_warnings"]) == 0
                        and any(int(r[side + "_" + k]) for k in ("sub", "del", "ins"))
                        for r in rows
                    )
                    self.assertEqual(
                        missed, (349 if side == "before" else 348) if name == "q8" else 354
                    )
            for r in rows:
                if not int(r["reviewed"]):
                    self.assertEqual((r["retimed"], r["changed"]), ("0", "0"))
                    self.assertEqual(r["before_warnings"], r["after_warnings"])
                    self.assertEqual(r["before_samples"], r["after_samples"])
                for side in ("before_", "after_"):
                    self.assertLessEqual(
                        int(r[side + "context_revisions"]), int(r[side + "context_checks"])
                    )
                    self.assertLessEqual(
                        2 * int(r[side + "continued_endings"]), int(r[side + "boundary_checks"])
                    )
                    if int(r[side + "context_revisions"]):
                        self.assertGreater(int(r[side + "warnings"]), 0)


if __name__ == "__main__":
    unittest.main()
