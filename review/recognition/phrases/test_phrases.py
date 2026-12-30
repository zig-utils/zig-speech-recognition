"""Offline invariants for the paired sentence evaluation."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from options_check import TARGET, recovered
from phrases import CONTROLS, PRIOR, compare, summarize, table
from prompt_check import loop_candidate, signals

ROOT = Path(__file__).resolve().parent


def read(cp):
    return table(ROOT / f"{cp}.csv")


def reference(cp):
    # Timings can acquire the additional warning from the preceding review.
    updates = {(r["group"], r["id"]): r for r in table(PRIOR / "agreement" / f"{cp}.csv")}
    for prefix in ("", "additional-", *(g + "-" for g in CONTROLS)):
        for r in table(PRIOR / "tails" / f"{prefix}{cp}.csv"):
            k = r["group"], r["id"]
            warnings = (
                updates[k]["after_low_confidence_windows"] if k in updates else r["after_warnings"]
            )
            errors = sum(int(r["after_" + t]) for t in ("sub", "del", "ins"))
            yield (*k, r["sha"], r["words"], warnings, errors)
    for r in table(PRIOR / "agreement" / f"next-{cp}.csv"):
        yield (
            r["group"],
            r["id"],
            r["sha"],
            r["words"],
            r["after_low_confidence_windows"],
            int(r["errors"]),
        )


class PairedResults(unittest.TestCase):
    def test_same_inputs_and_prior_results(self):
        for cp in ("q8", "q5"):
            rows = read(cp)
            self.assertEqual(len(rows), 1985)
            self.assertEqual(len({(r["group"], r["id"]) for r in rows}), len(rows))
            self.assertEqual(
                list(reference(cp)),
                [
                    (
                        r["group"],
                        r["id"],
                        r["sha"],
                        r["words"],
                        r["before_warnings"],
                        sum(int(r["before_" + t]) for t in ("sub", "del", "ins")),
                    )
                    for r in rows
                ],
            )

    def test_all_revisions_supported(self):
        for cp in ("q8", "q5"):
            for r in read(cp):
                extra = int(r["after_checks"]) - int(r["before_checks"])
                revisions = int(r["after_revisions"]) - int(r["before_revisions"])
                self.assertGreaterEqual(extra, 2 * revisions)
                self.assertEqual(revisions, int(r["changed"]))
                if revisions:
                    self.assertGreater(int(r["after_warnings"]), 0)
                    self.assertGreater(int(r["after_disputes"]), 0)
                else:
                    self.assertEqual(r["before_warnings"], r["after_warnings"])
                    self.assertEqual(r["before_disputes"], r["after_disputes"])
                    self.assertEqual(int(r["retimed"]), 0)

    def test_measured_totals(self):
        for cp, start, end in (("q8", 1883, 1881), ("q5", 1937, 1934)):
            rows = read(cp)
            recordings = [r for r in rows if r["group"] not in CONTROLS]
            self.assertEqual(len({r["sha"] for r in recordings}), 1505)
            s = summarize(recordings)
            self.assertEqual(
                (s["words"], s["before_errors"], s["after_errors"]), (26432, start, end)
            )
            self.assertEqual((s["better"], s["worse"], s["after_failed"]), (2, 0, 0))
            controls = [r for r in rows if r["group"] in CONTROLS]
            self.assertEqual(len(controls), 480)
            self.assertFalse(any(int(r["changed"]) for r in controls))

    def test_reported_corrections_and_search_cost(self):
        for cp, extra, second in (
            ("q8", 81, "7176-92135-0008"),
            ("q5", 71, "4992-23283-0015"),
        ):
            speech = [r for r in read(cp) if r["group"] not in CONTROLS]
            costs = [int(r["after_checks"]) - int(r["before_checks"]) for r in speech]
            self.assertEqual(sum(costs), extra)
            self.assertEqual(sum(c > 0 for c in costs), extra - 2)
            self.assertEqual(
                sum(c for c, r in zip(costs, speech, strict=True) if r["group"] == "next"), 8
            )
            self.assertFalse(any(int(r["retimed"]) for r in speech))
            self.assertEqual(
                {(r["group"], r["id"]) for r in speech if int(r["changed"])},
                {("short", "4992-41806-0009"), ("short", second)},
            )


class PromptControls(unittest.TestCase):
    def test_prompted_measurements(self):
        for cp in ("q8", "q5"):
            rows = table(ROOT / f"prompt-{cp}.csv")
            corpus = read(cp)
            expected = []
            for group, count in (("short", 12), ("next", 32), ("pairs", 4)):
                pool = [r for r in corpus if r["group"] == group]
                if group == "short":
                    target = next(r for r in pool if r["id"] == TARGET)
                    expected.append(target)
                    pool.remove(target)
                if group != "pairs":
                    pool.sort(key=lambda r: r["sha"])
                expected.extend(pool[:count])
            self.assertEqual(len(rows), 52)
            for old, new in zip(expected, rows[:-3], strict=True):
                for key in ("group", "id", "words", "sha"):
                    self.assertEqual(old[key], new[key])
                self.assertEqual(int(new["stationary_samples"]), 0)
                self.assertIn(int(new["checks"]), (0, 1, 2, 3))
                self.assertEqual(new["confirmed"], new["changed"])
                if int(new["confirmed"]):
                    self.assertIn(int(new["checks"]), (2, 3))
                    self.assertLess(int(new["after_errors"]), int(new["before_errors"]))
                else:
                    self.assertEqual(new["before_errors"], new["after_errors"])
            self.assertEqual(
                (rows[0]["before_errors"], rows[0]["after_errors"], rows[0]["checks"]),
                ("15", "1", "3"),
            )
            self.assertEqual([r["id"] for r in rows[:-3] if int(r["changed"])], [TARGET])
            speech = [r for r in rows if r["group"] in ("short", "next")]
            totals = tuple(
                sum(int(r[k]) for r in speech)
                for k in ("words", "before_errors", "after_errors", "checks", "confirmed")
            )
            self.assertEqual(totals, (677, 71, 57, 3, 1) if cp == "q8" else (677, 77, 63, 3, 1))
            with tempfile.TemporaryDirectory() as directory:
                for clip, row in zip(signals(Path(directory)), rows[-3:], strict=True):
                    key, _, path, sha = clip
                    self.assertEqual((row["group"], row["id"], row["sha"]), ("signal", key, sha))
                    self.assertEqual(loop_candidate(path), key == "chord")
                    self.assertEqual(int(row["stationary_samples"]), 64000 if key == "chord" else 0)
                    self.assertEqual(int(row["changed"]), int(key == "chord"))
                    self.assertEqual(int(row["before_errors"]), int(key == "chord"))
                    for k in ("checks", "confirmed", "after_errors", "words"):
                        self.assertEqual(int(row[k]), 0)

    def test_recovery_requires_independent_evidence_and_warnings(self):
        clip = ("sample", "we can leave for the station", None, "digest")
        before = {
            "text": "",
            "segments": [],
            "timings": {
                "search_disagreements": 0,
                "windows": {
                    "quality_checks": 0,
                    "confirmed_recoveries": 0,
                    "decoded_samples": 32000,
                },
            },
        }
        after = {
            "text": clip[1],
            "words": [{"word": w} for w in clip[1].split()],
            "segments": [{"warning_flags": 2}],
            "timings": {
                "search_disagreements": 1,
                "low_confidence_windows": 1,
                "windows": {
                    "quality_checks": 2,
                    "confirmed_recoveries": 1,
                    "decoded_samples": 32000,
                },
            },
        }
        recovered(clip, before, after)
        for field, value in (
            ("text", ""),
            ("words", []),
            ("segments", [{"warning_flags": 128}]),
            ("text", "something"),
        ):
            with self.assertRaises(ValueError):
                recovered(clip, before, after | {field: value})
        for field in (
            "search_disagreements",
            "low_confidence_windows",
            "quality_checks",
            "confirmed_recoveries",
            "decoded_samples",
        ):
            bad = deepcopy(after)
            counters = bad["timings"]
            if field not in counters:
                counters = counters["windows"]
            counters[field] -= 1
            with self.assertRaises(ValueError):
                recovered(clip, before, bad)
        with self.assertRaises(ValueError):
            recovered(clip, before | {"text": "existing"}, after)


class CorruptCapture(unittest.TestCase):
    def setUp(self):
        self.clip = ("a", "We put the black box beside it", None, "digest")
        self.before = {
            "id": "a",
            "sha": "digest",
            "output": "We put the block box beside it",
            "words": 7,
            "failed": 0,
            "duration_ms": 3500,
            "segments": [[0, 3, -0.27, 0]],
            "lexical_checks": 0,
            "lexical_revisions": 0,
            "warning": 0,
        }
        self.after = dict(
            self.before,
            output=self.clip[1],
            lexical_checks=2,
            lexical_revisions=1,
            warning=1,
            segments=[[0, 3, -0.22, 2]],
        )

    def check(self, **updates):
        (row,) = compare("group", [self.clip], [self.before], [dict(self.after, **updates)])
        return row

    def test_guard_search_counts_and_word_changes(self):
        self.assertEqual(self.check()["changed"], 1)
        for bad in (
            {"lexical_checks": 1},
            {"lexical_revisions": 0},
            {"warning": 0},
            {"output": self.before["output"]},
            {"sha": "different"},
            {"segments": [[0, 3, -0.22, 128]]},
            {"segments": [[0, 4, -0.22, 2]]},
        ):
            with self.assertRaises(ValueError):
                self.check(**bad)

    def test_unaccepted_search_preserves_timing_and_flags(self):
        no_change = dict(self.before, lexical_checks=1)
        self.assertEqual(self.check(**no_change)["changed"], 0)
        for bad in ({"warning": 1}, {"segments": [[0, 3.1, -0.27, 0]]}, {"lexical_checks": -1}):
            with self.assertRaises(ValueError):
                self.check(**(no_change | bad))


if __name__ == "__main__":
    unittest.main()
