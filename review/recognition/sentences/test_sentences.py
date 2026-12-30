"""Validate the checked-in scores and failure accounting without a model."""

import csv
from collections import Counter
from pathlib import Path
import unittest
import tempfile
import wave

from trials import GROUPS, MODES, HERE, paired, schedule, summarize, score


def load(path):
    with path.open() as table:
        return list(csv.DictReader(table))


class SentenceChecks(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(schedule("auto"), [])
        self.assertEqual(schedule("2"), ["--beam-size", "2"])
        self.assertEqual(schedule("3"), ["--beam-size", "3"])
        with self.assertRaises(ValueError):
            schedule("1")

    def test_rejections(self):
        items = [("clip", "One two three", Path("clip.wav"), "abc")]
        old = dict(id="clip", sha="abc", words=3, failed=1, output="")
        new = dict(old, failed=0, output="one, two, three", duration_ms=1300, segments=[[0, 1.3]])
        rows = list(paired("test", items, [old], [new]))
        self.assertEqual(summarize(rows)["before_errors"], 3)
        self.assertEqual(summarize(rows)["better"], 1)
        self.assertEqual(summarize(rows)["after_errors"], 0)
        for other in [
            dict(old, id="wrong"),
            dict(old, sha="wrong"),
            dict(old, output="one"),
            dict(new, segments=[[0, 1.4]]),
            dict(new, words=2),
        ]:
            with self.assertRaises(ValueError):
                list(paired("test", items, [old], [other]))
        with self.assertRaises(ValueError):
            list(paired("test", items, [old], []))
        for invalid in [
            dict(rows[0], before_del=1),
            dict(rows[0], confirmed=1),
            dict(rows[0], recoveries=1),
            dict(rows[0], changed=2),
            dict(rows[0], after_ins=-1),
            dict(rows[0], changed=0),
        ]:
            with self.assertRaises(ValueError):
                summarize([invalid])

    def test_warning_and_retry_accounting(self):
        stats = dict(
            expanded_passes=1,
            quality_retries=1,
            early_boundary_retries=0,
            implausible_text_retries=0,
            loop_retries=0,
            detached_tail_expansions=0,
            low_confidence_windows=1,
            windows=dict(
                decoded_samples=16000,
                quality_checks=2,
                confirmed_recoveries=1,
            ),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(bytes(32000))
            result = dict(text="One.", segments=[], timings=stats, processing_ms=1)
            self.assertEqual(score("a", "one", result, path)["confirmed_recoveries"], 1)
            for bad in [
                dict(stats, quality_retries=2),
                dict(stats, low_confidence_windows=0),
                dict(stats, windows=dict(stats["windows"], quality_checks=0)),
            ]:
                with self.assertRaises(ValueError):
                    score("a", "one", dict(result, timings=bad), path)

    def test_report_totals(self):
        # Pin the published result and the comparison excluding rejections.
        for name, expected in [
            ("auto", (15481, 1120, 1110, 286, 286, 5, 0, 0, 15481, 1120, 1110)),
            ("2", (15481, 1175, 1071, 281, 286, 18, 5, 1, 15387, 1081, 1060)),
            ("3", (15481, 1158, 1051, 283, 289, 19, 5, 1, 15387, 1064, 1040)),
            ("fresh-auto", (3319, 209, 209, 73, 73, 0, 0, 0, 3319, 209, 209)),
            ("fresh-2", (3319, 191, 181, 74, 75, 4, 0, 0, 3319, 191, 181)),
            ("fresh-3", (3319, 192, 184, 73, 74, 4, 0, 0, 3319, 192, 184)),
        ]:
            totals = summarize(load(HERE / f"{name}.csv"))
            fields = (
                "words",
                "before_errors",
                "after_errors",
                "before_exact",
                "after_exact",
                "better",
                "before_failed",
                "after_failed",
                "shared_words",
                "shared_before",
                "shared_after",
            )
            self.assertEqual(tuple(totals[k] for k in fields), expected, name)
            self.assertEqual(totals["worse"], 0, name)

    def test_fresh(self):
        known = [r for g in GROUPS for r in load(HERE.parent / "context" / f"{g}.csv")]
        sample = load(HERE / "fresh-auto.csv")
        self.assertEqual(len(sample), 160)
        self.assertEqual(len({r["id"] for r in sample}), len(sample))
        self.assertEqual(len({r["sha"] for r in sample}), len(sample))
        self.assertTrue({r["id"] for r in sample}.isdisjoint(r["id"] for r in known))
        self.assertTrue({r["sha"] for r in sample}.isdisjoint(r["sha"] for r in known))
        speakers = Counter(r["id"].split("-")[0] for r in sample)
        self.assertEqual(len(speakers), 40)
        self.assertEqual(set(speakers.values()), {4})
        for mode in MODES:
            results = load(HERE / f"fresh-{mode}.csv")
            for ref, r in zip(sample, results, strict=True):
                self.assertEqual(r["group"], "fresh")
                for key in ("id", "sha", "words"):
                    self.assertEqual(ref[key], r[key])
            self.assertEqual(summarize(results)["clips"], 160)

    def test_manifest(self):
        expected = [(g, r) for g in GROUPS for r in load(HERE.parent / "context" / f"{g}.csv")]
        self.assertEqual(len({r["id"] for g, r in expected}), 713)
        self.assertEqual(len({r["sha"] for g, r in expected}), 713)
        for mode in MODES:
            results = load(HERE / f"{mode}.csv")
            for (group, ref), trial in zip(expected, results, strict=True):
                self.assertEqual(
                    (group, ref["id"], ref["words"]), (trial["group"], trial["id"], trial["words"])
                )
                if mode == "auto":
                    for old, new in zip(("sub", "delete", "insert"), ("sub", "del", "ins")):
                        self.assertEqual(ref["after_" + old], trial["before_" + new])
            totals = summarize(results)
            self.assertEqual(totals["before_failed"], 0 if mode == "auto" else 5)
            self.assertLess(totals["after_errors"], totals["before_errors"])


if __name__ == "__main__":
    unittest.main()
