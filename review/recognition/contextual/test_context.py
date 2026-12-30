"""Offline evidence checks for full-context retries."""

from pathlib import Path
import unittest

from context import compare, report
from compare_search import table
from short import samples

ROOT = Path(__file__).resolve().parent
COUNTS = {
    "q8": (1295, 1279, 7, 0, 43, 8, 950, 946, 2, 0),
    "q5": (1357, 1348, 4, 0, 53, 4, 980, 976, 2, 0),
}


NEW_RECORDINGS = {
    "q8": (272, 2553, 252, 249, 2, 0, 22, 2, 0, 0),
    "q5": (272, 2553, 274, 271, 2, 0, 15, 2, 0, 0),
}
SPEAKER_COUNT = 39
INITIAL = {"q8": (252, 250, 2, 1, 22, 3), "q5": (274, 273, 2, 1, 15, 4)}


class ContextTests(unittest.TestCase):
    def test_validation(self):
        clip = ("clip", "we left", None, "hash")
        base = dict(
            id="clip",
            sha="hash",
            words=2,
            failed=0,
            segments=[],
            output="we left",
            decoded=64000,
            duration_ms=4000,
            warning=0,
        )

        def trial(**changes):
            return list(compare("read", [clip], [base], [dict(base, **changes)]))

        self.assertEqual(report(trial())["after_errors"], 0)
        self.assertEqual(report(trial(context_checks=1, decoded=128000))["context_checks"], 1)
        self.assertEqual(
            report(
                trial(
                    context_checks=1,
                    context_revisions=1,
                    decoded=128000,
                    warning=1,
                    output="we went",
                )
            )["worse"],
            1,
        )
        for kwargs in [
            dict(output="we went"),
            dict(sha="invalid"),
            dict(context_checks=1),
            dict(decoded=64001),
            dict(context_checks=1, decoded=150000),
            dict(context_checks=1, decoded=120000, warning=1),
            dict(context_checks=1, context_revisions=2, warning=2),
            dict(context_checks=1, context_revisions=1, warning=0),
        ]:
            with self.assertRaises(ValueError):
                trial(**kwargs)

    def test_inputs(self):
        prior = table(ROOT.parent / "selection" / "q8.csv")

        def manifest(rows):
            return [(r["group"], r["id"], r["words"], r["sha"]) for r in rows]

        self.assertEqual(len({r["sha"] for r in prior}), 873)
        self.assertEqual(len({r["id"].split("-")[0] for r in prior}), 41)
        for cp in COUNTS:
            self.assertEqual(manifest(table(ROOT / f"{cp}.csv")), manifest(prior))

    def test_new_recordings(self):
        historic = table(ROOT / "q8.csv")
        used = {r["id"] for r in historic}
        used_audio = {r["sha"] for r in historic}
        reference = None
        for cp, expected in NEW_RECORDINGS.items():
            rows = table(ROOT / f"short-{cp}.csv")
            initial = table(ROOT / f"initial-{cp}.csv")
            totals = report(initial)
            self.assertEqual(
                tuple(
                    totals[k]
                    for k in (
                        "before_errors",
                        "after_errors",
                        "better",
                        "worse",
                        "context_checks",
                        "context_revisions",
                    )
                ),
                INITIAL[cp],
            )
            for a, b in zip(initial, rows, strict=True):
                for key in a:
                    if key in ("id", "sha", "words", "context_checks") or key.startswith("before_"):
                        self.assertEqual(a[key], b[key])
                if a["context_revisions"] == "0":
                    self.assertEqual(a, b)
                self.assertLessEqual(int(b["context_revisions"]), int(a["context_revisions"]))
            manifest = [(r["id"], r["sha"], r["words"]) for r in rows]
            if reference is None:
                reference = manifest
            self.assertEqual(manifest, reference)
            ids = {r["id"] for r in rows}
            digests = {r["sha"] for r in rows}
            self.assertEqual(len(rows), len(ids))
            self.assertEqual(len(rows), len(digests))
            self.assertTrue(ids.isdisjoint(used))
            self.assertTrue(digests.isdisjoint(used_audio))
            speakers = [r["id"].split("-")[0] for r in rows]
            self.assertTrue(all(speakers.count(k) <= 8 for k in set(speakers)))
            self.assertEqual(len(set(speakers)), SPEAKER_COUNT)
            summary = report(rows)
            keys = (
                "clips",
                "words",
                "before_errors",
                "after_errors",
                "better",
                "worse",
                "context_checks",
                "context_revisions",
                "before_failed",
                "after_failed",
            )
            self.assertEqual(tuple(summary[k] for k in keys), expected)
            for r in rows:
                self.assertEqual(r["group"], "short")
                self.assertTrue(0 <= int(r["context_revisions"]) <= int(r["context_checks"]))
                if int(r["context_revisions"]):
                    self.assertGreater(int(r["after_warnings"]), 0)
                else:
                    self.assertEqual(r["before_warnings"], r["after_warnings"])
                    self.assertEqual(int(r["changed"]), 0)

    def test_comparison(self):
        for cp, expected in COUNTS.items():
            rows = table(ROOT / f"{cp}.csv")
            for r in rows:
                count = int(r["context_checks"])
                changes = int(r["context_revisions"])
                self.assertTrue(0 <= changes <= count)
                if changes:
                    self.assertGreater(int(r["after_warnings"]), 0)
                else:
                    self.assertEqual(r["before_warnings"], r["after_warnings"])
                    self.assertEqual(int(r["changed"]), 0)
                    diff = int(r["after_samples"]) - int(r["before_samples"])
                    self.assertTrue(28800 * count <= diff <= 80015 * count)
            totals = report(rows)
            self.assertEqual((totals["clips"], totals["words"]), (873, 18800))
            self.assertEqual(totals["before_failed"] + totals["after_failed"], 0)
            rest = report([r for r in rows if r["group"] not in ("read", "tune")])
            keys = (
                "before_errors",
                "after_errors",
                "better",
                "worse",
                "context_checks",
                "context_revisions",
            )
            self.assertEqual(
                tuple(totals[k] for k in keys) + tuple(rest[k] for k in keys[:4]), expected
            )

    def test_levels(self):
        sources = {
            r["id"]: r["sha"]
            for r in table(ROOT / "q8.csv")
            if r["group"] in ("read", "tune") and int(r["context_checks"])
        }
        self.assertEqual(len(sources), 14)
        quiet = table(ROOT / "quiet.csv")
        self.assertEqual(len(quiet), 28)
        for db, expected in [(24, (30, 26, 10, 1)), (58, (45, 45, 6, 0))]:
            rows = [r for r in quiet if int(r["attenuation_db"]) == db]
            self.assertEqual({r["id"]: r["original_sha"] for r in rows}, sources)
            self.assertTrue(all(r["original_sha"] != r["sha"] for r in rows))
            s = report(rows)
            self.assertEqual(
                tuple(
                    s[k]
                    for k in (
                        "before_errors",
                        "after_errors",
                        "context_checks",
                        "context_revisions",
                    )
                ),
                expected,
            )

    def test_flac_duration(self):
        def stream(rate, channels, frames):
            packed = (rate << 44) | ((channels - 1) << 41) | (15 << 36) | frames
            return (
                b"fLaC" + bytes([128, 0, 0, 34]) + bytes(10) + packed.to_bytes(8, "big") + bytes(16)
            )

        for frames in (28799, 28800, 80000, 80001, (1 << 35) + 1):
            self.assertEqual(samples(stream(16000, 1, frames)), frames)
        for data in (b"fLaC", stream(8000, 1, 48000), stream(16000, 2, 48000)):
            with self.assertRaises(ValueError):
                samples(data)

    def test_cost(self):
        result = table(ROOT / "timing.csv")
        self.assertEqual([r["build"] for r in result], ["before", "after", "after", "before"])
        self.assertEqual({float(r["duration_ms"]) for r in result}, {373875.0})
        for r in result:
            self.assertGreater(float(r["cpu_ms"]), 0)
            self.assertGreater(float(r["time"]), 0)
        for field in ("edits", "decoded", "context_checks", "context_revisions"):
            self.assertEqual(result[0][field], result[3][field])
            self.assertEqual(result[1][field], result[2][field])


if __name__ == "__main__":
    unittest.main()
