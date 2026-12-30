"""Check the paired recordings and regression diagnostics without a native build."""

import csv
import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

from score_library import MODEL, collect

sys.path.insert(0, "review/recognition/repeats")
import bindings
import compare
import sweep

here = Path(__file__).resolve().parent


def table(path):
    with (here / path).open() as source:
        return list(csv.DictReader(source))


class ParityTests(unittest.TestCase):
    def test_paired_checks(self):
        clips = {r["pcmHash"]: r["voice"] + r["word"] for r in table("../repeats/pairs.csv")}
        suites = {
            "auto": [
                v + w
                for v in ("Karen", "Daniel", "Samantha")
                for w in ("Stock", "Stop", "Right", "Ride")
            ],
            "mismatch": [
                "KarenStock",
                "RishiStop",
                "Shelley (English (UK))Last",
                "TaraLast",
                "TessaGo",
            ],
        }
        for suite, names in suites.items():

            def read(version):
                path = here / f"{suite}-{version}.jsonl"
                return list(map(json.loads, path.read_text().splitlines()))

            old, new = read("before"), read("after")
            self.assertEqual(len(old), len(names))
            for i, (a, b) in enumerate(zip(old, new, strict=True)):
                self.assertEqual(a["index"], i)
                self.assertEqual(a["modelHash"], MODEL)
                self.assertRegex(a["wavHash"], r"^[0-9a-f]{64}$")
                self.assertEqual(clips[a["pcmHash"]], names[i])
                self.assertEqual(dict(a, differences=[]), b)
                if suite == "mismatch" or i == 0:
                    self.assertIn("file.text", a["differences"])
                    self.assertIn("pcm.text", a["differences"])
            self.assertEqual(sum("file.segments" in r["differences"] for r in old), 5)

    def test_recordings(self):
        expected = {
            "read": (73, 124, 126),
            "tune": (160, 246, 233),
            "hold": (160, 234, 238),
            "extra": (320, 542, 523),
        }
        for sample, counts in expected.items():
            filename = sample + ".csv"
            summary = compare.summarize(here / filename)
            self.assertEqual(
                (summary["clips"], summary["before_errors"], summary["after_errors"]), counts
            )
            for current, cli in zip(table(filename), table("../context/" + filename), strict=True):
                for key in ["id", "sha", "words", *("after_" + k for k in compare.fields)]:
                    self.assertEqual(current[key], cli[key], (sample, current["id"], key))

    def test_capture_identity(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "sample.tsv"
            manifest.write_text("one\treading\n")
            with self.assertRaises(ValueError):
                list(collect(manifest, []))
            for key, model in (("one", "bad"), ("other", MODEL)):
                with self.assertRaises(ValueError):
                    list(collect(manifest, [dict(id=key, modelHash=model)]))
            (Path(directory) / "one.wav").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                list(collect(manifest, [dict(id="one", modelHash=MODEL, hash="bad")]))

    def test_stream_and_offline(self):
        pairs = table("../repeats/pairs.csv")
        rows = table("bindings.csv")
        rescored = bindings.collect(pairs, (dict(r, modelHash=MODEL) for r in rows))
        for result, stored in zip(rescored, rows, strict=True):
            self.assertEqual({k: str(v) for k, v in result.items()}, stored)
        scores = bindings.summarize(pairs, rows)
        self.assertEqual(scores["cli_diff"], 0)
        self.assertEqual((scores["offline_exact"], scores["offline_edits"]), (88, 109))
        self.assertEqual((scores["live_exact"], scores["live_edits"]), (79, 111))
        previous = table("../repeats/bindings.csv")
        self.assertEqual(bindings.summarize(pairs, previous)["cli_diff"], 5)
        for mode, changes in [
            ("offline", {"KarenStock.wav": 2, "TaraLast.wav": 1}),
            ("live", {"DanielGo.wav": -2, "MoiraStop.wav": 1, "Reed (English (US))Ride.wav": 1}),
        ]:
            observed = {}
            for old, new in zip(previous, rows, strict=True):
                self.assertEqual((old["name"], old["pcmHash"]), (new["name"], new["pcmHash"]))
                delta = int(new[mode + "_edits"]) - int(old[mode + "_edits"])
                if delta:
                    observed[new["name"]] = delta
            self.assertEqual(observed, changes)

    def test_rhythm(self):
        rows = table("rhythm.csv")
        counts = sweep.compare(rows)
        self.assertEqual((counts["ordinary_exact"], counts["stress_exact"]), (42, 179))
        self.assertEqual(counts["unwarned"], 0)
        self.assertEqual(counts["warned_correct"], 185)
        previous = table("../repeats/rhythm.csv")
        deltas = []
        for old, new in zip(previous, rows, strict=True):
            self.assertEqual(sweep.key(old), sweep.key(new))
            self.assertEqual(old["pcmHash"], new["pcmHash"])
            change = int(new["edits"]) - int(old["edits"])
            if change:
                deltas.append((new["voice"], new["word"], int(new["cap"]), change))
        self.assertEqual(
            deltas,
            [
                ("Samantha", "Don’t", 2, 1),
                ("Karen", "Wait", 1, -3),
                ("Karen", "Red", 0, -4),
                ("Daniel", "Red", 2, 1),
                ("Daniel", "Don’t", 1, 2),
            ],
        )


if __name__ == "__main__":
    unittest.main()
