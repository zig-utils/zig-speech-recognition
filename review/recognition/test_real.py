"""Offline checks for the matched human-speech evaluation."""

import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from compare import collect, summarize
from real import edit, words


class TrialTests(unittest.TestCase):
    def test_published_samples(self):
        root = Path(__file__).resolve().parent
        manifests = {}
        for sample, clips, speakers, words_ref, before, after in [
            ("read", 73, 1, 1150, 144, 128),
            ("base-en", 73, 1, 1150, 149, 133),
            ("tune", 160, 20, 3697, 286, 244),
            ("hold", 160, 20, 3601, 271, 242),
        ]:
            path = root / (sample + ".csv")
            with path.open() as f:
                manifests[sample] = {r["id"]: r["sha"] for r in csv.DictReader(f)}
            stats = summarize(path)
            self.assertEqual(
                (stats["clips"], stats["speakers"], stats["words"]), (clips, speakers, words_ref)
            )
            self.assertEqual((stats["before_errors"], stats["after_errors"]), (before, after))
            self.assertEqual(stats["better"] + stats.get("worse", 0) + stats["tied"], clips)
        self.assertEqual(manifests["read"], manifests["base-en"])
        speakers = set()
        audio = set()
        for sample in ["read", "tune", "hold"]:
            ids = {key.split("-")[0] for key in manifests[sample]}
            self.assertTrue(ids.isdisjoint(speakers))
            self.assertTrue(audio.isdisjoint(manifests[sample].values()))
            speakers.update(ids)
            audio.update(manifests[sample].values())

    def test_ending_samples(self):
        root = Path(__file__).resolve().parent
        ids = set()
        hashes = set()
        for group, count, before, after in [
            ("read", 73, 128, 126),
            ("tune", 160, 244, 233),
            ("hold", 160, 242, 238),
            ("extra", 320, 531, 523),
        ]:
            path = root / "context" / (group + ".csv")
            stats = summarize(path)
            self.assertEqual(
                (stats["clips"], stats["before_errors"], stats["after_errors"]),
                (count, before, after),
            )
            with path.open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                self.assertNotIn(row["id"], ids)
                self.assertNotIn(row["sha"], hashes)
                ids.add(row["id"])
                hashes.add(row["sha"])
            if group == "extra":
                by_speaker = Counter(row["id"].split("-")[0] for row in rows)
                self.assertEqual(len(by_speaker), 40)
                self.assertEqual(set(by_speaker.values()), {8})
                continue
            with (root / path.name).open() as f:
                for old, new in zip(csv.DictReader(f), rows, strict=True):
                    for key in ["id", "sha", "words"]:
                        self.assertEqual(old[key], new[key])
                    for name in ["sub", "delete", "insert", "decoded"]:
                        self.assertEqual(old["after_" + name], new["before_" + name])

    def test_command_replay(self):
        root = Path(__file__).resolve().parent
        source = (root.parent / "round12/after/speech.jsonl").read_text().splitlines()
        with (root / "commands.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({r["row"] for r in rows}), 108)
        for row in rows:
            original = json.loads(source[int(row["row"]) - 1])
            self.assertEqual(original["pcm"], row["pcm"])
            self.assertFalse(original["flags"])
            self.assertLessEqual(int(row["before_exact"]), int(row["after_exact"]))
        for key, expected in [("1", (53, 39, 48)), ("0", (55, 38, 38))]:
            group = [r for r in rows if r["in_vocabulary"] == key]
            totals = tuple(
                sum(int(r[field]) for r in group) for field in ("before_exact", "after_exact")
            )
            self.assertEqual((len(group), *totals), expected)
        self.assertEqual(
            [r["row"] for r in rows if r["after_exact"] == r["after_warned"] == "0"], ["231"]
        )

    def test_alignment(self):
        self.assertEqual(words("Don't, DON’T stop. 42"), ["dont", "dont", "stop", "42"])
        self.assertEqual(edit([], ["one"]), (1, 0, 0, 1))
        self.assertEqual(edit(["one"], []), (1, 0, 1, 0))
        self.assertEqual(edit(["left", "now"], ["right", "now"]), (1, 1, 0, 0))
        self.assertEqual(edit(["no", "no"], ["no"]), (1, 0, 1, 0))
        self.assertEqual(edit([], []), (0, 0, 0, 0))

    def test_paired_scores(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            audio = root / "1-2-3.wav"
            manifest = root / "test.tsv"
            first, second = root / "a", root / "b"
            dest = root / "scores.csv"
            manifest.write_text("1-2-3\tONE TWO\n")
            audio.write_bytes(b"sample")
            row = dict(
                id=audio.stem,
                sha=hashlib.sha256(b"sample").hexdigest(),
                words=2,
                output="one",
                sub=0,
                delete=1,
                insert=0,
                edits=1,
                duration_ms=1000,
                segments=[[0, 0.5], [0.5, 1.0]],
                decoded=16,
            )
            first.write_text(json.dumps(row))
            improved = dict(row, output="One, two.", edits=0, delete=0)
            second.write_text(json.dumps(improved))
            collect(manifest, first, second, dest)
            summary = summarize(dest)
            self.assertEqual(summary["before_wer"], 50)
            self.assertEqual(summary["after_wer"], 0)
            self.assertEqual(summary["speakers_better"], 1)
            self.assertNotIn("One, two.", dest.read_text())
            for bad in [
                "",
                json.dumps(row) + "\n" + json.dumps(row),
                json.dumps(dict(row, sha="0" * 64)),
                json.dumps(dict(row, edits=0, delete=0)),
                json.dumps(dict(row, segments=[[0, 0.5], [0.49, 1.0]])),
                json.dumps(dict(row, segments=[[0, 1.1]])),
            ]:
                with self.subTest(bad=bad):
                    second.write_text(bad)
                    with self.assertRaises(ValueError):
                        collect(manifest, first, second, dest)


if __name__ == "__main__":
    unittest.main()
