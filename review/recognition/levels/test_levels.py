"""Check the published pairing, identities, scores and level counters offline."""

import array
import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
import wave

from levels import DB, GROUPS, attenuate, summarize

ROOT = Path(__file__).resolve().parent


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def scores(rows):
    stats = summarize(rows)
    return tuple(
        stats[key]
        for key in (
            "words",
            "before_errors",
            "after_errors",
            "before_exact",
            "after_exact",
            "better",
            "worse",
            "before_failed",
            "after_failed",
        )
    )


def refs(group):
    return table(ROOT.parent / "context" / (group + ".csv"))


class LevelsTests(unittest.TestCase):
    def test_rounded_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "in.wav"
            pcm = array.array("h", [-32768, -152, -150, -49, 0, 49, 150, 152, 32767])
            if sys.byteorder != "little":
                pcm.byteswap()
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm.tobytes())
            _, _, path, digest = attenuate(("clip", "label", source, ""), 40, folder)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            with wave.open(str(path), "rb") as wav:
                result = array.array("h", wav.readframes(wav.getnframes()))
            if sys.byteorder != "little":
                result.byteswap()
            self.assertEqual(list(result), [-328, -2, -2, 0, 0, 0, 2, 2, 328])

    def test_offline(self):
        rows = table(ROOT / "offline.csv")
        self.assertEqual(
            [(r["group"], int(r["attenuation_db"]), r["id"], r["words"]) for r in rows],
            [(g, db, r["id"], r["words"]) for g in GROUPS for db in DB for r in refs(g)[:40]],
        )
        self.assertEqual(len({r["sha"] for r in rows}), 240)
        for r in rows:
            self.assertRegex(r["sha"], r"^[0-9a-f]{64}$")
            self.assertGreater(int(r["regions"]), 0)
            self.assertGreaterEqual(int(r["scratch_bytes"]), 16000 * 4)
            self.assertEqual(int(r["scratch_bytes"]) % 4, 0)
        expected = {
            24: (163, 140, 22, 27, 18, 10, 32),
            40: (184, 157, 24, 26, 21, 9, 38),
            50: (363, 279, 13, 16, 37, 12, 61),
        }
        for db, (*counts, changes) in expected.items():
            batch = [r for r in rows if int(r["attenuation_db"]) == db]
            self.assertEqual(scores(batch), (1914, *counts, 0, 0))
            self.assertEqual(sum(int(r["changed"]) for r in batch), changes)
            self.assertEqual(sum(int(r["retimed"]) for r in batch), {24: 51, 40: 61, 50: 70}[db])
        self.assertEqual(sum(r["changed"] == "0" and r["retimed"] == "1" for r in rows), 62)
        self.assertEqual(max(int(r["scratch_bytes"]) for r in rows), 2681408)

    def test_controls(self):
        rows = table(ROOT / "controls.csv")
        self.assertEqual(len(rows), 240)
        quiet = {
            r["id"]: r["sha"] for r in table(ROOT / "offline.csv") if r["attenuation_db"] == "40"
        }
        for (option, db), (expected, amplified) in {
            ("no-vad", 0): ((918, 60, 60, 13, 13, 0, 0, 0, 0), 0),
            ("no-vad", 40): ((918, 90, 90, 9, 9, 0, 0, 0, 0), 0),
            ("normalize", 0): ((1914, 130, 132, 27, 25, 2, 3, 0, 0), 0),
            ("normalize", 40): ((1914, 182, 167, 21, 22, 13, 8, 0, 0), 62),
        }.items():
            batch = [r for r in rows if r["option"] == option and int(r["attenuation_db"]) == db]
            groups = ("tune",) if option == "no-vad" else GROUPS
            self.assertEqual(
                [(r["group"], r["id"], r["sha"], r["words"]) for r in batch],
                [
                    (g, r["id"], quiet[r["id"]] if db else r["sha"], r["words"])
                    for g in groups
                    for r in refs(g)[:40]
                ],
            )
            self.assertEqual(scores(batch), expected)
            self.assertEqual(sum(int(r["regions"]) > 0 for r in batch), amplified)
            if option == "no-vad":
                self.assertTrue(all(r["changed"] == "0" for r in batch))

    def test_q5(self):
        rows = table(ROOT / "q5.csv")
        q8 = [r for r in table(ROOT / "offline.csv") if r["attenuation_db"] == "40"]
        keys = ("group", "id", "words", "attenuation_db", "sha", "regions")
        for a, b in zip(q8, rows, strict=True):
            self.assertEqual([a[k] for k in keys], [b[k] for k in keys])
            self.assertGreaterEqual(int(b["scratch_bytes"]), 16000 * 4)
        self.assertEqual(scores(rows), (1914, 212, 150, 23, 29, 27, 7, 0, 0))

    def test_live(self):
        rows = table(ROOT / "live.csv")
        self.assertEqual(
            [(r["id"], r["words"]) for r in rows],
            sorted((r["id"], r["words"]) for g in GROUPS for r in refs(g)[:20]),
        )
        self.assertEqual(len({r["pcm_sha"] for r in rows}), 40)
        for r in rows:
            self.assertRegex(r["pcm_sha"], r"^[0-9a-f]{64}$")
            r.update(checks=0, confirmed=0, quality_checks=0, recoveries=0)
        self.assertEqual(scores(rows), (959, 134, 113, 9, 10, 9, 2, 0, 0))
        self.assertEqual(sum(int(r["changed"]) for r in rows), 20)


if __name__ == "__main__":
    unittest.main()
