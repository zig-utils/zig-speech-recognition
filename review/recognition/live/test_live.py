"""Recheck the live command scores without speech synthesis or inference."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare import MODEL, compare, distinct, edit, load, read, references, root, totals, words


class LiveCommands(unittest.TestCase):
    def test_recordings(self):
        for group in ("pairs", "cases", "transfer"):
            rows = read(root / "live" / f"{group}.csv")
            for row, (name, kind, reference, digest) in zip(rows, references(group), strict=True):
                self.assertEqual(
                    (row["name"], row["kind"], row["reference"]), (name, kind, reference)
                )
                self.assertRegex(row["pcmHash"], "^[a-f0-9]{64}$")
                if group == "pairs":
                    self.assertEqual(row["pcmHash"], digest)
                for key in ("before", "after"):
                    value = edit(words(reference), words(row[key]))[0]
                    self.assertEqual(value, int(row[key + "_edits"]))
                self.assertLessEqual(int(row["after_edits"]), int(row["before_edits"]))

    def test_baseline(self):
        paired = read(root / "live/pairs.csv")
        for row, old in zip(paired, read(root / "parity/bindings.csv"), strict=True):
            self.assertEqual(row["name"], old["name"])
            self.assertEqual(row["before"], old["live"])
        self.assertEqual(totals(paired)[:2], (120, 79))

    def test_distinct_recordings(self):
        rows = [
            row
            for group in ("pairs", "cases", "transfer")
            for row in read(root / "live" / f"{group}.csv")
        ]
        unique = distinct(rows)
        self.assertEqual(len(rows), 444)
        self.assertEqual(totals(unique), (424, 243, 246, 464, 454, 3, 0))
        self.assertEqual(sum(len(words(row["reference"])) for row in unique), 2988)
        changes = [r for r in rows if r["kind"] == "change"]
        self.assertEqual(totals(changes), (117, 63, 63, 116, 116, 0, 0))
        self.assertTrue(all(r["before"] == r["after"] for r in changes))
        self.assertFalse(any(r["after_failure"] for r in rows))
        self.assertEqual(
            [(r["name"], r["before_failure"]) for r in rows if r["before_failure"]],
            [("case242.wav", "RepetitionLoop")],
        )
        for key in ("reference", "after", "before_failure"):
            with self.assertRaises(ValueError):
                distinct([rows[0], dict(rows[0], **{key: "different"})])

    def test_comparison_guards(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            row = dict(name="clip.wav", modelHash=MODEL, prefix="yes", live="yes no", pcmHash="x")
            path.write_text(json.dumps(row))
            self.assertEqual(load(path), {"clip.wav": row})
            for invalid in ([row, row], [dict(row, modelHash="x")], [dict(row, live="no")]):
                path.write_text("\n".join(map(json.dumps, invalid)))
                with self.assertRaises(ValueError):
                    load(path)
            path.write_text("")
            name = next(references("pairs"))[0]
            (path.parent / name).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Recording changed"):
                list(compare("pairs", path.parent, path, path))


if __name__ == "__main__":
    unittest.main()
