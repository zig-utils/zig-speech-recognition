"""Recheck the paired synthetic tables without a model or system voices."""

import csv
from pathlib import Path
import unittest

from bindings import MODEL, collect, summarize
from pairs import plans
from sweep import compare, edit, words
from score import totals

here = Path(__file__).resolve().parent


def read(name):
    with (here / name).open() as source:
        return list(csv.DictReader(source))


class RepeatedCommands(unittest.TestCase):
    def test_pairs(self):
        data = read("pairs.csv")
        self.assertEqual(len(data), 120)
        self.assertEqual(len({r["pcmHash"] for r in data}), len(data))
        for row, expected in zip(data, plans(), strict=True):
            self.assertEqual(
                tuple(row[k] for k in ("sample", "voice", "word", "reference")), expected
            )
            self.assertRegex(row["pcmHash"], r"^[0-9a-f]{64}$")
            for side in ("before", "after"):
                cost = edit(words(row["reference"]), words(row[side + "_text"]))[0]
                self.assertEqual(cost, int(row[side + "_edits"]))
                self.assertIn(row[side + "_warned"], ("0", "1"))
            self.assertLessEqual(int(row["after_edits"]), int(row["before_edits"]))
            if row["before_text"] != row["after_text"]:
                self.assertEqual(row["after_warned"], "1")

    def test_group_results(self):
        groups = {
            "development": (40, 32, 36, 33, 17),
            "additional": (24, 16, 16, 21, 21),
            "challenge": (24, 20, 20, 16, 16),
            "reserved": (32, 15, 16, 58, 55),
        }
        pairs = read("pairs.csv")
        self.assertEqual(
            sum(row["after_warned"] == "0" and int(row["after_edits"]) > 0 for row in pairs), 1
        )
        for group, expected in groups.items():
            subset = [row for row in pairs if row["sample"] == group]
            before = [int(row["before_edits"]) for row in subset]
            after = [int(row["after_edits"]) for row in subset]
            self.assertEqual(
                (len(subset), before.count(0), after.count(0), sum(before), sum(after)), expected
            )

    def test_workload(self):
        pairs = read("pairs.csv")
        for key, expected in [
            ("decoded_samples", [10840139, 11130322]),
            ("retry_count", [72, 119]),
        ]:
            totals = []
            for side in ("before", "after"):
                counts = [int(r[side + "_" + key]) for r in pairs]
                self.assertGreaterEqual(min(counts), 0)
                totals.append(sum(counts))
            self.assertEqual(totals, expected)

    def test_bindings(self):
        pairs = read("pairs.csv")
        before = read("bindings-before.csv")
        after = read("bindings.csv")
        differences = []
        for side, rows, exact, errors in [("before", before, 83, 125), ("after", after, 88, 106)]:
            recomputed = collect(pairs, (dict(item, modelHash=MODEL) for item in rows))
            for item, stored in zip(recomputed, rows, strict=True):
                self.assertEqual({k: str(v) for k, v in item.items()}, stored)
            counts = summarize(pairs, rows, side)
            self.assertEqual((counts["offline_exact"], counts["offline_edits"]), (exact, errors))
            self.assertEqual((counts["live_exact"], counts["live_edits"]), (79, 111))
            self.assertEqual(counts["cli_diff"], 5)
            differences.append(
                {
                    row["name"]
                    for row, pair in zip(rows, pairs, strict=True)
                    if words(row["offline"]) != words(pair[side + "_text"])
                }
            )
        self.assertEqual(differences[0], differences[1])
        for old, new in zip(before, after, strict=True):
            self.assertEqual(words(old["live"]), words(new["live"]))
            self.assertLessEqual(int(new["offline_edits"]), int(old["offline_edits"]))

    def test_binding_identity(self):
        pair = read("pairs.csv")[0]
        item = dict(
            name=pair["voice"] + pair["word"] + ".wav",
            modelHash=MODEL,
            pcmHash=pair["pcmHash"],
            live="",
            offline=pair["reference"],
        )
        self.assertEqual(next(collect([pair], [item]))["offline_edits"], 0)
        for bad in ([], [item, item], [dict(item, modelHash="")], [dict(item, pcmHash="")]):
            with self.assertRaises(ValueError):
                list(collect([pair], bad))

    def test_similar_word_controls(self):
        data = {(r["voice"], r["word"]): r for r in read("pairs.csv")}
        for voice, word in [
            ("Daniel", "Stop"),
            ("Karen", "Right"),
            ("Eddy (English (US))", "Stock"),
            ("Aman", "Right"),
        ]:
            row = data[voice, word]
            self.assertEqual(row["after_edits"], "0")
            self.assertEqual(row["before_edits"], "4" if voice in ("Daniel", "Karen") else "0")

    def test_rhythm(self):
        rows = read("rhythm.csv")
        counts = compare(rows)
        self.assertEqual(len({r["pcmHash"] for r in rows}), 144)
        self.assertEqual(counts["ordinary_exact"], 42)
        self.assertEqual(counts["stress_exact"], 180)
        self.assertEqual((counts["before"], counts["after"]), (103, 62))
        self.assertEqual(counts["better"], 12)
        self.assertEqual(counts["warned_correct"], 186)
        self.assertEqual(counts["unwarned"], 0)
        self.assertEqual(counts["worse"], 0)

    def test_sweep_rejects_missing_different_and_misscored_trials(self):
        rows = read("rhythm.csv")
        with self.assertRaises(ValueError):
            compare(rows[:-1])
        index = next(i for i, row in enumerate(rows) if row["cap"] == "1")
        for changes in [
            dict(pcmHash="0" * 64),
            dict(voice="another voice"),
            dict(group="ordinary"),
            dict(edits="100"),
            dict(lowConfidence="-1"),
            dict(beam="2"),
            dict(expandedBeam="2"),
            dict(beam="-1"),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                altered = rows.copy()
                altered[index] = dict(rows[index], **changes)
                compare(altered)

    def test_openings(self):
        for name, size in (("cases", 270), ("transfer", 54)):
            prior = read("../openings/" + name + ".csv")
            new = read(name + ".csv")
            self.assertEqual(len(new), size)
            for old, row in zip(prior, new, strict=True):
                for key in ("name", "voice", "word", "count", "kind", "text", "sha"):
                    self.assertEqual(old[key], row[key])
                for key in ("edits", "sub", "delete", "insert", "failed", "text", "warned"):
                    self.assertEqual(old["final_" + key], row["base_" + key])
                self.assertEqual(row["final_failed"], "0")
                self.assertIn(row["final_warned"], ("0", "1"))
                self.assertEqual(
                    edit(words(row["text"]), words(row["final_text"])),
                    tuple(int(row["final_" + k]) for k in ("edits", "sub", "delete", "insert")),
                )
                self.assertLessEqual(int(row["final_edits"]), int(row["base_edits"]))
            expected = (152, 319, 0, 9) if name == "cases" else (36, 41, 0, 1)
            self.assertEqual(totals(new, "final"), expected)
            self.assertLessEqual(totals(new, "final")[3], totals(new, "base")[3])


if __name__ == "__main__":
    unittest.main()
