"""Verify selection, edit counts and the distinction between recovery and shortening."""

import unittest

from runs import HERE, compare, turns


def results(cp):
    return turns.table(HERE / f"{cp}.csv")


def originals(rows):
    return [r for r in rows if r["group"] not in ("repeated", "interrupted")]


class TestRuns(unittest.TestCase):
    def test_original_audio(self):
        for cp, count in (("q8", 14), ("q5", 11)):
            archive = {}
            for study in ("phrases", "overlap", "splits"):
                for r in turns.table(HERE.parent / study / f"{cp}.csv"):
                    archive[r["group"], r["id"]] = r
            actual = originals(results(cp))
            self.assertEqual(len(actual), count)
            self.assertEqual(len({r["id"] for r in actual}), count)
            for r in actual:
                ref = archive[r["group"], r["id"]]
                for key in ("sha", "words"):
                    self.assertEqual(r[key], ref[key])
                for k in ("sub", "ins", "del", "failed"):
                    self.assertEqual(r["before_" + k], ref["after_" + k])

    def test_repetition_controls(self):
        first, second = [
            [r for r in results(cp) if r["group"] in ("repeated", "interrupted")]
            for cp in ("q8", "q5")
        ]
        self.assertEqual(len(first), 40)
        self.assertEqual(len({r["sha"] for r in first}), 40)
        self.assertEqual(len({r["id"].split("-")[0] for r in first}), 10)
        for a, b in zip(first, second, strict=True):
            for k in ("id", "sha", "group", "words"):
                self.assertEqual(a[k], b[k])
        counts = {r["id"]: int(r["words"]) for r in first}
        keys = [key[:-2] for key in counts if key.endswith("-3")]
        self.assertEqual(len(keys), 10)
        for i, key in enumerate(keys):
            size = counts[f"{key}-3"] // 3
            self.assertIn(size, range(3, 7))
            self.assertEqual(counts[f"{key}-3"], 3 * size)
            self.assertEqual(counts[f"{key}-4"], 4 * size)
            self.assertEqual(counts[f"{key}-4-0"], 3 * size)
            other = keys[(i + 1) % len(keys)]
            self.assertEqual(counts[f"{key}-4-1"], 3 * size + counts[f"{other}-3"] // 3)

    def test_group_scores_and_untouched_controls(self):
        for cp, orig, repeats, interruptions in (
            ("q8", (44, 36), (98, 54), (16, 16)),
            ("q5", (27, 25), (76, 32), (15, 15)),
        ):
            rows = results(cp)
            for group, errors in (
                ("original", orig),
                ("repeated", repeats),
                ("interrupted", interruptions),
            ):
                selected = (
                    originals(rows)
                    if group == "original"
                    else [r for r in rows if r["group"] == group]
                )
                stats = turns.summarize(selected)
                self.assertEqual((stats["before_errors"], stats["after_errors"]), errors)
                if group == "interrupted":
                    self.assertEqual((stats["after_exact"], stats["clips"]), (15, 20))
            for r in rows:
                if r["changed"] == "0":
                    self.assertEqual((r["reviewed"], r["retimed"]), ("0", "0"))
                    for key in ("samples", "warnings", "context_checks", "context_revisions"):
                        self.assertEqual(r["before_" + key], r["after_" + key])

    def test_which_transcripts_changed(self):
        for cp, key, removed in (("q8", "4992-41797-0010", 8), ("q5", "8455-210777-0063", 2)):
            rows = results(cp)
            stats = turns.summarize(rows)
            self.assertEqual((stats["better"], stats["worse"]), (3, 0))
            self.assertEqual((stats["before_failed"], stats["after_failed"]), (2, 0))
            self.assertEqual(stats["shared_before"] - stats["shared_after"], removed)
            changed = {r["id"]: r for r in rows if int(r["changed"])}
            self.assertEqual(set(changed), {key, "8463-294828-0025-4", "5105-28240-0020-4"})
            for r in changed.values():
                self.assertGreater(int(r["after_warnings"]), 0)
                if r["id"] == key:
                    self.assertEqual(int(r["before_failed"]), 0)
                    self.assertEqual(
                        int(r["after_context_revisions"]) - int(r["before_context_revisions"]), 1
                    )
                    self.assertEqual(
                        int(r["after_context_checks"]) - int(r["before_context_checks"]), 1
                    )
                else:
                    self.assertEqual(r["group"], "repeated")
                    self.assertEqual(int(r["before_failed"]), 1)
                    self.assertEqual(int(r["recoveries"]), 1)
                    self.assertGreaterEqual(int(r["quality_checks"]), 4)
                    self.assertEqual(sum(int(r["after_" + k]) for k in ("ins", "del", "sub")), 0)

    def test_recovery_requires_evidence_on_every_caption(self):
        clip = ("sample", "Come this way. " * 3, None, "digest")
        old = {"id": "sample", "sha": "digest", "words": 9, "output": "", "failed": 1}
        new = dict(
            old,
            output=clip[1],
            failed=0,
            warning=1,
            quality_checks=3,
            confirmed_recoveries=1,
            duration_ms=3000,
            segments=[[i, i + 1, -0.3, 16] for i in range(3)],
        )
        self.assertEqual(len(list(compare("repeated", [clip], [old], [new]))), 1)
        for changes in (
            {"quality_checks": 2},
            {"warning": 0},
            {"confirmed_recoveries": 0},
            {"segments": new["segments"][:2] + [[2, 3, -0.2, 2]]},
        ):
            with self.assertRaises(ValueError):
                list(compare("repeated", [clip], [old], [dict(new, **changes)]))


if __name__ == "__main__":
    unittest.main()
