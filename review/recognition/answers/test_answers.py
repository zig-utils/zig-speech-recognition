"""Offline checks for the original reply controls and the additional speakers."""

import io
import tarfile
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from answers import (
    EXTRA,
    FIRST,
    HERE,
    REPLIES,
    SOURCES,
    archive_inputs,
    compare,
    selected_files,
    turns,
)
from scheduler import originals


def results(cp):
    return turns.table(HERE / f"{cp}.csv")


class TestArchive(unittest.TestCase):
    def test_selected_members_only(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for kind in ("zip", "tar.gz"):
                archive = folder / f"audio.{kind}"
                if kind == "zip":
                    with zipfile.ZipFile(archive, "w") as z:
                        z.writestr("test/speaker/one.flac", b"clip")
                        z.writestr("unused.flac", b"")
                else:
                    with tarfile.open(archive, "w:gz") as tar:
                        info = tarfile.TarInfo("test/speaker/one.flac")
                        info.size = 4
                        tar.addfile(info, io.BytesIO(b"clip"))
                        tar.addfile(tarfile.TarInfo("unused.flac"))
                self.assertEqual(
                    list(selected_files(archive, {"one.flac"})), [("one.flac", b"clip")]
                )
                with self.assertRaisesRegex(ValueError, "member size"):
                    list(selected_files(archive, {"unused.flac"}))
                self.assertEqual(list(folder.glob("*.flac")), [])

    def test_detector_requires_a_complete_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "test.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("test/notes.txt", b"ignore")
                z.writestr("test/one.flac", b"recording")
            clips = originals(archive)
            self.assertEqual(next(clips), b"recording")
            with self.assertRaisesRegex(ValueError, "complete"):
                next(clips)
            with zipfile.ZipFile(archive, "a") as z:
                z.writestr("other/one.flac", b"again")
            with self.assertRaisesRegex(ValueError, "Duplicate source"):
                list(originals(archive))
        # A matching count alone must not pass the corpus check.
        with (
            patch(
                "scheduler.selected_files",
                return_value=[(f"{i}.flac", b"incorrect") for i in range(2620)],
            ),
            self.assertRaisesRegex(ValueError, "complete"),
        ):
            list(originals(archive))

    def test_reject_incomplete_duplicate_or_relabeled_input(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            archive = folder / "sample.zip"
            key = next(iter(SOURCES))
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(f"first/{key}.flac", b"one")
            with self.assertRaisesRegex(ValueError, "Missing"):
                archive_inputs("q5", archive, folder)
            with zipfile.ZipFile(archive, "a") as z:
                z.writestr(f"second/{key}.flac", b"two")
            with self.assertRaisesRegex(ValueError, "Repeated"):
                archive_inputs("q5", archive, folder)
            keys = set(SOURCES) | set(REPLIES) | {item[0] for item in EXTRA}
            with zipfile.ZipFile(archive, "w") as z:
                for k in keys:
                    z.writestr(k + ".flac", b"fake")
                for chapter in {k.rsplit("-", 1)[0] for k in keys}:
                    z.writestr(
                        chapter + ".trans.txt",
                        "".join(f"{k} OTHER\n" for k in keys if k.startswith(chapter + "-")),
                    )
            with patch("answers.real.write_clip") as write:
                with self.assertRaisesRegex(ValueError, "reference text"):
                    archive_inputs("q5", archive, folder)
                write.assert_not_called()


class TestAnswers(unittest.TestCase):
    def test_original_controls_match_prior_build(self):
        for cp in ("q8", "q5"):
            earlier = {
                r["id"]: r
                for r in turns.table(HERE.parent / "syllables" / f"{cp}.csv")
                if r["group"] in ("soft", "reply")
            }
            controls = [r for r in results(cp) if r["group"] != "additional"]
            self.assertEqual(len(controls), 48)
            self.assertEqual(set(earlier), {r["id"] for r in controls})
            for row in controls:
                prior = earlier[row["id"]]
                for key in ("group", "sha", "words"):
                    self.assertEqual(row[key], prior[key])
                for key in ("sub", "del", "ins", "last", "warnings", "failed", "samples"):
                    self.assertEqual(row["before_" + key], prior["after_" + key])
                if row["group"] == "reply":
                    self.assertEqual(row["reviewed"], "0")

    def test_audio_and_labels(self):
        def inputs(cp):
            return [(r["group"], r["id"], r["sha"], r["words"]) for r in results(cp)]

        rows = inputs("q8")
        self.assertEqual(rows, inputs("q5"))
        self.assertEqual(len(rows), 78)
        self.assertEqual(len({r[2] for r in rows}), len(rows))
        counts = Counter(key.split("-")[3] for group, key, _, _ in rows if group == "additional")
        self.assertEqual(
            counts, {"emil": 4, "again": 4, "fine": 6, "indeed": 6, "oh": 4, "venice": 6}
        )
        for group, key, _, _ in rows:
            if group == "additional":
                self.assertIn(key.rsplit("-", 2)[-2:], (["100", "24"], ["100", "36"]))

    def test_scores(self):
        for cp, expected in (
            (
                "q8",
                [(30, 30, 3, 3, 11, 11, 0), (45, 43, 1, 3, 3, 6, 2), (40, 28, 1, 13, 2, 21, 12)],
            ),
            (
                "q5",
                [(24, 24, 7, 7, 14, 14, 0), (39, 36, 2, 5, 5, 8, 3), (29, 11, 1, 19, 1, 19, 18)],
            ),
        ):
            for group, scores in zip(("reply", "soft", "additional"), expected, strict=True):
                rows = [r for r in results(cp) if r["group"] == group]
                sums = turns.summarize(rows)
                self.assertEqual(
                    (
                        sums["before_errors"],
                        sums["after_errors"],
                        sums["before_exact"],
                        sums["after_exact"],
                        sum(int(r["before_last"]) for r in rows),
                        sum(int(r["after_last"]) for r in rows),
                        sums["better"],
                    ),
                    scores,
                )
                for key in ("worse", "before_failed", "after_failed"):
                    self.assertEqual(sums[key], 0)

    def test_only_a_correct_answer_may_be_new(self):
        for cp, expected in (("q8", 22), ("q5", 21)):
            rows = results(cp)
            self.assertEqual(sum(int(r["changed"]) for r in rows), expected)
            self.assertEqual(sum(int(r["reviewed"]) for r in rows), 26)
            for r in rows:
                added = int(r["changed"])
                self.assertEqual(int(r["after_last"]) - int(r["before_last"]), added)
                self.assertEqual(int(r["after_warnings"]) - int(r["before_warnings"]), added)
                self.assertEqual(int(r["retimed"]), added)
                self.assertEqual(
                    int(r["after_samples"]) > int(r["before_samples"]), bool(int(r["reviewed"]))
                )
                if "-emil-" in r["id"]:
                    self.assertEqual((r["reviewed"], r["after_last"]), ("1", "0"))

    def test_pause_selection_and_previous_results(self):
        trials = {}
        for cp in ("q8", "q5"):
            rows = turns.table(HERE / f"pauses-{cp}.csv")
            trials[cp] = [(r["group"], r["id"], r["sha"], r["words"]) for r in rows]
            self.assertEqual(len(rows), 30)
            self.assertEqual(len({r["sha"] for r in rows}), 30)
            prior = {r["id"]: r for r in results(cp) if "-venice-" in r["id"]}
            original = {r["id"]: r for r in rows if r["group"] == "original"}
            self.assertEqual(original.keys(), prior.keys())
            for key, old in prior.items():
                row = original[key]
                for field in ("sha", "words"):
                    self.assertEqual(row[field], old[field])
                for field in (
                    "sub",
                    "del",
                    "ins",
                    "failed",
                    "samples",
                    "warnings",
                    "first",
                    "last",
                ):
                    self.assertEqual(row["before_" + field], old["after_" + field])
            self.assertEqual(
                {r["id"] for r in rows if r["group"] == "pause"},
                {
                    f"{key}-{word}-{gap}-30"
                    for key in FIRST
                    for word in ("direction", "fine", "indeed", "venice")
                    for gap in (200, 280)
                },
            )
        self.assertEqual(trials["q8"], trials["q5"])

    def test_pause_recoveries(self):
        for cp, expected in (("q5", (28, 13, 4, 19, 4, 19, 15)), ("q8", (37, 28, 3, 12, 5, 20, 9))):
            rows = turns.table(HERE / f"pauses-{cp}.csv")
            totals = turns.summarize(rows)
            self.assertEqual(
                (
                    totals["before_errors"],
                    totals["after_errors"],
                    totals["before_exact"],
                    totals["after_exact"],
                    sum(int(r["before_last"]) for r in rows),
                    sum(int(r["after_last"]) for r in rows),
                    totals["better"],
                ),
                expected,
            )
            for key in ("worse", "before_failed", "after_failed"):
                self.assertEqual(totals[key], 0)
            self.assertEqual(sum(int(r["reviewed"]) for r in rows), 17)
            for row in rows:
                changed = int(row["changed"])
                self.assertEqual(row["before_first"], row["after_first"])
                self.assertEqual(int(row["after_last"]) - int(row["before_last"]), changed)
                self.assertEqual(int(row["after_warnings"]) - int(row["before_warnings"]), changed)
                self.assertEqual(int(row["retimed"]), changed)
                self.assertEqual(
                    int(row["after_samples"]) > int(row["before_samples"]),
                    bool(int(row["reviewed"])),
                )

    def test_reject_unverified_extension(self):
        clip = ("example", "First words. Fine.", None, "digest")
        old = {
            "id": clip[0],
            "sha": clip[3],
            "output": "First words.",
            "words": 3,
            "decoded": 16000,
            "warning": 0,
            "failed": 0,
            "duration_ms": 1600,
            "active_frames": 51,
            "segments": [[0.0, 1.0, -0.3, 0]],
        }
        new = dict(
            old,
            output=clip[1],
            decoded=25600,
            warning=1,
            segments=old["segments"] + [[1.0, 1.6, -0.4, 1]],
        )
        self.assertEqual(compare("soft", clip, old, new)["after_last"], 1)
        for delta in (
            {"active_frames": 55},
            {"decoded": 16000},
            {"warning": 0},
            {"output": "Other words. Fine."},
            {"output": "First words. So fine."},
            {"failed": 1},
            {"segments": old["segments"] + [[0.9, 1.6, -0.4, 1]]},
            {"segments": old["segments"] + [[1.0, 1.7, -0.4, 1]]},
            {"segments": old["segments"] + [[1.0, 1.6, -0.4, 2]]},
            {"segments": [[0, 0.9, -0.3, 0], new["segments"][-1]]},
        ):
            with self.assertRaises(ValueError):
                compare("soft", clip, old, dict(new, **delta))


if __name__ == "__main__":
    unittest.main()
