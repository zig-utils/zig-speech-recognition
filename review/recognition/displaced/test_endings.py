"""Check sources, true repetitions, caption changes and decoder evidence."""

import unittest

from endings import HERE, SOURCES, compare, turns


def results(cp, prefix=""):
    return turns.table(HERE / f"{prefix}{cp}.csv")


def originals(rows):
    return [r for r in rows if r["group"] not in ("repeat", "change")]


class TestEndings(unittest.TestCase):
    def test_original_audio(self):
        for cp, count, more in (("q8", 18, 63), ("q5", 26, 62)):
            archive = {}
            for stem in ("phrases/", "overlap/", "overlap/lead-", "splits/", "clause_runs/"):
                for r in turns.table(HERE.parent / f"{stem}{cp}.csv"):
                    archive[r["group"], r["id"]] = r
            actual = originals(results(cp))
            self.assertEqual(len(actual), count)
            wider = results(cp, "wider-")
            self.assertEqual(len(wider), more)
            self.assertEqual(len({r["id"] for r in actual + wider}), count + more)
            self.assertEqual(len({r["sha"] for r in actual + wider}), count + more)
            for r in actual + wider:
                ref = archive[r["group"], r["id"]]
                for key in ("sha", "words"):
                    self.assertEqual(r[key], ref[key])
                for k in ("sub", "ins", "del", "failed"):
                    self.assertEqual(r["before_" + k], ref["after_" + k])

    def test_wider_trials(self):
        for cp, words, errors, exact, key in (
            ("q8", 1072, 82, 26, "7021-85628-0012"),
            ("q5", 1055, 103, 23, "5142-33396-0001"),
        ):
            rows = results(cp, "wider-")
            stats = turns.summarize(rows)
            self.assertEqual(stats["words"], words)
            for side in ("before", "after"):
                self.assertEqual(stats[f"{side}_errors"], errors)
                self.assertEqual(stats[f"{side}_exact"], exact)
                self.assertEqual(stats[f"{side}_failed"], 0)
            self.assertFalse(any(int(r["changed"]) or int(r["retimed"]) for r in rows))
            (reviewed,) = [r for r in rows if int(r["reviewed"])]
            self.assertEqual(reviewed["id"], key)
            self.assertEqual(
                int(reviewed["after_context_checks"]) - int(reviewed["before_context_checks"]), 1
            )
            self.assertEqual(int(reviewed["after_context_revisions"]), int(cp == "q8"))
            self.assertEqual(
                int(reviewed["after_warnings"]) - int(reviewed["before_warnings"]), int(cp == "q8")
            )
            self.assertGreater(int(reviewed["after_sub"]) + int(reviewed["after_ins"]), 0)

    def test_controls_match_across_models(self):
        counts = {r["id"]: int(r["words"]) for r in originals(results("q8"))}
        keys = list(SOURCES)
        controls = {}
        for cp in ("q8", "q5"):
            rows = [r for r in results(cp) if r["group"] in ("repeat", "change")]
            self.assertEqual(len(rows), 12)
            self.assertEqual(len({r["sha"] for r in rows}), 12)
            controls[cp] = {r["id"]: (r["group"], int(r["words"]), r["sha"]) for r in rows}
        self.assertEqual(controls["q8"], controls["q5"])
        for i, key in enumerate(keys):
            for tag in range(3):
                group, n, _ = controls["q8"][f"{key}-{tag}"]
                added = key if tag < 2 else keys[(i + 1) % len(keys)]
                self.assertEqual(group, "repeat" if tag < 2 else "change")
                self.assertEqual(n, counts[key] + SOURCES[added][2])

    def test_group_scores(self):
        for cp, orig, repeat in (("q8", (32, 30, 2), 17), ("q5", (49, 45, 4), 18)):
            rows = results(cp)
            for group, expected in (
                ("original", orig),
                ("repeat", (repeat, repeat, 0)),
                ("change", (10, 9, 1)),
            ):
                selected = (
                    originals(rows)
                    if group == "original"
                    else [r for r in rows if r["group"] == group]
                )
                stats = turns.summarize(selected)
                self.assertEqual(
                    tuple(stats[k] for k in ("before_errors", "after_errors", "better")), expected
                )
                self.assertEqual(
                    tuple(stats[k] for k in ("worse", "before_failed", "after_failed")), (0, 0, 0)
                )

    def test_confirmations(self):
        for cp, ids in (
            ("q8", {"4992-41797-0009"}),
            ("q5", {"4507-16021-0041", "7127-75947-0030", "7127-75947-0012"}),
        ):
            rows = results(cp)
            changed = {r["id"] for r in rows if int(r["changed"])}
            self.assertEqual(changed, ids | {"6930-76324-0000", "6930-76324-0000-2"})
            for r in rows:
                revised = r["id"] in changed
                self.assertEqual(
                    int(r["after_context_revisions"]) - int(r["before_context_revisions"]),
                    int(revised),
                )
                self.assertEqual(int(r["retimed"]), int(revised and r["id"] != "7127-75947-0012"))
                if revised:
                    self.assertGreater(int(r["after_warnings"]), 0)
                    for key, delta in (("boundary_checks", 2), ("context_checks", 1)):
                        self.assertEqual(int(r["after_" + key]) - int(r["before_" + key]), delta)
                else:
                    self.assertEqual(r["before_warnings"], r["after_warnings"])

    def test_warning_only_needs_new_disagreement(self):
        clip = ("sample", "Last word.", None, "digest")
        old = {
            "id": clip[0],
            "sha": clip[3],
            "words": 2,
            "output": "Lost word.",
            "failed": 0,
            "warning": 0,
            "boundary_checks": 0,
            "continued_endings": 0,
            "context_checks": 0,
            "context_revisions": 0,
            "duration_ms": 2000,
            "segments": [[0, 2, -0.3, 0]],
        }
        new = dict(
            old,
            warning=1,
            segments=[[0, 2, -0.3, 2]],
            boundary_checks=2,
            context_checks=1,
            context_revisions=1,
            continued_endings=1,
        )
        (row,) = compare("test", [clip], [old], [new])
        self.assertEqual((row["changed"], row["retimed"], row["reviewed"]), (0, 0, 1))
        with self.assertRaises(ValueError):
            list(compare("test", [clip], [dict(old, warning=1, segments=new["segments"])], [new]))

    def test_rejects_unexplained_corrections(self):
        clip = ("example", "Travel safely.", None, "digest")
        old = {
            "id": clip[0],
            "sha": clip[3],
            "words": 2,
            "output": "Travel safely. Safely.",
            "failed": 0,
            "warning": 0,
            "boundary_checks": 0,
            "continued_endings": 0,
            "context_checks": 0,
            "context_revisions": 0,
            "duration_ms": 2000,
            "segments": [[0, 1, -0.2, 0], [1, 2, -0.4, 0]],
        }
        new = dict(
            old,
            output=clip[1],
            warning=1,
            segments=[[0, 2, -0.2, 2]],
            context_checks=1,
            boundary_checks=2,
            context_revisions=1,
            continued_endings=1,
        )
        self.assertEqual(len(list(compare("test", [clip], [old], [new]))), 1)
        for change in (
            {"warning": 0},
            {"context_revisions": 0},
            {"context_revisions": 2},
            {"boundary_checks": 1},
            {"context_checks": 0},
            {"segments": [[0, 2, -0.2, 1]]},
            {"output": "", "failed": 1},
        ):
            with self.assertRaises(ValueError):
                list(compare("test", [clip], [old], [dict(new, **change)]))


if __name__ == "__main__":
    unittest.main()
