"""Audit results without the model or audio."""

from pathlib import Path
import unittest

from alerts import summary, validate
from compare_search import table

ROOT = Path(__file__).resolve().parent


class AlertTests(unittest.TestCase):
    def test_reject_unrelated_changes(self):
        before = dict(
            id="demo",
            failed=0,
            output="The next stop.",
            decoded=32000,
            warning=0,
            segments=[[0, 1, -0.3, 0], [1, 2, -0.2, 0]],
        )
        after = dict(before, warning=1, segments=[[0, 1, -0.3, 128], [1, 2, -0.2, 0]])
        self.assertEqual(validate(before, after), 1)
        self.assertEqual(
            validate(before, dict(after, segments=[[0, 1, -0.3, 128], [1, 2, -0.2, 128]])), 2
        )
        self.assertEqual(validate(dict(before, warning=1), after), 1)
        for change in (
            dict(decoded=0),
            dict(failed=1),
            dict(output="the next stop"),
            dict(warning=2),
            dict(warning=0),
            dict(segments=after["segments"][:1]),
            dict(segments=[[0, 1, -0.3, 130], [1, 2, -0.2, 0]]),
            dict(segments=[[0, 1, -0.4, 128], [1, 2, -0.2, 0]]),
            dict(segments=[[0, 0.9, -0.3, 128], [1, 2, -0.2, 0]]),
        ):
            with self.assertRaises(ValueError):
                validate(before, dict(after, **change))

    def audit(self, cp, db):
        rows = [r for r in table(ROOT / f"{cp}.csv") if int(r["attenuation_db"]) == db]
        source = ROOT.parent / ("faint" if db else "selection") / f"{cp}.csv"
        previous = [r for r in table(source) if int(r.get("attenuation_db", 0)) == db]
        self.assertEqual(len(rows), len({r["sha"] for r in rows}))
        for r, old in zip(rows, previous, strict=True):
            for k in ("group", "id", "words", "sha"):
                self.assertEqual(r[k], old[k])
            self.assertEqual(old["after_failed"], "0")
            for k, c in (("sub", "sub"), ("delete", "del"), ("insert", "ins")):
                self.assertEqual(r[k], old["after_" + c])
            self.assertEqual(r["before_warned"], old["after_warned" if db else "warned"])
            count = int(r["lexical_segments"])
            self.assertTrue(0 <= count <= int(r["segments"]))
            self.assertTrue(0 <= int(r["after_warned"]) - int(r["before_warned"]) <= count)
            self.assertFalse(count and not int(r["after_warned"]))
            self.assertIn(r["mean_alert"], ("0", "1"))
        return rows

    def test_ordinary(self):
        rows = self.audit("q8", 0)
        self.assertEqual(
            summary(rows),
            dict(
                clips=873,
                words=18800,
                incorrect=511,
                edits=1295,
                before=(41, 6, 142),
                mean=(207, 43, 646),
                after=(222, 29, 719),
            ),
        )
        reserved = [r for r in rows if r["group"] not in ("read", "tune")]
        self.assertEqual(
            summary(reserved),
            dict(
                clips=640,
                words=13953,
                incorrect=368,
                edits=950,
                before=(30, 4, 113),
                mean=(145, 31, 465),
                after=(157, 23, 524),
            ),
        )

    def test_attenuated(self):
        self.assertEqual(len(table(ROOT / "q8.csv")), 1113)
        self.assertEqual(len(table(ROOT / "q5.csv")), 80)
        rows = self.audit("q8", 50)
        self.assertEqual(
            summary(rows),
            dict(
                clips=240,
                words=5233,
                incorrect=160,
                edits=474,
                before=(22, 3, 72),
                mean=(81, 18, 283),
                after=(78, 6, 298),
            ),
        )
        empty = [r for r in rows if r["segments"] == "0"]
        self.assertEqual(len(empty), 1)
        self.assertEqual(empty[0]["delete"], empty[0]["words"])
        self.assertEqual(
            summary(self.audit("q5", 50)),
            dict(
                clips=80,
                words=1914,
                incorrect=61,
                edits=206,
                before=(8, 0, 30),
                mean=(34, 2, 140),
                after=(36, 1, 148),
            ),
        )


if __name__ == "__main__":
    unittest.main()
