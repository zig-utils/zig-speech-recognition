"""Check short trailing captions against repeated readings and genuine replies."""

import array
import hashlib
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clause_runs"))
from runs import recordings, turns

# End of the first utterance in milliseconds, including a short release.
SOURCES = {
    "237-134500-0019": 2320,
    "5105-28241-0009": 6450,
    "4446-2273-0014": 2210,
    "1089-134686-0010": 4290,
    "8463-294825-0005": 7500,
    "4446-2273-0028": 5310,
}
REPLIES = {"7127-75947-0012": (1380, 1650), "4507-16021-0041": (2280, 2750)}


def controls(inputs, out):
    out.mkdir(exist_ok=True, parents=True)
    for key, end in SOURCES.items():
        label, source = inputs[key]
        first = turns.pcm(source)[: 32 * end]
        for speaker, (a, b) in REPLIES.items():
            reply, file = inputs[speaker]
            last = reply.split()[-1]
            raw = turns.pcm(file)[32 * a : 32 * b]
            for gap, db in ((0, 0), (100, 0), (0, 24), (100, 24)):
                samples = array.array("h", raw)
                if sys.byteorder != "little":
                    samples.byteswap()
                gain = 10 ** (-db / 20)
                part = array.array("h", (round(x * gain) for x in samples))
                if sys.byteorder != "little":
                    part.byteswap()
                name = f"{key}-{last.lower()}-{gap}-{db}"
                path = out / (name + ".wav")
                with wave.open(str(path), "wb") as f:
                    f.setparams((1, 2, 16000, 0, "NONE", ""))
                    f.writeframes(first + bytes(32 * gap) + part.tobytes())
                yield (
                    ("soft" if db else "reply"),
                    (name, label + " " + last, path, hashlib.sha256(path.read_bytes()).hexdigest()),
                )


def trials(cp, out, expected):
    selected = {(r["group"], r["id"]) for r in expected}
    sources = {}
    for group, clips in recordings(cp, out).items():
        for c in clips:
            if (group, c[0]) in selected:
                yield group, c
            if c[0] in SOURCES or c[0] in REPLIES:
                sources[c[0]] = (c[1], c[2])
    yield from controls(sources, out / "syllables")


def compare(group, clip, a, b):
    (row,) = turns.compare_openings(group, [clip], [a], [b])
    for side, rec in (("before", a), ("after", b)):
        if rec["failed"]:
            raise ValueError(f"Unexpected rejection for {clip[0]}")
        for field in (
            "boundary_checks",
            "continued_endings",
            "context_checks",
            "context_revisions",
        ):
            row[f"{side}_{field}"] = rec[field]
        row[f"{side}_last"] = int(turns.words(rec["output"])[-1:] == turns.words(clip[1])[-1:])
    revised = b["context_revisions"] - a["context_revisions"]
    if revised:
        # A previously unsuccessful review can now succeed without increasing the search counters.
        if (
            revised != 1
            or b["boundary_checks"] < 2
            or b["context_checks"] < b["context_revisions"]
            or not b["warning"]
            or not any(s[3] & 2 for s in b["segments"])
            or not row["retimed"]
        ):
            raise ValueError(f"Unconfirmed revision for {clip[0]}")
    elif (
        a["segments"] != b["segments"] or a["output"] != b["output"] or a["warning"] != b["warning"]
    ):
        raise ValueError(f"Unexpected change for {clip[0]}")
    return row


def evaluate(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(turns.model.read_bytes()).hexdigest() != turns.HASHES[cp]
    ):
        raise ValueError("Expected two builds and the selected model")
    expected = turns.table(HERE / f"{cp}.csv")
    items = list(trials(cp, out, expected))
    if [(g, c[0], c[3], len(turns.words(c[1]))) for g, c in items] != [
        (r["group"], r["id"], r["sha"], int(r["words"])) for r in expected
    ]:
        raise ValueError("Wrong selection or unexpected input")
    clips = [c for _, c in items]
    old, new = [
        turns.capture(exe, clips, out / f"syllables-{cp}-{side}")
        for exe, side in ((before, "before"), (after, "after"))
    ]
    rows = []
    revised = []
    for (group, clip), a, b in zip(items, old, new, strict=True):
        row = compare(group, clip, a, b)
        rows.append(row)
        if row["reviewed"]:
            turns.aligned(before, clip, a)
            turns.aligned(after, clip, b)
        if row["changed"]:
            revised.append(clip[2])
    if not revised:
        raise ValueError("Missing transcript changes")
    turns.verify_interfaces(after, revised)
    turns.write(rows, out / f"syllables-{cp}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
