"""Replay potential duplicates on either side of an early caption boundary."""

import hashlib
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "clause_runs"))
from runs import recordings, turns

# The last phrase starts and ends in milliseconds on the original recording.
# Its label comes from the final N reference words.
SOURCES = {
    "4992-41797-0009": (11150, 12750, 3),
    "6930-76324-0000": (1900, 2750, 1),
    "4507-16021-0041": (2280, 2750, 1),
    "7127-75947-0012": (1380, 1650, 1),
}


def controls(inputs, out):
    out.mkdir(exist_ok=True, parents=True)
    raw = {key: turns.pcm(path) for key, (_, path) in inputs.items()}
    keys = list(SOURCES)
    for idx, (key, (start, end, count)) in enumerate(SOURCES.items()):
        label, _ = inputs[key]
        text = " ".join(label.split()[-count:])
        other = keys[(idx + 1) % len(keys)]
        first = raw[key][: 32 * end]
        last = raw[key][32 * start : 32 * end]
        a, b, k = SOURCES[other]
        change = raw[other][a * 32 : b * 32]
        reply = " ".join(inputs[other][0].split()[-k:])
        for tag, pause, part, words in [
            (0, 0, last, text),
            (1, 180, last, text),
            (2, 80, change, reply),
        ]:
            name = f"{key}-{tag}"
            path = out / (name + ".wav")
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, 16000, 0, "NONE", ""))
                output.writeframes(first + bytes(32 * pause) + part)
            yield (
                ("repeat" if tag < 2 else "change"),
                (name, label + " " + words, path, hashlib.sha256(path.read_bytes()).hexdigest()),
            )


def trials(cp, out, expected):
    selected = {(r["group"], r["id"]) for r in expected}
    sources = {}
    for group, clips in recordings(cp, out).items():
        for c in clips:
            if (group, c[0]) in selected:
                yield group, c
            if c[0] in SOURCES:
                sources[c[0]] = (c[1], c[2])
    if any(group in ("repeat", "change") for group, _ in selected):
        yield from controls(sources, out / "displaced")


def compare(group, clips, old, new):
    rows = turns.compare_openings(group, clips, old, new)
    for row, a, b in zip(rows, old, new, strict=True):
        if a["failed"] or b["failed"]:
            raise ValueError(f"Unexpected rejection for {a['id']}")
        for side, rec in (("before", a), ("after", b)):
            for field in (
                "boundary_checks",
                "continued_endings",
                "context_checks",
                "context_revisions",
            ):
                row[f"{side}_{field}"] = rec[field]
        added = b["context_revisions"] - a["context_revisions"]
        if added:
            # A later retry may already have found the same words and times.
            # In that case the revision must identify a new disagreement.
            marked = b["warning"] > a["warning"] and any(
                not (left[3] & 2) and right[3] & 2
                for left, right in zip(a["segments"], b["segments"], strict=False)
            )
            if (
                added != 1
                or b["boundary_checks"] < a["boundary_checks"] + 2
                or b["context_checks"] <= a["context_checks"]
                or not b["warning"]
                or not (row["retimed"] or row["changed"] or marked)
                or not any(s[3] & 2 for s in b["segments"])
            ):
                raise ValueError(f"Missing evidence of a revision for {a['id']}")
        elif (
            a["output"] != b["output"]
            or a["segments"] != b["segments"]
            or a["warning"] != b["warning"]
        ):
            raise ValueError(f"Unexpected caption change for {a['id']}")
        yield row


def evaluate(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(turns.model.read_bytes()).hexdigest() != turns.HASHES[cp]
    ):
        raise ValueError("Expected separate builds and the selected checkpoint")
    for prefix in ("", "wider-"):
        name = prefix + cp
        expected = turns.table(HERE / f"{name}.csv")
        replay(cp, before, after, out, name, expected)


def replay(cp, before, after, out, name, expected):
    items = list(trials(cp, out, expected))
    if [(g, c[0], c[3], len(turns.words(c[1]))) for g, c in items] != [
        (r["group"], r["id"], r["sha"], int(r["words"])) for r in expected
    ]:
        raise ValueError("Unexpected inputs")
    clips = [c for _, c in items]
    old, new = [
        turns.capture(exe, clips, out / f"endings-{name}-{side}")
        for exe, side in ((before, "before"), (after, "after"))
    ]
    rows = []
    revised = []
    for (group, clip), a, b in zip(items, old, new, strict=True):
        (row,) = compare(group, [clip], [a], [b])
        rows.append(row)
        if row["reviewed"]:
            turns.aligned(before, clip, a)
            turns.aligned(after, clip, b)
        if row["after_context_revisions"] > row["before_context_revisions"]:
            revised.append(clip[2])
    if name == cp and not revised:
        raise ValueError("Missing corrections")
    if revised:
        turns.verify_interfaces(after, revised)
    turns.write(rows, out / f"endings-{name}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
