"""Replay short endings, repeated clauses, and the complete set of reply controls."""

import array
import hashlib
import os
import subprocess
import sys
import wave
from pathlib import Path

sys.path.insert(0, "review/recognition/phrases")
from phrases import (
    CONTROLS,
    HASHES,
    aligned,
    capture,
    corpus,
    model,
    paired,
    summarize,
    table,
    words,
    write,
)

# The phrases runner adds its earlier studies to the import path.
# isort: split
from challenges import bounds
from clauses import compare as compare_clauses
from replies import pcm
from thanks import count_thanks

HERE = Path(__file__).resolve().parent


def compare(group, clips, old, new):
    rows = compare_clauses(group, clips, old, new)
    for row, clip, a, b in zip(rows, clips, old, new, strict=True):
        for key in ("source", "rate_pct", "gap_ms", "attenuation_db", "copies"):
            row.pop(key, None)
        row["reference_thanks"] = count_thanks(clip[1])
        row["before_thanks"] = count_thanks(a["output"])
        row["after_thanks"] = count_thanks(b["output"])
        yield row


def soft_words(groups, out):
    """Prepend a quiet word from each repeated pair to one recorded sentence."""
    (source,) = [c for items in groups.values() for c in items if c[0] == "6829-68769-0041"]
    sentence = pcm(source[2])
    start, end = bounds(sentence)
    out.mkdir(exist_ok=True, parents=True)
    for key, label, path, _ in groups["pairs"]:
        first, second = label.split()
        if first != second:
            continue
        raw = pcm(path)
        # The pair renderer uses the identical word twice around a 100 ms gap.
        half = (len(raw) - 3200) // 2
        if half <= 0 or half % 2 or raw != raw[:half] + bytes(3200) + raw[:half]:
            raise ValueError("Expected identical PCM on both sides of a pause")
        samples = array.array("h", raw[:half])
        if sys.byteorder != "little":
            samples.byteswap()
        for db in (36, 42, 48):
            gain = 10 ** (-db / 20)
            quiet = array.array("h", (round(v * gain) for v in samples))
            if sys.byteorder != "little":
                quiet.byteswap()
            name = f"{key}-{db}"
            file = out / f"{name}.wav"
            with wave.open(str(file), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(quiet.tobytes() + bytes(3200) + sentence[start * 2 : end * 2])
            yield name, first + " " + source[1], file, hashlib.sha256(file.read_bytes()).hexdigest()


def compare_openings(group, clips, old, new):
    for row, clip, a, b in zip(paired(group, clips, old, new), clips, old, new, strict=True):
        row["sha"] = clip[3]
        for side, record in (("before", a), ("after", b)):
            row[side + "_warnings"] = record.get("warning", 0)
            row[side + "_samples"] = record.get("decoded", 0)
            row[side + "_first"] = int(words(record["output"])[:1] == words(clip[1])[:1])
        row["retimed"] = int(
            [s[:2] for s in a.get("segments", [])] != [s[:2] for s in b.get("segments", [])]
        )
        row["reviewed"] = int(any(a.get(k) != b.get(k) for k in (a.keys() | b.keys()) - {"time"}))
        yield row


def verify_interfaces(exe, paths):
    # Each stage needs its own native library as well as its own CLI.
    env = {**os.environ, "ASR": str(exe.resolve()), "ASR_PARITY_NORMALIZE": "0"}
    for key in ("ASR_PARITY_NAMES", "ASR_PARITY_PROMPT"):
        env.pop(key, None)
    subprocess.run(
        ["bun", "tests/recognition-parity.ts", model.resolve(), *(p.resolve() for p in paths)],
        cwd=exe.resolve().parents[2],
        check=True,
        env=env,
    )


def evaluate(stage, cp, before, after, out):
    if stage not in ("endings", "openings"):
        raise ValueError("Choose endings or openings")
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    if before.resolve() == after.resolve():
        raise ValueError("Expected separate builds")
    groups = corpus(cp, out)
    if stage == "openings":
        groups["soft"] = list(soft_words(groups, out / "soft"))
    filename = f"lead-{cp}.csv" if stage == "openings" else f"{cp}.csv"
    method = compare_openings if stage == "openings" else compare
    expected = table(HERE / filename)
    selected = {(r["group"], r["id"], r["sha"]) for r in expected}
    rows = []
    changed = []
    for group, items in groups.items():
        clips = [c for c in items if (group, c[0], c[3]) in selected]
        if not clips:
            continue
        old, new = [
            capture(exe, clips, out / f"{stage}-{side}-{cp}-{group}")
            for side, exe in (("before", before), ("after", after))
        ]
        batch = list(method(group, clips, old, new))
        print(group, summarize(batch), flush=True)
        rows.extend(batch)
        for row, clip, a, b in zip(batch, clips, old, new, strict=True):
            if row["changed"] or row["retimed"] or (stage == "openings" and row["reviewed"]):
                aligned(before, clip, a)
                aligned(after, clip, b)
                changed.append(clip[2])
    if len(rows) != len(expected) or len(rows) != len(selected):
        raise ValueError("Missing or duplicate measurements")
    if changed:
        verify_interfaces(after, changed)
    write(rows, out / filename)
    for controls in (False, True):
        subset = [r for r in rows if (r["group"] in (*CONTROLS, "soft")) == controls]
        print(cp, "controls" if controls else "recordings", summarize(subset))


if __name__ == "__main__":
    evaluate(sys.argv[1], sys.argv[2], *map(Path, sys.argv[3:]))
