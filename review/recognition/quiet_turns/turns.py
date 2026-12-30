"""Compare a quiet first turn with a louder second sentence on identical PCM."""

import array
import hashlib
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "overlap"))
from overlap import (
    CONTROLS,
    HASHES,
    aligned,
    bounds,
    capture,
    compare_openings,
    corpus,
    model,
    pcm,
    soft_words,
    summarize,
    table,
    verify_interfaces,
    words,
    write,
)

# The earlier replay sets up the import path for challenges and pairs.
# isort: split
from challenges import SOURCES

HERE = Path(__file__).resolve().parent


def trimmed(path):
    data = pcm(path)
    lo, hi = bounds(data)
    return data[lo * 2 : hi * 2]


def commands(groups, out):
    """Additional commands rendered after choosing the turn detector."""
    from pairs import VOICES, render

    out.mkdir(exist_ok=True, parents=True)
    source = "5142-36586-0002"
    (tail,) = [c for items in groups.values() for c in items if c[0] == source]
    second = trimmed(tail[2])
    for i, voice in enumerate(VOICES, 1):
        for j, word in enumerate(("Blue", "Home", "Next", "Call", "Stop", "North"), 1):
            name = f"{i}-{j}-46"
            target = out / (name + ".wav")
            first = render(voice, word)
            with wave.open(str(target), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(attenuate(first, 46) + bytes(150 * 32) + second)
            yield (
                (
                    name,
                    word + " " + tail[1],
                    target,
                    hashlib.sha256(target.read_bytes()).hexdigest(),
                ),
                (word, source, 150),
            )


def attenuate(raw, db):
    sound = array.array("h", raw)
    if sys.byteorder != "little":
        sound.byteswap()
    gain = 10 ** (-db / 20)
    scaled = array.array("h", (round(x * gain) for x in sound))
    if sys.byteorder != "little":
        scaled.byteswap()
    return scaled.tobytes()


def recorded(groups, out):
    # Preserve manifest order so each opening cycles through the same four
    # follow-up sentences at the same levels on both checkpoints.
    audio = {c[0]: c for g, items in groups.items() if g not in CONTROLS for c in items}
    starts = [c for c in audio.values() if len(words(c[1])) <= 2]
    out.mkdir(exist_ok=True, parents=True)
    for i, (key, label, path, _) in enumerate(starts):
        first = trimmed(path)
        for j, db in enumerate((36, 42, 48, 54)):
            source = SOURCES[(i + j) % len(SOURCES)]
            _, tail, file, _ = audio[source]
            gap = 100 if (i + j) % 2 == 0 else 200
            name = f"{key}-{db}"
            target = out / (name + ".wav")
            with wave.open(str(target), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(attenuate(first, db) + bytes(gap * 32) + trimmed(file))
            yield (
                (name, label + " " + tail, target, hashlib.sha256(target.read_bytes()).hexdigest()),
                (label, source, gap),
            )


def inputs(groups, out):
    yield (
        "soft",
        [
            (clip, (clip[1].split()[0], "6829-68769-0041", 100))
            for clip in soft_words(groups, out / "soft")
        ],
    )
    yield "recorded", list(recorded(groups, out / "recorded"))
    yield "commands", list(commands(groups, out / "commands"))


def compare(group, items, old, new):
    clips = [clip for clip, _ in items]
    paired = compare_openings(group, clips, old, new)
    for row, (clip, (lead, source, gap)), a, b in zip(paired, items, old, new, strict=True):
        prefix = words(lead)
        if not prefix or words(clip[1])[: len(prefix)] != prefix:
            raise ValueError(f"Bad opening reference for {clip[0]}")
        row["source"] = source
        row["gap_ms"] = gap
        row["attenuation_db"] = int(clip[0].split("-")[-1])
        row["prefix_words"] = len(prefix)
        for side, record in (("before", a), ("after", b)):
            row[side + "_prefix"] = int(words(record["output"])[: len(prefix)] == prefix)
            row[side + "_quiet"] = record.get("quiet_regions", 0)
        if row["reviewed"] and row["after_quiet"] != row["before_quiet"] + 1:
            raise ValueError(f"Unexpected change without separate gain for {clip[0]}")
        yield row


def evaluate(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]
    ):
        raise ValueError("Expected distinct builds and the selected model")
    expected = table(HERE / f"{cp}.csv")
    rows = []
    checks = []
    for group, items in inputs(corpus(cp, out), out):
        clips = [clip for clip, _ in items]
        ids = [(group, c[0], c[3], len(words(c[1]))) for c in clips]
        if ids != [
            (r["group"], r["id"], r["sha"], int(r["words"]))
            for r in expected
            if r["group"] == group
        ]:
            raise ValueError("Changed recording, reference length or order")
        old, new = [
            capture(exe, clips, out / f"turns-{side}-{group}-{cp}")
            for exe, side in ((before, "before"), (after, "after"))
        ]
        batch = list(compare(group, items, old, new))
        for row, clip, a, b in zip(batch, clips, old, new, strict=True):
            if row["reviewed"]:
                aligned(before, clip, a)
                aligned(after, clip, b)
                checks.append(clip[2])
        print(cp, group, summarize(batch))
        rows.extend(batch)
    if not checks or len(rows) != len(expected):
        raise ValueError("Missing checks or unexpected records")
    verify_interfaces(after, checks)
    write(rows, out / f"turns-{cp}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
