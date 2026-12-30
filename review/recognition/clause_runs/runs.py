"""Check repeated words on original speech and deliberately repeated sentences."""

import hashlib
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quiet_turns"))
import turns

# Loaded from the paths set up by the preceding replays.
# isort: split
from boundaries import inputs
from tails import manifest


def recordings(cp, out):
    groups = inputs(cp, out)
    groups["unseen"] = manifest(out, "unseen")
    groups["additional"] = manifest(out, "additional")
    groups["next"] = manifest(out / "next", "additional")
    previous = turns.table(HERE.parent / "phrases" / f"{cp}.csv")
    expected = [
        (r["group"], r["id"], r["sha"]) for r in previous if r["group"] not in turns.CONTROLS
    ]
    if [(g, c[0], c[3]) for g, cs in groups.items() for c in cs] != expected:
        raise ValueError("Unexpected recordings")
    return groups


def fastest(groups):
    candidates = []
    for clips in groups.values():
        for key, label, path, _ in clips:
            ref = turns.words(label)
            if not 3 <= len(ref) <= 6 or len(set(ref)) != len(ref):
                continue
            data = turns.trimmed(path)
            seconds = len(data) / 32000
            if 0.4 <= seconds <= 2.25:
                candidates.append((len(ref) / seconds, key, label, data))
    seen = set()
    for _, key, label, data in sorted(candidates, reverse=True):
        speaker = key.split("-")[0]
        if speaker in seen:
            continue
        yield key, label, data
        seen.add(speaker)
        if len(seen) == 10:
            return
    raise ValueError("Insufficient speakers")


def repeats(groups, out):
    out.mkdir(exist_ok=True, parents=True)
    for key, label, data in fastest(groups):
        for count, pause in ((3, 0), (4, 120)):
            name = f"{key}-{count}"
            path = out / f"{name}.wav"
            with wave.open(str(path), "wb") as file:
                file.setparams((1, 2, 16000, 0, "NONE", ""))
                file.writeframes(bytes(32 * pause).join([data] * count))
            yield (
                name,
                " ".join([label] * count),
                path,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )


def trials(cp, out, expected):
    groups = recordings(cp, out)
    selected = {(r["group"], r["id"]) for r in expected}
    for group, clips in groups.items():
        batch = [clip for clip in clips if (group, clip[0]) in selected]
        if batch:
            yield group, batch
    yield "repeated", list(repeats(groups, out / "repeated"))
    yield "interrupted", list(interruptions(groups, out / "interrupted"))


def interruptions(groups, out):
    """Replace the third of four copies with silence or a different speaker."""
    out.mkdir(exist_ok=True, parents=True)
    sources = list(fastest(groups))
    for index, (key, label, data) in enumerate(sources):
        _, other, audio = sources[(index + 1) % len(sources)]
        for tag, replacement, ref in ((0, bytes(len(data)), ""), (1, audio, other)):
            name = f"{key}-4-{tag}"
            path = out / f"{name}.wav"
            with wave.open(str(path), "wb") as file:
                file.setparams((1, 2, 16000, 0, "NONE", ""))
                file.writeframes(bytes(32 * 120).join([data, data, replacement, data]))
            yield (
                name,
                " ".join(filter(None, (label, label, ref, label))),
                path,
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )


def compare(group, clips, old, new):
    rows = turns.compare_openings(group, clips, old, new)
    for row, a, b in zip(rows, old, new, strict=True):
        for side, record in (("before", a), ("after", b)):
            for field in ("context_checks", "context_revisions"):
                row[f"{side}_{field}"] = record.get(field, 0)
        if a["failed"] and not b["failed"]:
            if (
                not b["warning"]
                or not b["confirmed_recoveries"]
                or b["quality_checks"] < len(b["segments"])
                or len(b["segments"]) < 3
                or any(not s[3] & 16 for s in b["segments"])
            ):
                raise ValueError(f"Unverified recovery for {a['id']}")
        elif row["changed"] and (
            not b.get("warning")
            or b["context_revisions"] <= a["context_revisions"]
            or not any(s[3] & 2 for s in b["segments"])
        ):
            raise ValueError(f"Missing context check or disagreement for {a['id']}")
        yield row


def evaluate(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(turns.model.read_bytes()).hexdigest() != turns.HASHES[cp]
    ):
        raise ValueError("Expected separate builds and the selected checkpoint")
    expected = turns.table(HERE / f"{cp}.csv")
    rows = []
    changed = []
    for group, clips in trials(cp, out, expected):
        if [(c[0], c[3], len(turns.words(c[1]))) for c in clips] != [
            (r["id"], r["sha"], int(r["words"])) for r in expected if r["group"] == group
        ]:
            raise ValueError(f"Unexpected clips in {group}")
        old, new = [
            turns.capture(exe, clips, out / f"runs-{cp}-{side}-{group}")
            for exe, side in ((before, "before"), (after, "after"))
        ]
        batch = list(compare(group, clips, old, new))
        for row, clip, a, b in zip(batch, clips, old, new, strict=True):
            if row["reviewed"]:
                if not a["failed"]:
                    turns.aligned(before, clip, a)
                if not b["failed"]:
                    turns.aligned(after, clip, b)
            if row["changed"]:
                changed.append(clip[2])
        rows.extend(batch)
        print(cp, group, turns.summarize(batch), flush=True)
    if len(rows) != len(expected) or not changed:
        raise ValueError("Missing clips or revisions")
    turns.verify_interfaces(after, changed)
    turns.write(rows, out / f"runs-{cp}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
