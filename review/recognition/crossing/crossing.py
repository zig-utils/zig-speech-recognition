"""Pair the two builds on final syllables, genuine repeats and edited replies."""

import argparse
import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / name) for name in ("answers", "displaced")]
import answers
import endings

# The earlier studies add the real speech scoring modules.
# isort: split
import real

turns = answers.turns
REFERENCES = {
    "q8": "012c37a86d4ee6f5e9d6fcd08e53af20b302fc145f46f6f95beec076308f0def",
    "q5": "a67ac18fd0c4e8f1b92140a98449faca41be37ff4f8ad57f1a54a2cd7644f2a4",
}


def repeats(sources, folder):
    # Repeat the entire last word with and without added silence.
    key = "8463-294825-0005"
    label, source = sources[key]
    raw = turns.pcm(source)
    for pause in (0, 180):
        name = f"{key}-repeat-{pause}"
        path = folder / (name + ".wav")
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(raw[: 7500 * 32] + bytes(32 * pause) + raw[6820 * 32 : 7500 * 32])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        yield name, label + " " + label.split()[-1], path, digest


def trials(cp, archive, out, expected):
    # Validate the real recordings against the two old manifests and
    # independently check this replay's complete reference and WAV hashes.
    groups = {"original", "fresh"}
    selected = {r["id"] for r in expected if r["group"] in groups} | set(endings.SOURCES)
    files, labels = answers.source_members(archive, selected)
    folder = out / "recordings"
    folder.mkdir(parents=True, exist_ok=True)
    sources = {}
    clips = {}
    hashes = {r["id"]: r["sha"] for r in turns.table(ROOT / "phrases" / f"{cp}.csv")}
    for key in sorted(selected):
        real.write_clip(None, key, labels[key], files[key + ".flac"], directory=folder)
        path = folder / f"{key}.wav"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if key in hashes and hashes[key] != digest:
            raise ValueError(f"Unexpected recording {key}")
        sources[key] = labels[key], path
        clips[key] = key, labels[key], path, digest
    for _, clip in endings.controls({k: sources[k] for k in endings.SOURCES}, out / "endings"):
        clips[clip[0]] = clip
    for clip in repeats(sources, folder):
        clips[clip[0]] = clip
    for pauses in (True, False):
        for _, clip in answers.trials(cp, out, archive, pauses=pauses):
            clips[clip[0]] = clip
    items = []
    for row in expected:
        key = row["id"]
        clip = clips[key]
        if clip[3] != row["sha"] or len(turns.words(clip[1])) != int(row["words"]):
            raise ValueError(f"Unexpected audio or label for {key}")
        items.append((row["group"], clip))
    reference = "".join(f"{g} {c[0]} {c[1]}\n" for g, c in items)
    if hashlib.sha256(reference.encode()).hexdigest() != REFERENCES[cp]:
        raise ValueError("Reference changed")
    return items


def transcribe(exe, path):
    raw = subprocess.check_output(
        [
            exe,
            "transcribe",
            "-m",
            turns.model,
            "-t",
            "1",
            "-f",
            "verbose_json",
            "--word-timestamps",
            path,
        ],
        timeout=360,
    )
    return json.loads(raw)


def check_correction(before, after, old, new):
    """A later reply must survive removal of the spurious second caption."""
    first = before["segments"]
    revised = after["segments"]
    if len(first) != len(revised) + 1 or not revised:
        raise ValueError("Expected one fewer caption")

    def reply(segment):
        # Releasing a duplicate shifts only the subsequent caption IDs.
        return {k: v for k, v in segment.items() if k != "id"}

    if [reply(s) for s in first[2:]] != [reply(s) for s in revised[1:]]:
        raise ValueError("Changed a later reply")
    if (
        new["boundary_checks"] < 4
        or new["context_checks"] < 1
        or not new["warning"]
        or not (revised[0]["warning_flags"] & 2)
        or revised[0]["start"] != first[0]["start"]
        or revised[0]["end"] - first[0]["end"] < 0.3 - 1e-6
        or abs(revised[0]["end"] - first[1]["end"]) > 0.16 + 1e-6
        or (len(revised) > 1 and revised[0]["end"] > revised[1]["start"])
        or first[1]["start"] != first[0]["end"]
    ):
        raise ValueError("Missing timing or verification evidence")
    a, b = (turns.words(s[0]["text"]) for s in (first, revised))
    if len(a) < 6 or len(a) != len(b) or a[:2] != b[:2] or a[-3:] != b[-3:]:
        raise ValueError("Changed the opening or ending")
    duplicate = turns.words(first[1]["text"])
    if len(duplicate) != 1 or not a[-1].endswith(duplicate[0]):
        raise ValueError("Removed caption was not a repeated ending")
    corrections = sum(x != y for x, y in zip(a, b, strict=True))
    if corrections > 1 or new["context_revisions"] - old["context_revisions"] != corrections:
        raise ValueError("Unconfirmed spelling change")


def compare(group, clip, before, after):
    key, label, path, _ = clip
    old, new = [dict(real.score(key, label, data, path), failed=0) for data in (before, after)]
    (row,) = turns.compare_openings(group, [clip], [old], [new])
    for side, record in (("before", old), ("after", new)):
        for counter in (
            "boundary_checks",
            "context_checks",
            "context_revisions",
            "continued_endings",
        ):
            row[f"{side}_{counter}"] = record[counter]
    if old["active_frames"] != new["active_frames"]:
        raise ValueError(f"Detector changed for {key}")
    for data in (before, after):
        for segment in data["segments"]:
            if not segment.get("words"):
                raise ValueError(f"Missing word alignment for {key}")
    if row["retimed"] or row["changed"]:
        check_correction(before, after, old, new)
    elif before["segments"] != after["segments"] or old["output"] != new["output"]:
        raise ValueError(f"Unexplained caption change for {key}")
    return row


def evaluate(cp, archive, before, after, out):
    if (
        before.samefile(after)
        or hashlib.sha256(turns.model.read_bytes()).hexdigest() != turns.HASHES[cp]
    ):
        raise ValueError("Expected two builds and the selected checkpoint")
    expected = turns.table(HERE / f"{cp}.csv")
    items = trials(cp, archive, out, expected)
    rows, changed = [], []
    for group, clip in items:
        old = transcribe(before, clip[2])
        new = transcribe(after, clip[2])
        row = compare(group, clip, old, new)
        rows.append(row)
        if row["changed"] or group == "literal" or clip[0] == "8463-294825-0005":
            changed.append(clip[2])
    if changed:
        turns.verify_interfaces(after, changed)
    turns.write(rows, out / f"crossing-{cp}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cp", choices=("q8", "q5"))
    for field in ("archive", "before", "after", "out"):
        parser.add_argument(field, type=Path)
    evaluate(**vars(parser.parse_args()))
