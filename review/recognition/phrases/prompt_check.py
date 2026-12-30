"""Replay prompted readings and verify waveform and search safeguards."""

import array
import csv
import hashlib
import math
import sys
import tempfile
import wave
from pathlib import Path

from options_check import PROMPT, TARGET, capture, recovered, stable
from phrases import HASHES, corpus, model, words
from real import edit


def loop_candidate(path):
    # Any nonzero loop lasting a second at a period <=100 ms contains
    # an 800 ms run starting on this grid and recurring within 100 ms.
    # Include unaligned byte matches to give a conservative upper bound.
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (16000, 2, 1):
            raise ValueError(f"Expected mono 16 kHz s16 audio for {path}")
        pcm = audio.readframes(audio.getnframes())
    hop = 3200
    size = 8 * hop
    silence = bytes(size)
    for start in range(0, len(pcm) - size, hop):
        block = pcm[start : start + size]
        if block != silence and pcm.find(block, start + 1, start + size + hop) >= 0:
            return True
    return False


def signals(folder):
    for name in ("silence", "click", "chord"):
        samples = array.array("h", [0]) * 64000
        if name == "click":
            samples[32000] = 18000
        if name == "chord":
            for i in range(len(samples)):
                samples[i] = round(
                    3200 * sum(math.sin(2 * math.pi * f * i / 16000) for f in (220, 330, 440))
                )
        if sys.byteorder != "little":
            samples.byteswap()
        path = folder / f"{name}.wav"
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", ""))
            file.writeframes(samples.tobytes())
        yield name, "", path, hashlib.sha256(path.read_bytes()).hexdigest()


def compare(group, clip, a, b):
    key, ref, path, sha = clip
    aw, bw = [r["timings"]["windows"] for r in (a, b)]
    if group == "signal":
        if b["text"].strip() or b.get("words") or b["segments"]:
            raise ValueError(f"Non-speech produced text for {key}")
        if key == "chord":
            if (
                not loop_candidate(path)
                or not a["text"].strip()
                or bw["stationary_samples"] != 64000
                or bw["decoded_samples"]
                or bw["quality_checks"]
            ):
                raise ValueError("Expected a rejected digital chord")
        else:
            stable(a, b)
    elif a["text"] != b["text"]:
        recovered(clip, a, b)
    else:
        stable(a, b)
    x, y = [edit(words(ref), words(r["text"]))[0] for r in (a, b)]
    return {
        "group": group,
        "id": key,
        "sha": sha,
        "words": len(words(ref)),
        "before_errors": x,
        "after_errors": y,
        "changed": int(a["text"] != b["text"]),
        "checks": bw["quality_checks"] - aw["quality_checks"],
        "confirmed": bw["confirmed_recoveries"] - aw["confirmed_recoveries"],
        "stationary_samples": bw["stationary_samples"],
    }


def check(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]
    ):
        raise ValueError("Expected separate builds and matching checkpoint")
    groups = corpus(cp, out)
    for clips in groups.values():
        for key, _, path, _ in clips:
            if loop_candidate(path):
                raise ValueError(f"Check for repeated audio in {key}")
    target = next(c for c in groups["short"] if c[0] == TARGET)
    ordered = sorted(groups["short"], key=lambda c: c[3])
    short = [target, *[c for c in ordered if c != target][:12]]
    fresh = sorted(groups["next"], key=lambda c: c[3])[:32]
    rows = []
    with tempfile.TemporaryDirectory() as root:
        for group, clips in (
            ("short", short),
            ("next", fresh),
            ("pairs", groups["pairs"][:4]),
            ("signal", list(signals(Path(root)))),
        ):
            cases = [(c, None) for c in clips]
            for clip, a, b in zip(
                clips, capture(before, cases, PROMPT), capture(after, cases, PROMPT), strict=True
            ):
                row = compare(group, clip, a, b)
                rows.append(row)
                if row["checks"] or row["changed"]:
                    print(
                        cp,
                        group,
                        clip[0],
                        row["before_errors"],
                        row["after_errors"],
                        row["checks"],
                        row["confirmed"],
                    )
            print(cp, group, len(clips), "checked")
    if (
        rows[0]["before_errors"],
        rows[0]["after_errors"],
        rows[0]["confirmed"],
        rows[0]["checks"],
    ) != (15, 1, 1, 3):
        raise ValueError("Expected the prompted sentence to recover")
    for args in (
        ("--beam-size", "1"),
        ("--beam-size", "2"),
        ("--beam-size", "3"),
        ("--diarize",),
        ("--without-timestamps",),
        ("--best-of", "2"),
        ("--hotword", "lighthouse"),
    ):
        a, b = [next(capture(exe, [(target, None)], (*PROMPT, *args))) for exe in (before, after)]
        stable(a, b)
        for k in ("quality_checks", "confirmed_recoveries"):
            if a["timings"]["windows"][k] != b["timings"]["windows"][k]:
                raise ValueError(f"Unexpected search for {args}")
    print(cp, "explicit settings passed")
    with (out / f"prompt-{cp}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    check(sys.argv[1], *map(Path, sys.argv[2:]))
