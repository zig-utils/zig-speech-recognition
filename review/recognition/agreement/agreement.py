"""Recheck the warning on the retained caption using identical audio and aligned words."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, "review/recognition/tails")
from tails import HASHES, batches, model, parity, words
from boundaries import table
from challenges import challenges
from thanks import THANKS
from real import edit

PRIOR = Path(__file__).resolve().parents[1] / "tails"
LEXICAL = 128
EDITED = ("answers", "controls", "challenges", "thanks", "pairs")
METRICS = ("low_confidence_windows", "warning_events", "warned_ms")


def sample(cp, out):
    groups, _ = batches(cp, out)
    groups["thanks"] = [c for c, _, _ in challenges(cp, out, THANKS, (0, 18), "thanks")]
    original = table(PRIOR / f"{cp}.csv")
    for g, clips in groups.items():
        if g in EDITED or g == "additional":
            rows = table(PRIOR / f"{g}-{cp}.csv")
        else:
            rows = [r for r in original if r["group"] == g]
        # Include every previously extended example plus one matched
        # negative per group, chosen independently of correctness.
        control = min(r["sha"] for r in rows if not int(r["after_continued_endings"]))
        for clip, row in zip(clips, rows, strict=True):
            if (g, clip[0], clip[3], len(words(clip[1]))) != (
                row["group"],
                row["id"],
                row["sha"],
                int(row["words"]),
            ):
                raise ValueError("Wrong waveform, order or reference")
            if int(row["after_continued_endings"]) or row["sha"] == control:
                yield clip, row


def capture(exe, items, extra=()):
    with tempfile.TemporaryDirectory() as folder:
        for i in range(0, len(items), 16):
            batch = items[i : i + 16]
            # Names can collide between two sets of constructed replies.
            audio = []
            for j, (c, _) in enumerate(batch, i):
                path = Path(folder) / f"{j}.wav"
                path.symlink_to(c[2].resolve())
                audio.append(path)
            subprocess.run(
                [
                    exe,
                    "transcribe",
                    "-m",
                    model,
                    "-t",
                    "4",
                    "-f",
                    "verbose_json",
                    "--word-timestamps",
                    "--output-dir",
                    folder,
                    *extra,
                    *audio,
                ],
                check=True,
                timeout=600,
            )
            for f in audio:
                yield json.loads(f.with_suffix(".json").read_text())


def compare(clip, prior, a, b):
    key, ref, _, digest = clip
    timing = [row["timings"] for row in (a, b)]
    windows = [row["windows"] for row in timing]
    counts = [(t[METRICS[0]], w[METRICS[1]], w[METRICS[2]]) for t, w in zip(timing, windows)]
    if any(
        a[k] != b[k]
        for k in a.keys() | b.keys()
        if k not in ("processing_ms", "rtf", "timings", "segments")
    ):
        raise ValueError(f"Changed recognition or alignment for {key}")
    for x, y in (timing, windows):
        for k in x.keys() | y.keys():
            if k in (*METRICS, "windows", "peak_pcm_bytes", "relocated_pcm_bytes") or k.endswith(
                "_ms"
            ):
                continue
            if x[k] != y[k]:
                raise ValueError(f"Changed {k} for {key}")
    continued = windows[0]["continued_endings"]
    errors = edit(words(ref), words(a["text"]))
    if (
        continued != int(prior["after_continued_endings"])
        or counts[0][0] != int(prior["after_warnings"])
        or errors[1:] != tuple(int(prior["after_" + k]) for k in ("sub", "del", "ins"))
        or windows[0]["decoded_samples"] != int(prior["after_samples"])
    ):
        raise ValueError(f"Baseline mismatch for {key}")
    added = 0
    duration = 0
    for x, y in zip(a["segments"], b["segments"], strict=True):
        if not x.get("words") or any(
            x[k] != y[k] for k in x.keys() | y.keys() if k != "warning_flags"
        ):
            raise ValueError(f"Changed caption for {key}")
        if x["warning_flags"] != y["warning_flags"]:
            if x["warning_flags"] | LEXICAL != y["warning_flags"]:
                raise ValueError(f"Unexpected change to warning flags for {key}")
            added += 1
            duration += round((x["end"] - x["start"]) * 1000)
    delta, events, ms = [y - x for x, y in zip(*counts)]
    if not (0 <= delta <= added <= continued and 0 <= ms <= duration and abs(events) <= added):
        raise ValueError(f"Invalid warning accounting for {key}")
    if counts[0][0] == 0 and added and (not delta or ms != duration or events < 1):
        raise ValueError(f"Missing warning interval for {key}")
    row = dict(
        group=prior["group"],
        id=key,
        sha=digest,
        words=len(words(ref)),
        errors=errors[0],
        continued=continued,
        added=added,
    )
    for side, stats in zip(("before", "after"), counts):
        for k, v in zip(METRICS, stats):
            row[side + "_" + k] = v
    return row


def main(cp, before, after, out, mode):
    if (
        hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]
        or before.resolve() == after.resolve()
    ):
        raise ValueError("Mismatched inputs")
    items = list(sample(cp, out))
    dest = out / f"{cp}.csv"
    if mode == "interfaces":
        rows = table(dest)
        paths = []
        for (clip, prior), row in zip(items, rows, strict=True):
            if row["sha"] != clip[3] or prior["group"] != row["group"]:
                raise ValueError("Mismatched input table")
            if int(row["added"]):
                paths.append(clip[2])
        if not paths:
            raise ValueError("No changed examples")
        parity(paths)
        return
    if mode != "measure":
        raise ValueError(mode)
    print(cp, len(items), "inputs", flush=True)
    rows = []
    for (clip, prior), a, b in zip(
        items, capture(before, items), capture(after, items), strict=True
    ):
        row = compare(clip, prior, a, b)
        rows.append(row)
        if row["added"]:
            print(row["group"], row["id"], row["errors"], row["added"], flush=True)
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:5]), sys.argv[5])
