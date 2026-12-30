"""Compare automatic recognition at three low recording levels."""

import array
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

sys.path.insert(0, "review/recognition/sentences")
from trials import MODEL, check_words, edit, inputs, model, paired, run, summarize, words

GROUPS = ("tune", "hold")
DB = (24, 40, 50)


def attenuate(item, db, folder):
    key, label, source, _ = item
    path = folder / str(db) / (key + ".wav")
    path.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(source), "rb") as f:
        if (f.getsampwidth(), f.getnchannels(), f.getframerate()) != (2, 1, 16000):
            raise ValueError(f"Unexpected audio format {key}")
        pcm = array.array("h", f.readframes(f.getnframes()))
    if sys.byteorder != "little":
        pcm.byteswap()
    gain = 10 ** (-db / 20)
    result = array.array("h", (round(v * gain) for v in pcm))
    if sys.byteorder != "little":
        result.byteswap()
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(result.tobytes())
    return key, label, path, hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(audio, folder):
    result = {}
    for group in GROUPS:
        chosen = list(inputs(group, audio))[:40]
        for db in DB:
            result[group, db] = [attenuate(item, db, folder) for item in chosen]
        for key, _, path, _ in result[group, 40][:20]:
            target = folder / "live" / (key + ".wav")
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, target)
    return result


def load(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def write(rows, dest):
    with dest.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def capture(exe, out, tag, fixtures):
    for (group, db), items in fixtures.items():
        with (out / f"{tag}-{group}-{db}").open("w") as f:
            for row in run(exe, "auto", items):
                print(json.dumps(row), file=f, flush=True)


def compare(exe, out, fixtures):
    rows = []
    for (g, db), items in fixtures.items():
        a, b = [load(out / f"{side}-{g}-{db}") for side in ("before", "after")]
        batch = list(paired(g, items, a, b))
        for (key, label, path, digest), row, prev, result in zip(items, batch, a, b, strict=True):
            before_times = [s[:2] for s in prev.get("segments", [])]
            after_times = [s[:2] for s in result.get("segments", [])]
            row.update(
                retimed=int(before_times != after_times),
                attenuation_db=db,
                sha=digest,
                regions=result.get("quiet_regions", 0),
                scratch_bytes=result.get("level_scratch_bytes", 0),
            )
            if not row["after_failed"] and (row["changed"] or row["retimed"]):
                check_words(exe, "auto", key, label, path, row, result["output"])
        print(g, db, summarize(batch), flush=True)
        rows.extend(batch)
    return rows


def live(out, fixtures):
    previous, current = [load(out / f"live-{side}.jsonl") for side in ("before", "after")]
    expected = sorted(item for g in GROUPS for item in fixtures[g, 40][:20])
    rows = []
    for (key, label, path, _), a, b in zip(expected, previous, current, strict=True):
        digest = hashlib.sha256(path.read_bytes()[44:]).hexdigest()
        row = dict(id=key, pcm_sha=digest, words=len(words(label)))
        for side, r in (("before", a), ("after", b)):
            if (
                r["name"] != path.name
                or r["pcmHash"] != digest
                or r["modelHash"] != MODEL
                or not r["live"].startswith(r["prefix"])
            ):
                raise ValueError(f"Mismatched live result {key}")
            _, s, d, i = edit(words(label), words(r["live"]))
            row[side + "_failed"] = int("failure" in r)
            row[side + "_sub"] = s
            row[side + "_del"] = d
            row[side + "_ins"] = i
        row["changed"] = int(words(a["live"]) != words(b["live"]))
        rows.append(row)
    return rows


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: levels.py BEFORE_ROOT AFTER_ROOT AUDIO OUTPUT")
    before, after, audio, out = map(lambda p: Path(p).resolve(), sys.argv[1:])
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        sys.exit("Expected Tiny English Q8")
    out.mkdir(parents=True, exist_ok=True)
    clips = fixtures(audio, out)
    for root, tag in ((before, "before"), (after, "after")):
        capture(root / "zig-out/bin/asr", out, tag, clips)
        with (out / f"live-{tag}.jsonl").open("w") as f:
            subprocess.run(
                [
                    "bun",
                    root / "review/recognition/repeats/bindings.ts",
                    model,
                    out / "live",
                    "--live",
                    "1600",
                ],
                stdout=f,
                check=True,
            )
    write(compare(after / "zig-out/bin/asr", out, clips), out / "offline.csv")
    write(live(out, clips), out / "live.csv")


if __name__ == "__main__":
    main()
