"""Matched ASR trials on human speech. Run from the project root."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

root = Path(os.environ.get("ASR_TRIAL_DIR", "zig-out/quality1"))
model = Path(
    os.environ.get(
        "ASR_MODEL", Path.home() / ".cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
    )
)
cli = Path(os.environ.get("ASR", "zig-out/bin/asr"))


def prepare():
    import duckdb

    source = root / "clean.parquet"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"
    ):
        raise ValueError("Unexpected LibriSpeech fixture")
    data = (
        duckdb.connect()
        .execute("select id, text, audio.bytes from read_parquet(?) order by id", [str(source)])
        .fetchall()
    )
    if len(data) != 73 or len({row[0] for row in data}) != len(data):
        raise ValueError("Missing or duplicate development examples")
    with (root / "read.tsv").open("w") as out:
        for key, text, flac in data:
            write_clip(out, key, text, flac)


def write_clip(out, key, text, flac, *, directory=None):
    if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", key):
        raise ValueError(key)
    file = (root if directory is None else directory) / (key + ".wav")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            "-",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            file,
        ],
        input=flac,
        check=True,
    )
    if out is not None:
        print(key, text, sep="\t", file=out)


def prepare_test(*, extra=False, fresh=False):
    # Select clips using only speaker and utterance IDs. Interleave
    # speakers so prefixes of the manifest are also balanced.
    source = root / "test-clean.tar.gz"
    md5 = hashlib.md5()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            md5.update(block)
    if md5.hexdigest() != "32fa31d27d2e1cad72775fee3f4849a9":
        raise ValueError("Unexpected OpenSLR 12 test-clean archive")
    labels = {}
    groups = defaultdict(list)
    with tarfile.open(source, "r|gz") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".trans.txt"):
                continue
            for line in tar.extractfile(entry):
                key, text = line.decode().strip().split(" ", 1)
                if key in labels:
                    raise ValueError(key)
                labels[key] = text
                groups[key.split("-")[0]].append(key)
    if len(groups) != 40 or len(labels) != 2620:
        raise ValueError("Missing labels")
    speakers = sorted(groups, key=int)
    for group in groups.values():
        group.sort(key=lambda k: hashlib.sha256(k.encode()).digest())
    # The next eight clips per speaker supply a separate recording-level
    # check. Keep the existing development and reserved manifests intact.
    splits = [("extra", speakers)] if extra else [("tune", speakers[::2]), ("hold", speakers[1::2])]
    positions = range(8, 16) if extra else range(8)
    # Four further recordings per speaker for the beam comparison.
    if fresh:
        splits = [("fresh", speakers)]
        positions = range(16, 20)
    chosen = set()
    for split, ids in splits:
        with (root / (split + ".tsv")).open("w") as out:
            for index in positions:
                for speaker in ids:
                    key = groups[speaker][index]
                    chosen.add(key)
                    print(key, labels[key], sep="\t", file=out)
    with tarfile.open(source, "r|gz") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".flac"):
                continue
            key = Path(entry.name).stem
            if key in chosen:
                write_clip(None, key, labels[key], tar.extractfile(entry).read())
                chosen.remove(key)
    if chosen:
        raise ValueError("Missing audio")


def words(text):
    return re.findall("[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))


def edit(target, actual):
    # Entries are (distance, substitutions, deletions, insertions).
    row = [(i, 0, 0, i) for i in range(len(actual) + 1)]

    def inc(r, i):
        return (r[0] + 1, r[1] + (i == 1), r[2] + (i == 2), r[3] + (i == 3))

    for x in target:
        prev, row = row, [inc(row[0], 2)]
        for j, y in enumerate(actual):
            row.append(
                prev[j] if x == y else min(inc(prev[j], 1), inc(prev[j + 1], 2), inc(row[-1], 3))
            )
    return row[-1]


def score(key, text, r, path):
    with wave.open(str(path)) as audio:
        ms = audio.getnframes() / 16
    words_ref = words(text)
    hyp = words(r["text"])
    distance, s, d, i = edit(words_ref, hyp)
    timings = r["timings"]
    segments = r["segments"]
    windows = timings["windows"]
    checks = windows.get("ending_checks", 0)
    confirmed = windows.get("confirmed_endings", 0)
    if not 0 <= confirmed <= checks:
        raise ValueError(f"Inconsistent ending checks for {key}")
    boundary = windows.get("boundary_checks", 0)
    continued = windows.get("continued_endings", 0)
    resumed = windows.get("resumed_phrases", 0)
    if min(continued, resumed) < 0 or 2 * continued + resumed > boundary:
        raise ValueError(f"Inconsistent boundary review for {key}")
    quality = windows.get("quality_checks", 0)
    recoveries = windows.get("confirmed_recoveries", 0)
    if not 0 <= recoveries <= quality or (recoveries and not timings["low_confidence_windows"]):
        raise ValueError(f"Inconsistent quality recovery for {key}")
    spelling = windows.get("spelling_checks", 0)
    substitutions = windows.get("spelling_revisions", 0)
    if (
        not 0 <= substitutions <= spelling
        or (substitutions and not timings["low_confidence_windows"])
        or substitutions > timings.get("search_disagreements", 0)
    ):
        raise ValueError(f"Inconsistent name review for {key}")
    context = windows.get("context_checks", 0)
    accepted = windows.get("context_revisions", 0)
    if (
        not 0 <= accepted <= context <= windows.get("retry_count", 0)
        or (accepted and not timings["low_confidence_windows"])
        or accepted > timings.get("search_disagreements", 0)
    ):
        raise ValueError(f"Inconsistent context review for {key}")
    lexical = windows.get("lexical_checks", 0)
    revisions = windows.get("lexical_revisions", 0)
    if (
        not 0 <= 2 * revisions <= lexical
        or (revisions and not timings["low_confidence_windows"])
        or revisions > timings.get("search_disagreements", 0)
    ):
        raise ValueError(f"Inconsistent sentence review for {key}")
    if "quality_checks" in windows:
        causes = (
            "early_boundary_retries",
            "implausible_text_retries",
            "quality_retries",
            "loop_retries",
            "detached_tail_expansions",
        )
        if sum(timings[k] for k in causes) != timings["expanded_passes"]:
            raise ValueError(f"Unaccounted expanded pass for {key}")
    return {
        "id": key,
        "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
        "duration_ms": ms,
        "words": len(words_ref),
        "edits": distance,
        "sub": s,
        "delete": d,
        "insert": i,
        "output": r["text"],
        "warning": timings["low_confidence_windows"],
        "time": r["processing_ms"],
        "decoded": windows["decoded_samples"],
        "ending_checks": checks,
        "confirmed_endings": confirmed,
        "boundary_checks": boundary,
        "continued_endings": continued,
        "resumed_phrases": resumed,
        "quality_checks": quality,
        "confirmed_recoveries": recoveries,
        "spelling_checks": spelling,
        "spelling_revisions": substitutions,
        "context_checks": context,
        "context_revisions": accepted,
        "lexical_checks": lexical,
        "lexical_revisions": revisions,
        "quiet_regions": windows.get("quiet_regions", 0),
        "faint_frames": windows.get("faint_frames", 0),
        "active_frames": windows.get("active_frames", 0),
        "level_scratch_bytes": windows.get("level_scratch_bytes", 0),
        "segments": [
            [x["start"], x["end"], x.get("avg_logprob"), x.get("warning_flags")] for x in segments
        ],
    }


def trials(manifest, flags):
    items = [line.split("\t") for line in manifest.read_text().splitlines()]
    if any(not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", key) for key, _ in items):
        raise ValueError("Invalid utterance ID")
    if not items or len({k for k, _ in items}) != len(items):
        raise ValueError("Empty or duplicate inputs")
    for start in range(0, len(items), 20):
        batch = items[start : start + 20]
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            paths = [manifest.parent / (key + ".wav") for key, text in batch]
            subprocess.run(
                [
                    cli,
                    "transcribe",
                    "-m",
                    model,
                    "-t",
                    "4",
                    "-f",
                    "verbose_json",
                    "--output-dir",
                    tmp,
                    *flags,
                    *paths,
                ],
                check=True,
                timeout=900,
            )
            for (key, text), path in zip(batch, paths, strict=True):
                yield score(key, text, json.loads((Path(tmp) / (key + ".json")).read_text()), path)


def metrics(rows):
    keys = ["words", "edits", "sub", "delete", "insert", "time", "duration_ms"]
    r = {k: sum(x[k] for x in rows) for k in keys}
    r.update(
        clips=len(rows),
        exact=sum(not x["edits"] for x in rows),
        wer=round(100 * r["edits"] / r["words"], 2),
        rtf=round(r["time"] / r["duration_ms"], 4),
    )
    return r


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(
            "Usage: real.py prepare | prepare-test | prepare-extra | prepare-fresh | stats FILE... | MANIFEST [FLAGS...]"
        )
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "prepare-test":
        prepare_test()
    elif sys.argv[1] == "prepare-extra":
        prepare_test(extra=True)
    elif sys.argv[1] == "prepare-fresh":
        prepare_test(fresh=True)
    elif sys.argv[1] == "stats":
        for p in sys.argv[2:]:
            rows = list(map(json.loads, Path(p).read_text().splitlines()))
            if rows:
                print(p, metrics(rows))
    else:
        manifest = root / (sys.argv[1] + ".tsv")
        for row in trials(manifest, sys.argv[2:]):
            print(json.dumps(row, ensure_ascii=False), flush=True)
