"""Compare ordinary unhinted transcription and verify each context retry."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys

sys.path.insert(0, "review/recognition/subfloor")
from quiet import HASHES, SAMPLES, capture, items, load, manifest, model, paired, summarize, write
from levels import words
from trials import measure


def recordings(group, out):
    audio = Path("zig-out/quality1")
    return manifest(group, audio) if (audio / f"{group}.tsv").exists() else items(group, 0, out)


def verify(exe, clip, record):
    key, label, path, _ = clip
    data = json.loads(
        subprocess.check_output(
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
                path,
            ],
            timeout=120,
        )
    )
    aligned = measure(data, words(label))
    timing = data["timings"]
    windows = timing["windows"]
    if (
        words(aligned["text"]) != words(record["output"])
        or aligned["edits"] != record["edits"]
        or timing["low_confidence_windows"] != record["warning"]
        or windows["decoded_samples"] != record["decoded"]
        or any(
            windows[k] != record[k]
            for k in ("lexical_checks", "lexical_revisions", "context_checks", "context_revisions")
        )
    ):
        raise ValueError(f"Alignment changed the result for {key}")


def compare(group, clips, old, new):
    for r, clip, a, b in zip(paired(group, clips, old, new), clips, old, new, strict=True):
        key, _, _, digest = clip
        count = b.get("context_checks", 0)
        accepted = b.get("context_revisions", 0)
        if not 0 <= accepted <= count or (accepted and not b.get("warning")):
            raise ValueError(f"Invalid context counters for {key}")
        if not accepted:
            for field in (
                "output",
                "segments",
                "warning",
                "failed",
                "lexical_revisions",
                "lexical_checks",
            ):
                if a.get(field) != b.get(field):
                    raise ValueError(f"Unexpected {field} change for {key}")
            extra = b.get("decoded", 0) - a.get("decoded", 0)
            if not count * 28800 <= extra <= count * 80015:
                raise ValueError(f"Unexpected sample count for {key}")
        r.update(sha=digest, context_checks=count, context_revisions=accepted)
        for side, row in (("before", a), ("after", b)):
            r[side + "_samples"] = row.get("decoded", 0)
            r[side + "_warnings"] = row.get("warning", 0)
        yield r


def report(rows):
    s = summarize(rows)
    for k in (
        "context_checks",
        "context_revisions",
        "changed",
        "before_samples",
        "after_samples",
        "before_warnings",
        "after_warnings",
    ):
        s[k] = sum(int(r[k]) for r in rows)
    return s


def run_pair(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong checkpoint")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for g in SAMPLES:
        clips = recordings(g, out)
        base = out / f"prior-{cp}-{g}"
        old = capture(before, clips, base) if before else load(base)
        new = capture(after, clips, out / f"new-{cp}-{g}")
        batch = list(compare(g, clips, old, new))
        print(cp, g, report(batch), flush=True)
        for clip, r, b in zip(clips, batch, new, strict=True):
            if r["context_checks"]:
                verify(after, clip, b)
        rows.extend(batch)
    print(cp, "all", report(rows), flush=True)
    print(cp, "other", report([r for r in rows if r["group"] not in ("read", "tune")]), flush=True)
    write(rows, out / f"{cp}.csv")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in HASHES:
        sys.exit("Usage: context.py q8|q5 BEFORE AFTER OUT")
    run_pair(sys.argv[1], *map(Path, sys.argv[2:]))
