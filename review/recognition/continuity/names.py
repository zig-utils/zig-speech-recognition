"""Compare recognition with a fixed list of names for each speaker group."""

from collections import Counter
import hashlib
import json
import subprocess
from pathlib import Path
import re
import sys

sys.path.insert(0, "review/recognition/subfloor")
from quiet import HASHES, capture, items, model, paired, summarize, write
from levels import words
from trials import measure

NAMES = {
    "read": "Quilter,Leighton,Ruskin,Kaliko,Ruggedo,Polychrome,Shaggy,Brion",
    "tune": "Dorcas,Edison,Hester,Jasper,Leavenworth,Nancy,Plato,Popham,Rachel,Robin,Wylder,Brontes",
    "hold": "Douglas,Innerlochy,Montrose,Paul,Poyser,Rodolfo,Ruth,Servadac,Silvia,Turner",
}


def occurrences(g, text, hints=None):
    names = set((NAMES[g] if hints is None else hints).lower().split(","))
    tokens = re.findall(r"[a-z0-9]+(?:['’][a-z]+)*", text.lower())
    return Counter(
        t for word in tokens if (t := word.replace("’", "'").removesuffix("'s")) in names
    )


def compare(g, clips, a, b, hints=None):
    for row, item, previous, current in zip(paired(g, clips, a, b), clips, a, b, strict=True):
        key, label, _, digest = item
        ref = occurrences(g, label, hints)
        row.update(sha=digest, names=sum(ref.values()))
        for side, record in (("before", previous), ("after", current)):
            actual = occurrences(g, record["output"], hints)
            row[side + "_hits"] = sum((ref & actual).values())
            row[side + "_extra"] = sum((actual - ref).values())
            row[side + "_warned"] = record.get("warning", 0)
        row["searches"] = current.get("spelling_checks", 0)
        row["revisions"] = current.get("spelling_revisions", 0)
        if row["revisions"] and (not row["after_warned"] or row["searches"] < row["revisions"]):
            raise ValueError(f"Invalid search counters {key}")
        yield row


def report(rows):
    counts = summarize(rows)
    for k in (
        "names",
        "before_hits",
        "before_extra",
        "after_hits",
        "after_extra",
        "searches",
        "revisions",
        "changed",
        "before_warned",
        "after_warned",
    ):
        counts[k] = sum(int(r[k]) for r in rows)
    return counts


def controls(exe, group, clips, rows, current, hints=None):
    flags = ["--hotword", NAMES[group] if hints is None else hints]
    for (key, label, path, _), row, record in zip(clips, rows, current, strict=True):
        if not (row["changed"] or row["revisions"]) or record["failed"]:
            continue
        raw = json.loads(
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
                    *flags,
                    path,
                ],
                timeout=90,
            )
        )
        result = measure(raw, words(label))
        timings = raw["timings"]
        stats = timings["windows"]
        if (
            stats["spelling_checks"],
            stats["spelling_revisions"],
            timings["low_confidence_windows"],
            stats["decoded_samples"],
        ) != (
            row["searches"],
            row["revisions"],
            row["after_warned"],
            record["decoded"],
        ) or words(result["text"]) != words(record["output"]):
            raise ValueError(f"Changed timed result {key}")


def main(args):
    if len(args) != 5 or args[1] not in HASHES:
        sys.exit("Usage: names.py q8|q5 BEFORE AFTER OUTPUT")
    cp = args[1]
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        sys.exit("Set ASR_MODEL to the requested checkpoint")
    old, new, out = map(lambda path: Path(path).resolve(), args[2:])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g, hints in NAMES.items():
        clips = items(g, 0, out)
        a = capture(old, clips, out / f"before-{cp}-{g}", ["--hotword", hints])
        b = capture(new, clips, out / f"after-{cp}-{g}", ["--hotword", hints])
        batch = list(compare(g, clips, a, b))
        controls(new, g, clips, batch, b)
        rows.extend(batch)
        print(cp, g, report(batch))
    print(cp, report(rows))
    write(rows, out / f"{cp}.csv")


if __name__ == "__main__":
    main(sys.argv)
