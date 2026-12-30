"""Replay the same fixed command vocabulary on prompted and unprompted audio."""

import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from real import root, trials, words

sys.path.insert(0, "review/round12")
from experiments import say, wav  # noqa: E402

# One application vocabulary for every recording, including distractors.
vocabulary = "stop,resume,play,pause,save,send,call,help,cancel,turn,left,right,end,start"


def main(output):
    source = Path("review/round12/after/speech.jsonl")
    examples = {}
    with tempfile.TemporaryDirectory(dir=root) as folder:
        manifest = Path(folder) / "commands.tsv"
        with manifest.open("w") as out:
            for index, row in enumerate(map(json.loads, source.read_text().splitlines()), 1):
                if row["kind"] not in ("single", "novel") or row["flags"]:
                    continue
                audio = say(row["voice"], row["target"], row["rate"])
                if row["pad"]:
                    audio = bytes(4800) + audio + bytes(8000)
                if hashlib.sha256(audio).hexdigest() != row["pcm"]:
                    raise ValueError(f"Unexpected speech fixture at row {index}")
                key = f"0-0-{index}"
                examples[key] = row
                (manifest.parent / (key + ".wav")).write_bytes(wav(audio))
                print(key, row["target"], sep="\t", file=out)
        if len(examples) != 108:
            raise ValueError("Incomplete command set")
        flags = ["--word-timestamps"]
        baseline = list(trials(manifest, flags))
        prompted = list(trials(manifest, [*flags, "--hotword", vocabulary]))
    counts = Counter()
    with output.open("w", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(
            [
                "row",
                "pcm",
                "in_vocabulary",
                "before_exact",
                "after_exact",
                "before_warned",
                "after_warned",
            ]
        )
        for a, b in zip(baseline, prompted, strict=True):
            if a["id"] != b["id"] or a["sha"] != b["sha"]:
                raise ValueError("Unmatched command trials")
            row = examples[a["id"]]
            known = words(row["target"])[0] in vocabulary.split(",")
            before, after = not a["edits"], not b["edits"]
            counts[known, before, after] += 1
            w.writerow(
                [
                    a["id"].split("-")[-1],
                    row["pcm"],
                    int(known),
                    int(before),
                    int(after),
                    int(bool(a["warning"])),
                    int(bool(b["warning"])),
                ]
            )
    print(counts)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
