"""Convert binding results to the same per-recording scores as the CLI."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition")
sys.path.insert(0, "review/recognition/openings")
from real import score
from rhythm import MODEL


def collect(manifest, results):
    inputs = [line.split("\t") for line in manifest.read_text().splitlines()]
    if not inputs or len({item[0] for item in inputs}) != len(inputs):
        raise ValueError("Empty or duplicate manifest")
    for (key, reference), row in zip(inputs, results, strict=True):
        if key != row["id"] or row["modelHash"] != MODEL:
            raise ValueError(f"Unexpected ID or model for {key}")
        path = manifest.parent / (key + ".wav")
        if row["hash"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Changed input for {key}")
        yield score(key, reference, row["result"], path)


if __name__ == "__main__":
    for result in collect(Path(sys.argv[1]), map(json.loads, sys.stdin)):
        print(json.dumps(result, ensure_ascii=False), flush=True)
