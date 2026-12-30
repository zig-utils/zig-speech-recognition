"""Run the window scheduler on the reply edits and all of LibriSpeech test-clean."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

from answers import HERE, selected_files, trials, turns


def recordings(archive, folder):
    seen = set()
    for pauses in (False, True):
        name = "pauses-q8.csv" if pauses else "q8.csv"
        expected = turns.table(HERE / name)
        items = trials("q8", folder, archive, pauses=pauses)
        for (_, (key, _, path, digest)), row in zip(items, expected, strict=True):
            if key != row["id"] or digest != row["sha"]:
                raise ValueError(f"Unexpected edit {key}")
            if digest not in seen:
                seen.add(digest)
                yield path.read_bytes()
    if len(seen) != 102:
        raise ValueError("Expected 102 distinct edited recordings")
    yield from originals(archive)


def originals(archive):
    sources = {}
    for name, data in selected_files(archive, None):
        if name in sources:
            raise ValueError(f"Duplicate source {name}")
        sources[name] = hashlib.sha256(data).hexdigest()
        yield data
    manifest = "".join(f"{key} {digest}\n" for key, digest in sorted(sources.items()))
    expected = "f485f1a7086a311d49989b589759d62c807a4043f5f87f786f80b10b01a9e610"
    if len(sources) != 2620 or hashlib.sha256(manifest.encode()).hexdigest() != expected:
        raise ValueError("Expected the complete LibriSpeech test-clean FLAC set")


def run(exe, archive):
    with (
        tempfile.TemporaryDirectory() as folder,
        subprocess.Popen([exe.resolve()], stdin=subprocess.PIPE) as process,
    ):
        with process.stdin as stream:
            for data in recordings(archive, Path(folder)):
                stream.write(len(data).to_bytes(4, "little"))
                stream.write(data)
        if process.wait():
            raise RuntimeError("Window check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("archive", type=Path)
    run(**vars(parser.parse_args()))
