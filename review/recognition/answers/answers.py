"""Measure short, quiet replies outside the last detected speech span."""

import argparse
import hashlib
import sys
import tarfile
import wave
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "syllables"))
from syllables import REPLIES, SOURCES, controls, recordings, turns

# The preceding replay sets the module search path.
# isort: split
import real

# Recording, start and end in milliseconds, index of the spoken reference word.
FINE = ("8555-284447-0016", 100, 780, 0)
INDEED = ("7127-75947-0012", 550, 1180, 0)
VENICE = ("8555-292519-0002", 510, 1300, 0)
EXTRA = (
    ("237-134500-0025", 810, 1450, -1),
    ("1089-134691-0018", 1740, 2410, -1),
    FINE,
    INDEED,
    ("237-134500-0025", 500, 790, 0),
    VENICE,
)
PAUSED = (("2094-142345-0041", 510, 1250, 0), FINE, INDEED, VENICE)
FIRST = ("237-134500-0019", "1089-134686-0010", "8463-294825-0005")


def selected_files(archive, names):
    """Read selected members without writing archive paths to disk."""

    def wanted(name):
        return name.endswith(".flac") if names is None else name in names

    def checked(name, size, opener, info):
        if not 0 < size <= 1 << 20:
            raise ValueError(f"Unexpected member size for {name}")
        with opener(info) as source:
            data = source.read(size)
            if len(data) != size:
                raise ValueError(f"Incomplete archive member {name}")
            return data

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                name = Path(info.filename).name
                if wanted(name):
                    yield name, checked(name, info.file_size, z.open, info)
    else:
        with tarfile.open(archive, "r|gz") as tar:
            for info in tar:
                name = Path(info.name).name
                if info.isfile() and wanted(name):
                    yield name, checked(name, info.size, tar.extractfile, info)


def source_members(archive, keys):
    """Select exactly one recording and one label per requested utterance."""
    names = {key + ".flac" for key in keys}
    names.update(key.rsplit("-", 1)[0] + ".trans.txt" for key in keys)
    files = {}
    for name, raw in selected_files(archive, names):
        if name in files:
            raise ValueError(f"Repeated recording or transcript {name}")
        files[name] = raw
    if missing := names - files.keys():
        raise ValueError(f"Missing recording or transcript {sorted(missing)}")
    labels = {}
    for name in names:
        if name.endswith(".trans.txt"):
            for line in files[name].decode().splitlines():
                key, text = line.strip().split(" ", 1)
                if key in keys:
                    if key in labels:
                        raise ValueError(f"Repeated reference {key}")
                    labels[key] = text
    if labels.keys() != keys:
        raise ValueError("Missing recording reference")
    return files, labels


def archive_inputs(cp, archive, directory, *, pauses=False):
    keys = set(SOURCES) | set(REPLIES) | {key for key, *_ in EXTRA}
    if pauses:
        keys.update(key for key, *_ in PAUSED)
    files, labels = source_members(archive, keys)
    # Check the reference text independently of the generated WAV hashes.
    reference = "".join(f"{k} {v}\n" for k, v in sorted(labels.items()))
    expected = (
        "b6586bda9352c6b7119e719bb36b96480781ffc4bc2d65768726c1c65686675a"
        if pauses
        else "1219873c7d4d26175a1d1731d5a748a55c55b0611312035f31c8df285efaa037"
    )
    if hashlib.sha256(reference.encode()).hexdigest() != expected:
        raise ValueError("Unexpected reply reference text")
    hashes = {r["id"]: r["sha"] for r in turns.table(HERE.parent / "phrases" / f"{cp}.csv")}
    directory.mkdir(exist_ok=True, parents=True)
    inputs = {}
    for key in sorted(keys):
        real.write_clip(None, key, labels[key], files[key + ".flac"], directory=directory)
        path = directory / (key + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"Unexpected source audio {key}")
        inputs[key] = labels[key], path
    return inputs


def trials(cp, out, archive=None, *, pauses=False):
    if archive is None:
        inputs = {
            key: (label, path)
            for items in recordings(cp, out).values()
            for key, label, path, _ in items
        }
    else:
        inputs = archive_inputs(cp, archive, out / "sources", pauses=pauses)
    folder = out / ("pauses" if pauses else "answers")
    if pauses:
        folder.mkdir(exist_ok=True, parents=True)
        yield from edits(inputs, folder, "original", (VENICE,), ((100, 24), (100, 36)))
        yield from edits(inputs, folder, "pause", PAUSED, ((200, 30), (280, 30)))
    else:
        yield from controls(inputs, folder)
        yield from edits(inputs, folder, "additional", EXTRA, ((100, 24), (100, 36)))


def edits(inputs, folder, group, words, variants):
    for speaker, start, stop, index in words:
        reply, source = inputs[speaker]
        word = reply.split()[index]
        audio = turns.pcm(source)[start * 32 : stop * 32]
        for key in FIRST:
            if key.split("-")[0] == speaker.split("-")[0]:
                continue
            label, path = inputs[key]
            first = turns.pcm(path)[: 32 * SOURCES[key]]
            for gap, db in variants:
                name = f"{key}-{word.lower()}-{gap}-{db}"
                target = folder / (name + ".wav")
                with wave.open(str(target), "wb") as f:
                    f.setparams((1, 2, 16000, 0, "NONE", ""))
                    f.writeframes(first + bytes(32 * gap) + turns.attenuate(audio, db))
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                yield group, (name, label + " " + word, target, digest)


def compare(group, clip, a, b):
    (row,) = turns.compare_openings(group, [clip], [a], [b])
    expected = turns.words(clip[1])[-1:]
    before, after = turns.words(a["output"]), turns.words(b["output"])
    row["before_last"] = int(before[-1:] == expected)
    row["after_last"] = int(after[-1:] == expected)
    if a["failed"] or b["failed"] or b["active_frames"] != a["active_frames"]:
        raise ValueError(f"Unexpected detector change for {clip[0]}")
    if row["changed"]:
        if not b["segments"] or not a["segments"]:
            raise ValueError("Missing speech")
        start, end, _, flags = b["segments"][-1]
        if (
            after[:-1] != before
            or len(after) != len(before) + 1
            or b["segments"][:-1] != a["segments"]
            or not a["segments"][-1][1] <= start < end <= b["duration_ms"] / 1000
            or not (flags & 1)
            or b["warning"] != a["warning"] + 1
            or b["decoded"] <= a["decoded"]
        ):
            raise ValueError(f"Unsupported reply for {clip[0]}")
    elif (
        a["segments"] != b["segments"] or a["warning"] != b["warning"] or a["output"] != b["output"]
    ):
        raise ValueError(f"Changed preceding sentence for {clip[0]}")
    return row


def evaluate(cp, before, after, out, archive=None, pauses=False):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(turns.model.read_bytes()).hexdigest() != turns.HASHES[cp]
    ):
        raise ValueError("Expected two builds and the selected model")
    items = list(trials(cp, out, archive, pauses=pauses))
    study = "pauses" if pauses else "answers"
    expected = turns.table(HERE / (f"pauses-{cp}.csv" if pauses else f"{cp}.csv"))
    if [(g, c[0], c[3], len(turns.words(c[1]))) for g, c in items] != [
        (r["group"], r["id"], r["sha"], int(r["words"])) for r in expected
    ]:
        raise ValueError("Unexpected input or label")
    clips = [c for _, c in items]
    old, new = [
        turns.capture(exe, clips, out / f"{study}-{cp}-{side}")
        for exe, side in ((before, "before"), (after, "after"))
    ]
    rows, revised = [], []
    for (group, clip), a, b in zip(items, old, new, strict=True):
        row = compare(group, clip, a, b)
        rows.append(row)
        if row["reviewed"]:
            turns.aligned(before, clip, a)
            turns.aligned(after, clip, b)
        if row["changed"]:
            revised.append(clip[2])
    if not revised:
        raise ValueError("Missing reply recoveries")
    turns.verify_interfaces(after, revised)
    turns.write(rows, out / f"{study}-{cp}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cp", choices=("q8", "q5"))
    for field in ("before", "after", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--archive", type=Path, help="LibriSpeech test-clean tar.gz or ZIP")
    parser.add_argument("--pauses", action="store_true", help="Replay the longer pauses")
    evaluate(**vars(parser.parse_args()))
