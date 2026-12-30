"""Compare similar commands in both directions with the same closing phrase."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import wave

sys.path.insert(0, "review/recognition/openings")
from score import measure, words

PAIRS = (("Right", "Ride"), ("Stop", "Stock"), ("Left", "Last"), ("Go", "No"))
SETS = {
    "development": (["Samantha", "Karen", "Daniel", "Moira", "Aman"], "Please listen."),
    "additional": (["Tessa", "Rishi", "Tara"], "Come back soon."),
    "challenge": (
        ["Eddy (English (US))", "Flo (English (UK))", "Reed (English (US))"],
        "Check the time.",
    ),
    "reserved": (
        [
            "Sandy (English (US))",
            "Shelley (English (UK))",
            "Rocko (English (US))",
            "Grandpa (English (UK))",
        ],
        "Start now.",
    ),
}


def plans():
    for sample, (voices, closing) in SETS.items():
        for voice in voices:
            for pair in PAIRS:
                for word in pair:
                    yield sample, voice, word, ", ".join([word] * 4) + ". " + closing


def prepare(folder):
    sys.path.insert(0, "review/round11/completion")
    from replay import say

    folder.mkdir(parents=True, exist_ok=True)
    for _, voice, word, reference in plans():
        name = folder / (voice + word + ".wav")
        data = say(voice, reference)
        if not data:
            raise ValueError(f"No recording for {voice} {word}")
        with wave.open(str(name), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(data)


def score(folder, before, after):
    expected = {voice + word for _, voice, word, _ in plans()}
    for root, suffix in [(folder, ".wav"), (before, ".json"), (after, ".json")]:
        if {path.stem for path in root.glob("*" + suffix)} != expected:
            raise ValueError(f"Unexpected or missing files under {root}")
    seen = set()
    for sample, voice, word, reference in plans():
        stem = voice + word
        with wave.open(str(folder / (stem + ".wav"))) as file:
            if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, 16000):
                raise ValueError(f"Unexpected audio format for {stem}")
            pcm = file.readframes(file.getnframes())
            if not pcm or len(pcm) != file.getnframes() * 2:
                raise ValueError(f"Truncated or empty recording for {stem}")
        digest = hashlib.sha256(pcm).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate recording for {stem}")
        seen.add(digest)
        row = dict(
            sample=sample,
            voice=voice,
            word=word,
            reference=reference,
            pcmHash=digest,
        )
        for prefix, root in [("before", before), ("after", after)]:
            result = json.loads((root / (stem + ".json")).read_text())
            if abs(result["duration"] - len(pcm) / 32000) > 0.001:
                raise ValueError(f"Duration mismatch for {stem}")
            measured = measure(result, words(reference))
            for key in ("text", "edits", "warned"):
                row[prefix + "_" + key] = measured[key]
            windows = result["timings"]["windows"]
            for key in ("decoded_samples", "retry_count"):
                value = windows[key]
                if type(value) is not int or value < 0:
                    raise ValueError(f"Invalid {key} for {stem}")
                row[prefix + "_" + key] = value
        yield row


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    elif len(sys.argv) == 5:
        rows = list(score(*map(Path, sys.argv[1:4])))
        with Path(sys.argv[4]).open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        sys.exit("Usage: pairs.py prepare AUDIO | pairs.py AUDIO BEFORE AFTER SCORES.csv")
