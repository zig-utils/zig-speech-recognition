"""Compare repeated and contrasting sibilant words from four local macOS voices."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import wave

from challenges import bounds

VOICES = ("Daniel", "Karen", "Moira", "Samantha")
PAIRS = (
    ("Six", "Six"),
    ("Six", "Seven"),
    ("Sit", "Sit"),
    ("Sit", "Stay"),
    ("Save", "Save"),
    ("Save", "Safe"),
    ("Soup", "Soup"),
    ("Soup", "Suit"),
)


def render(voice, word):
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "voice.aiff"
        subprocess.run(["say", "-v", voice, "-r", "160", "-o", file, word + "."], check=True)
        audio = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", file, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
        )
    lo, hi = bounds(audio)
    return audio[lo * 2 : hi * 2]


def pairs(out):
    folder = out / "pairs"
    folder.mkdir(exist_ok=True, parents=True)
    for i, voice in enumerate(VOICES, 1):
        rendered = {
            word: render(voice, word) for word in sorted({w for pair in PAIRS for w in pair})
        }
        for j, (a, b) in enumerate(PAIRS, 1):
            key = f"{i}-{j}"
            file = folder / f"{key}.wav"
            with wave.open(str(file), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", ""))
                writer.writeframes(rendered[a] + bytes(3200) + rendered[b])
            yield key, a + " " + b, file, hashlib.sha256(file.read_bytes()).hexdigest()


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    rendered = list(pairs(folder))
    with (folder / "pairs/pairs.tsv").open("w") as f:
        for key, label, _, _ in rendered:
            print(key, label, sep="\t", file=f)
