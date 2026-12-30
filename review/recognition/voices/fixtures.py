"""Prepare fixed speaker comparisons from the repository root."""

import array
import hashlib
import json
import struct
import sys
import wave
from pathlib import Path

sys.path.insert(0, "review/round12")
from experiments import say, wav  # noqa: E402

human = Path("zig-out/quality1")
out = Path("zig-out/quality2")
voices = ["Samantha", "Daniel", "Karen", "Moira", "Aman"]
lines = {
    0: "The train to Oxford leaves at noon from platform nine.",
    1: "Please bring the green bag, the green bag, and the blue one.",
    2: "Yes.",
    3: "No.",
    8: "Take me to the airport this afternoon, please.",
}


def prepare_human():
    with (out / "human.bin").open("wb") as dest:
        used = set()
        for split in ["tune", "hold"]:
            items = [
                row.split("\t")[0] for row in (human / (split + ".tsv")).read_text().splitlines()
            ]
            ordered = [key.split("-")[0] for key in items]
            if len(set(ordered)) != 20 or ordered != ordered[:20] * 8 or len(ordered) != 160:
                raise ValueError("Expected eight interleaved rounds of 20 speakers")
            if used.intersection(ordered) or len(set(items)) != 160:
                raise ValueError("Duplicate speaker group or recording")
            used.update(ordered)
            for key in items:
                with wave.open(str(human / (key + ".wav"))) as audio:
                    if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (
                        16000,
                        1,
                        2,
                    ):
                        raise ValueError(key)
                    pcm = audio.readframes(audio.getnframes())
                samples = array.array("h", pcm)
                if sys.byteorder == "big":
                    samples.byteswap()
                cutoff = 0.1 * max(map(abs, samples))
                start = 0
                for i in range(0, len(samples) - 160, 160):
                    frame = samples[i : i + 160]
                    if max(frame) - min(frame) > cutoff:
                        start = i
                        break
                for size in (35200, 8000):
                    part = pcm[2 * start : 2 * (start + size)]
                    dest.write(struct.pack("<I", len(part) // 2))
                    dest.write(part)


def plans():
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            yield f"pair{i}{j}", [(i, 0), (j, 3), (i, 2), (j, 1)]
            yield f"long{i}{j}", [(i, 0), (j, 1), (i, 8)]
            yield f"new{i}{j}", [(i, 0), (j, 3), ((i + 2) % 5, 2), ((j + 3) % 5, 1)]


def prepare_synthetic():
    clips = {
        (i, j): say(voice, text) for i, voice in enumerate(voices) for j, text in lines.items()
    }
    inputs = {}
    repeats = {}
    for key, turns in plans():
        audio = b""
        spans = []
        for i, j in turns:
            clip = clips[i, j]
            spans.append([i, len(audio) / 32, (len(audio) + len(clip)) / 32])
            audio += clip
        blob = wav(audio)
        (out / (key + ".wav")).write_bytes(blob)
        inputs[key] = {"wav": hashlib.sha256(blob).hexdigest(), "turns": spans}
        if key in ("long01", "pair01", "pair10", "pair21", "new12"):
            delay = len(audio) / 32 + 900
            twice = wav(audio + bytes(28800) + audio)
            name = "twice" + key
            (out / (name + ".wav")).write_bytes(twice)
            repeats[name] = {
                "wav": hashlib.sha256(twice).hexdigest(),
                "turns": spans + [[i, a + delay, b + delay] for i, a, b in spans],
            }
    (out / "mixtures.json").write_text(json.dumps(inputs))
    (out / "repeated.json").write_text(json.dumps(repeats))


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "human":
        prepare_human()
    elif sys.argv[1] == "synthetic":
        prepare_synthetic()
    else:
        sys.exit("Use human or synthetic")
