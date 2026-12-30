"""Append contrasting speech after the fading endings under test."""

import array
import hashlib
import sys
import wave

sys.path.insert(0, "review/recognition/omissions")
from boundaries import inputs, words
from replies import pcm

SOURCES = ("6829-68769-0041", "6829-68769-0013", "4992-41797-0003", "5142-36586-0002")
REPLIES = ("1272-141231-0016", "2094-142345-0016", "672-122797-0033", "121-123852-0001")


def bounds(raw):
    samples = array.array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    energy = [sum(s * s for s in samples[i : i + 160]) for i in range(0, len(samples), 160)]
    peak = max(energy, default=0)
    if not peak:
        raise ValueError("No active audio to trim")
    active = [i for i, x in enumerate(energy) if x > peak * 0.0016]
    return max(0, active[0] - 10) * 160, min(len(samples), (active[-1] + 11) * 160)


def challenges(cp, out, replies=REPLIES, levels=(0, 18, 36), group="challenges"):
    selected = {
        c[0]: c for clips in inputs(cp, out).values() for c in clips if c[0] in SOURCES + replies
    }
    folder = out / group
    folder.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(SOURCES, 1):
        _, a, path, _ = selected[key]
        raw = pcm(path)
        end = bounds(raw)[1]
        for j, reply in enumerate(replies, 1):
            _, b, file, _ = selected[reply]
            response = pcm(file)
            start = bounds(response)[0]
            audio = array.array("h", response[start * 2 :])
            if sys.byteorder != "little":
                audio.byteswap()
            for gap in (0, 200):
                for db in levels:
                    gain = 10 ** (-db / 20)
                    quieter = array.array("h", (round(x * gain) for x in audio))
                    if sys.byteorder != "little":
                        quieter.byteswap()
                    name = f"{i}-{j}-{gap * 100 + db}"
                    target = folder / (name + ".wav")
                    with wave.open(str(target), "wb") as w:
                        w.setparams((1, 2, 16000, 0, "NONE", ""))
                        w.writeframes(raw[: 2 * end] + bytes(gap * 32) + quieter.tobytes())
                    clip = (
                        name,
                        a + " " + b,
                        target,
                        hashlib.sha256(target.read_bytes()).hexdigest(),
                    )
                    meta = dict(source=key, reply=reply, pause_ms=gap, attenuation_db=db)
                    yield clip, meta, words(b)
