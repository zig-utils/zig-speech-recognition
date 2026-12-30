"""Append distinct quiet answers and repeats to human speech."""

import array
import hashlib
from pathlib import Path
import sys
import wave

from boundaries import HASHES, capture, compare, model, recordings, totals, words, write

# End of the source utterance and lead-in to retain for each answer, in ms.
SOURCE = {
    "1272-135031-0022": 2630,
    "6930-81414-0008": 5570,
    "4970-29095-0000": 2660,
    "4446-2273-0014": 2260,
}
ANSWERS = {
    "7127-75947-0004": 480,
    "8555-292519-0002": 470,
    "2094-142345-0041": 150,
    "672-122797-0049": 270,
}


def pcm(path):
    with wave.open(str(path), "rb") as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, 16000):
            raise ValueError(path)
        return reader.readframes(reader.getnframes())


def fixtures(out):
    chosen = {
        c[0]: c
        for g in ("read", "tune", "hold", "fresh")
        for c in recordings(g, out)
        if c[0] in SOURCE or c[0] in ANSWERS
    }
    for i, (key, end) in enumerate(SOURCE.items(), 1):
        _, label, path, _ = chosen[key]
        prefix = pcm(path)[: 16 * 2 * end]
        for j, (answer, start) in enumerate([*ANSWERS.items(), (key, 0)], 1):
            _, response, file, _ = chosen[answer]
            audio = prefix if answer == key else pcm(file)[16 * 2 * start :]
            samples = array.array("h", audio)
            if sys.byteorder != "little":
                samples.byteswap()
            for gap in (0, 100, 300):
                for db in (0, 18):
                    gain = 10 ** (-db / 20)
                    data = array.array("h", (round(x * gain) for x in samples))
                    if sys.byteorder != "little":
                        data.byteswap()
                    name = f"{i}-{j}-{100 * gap + db}"
                    dest = out / (name + ".wav")
                    with wave.open(str(dest), "wb") as w:
                        w.setparams((1, 2, 16000, 0, "NONE", ""))
                        w.writeframes(prefix + bytes(gap * 32) + data.tobytes())
                    info = dict(source=key, reply=answer, pause_ms=gap, attenuation_db=db)
                    yield (
                        (
                            name,
                            label + " " + response,
                            dest,
                            hashlib.sha256(dest.read_bytes()).hexdigest(),
                        ),
                        info,
                        words(response),
                    )


def main(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong checkpoint")
    out.mkdir(exist_ok=True, parents=True)
    clips, meta, answers = zip(*fixtures(out))
    a = capture(before, clips, out / "prior-replies")
    b = capture(after, clips, out / "new-replies")
    rows = list(compare("reply", clips, a, b))
    for r, m, suffix, old, new in zip(rows, meta, answers, a, b, strict=True):
        r.update(m)
        for side, data in (("before", old), ("after", new)):
            r[side + "_suffix"] = int(words(data["output"])[-len(suffix) :] == suffix)
        if r["before_suffix"] and not r["after_suffix"]:
            raise ValueError(f"Lost answer {r['id']}")
    print(totals(rows))
    write(rows, out / "replies.csv")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in HASHES:
        sys.exit("Usage: replies.py q8|q5 BEFORE AFTER OUTPUT")
    main(sys.argv[1], *map(Path, sys.argv[2:]))
