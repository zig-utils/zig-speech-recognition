"""Check single and doubled utterances at several speech rates and levels."""

import array
import hashlib
from pathlib import Path
import sys
import wave

sys.path.insert(0, "review/recognition/omissions")
from boundaries import HASHES, capture, inputs, model
from replies import pcm

FOCUS = ("7021-85628-0006", "1188-133604-0035")
# Twelve fast utterances from different readers plus the two development cases.
SOURCES = FOCUS + (
    "237-134500-0007",
    "7176-92135-0033",
    "8555-284447-0022",
    "4446-2271-0005",
    "1284-1180-0022",
    "2094-142345-0018",
    "3570-5694-0012",
    "7729-102255-0013",
    "1580-141083-0048",
    "5142-33396-0009",
    "1995-1837-0022",
    "2830-3980-0028",
)
# Playback speed in percent, gap in milliseconds and attenuation of the last copy.
# A negative gap denotes a single reading.
CASES = (
    (100, -1, 12),
    (100, -1, 30),
    (100, -1, 48),
    (115, -1, 0),
    (100, 0, 0),
    (100, 100, 0),
    (100, 0, 18),
    (100, 100, 18),
    (115, 0, 0),
    (115, 0, 18),
    (130, 0, 0),
    (130, 0, 18),
)


def speed_change(raw, percent):
    data = array.array("h", raw)
    if sys.byteorder != "little":
        data.byteswap()
    if percent == 100:
        return data
    result = array.array("h")
    for i in range(0, (len(data) - 1) * 100, percent):
        start, fraction = divmod(i, 100)
        result.append(round((data[start] * (100 - fraction) + data[start + 1] * fraction) / 100))
    return result


def make_clips(cp, folder):
    source = {k: (ref, path) for k, ref, path, _ in inputs(cp, folder)["short"]}
    out = folder / "controls"
    out.mkdir(exist_ok=True, parents=True)
    for key in SOURCES:
        label, path = source[key]
        raw = pcm(path)
        rates = {rate: speed_change(raw, rate) for rate in {100, 115, 130}}
        for number, (rate, gap, db) in enumerate(CASES):
            data = rates[rate]
            samples = array.array("h")
            if gap >= 0:
                samples.extend(data)
                samples.extend([0] * (gap * 16))
            gain = 10 ** (-db / 20)
            samples.extend(round(x * gain) for x in data)
            if sys.byteorder != "little":
                samples.byteswap()
            name = f"{key}-{number}"
            dest = out / (name + ".wav")
            with wave.open(str(dest), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(samples.tobytes())
            ref = label if gap < 0 else label + " " + label
            yield name, ref, dest, hashlib.sha256(dest.read_bytes()).hexdigest()


if __name__ == "__main__":
    cp, exe, folder, tag = sys.argv[1:]
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    out = Path(folder)
    capture(Path(exe), list(make_clips(cp, out)), out / f"{tag}-{cp}-controls")
