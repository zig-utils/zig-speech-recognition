"""Generate non-speech controls without requiring audio downloads."""

from pathlib import Path
import array
import hashlib
import json
from math import sin, pi
import random
import subprocess
import sys
import tempfile
import wave

from quiet import HASHES, model, write
from levels import words


def fixtures(dest):
    dest.mkdir(exist_ok=True, parents=True)
    for amp in (6, 10, 16, 24, 8, 14, 20, 29, 9, 13, 18, 27):
        extra = amp in (8, 14, 20, 29)
        reserved = amp in (9, 13, 18, 27)
        series = {}
        rng = random.Random(3967 if reserved else 9013 if extra else 1701)
        drift = rumble = 0
        for i in range(48000):
            time = i / 16000
            t = time * 2 * pi
            env = (0.05 + 0.95 * sin(1.6 * t) ** 4) if 0.2 < time < 2.75 else 0
            w = rng.uniform(-1, 1)
            drift = 0.9 * drift + 0.1 * w
            rumble = 0.985 * rumble + 0.015 * w
            signals = dict(
                silence=0,
                click=int(i == 15000),
                tone=sin(220 * t),
                pulse=env * sin(250 * t),
                buzzer=env * (-1 if i % 104 < 52 else 1),
                sweep=env * sin((90 + 90 * time) * t),
                hum=env * (sin(60 * t) + 0.4 * sin(120 * t)),
                clicks=env * int(i % 353 == 0),
                chord=env * (sin(260 * t) + sin(330 * t) + sin(392 * t)),
                white=w,
                hiss=w * env,
                wind=rumble * env,
                room=drift * env,
                alternating=env * sin((200 if i % 16000 < 8000 else 320) * t),
                crackle=env * w * int(i % 13 == 0),
            )
            if extra:
                gain = (0.5 + 0.5 * sin(2.3 * t)) ** 3 if 0.1 < time < 2.85 else 0
                signals = dict(
                    siren=gain * sin(375 * t + 100 * sin(1.4 * t)),
                    fan=gain * (0.35 * drift + sin(83 * t) + 0.3 * sin(166 * t)),
                    switch=gain * (1 if i % 130 < 30 else -1),
                    static=w * (1 if (i // 1200) % 3 == 0 else 0.02),
                    rattle=gain * w * int(i % 47 < 4),
                    dial=gain * (sin(697 * t) + sin(1209 * t)),
                    mains=gain * (sin(50 * t) + 0.3 * sin(150 * t) + 0.05 * w),
                    rustle=gain * (rumble + 0.15 * drift),
                )
            if reserved:
                gate = 0.5 + 0.5 * sin(1.19 * t + 0.7)
                beat = (i % 5600) / 5600
                signals = dict(
                    triangle=gate * (abs((i % 90) / 22.5 - 2) - 1),
                    bell=(1 - beat) ** 6 * (sin(487 * t) + 0.6 * sin(733 * t)),
                    whirr=gate * (sin(122 * t) + 0.3 * sin(244 * t) + 0.07 * w),
                    patter=w * max(0, 1 - 8 * beat),
                    flutter=sin(560 * t + 0.7 * sin(15 * t)) * gate**4,
                    friction=drift * (0.08 + 0.92 * gate**2),
                )
            for k, v in signals.items():
                series.setdefault(k, []).append(v)
        for k, x in series.items():
            path = dest / f"{amp}-{k}.wav"
            gain = amp / (max(map(abs, x)) or 1)
            y = array.array("h", (round(gain * v) for v in x))
            if sys.byteorder == "big":
                y.byteswap()
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(y.tobytes())
            yield path


def collect(exe, files):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        subprocess.run(
            [
                exe,
                "transcribe",
                "-t",
                "4",
                "-m",
                model,
                "-f",
                "verbose_json",
                "--output-dir",
                dest,
                *files,
            ],
            capture_output=True,
            timeout=600,
            check=True,
        )
        return [json.loads((dest / (p.stem + ".json")).read_text()) for p in files]


def publish(old, new, out):
    files = list(fixtures(out / "noise"))
    rows = []
    for p, a, b in zip(files, collect(old, files), collect(new, files), strict=True):
        peak, name = p.stem.split("-")
        row = dict(
            group="reserved"
            if int(peak) in (9, 13, 18, 27)
            else "additional"
            if int(peak) in (8, 14, 20, 29)
            else "development",
            signal=name,
            level=peak,
            sha=hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        for tag, r in (("before", a), ("after", b)):
            w = r["timings"]["windows"]
            row[tag + "_text"] = int(bool(r["text"].strip()))
            row[tag + "_words"] = len(words(r["text"]))
            row[tag + "_decoded"] = w["decoded_samples"]
            row[tag + "_active"] = w["active_frames"]
        rows.append(row)
    write(rows, out / "noise.csv")
    for g in ("development", "additional", "reserved"):
        batch = [r for r in rows if r["group"] == g]
        for side in ("before", "after"):
            print(
                g,
                side,
                len(batch),
                [
                    sum(r[side + "_" + key] > 0 for r in batch)
                    for key in ("decoded", "text", "words")
                ],
            )


if __name__ == "__main__":
    if len(sys.argv) != 4 or hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        sys.exit("Usage with Tiny English Q8: noise.py BEFORE AFTER OUTPUT")
    publish(*(Path(arg).resolve() for arg in sys.argv[1:]))
