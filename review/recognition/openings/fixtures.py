"""Generate matched changed-word and unchanged-word recordings on macOS."""

import hashlib
import json
import sys
from pathlib import Path

voices = ["Samantha", "Daniel", "Karen", "Moira", "Aman"]
pairs = [
    ("Left", "Right"),
    ("Right", "Left"),
    ("Last", "Right"),
    ("Wait", "Go"),
    ("Stop", "Start"),
    ("Up", "Down"),
]


def plans():
    for voice in voices:
        for word, other in pairs:
            for count in (3, 4, 5):
                prefix = ", ".join([word] + [word.lower()] * (count - 1))
                for kind, tail in (("change", other), ("same", word)):
                    yield voice, word, count, kind, f"{prefix}. {tail}. Please listen."
                yield voice, word, count, "joined", f"{prefix}, {word.lower()}. Please listen."


def transfer():
    for voice in ("Tessa", "Rishi", "Tara"):
        for word, other, closing in (
            ("Go", "Stop", "Call me back."),
            ("Yes", "No", "Check the time."),
            ("Red", "Blue", "Take the next one."),
        ):
            for count in (3, 4, 5):
                prefix = ", ".join([word] + [word.lower()] * (count - 1))
                for kind, tail in (("change", other), ("same", word)):
                    yield voice, word, count, kind, f"{prefix}. {tail}. {closing}"


def singles():
    for voice in [*voices, "Tessa", "Rishi", "Tara"]:
        for word in ("Help", "Hell", "Held", "Hello", "Health", "Hope", "Hill", "Hold"):
            yield voice, word, 1, "single", word + "."


def select(args):
    if args == ["--transfer"]:
        return transfer
    if args == ["--singles"]:
        return singles
    if args:
        raise ValueError("Use --transfer, --singles, or no switch")
    return plans


if __name__ == "__main__":
    sys.path.insert(0, "review/round12")
    from experiments import say, wav

    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = select(sys.argv[2:])
    for i, (voice, word, count, kind, text) in enumerate(cases()):
        name = f"case{i:03}"
        data = wav(say(voice, text))
        (root / (name + ".wav")).write_bytes(data)
        rows.append(
            dict(
                name=name,
                voice=voice,
                word=word,
                count=count,
                kind=kind,
                text=text,
                sha=hashlib.sha256(data).hexdigest(),
            )
        )
    (root / "cases.json").write_text(json.dumps(rows, indent=2) + "\n")
