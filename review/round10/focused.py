"""Rerun the highest-impact command cases separately from the long sweep."""
import tempfile
from pathlib import Path
from speech import voices, test

with tempfile.TemporaryDirectory() as tmp:
    voices.d = Path(tmp)
    for voice, phrase, settings in [
        ("Samantha", "Don't, don't, don't, don't. Please listen.", [("live",), ("q8",), ("moon",), ("q8", "--beam-size", "3")]),
        ("Daniel", "Right, right, right, right. Please listen.", [("q8",), ("q8", "--beam-size", "2"), ("q8", "--no-vad")]),
        ("Samantha", "Stop. Stop. Stop the car.", [("q8",), ("live",)]),
        ("Daniel", "Left, left, left, left. Please listen.", [("q8", "--beam-size", "2"), ("q8",)]),
    ]:
        audio = voices.say(1, voice, phrase)
        for opts in settings:
            test(phrase, audio, *opts)
