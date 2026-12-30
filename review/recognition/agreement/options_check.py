"""Compare the five previously lost warnings with explicit caller-selected settings."""

from pathlib import Path
import sys
import hashlib

from agreement import capture, model, HASHES, sample, compare

SETTINGS = (
    ("--beam-size", "1"),
    ("--beam-size", "3"),
    ("--prompt", "A reading."),
    ("--hotword", "lighthouse"),
    ("--without-timestamps",),
    ("--diarize",),
    ("--best-of", "2"),
)
CASES = {
    "q8": {"4970-29095-0010", "1188-133604-0027", "4446-2275-0011"},
    "q5": {"4970-29095-0010", "6829-68771-0017"},
}


def main(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    examples = [(c, row) for c, row in sample(cp, out) if c[0] in CASES[cp]]
    if len(examples) != len(CASES[cp]):
        raise ValueError("Missing examples")
    for flags in SETTINGS:
        for (clip, prior), a, b in zip(
            examples, capture(before, examples, flags), capture(after, examples, flags), strict=True
        ):
            if any(a[k] != b[k] for k in ("text", "segments", "words")):
                raise ValueError((clip[0], flags))
            for name in ("low_confidence_windows", "search_disagreements"):
                if a["timings"][name] != b["timings"][name]:
                    raise ValueError((clip[0], flags, name))
            x, y = (r["timings"]["windows"] for r in (a, b))
            for name in ("warning_events", "warned_ms", "continued_endings", "decoded_samples"):
                if x[name] != y[name]:
                    raise ValueError((clip[0], flags, name))
    no_boost = ("--hotword", "lighthouse", "--hotword-boost", "0")
    for (clip, prior), a, b in zip(
        examples, capture(before, examples), capture(after, examples, no_boost), strict=True
    ):
        row = compare(clip, prior, a, b)
        if row["added"] != 1:
            raise ValueError("Expected a continued caption warning")
    print(cp, len(examples), "examples", len(SETTINGS), "settings and zero boost passed")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
