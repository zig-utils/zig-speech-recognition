"""Check caller choices on every revised recording."""

import hashlib
import sys
from pathlib import Path

from phrases import HASHES, corpus, model, table

sys.path.insert(0, "review/recognition/agreement")
from agreement import capture
from real import edit, words

PROMPT = ("--prompt", "A reading.")
TARGET = "7176-92135-0008"


SETTINGS = (
    ("--beam-size", "1"),
    ("--beam-size", "2"),
    ("--beam-size", "3"),
    PROMPT,
    ("--hotword", "lighthouse"),
    ("--hotword", "Laurence,Isabel"),
    ("--without-timestamps",),
    ("--diarize",),
    ("--best-of", "2"),
)


def stable(a, b):
    for k in ("text", "segments"):
        if a[k] != b[k]:
            raise ValueError(f"Changed {k}")
    # Verbose JSON omits the optional words array on an empty transcript.
    if ("words" in a) != ("words" in b) or a.get("words") != b.get("words"):
        raise ValueError("Changed word alignment")
    if a["text"].strip() and not a.get("words"):
        raise ValueError("Missing word alignment")
    for k in ("low_confidence_windows", "search_disagreements"):
        if a["timings"][k] != b["timings"][k]:
            raise ValueError(f"Changed {k}")
    for k in (
        "lexical_checks",
        "lexical_revisions",
        "decoded_samples",
        "warning_events",
        "warned_ms",
    ):
        if a["timings"]["windows"][k] != b["timings"]["windows"][k]:
            raise ValueError(f"Changed {k}")


def recovered(clip, a, b):
    key, ref, _, _ = clip
    old, new = [r["timings"]["windows"] for r in (a, b)]
    if (
        a["text"].strip()
        or a.get("words")
        or a["segments"]
        or not ref
        or not b["text"].strip()
        or not b.get("words")
        or not b["timings"]["low_confidence_windows"]
        or not any(s["warning_flags"] & 2 for s in b["segments"])
        or b["timings"]["search_disagreements"] != a["timings"]["search_disagreements"] + 1
        or new["confirmed_recoveries"] != old["confirmed_recoveries"] + 1
        or new["quality_checks"] - old["quality_checks"] not in (2, 3)
        or new["decoded_samples"] != old["decoded_samples"]
        or edit(words(ref), words(b["text"]))[0] >= len(words(ref))
    ):
        raise ValueError(f"Invalid prompted recovery for {key}")


def main(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    changed = {
        (r["group"], r["id"], r["sha"]) for r in table(out / f"{cp}.csv") if int(r["changed"])
    }
    examples = [
        (c, None)
        for g, clips in corpus(cp, out).items()
        for c in clips
        if (g, c[0], c[3]) in changed
    ]
    if len(examples) != len(changed) or not examples:
        raise ValueError("Missing changed cases")
    for flags in SETTINGS:
        for (clip, _), a, b in zip(
            examples, capture(before, examples, flags), capture(after, examples, flags), strict=True
        ):
            if (cp, clip[0], flags) == ("q8", TARGET, PROMPT):
                recovered(clip, a, b)
                print(cp, clip[0], flags, "confirmed recovery")
                continue
            try:
                stable(a, b)
            except ValueError as e:
                raise ValueError((clip[0], flags)) from e
            if not a["text"].strip():
                print(cp, clip[0], flags, "empty on both builds")
    zero = ("--hotword", "Isabel,Laurence", "--hotword-boost", "0")
    for a, b in zip(capture(after, examples), capture(after, examples, zero), strict=True):
        stable(a, b)
        if not b["timings"]["windows"]["lexical_revisions"]:
            raise ValueError("Expected default automatic revision with zero boost")
    print(cp, len(examples), "cases", len(SETTINGS), "explicit settings and zero boost passed")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
