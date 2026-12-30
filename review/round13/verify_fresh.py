"""Compare today's synthetic fixtures with the frozen Round 13 captures."""

import json
import math
from pathlib import Path
import re
import sys

REFERENCE = Path(__file__).resolve().parent / "after"
NEW_COUNTERS = (
    "quiet_regions",
    "faint_frames",
    "level_scratch_bytes",
    "ending_checks",
    "confirmed_endings",
    "boundary_checks",
    "continued_endings",
    "resumed_phrases",
    "quality_checks",
    "confirmed_recoveries",
    "spelling_checks",
    "spelling_revisions",
    "lexical_checks",
    "lexical_revisions",
    "context_checks",
    "context_revisions",
)
CLOCKS = ("wall_ms", "input_ms", "publish_ms", "vad_ms", "other_ms")


def check_output(previous, current, *, measured):
    # The export fixture and synthetic silence should exercise no extra search.
    # Add the expected zeros to the historic record so unknown fields still fail.
    windows = previous["timings"]["windows"]
    for field in NEW_COUNTERS:
        windows[field] = 0
        if type(current["timings"]["windows"][field]) is not int:
            raise ValueError(f"Expected an integer counter for {field}")
    if measured:
        for a, b, keys in (
            (previous, current, ("processing_ms", "rtf")),
            (previous["timings"], current["timings"], CLOCKS),
        ):
            for key in keys:
                value = b[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid timing for {key}")
                a[key] = value
    if previous != current:
        raise ValueError("Changed output fields")


def check_cli(a, b):
    if a[:2] != b[:2] or len(b) != 4:
        raise ValueError("Changed command or exit status")
    for old, new in zip(a[2:], b[2:], strict=True):
        for left, right in zip(old.splitlines(), new.splitlines(), strict=True):
            if left.startswith("{") and '"timings":' in left:
                check_output(json.loads(left), json.loads(right), measured=True)
            elif left.startswith("[asr] ") and " proc=" in left:
                # Keep duration, language and segment count in the comparison.
                clock = r"\b(proc|rtf|other)=[0-9]+(?:\.[0-9]+)?"
                if re.sub(clock, r"\1=*", left) != re.sub(clock, r"\1=*", right):
                    raise ValueError("Changed CLI statistics")
            elif left != right:
                raise ValueError("Changed CLI output")


def verify(folder):
    for name in ("signals.txt", "client.jsonl", "policies.txt"):
        if (REFERENCE / name).read_bytes() != (folder / name).read_bytes():
            raise ValueError(f"Changed {name}")
    for name in ("probe.txt", "profile.txt", "cli.jsonl"):
        old, new = [(p / name).read_text().splitlines() for p in (REFERENCE, folder)]
        for i, (left, right) in enumerate(zip(old, new, strict=True), 1):
            try:
                if name == "cli.jsonl":
                    check_cli(json.loads(left), json.loads(right))
                elif left.startswith("render\tverbose_json\t"):
                    prefix = "render\tverbose_json\t"
                    if not right.startswith(prefix):
                        raise ValueError("Missing verbose export")
                    a, b = [json.loads(json.loads(s[len(prefix) :])) for s in (left, right)]
                    check_output(a, b, measured=False)
                elif left != right:
                    raise ValueError("Changed probe output")
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Mismatch in {name} on line {i}") from error
        print(name, len(new), "rows verified")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
