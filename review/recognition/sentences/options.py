"""Check quality confirmations and caller controls on a repeated chapter heading."""

from pathlib import Path
import sys

from trials import inputs, measure, model, words

sys.path.insert(0, "review/recognition/context")
from endings import transcribe


def run(root):
    key = "5142-36600-0000"
    _, label, path, _ = next(r for r in inputs("tune", root) if r[0] == key)
    for flags in ([], ["--beam-size", "2"], ["--beam-size", "3"]):
        result = transcribe(path, flags)
        t = result["timings"]
        windows = t["windows"]
        if (
            windows["confirmed_recoveries"] != 1
            or windows["quality_checks"] != 2
            or not t["low_confidence_windows"]
            or t["quality_retries"]
            or t["expanded_passes"]
            or measure(result, words(label))["edits"] != 1
        ):
            raise ValueError(f"Unexpected confirmation with {flags}")
    controls = [
        ["--beam-size", "1"],
        ["--without-timestamps"],
        ["--prompt", "Reading."],
        ["--hotword", "lighthouse"],
        ["--diarize"],
    ]
    for flags in controls:
        result = transcribe(path, flags)
        windows = result["timings"]["windows"]
        if windows["quality_checks"] or windows["confirmed_recoveries"]:
            raise ValueError(f"Unexpected extra search with {flags}")
    print(f"Verified three warnings and {len(controls)} opt-outs on {model.name}")


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) == 2 else Path("zig-out/quality1"))
