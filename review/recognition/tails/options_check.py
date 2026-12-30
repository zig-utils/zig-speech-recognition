"""Check caller controls, timestamp opt-in and full-context word alignment."""

from pathlib import Path
import hashlib
import sys

from tails import HASHES, capture, inputs, model, fixtures

sys.path.insert(0, "review/recognition/clauses")
from modes import timed
from quiet import unchanged


def main(cp, before, after, root):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError(cp)
    folder = root / f"options-{cp}"
    folder.mkdir(parents=True, exist_ok=True)
    keys = {"3570-5694-0013", "4992-41797-0003", "5142-36586-0002", "6829-68769-0041"}
    clips = [c for batch in inputs(cp, root).values() for c in batch if c[0] in keys]
    clips.extend(c for c, _, _ in fixtures(folder) if c[0] in ("1-4-10018", "3-4-18"))
    if len(clips) != 6:
        raise ValueError("Missing control inputs")
    common = ["--word-timestamps"]
    for i, flags in enumerate(
        (
            ["--beam-size", "1"],
            ["--beam-size", "2"],
            ["--beam-size", "3"],
            ["--without-timestamps"],
            ["--diarize"],
            ["--best-of", "2"],
            ["--hotword", "lighthouse"],
            ["--hotword", "Irene,Matilda"],
            ["--prompt", "A reading."],
        )
    ):
        a = capture(before, clips, folder / f"old-{i}", common + flags)
        b = capture(after, clips, folder / f"new-{i}", common + flags)
        unchanged(clips, a, b)

    normal = capture(after, clips, folder / "default", common)
    zero = capture(
        after, clips, folder / "zero", common + ["--hotword", "lighthouse", "--hotword-boost", "0"]
    )
    unchanged(clips, normal, zero)
    paths = {c[0]: c[2] for c in clips}
    for key in ("3570-5694-0013", "4992-41797-0003"):
        result = timed(after, paths[key])
        separate = timed(after, paths[key], "--no-dynamic-ctx", "--beam-size", "2")
        if len(result) != 1 or not result[0][3] or result[0][1:3] != separate[0][1:3]:
            raise ValueError(f"Unexpected closing timestamp for {key}")
        if key == "3570-5694-0013" and result[0] != separate[0]:
            raise ValueError("Full-context alignment did not follow the accepted text")
        if key == "4992-41797-0003" and result[0][0] != timed(before, paths[key])[0][0]:
            raise ValueError("Timing change replaced the original wording")
    print(cp, "nine caller settings, zero boost and two independent alignments passed")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
