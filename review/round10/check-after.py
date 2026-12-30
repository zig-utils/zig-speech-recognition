"""Check cross-mode invariants in saved Round 10 reruns. No models needed."""
from collections import Counter
from pathlib import Path
import csv
import json
import re
import sys

here = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "after"


def lines(name):
    return (root / name).read_text().splitlines()


def records(name):
    return [json.loads(row) for row in lines(name + ".jsonl")]


def markers(text):
    return re.findall(r"\[REDACTED:[A-Z]+\]", text)


with (here / "implementation.csv").open() as f:
    rows = list(csv.DictReader(f))
with (here / "findings.csv").open() as f:
    source = list(csv.DictReader(f))
assert len(source) == len(rows) == 220
for rank, (before, row) in enumerate(zip(source, rows), 1):
    assert int(row["Rank"]) == rank
    assert all(row[k] == before[k] for k in ["Rank", "Priority", "Area", "Finding"])
    assert row["Status"] in ("Implemented", "Partial")
    for path in row["Implementation"].split(", "):
        assert (here.parents[1] / path).is_file(), path
    for path in row["Evidence or reproduction"].split(", "):
        assert (here / path).is_file() or (here.parents[1] / path).is_file(), path
print("Ranks", Counter(row["Status"] for row in rows))

privacy = lines("privacy.txt")
group = lines("group.txt")
assert len(privacy) == len(group) == 160
schedules = 0
for t, g in zip(privacy, group):
    category, raw, full, diff, *_ = t.split("\t")
    assert diff.startswith("0/"), (raw, diff)
    schedules += int(diff.split("/")[1])
    label, original, baseline, live = g.split("\t")
    assert (category, raw, full) == (label, original, baseline)
    assert markers(full) == markers(live), (raw, live)
assert schedules == 13016
timed = lines("timed.txt")
assert len(timed) == 24
for batch, live in zip(timed[::2], timed[1::2]):
    assert batch.replace("live=false", "live=true") == live
    assert markers(batch), batch
print("Matched text schedules", schedules, "grouped outputs", len(group), "timed pairs", len(timed)//2)
cases = {tuple(row.split("\t")[:3]): row.split("\t")[3] for row in lines("score.txt")}
for ref, hyp, matches in [("1:00", "one o'clock", "true"), ("5 km/h", "five kilometres per hour", "true"),
                          ("1/2", "1 2", "false"), ("3:2", "3 2", "false"),
                          ("one fourth place", "0.25 place", "false"), ("room zero zero seven", "room 7", "false")]:
    assert cases["en", ref, hyp] == matches
media = records("media")
assert len(media) == 32
for label, file, pipe, strict_file, strict_pipe in media:
    assert file[:2] == pipe[:2] and strict_file[:2] == strict_pipe[:2], label
    if strict_file[0]:
        assert strict_file[2] == strict_pipe[2], label
for flag, status, out, err in records("bench"):
    if "--threads 1 -t 2" in flag:
        assert status and "Conflicting" in err
    if flag in ("samples 1", "samples 15"):
        data=json.loads(out)
        assert data["compute_rtf"] is None and data["wall_rtf"] is None
conversions = records("convert")
assert len(conversions) == 32
assert len({(row["fixture"],row["container"],row["quantization"]) for row in conversions}) == 32
for row in conversions:
    assert row["containers_agree"], row
    if row["quantization"] == "q8_0":
        assert row["exact"] and row["segments_match"]
print("Matched file/pipe cases", len(media), "conversion cases", len(conversions))

training = {}
for row in lines("train.txt"):
    if row.startswith(("reuse", "completed", "isolated", "activity")):
        name, result, data = row.split(" ", 2)
        # The fixture truncates expected error diagnostics to 160 bytes.
        training[name] = data if name == "isolated" else json.JSONDecoder().raw_decode(data.strip())[0]
        assert int(result) == int(name == "isolated")
assert training["completed"]["training_loss_source"] == "checkpoint"
assert '"kind":"InsufficientActivity"' in training["isolated"]
assert training["activity"]["training_active_frames"] >= 5
for budget in [0,1,64]:
    off, on = (training[f"reuse{budget}-{n}"] for n in [0,128])
    for field in ["online_token_loss", "validation_token_loss", "training_id", "validation_id"]:
        assert off[field] == on[field]
    for field in ["encoder_cache_hits", "validation_encoder_cache_hits"]:
        assert off[field] == 0 and on[field] == 1
print("Matched repeated-row losses and identities at all three mel budgets")

def words(text):
    return re.findall("[a-z]+", text.lower().replace("’", "").replace("'", ""))


parity = records("parity")
assert len(parity) == 14 and len({r[3] for r in parity}) == 1
for _, target, mode, _, result, *_ in parity:
    assert words(result) == words(target), (mode, result)
for target, mode, flags, _, _, result, *_ in records("live"):
    assert mode == "live" and words(result) == words(target), (flags, result)
for target, mode, flags, _, _, result, *_ in records("focused"):
    if mode == "q8" or target.startswith("Stop"):
        assert words(result) == words(target), (target, flags, result)
print("Matched 14 negation comparisons and both live step sizes")
pairs = [r for r in records("speech") if r[2] == "--diarize" and " One, two," in r[0]]
assert len(pairs) == 27
for left in ["Samantha", "Daniel", "Karen"]:
    counts = []
    for right in ["Samantha", "Daniel", "Karen"]:
        group = [r for r in pairs if r[0].startswith(left) and r[0].endswith(right)]
        assert len(group) == 3
        counts.append(sum(r[7]["assigned"] == 1 + (left != right) for r in group))
    print("Earlier correct speaker counts for", left, counts)

for corpus_case, status in [("reordered recovery",0), ("grouped",0), ("display overrun",1), ("partial",1), ("merged",1), ("bad timings",1)]:
    assert any(row.startswith(f"{corpus_case} {status} ") for row in lines("corpus.txt")), corpus_case
print("Matched grouped captions, key order and negative corpus controls")

commands = records("commands")
assert len(commands) == 18
for target in {r['target'] for r in commands}:
    subset = [r for r in commands if r['target'] == target]
    assert len(subset) == 3 and len({r['pcm'] for r in subset}) == 1
print("Command errors by target", Counter(r['target'] for r in commands if r['errors']))
beats = records("beats")
assert len(beats) == len({(r["voice"],r["count"],r["cap"]) for r in beats}) == 18
for row in beats:
    if row["cap"]:
        assert max(row["widths"]) <= row["cap"]
        assert any(other["cap"] == 0 and other["pcm"] == row["pcm"] for other in beats)
print("Rhythm errors by target count and cap", Counter((r["count"],r["cap"]) for r in beats if r["edits"]))

print("Above results describe the earlier reruns. See review/round10/completion/check.py for the final targeted comparisons.")
