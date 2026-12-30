# Round 10 completion

The [tracker](../implementation.csv) links the last 13 changes to their code and recordings. Run `python3 review/round10/completion/check.py` at the repository root for the saved comparisons. The [new review](../../../docs/round11.md) also covers failures outside these original targets.

## What changed

| Ranks | Change | Result and limits |
| --- | --- | --- |
| 16 | Reuse completed stream turns. Defer a final fragment shorter than 900 ms during a deterministic sliding decode and keep it pending through silence. | [Paired runs](performance.jsonl) met the median processing budget on two short exchanges. First confirmation for alternating Yes and No still came at flush. |
| 90, 95 | Score the text tokens of short commands, flag isolated repeated predictions and trim digital padding before short-command analysis. | [Padding](padding.jsonl) gave stable text and warnings for four commands at four padding lengths. All seven [Resume paths](parity.jsonl) warned about an incorrect transcript. The signal is conservative. |
| 92, 93 | On a disputed rhythm, cut at a measured pause and decode the disputed tail independently. Check word spans before removing repeats. | [Two search modes](controls.jsonl) each preserved one closing clause on five clips. Right, Left, Go and Wait matched in both modes. Stop became Stock in both. Four independent repetition controls survived including “Wait for me”. |
| 96 | Restore missing pre-roll on a pulsed opening during a Moonshine retry. | [Both original Samantha contractions](moon.jsonl), all three short negatives and all three positive controls matched after case, punctuation and apostrophe normalization. Daniel and Karen still missed the longer negative. |
| 98–101, 103 | Compare pitch distributions and voiced-frame ratios, reuse identical edge windows and align supported switches inside a merged segment. | [All 27 pairs](speakers.jsonl) got the correct speaker count. Nine retained one speaker and 18 switched within 9.6875 ms of the splice. Three returning voices and two exchanges kept their expected labels. Some request words are wrong. |
| 131 | Compare the disputed opening with the last pair of attacks before the closing request. | [Automatic search](beats.jsonl) matched 9/9 phrases, up from 7/9. Explicit greedy matched 6/9, up from 4/9. All three misses were Karen. Each beam limit held. |
| 173 | Share a decode window across matching short lists. Reject a compressed third copy only when all three lexical sequences agree. | [Traced windows](windows.jsonl) cover 59,296 samples once in both builds. The baseline had six adjacent expansions with zero overlap. The candidate used one expansion. All three voices retained both lists. |

### Latency and timing

The budget was median end-to-end processing below clip duration with the same normalized words. The [paired comparison](performance.jsonl) uses three independent CLI launches per build per clip, interleaved on identical input. The exchanges use 500 ms steps. Timing includes startup and machine load. These are processing times for complete recordings supplied as quickly as possible. Interactive latency needs separate measurement.

| Clip | Audio ms | Earlier median ms | Candidate median ms | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Yes, No, Yes, No | 2,566 | 3,276 | 1,978 | 39.6% |
| Six mixed replies | 3,989 | 3,719 | 2,328 | 37.4% |
| One to three twice | 3,706 | 3,487 | 804 | 76.9% |

The repeated list kept ordered word times within the recording. Its first word ended at 740 ms instead of 500 ms. The six-to-one change saved repeated encoder setup even with disjoint spans. The [last stream spot check](live.jsonl) includes a slower alternating run above the budget, so the medians should be remeasured on an idle host.

### Scope of the captures

The [full speech sweep](speech.jsonl) has 154 runs. The [calibration sweep](calibration.jsonl) has 204 lexical comparisons, 27 speaker pairs, three returns and nine sets of live trials. These two captures preceded final retry and warning adjustments. The paired performance run was collected earlier in development. Use the final targeted files above plus [screening](screening.jsonl), [commands](commands.jsonl), [live edges](edges.jsonl) and [parity](parity.jsonl) for overlapping cases. Absolute times vary under contention.

The final single-word screen used three voices, eight targets and three search modes. There were warnings on 14 of 17 errors and on 31 of 55 correct outputs. The narrower Samantha [18-case screen](commands.jsonl) warned on all three Ride substitutions. An alert is a reason to verify a command. Its absence cannot establish that the words were correct. The lexical probe treats digits and number words as different strings.

Speech rows give the case, backend, flags, audio and elapsed milliseconds, transcript, segments, speaker stats, recovery counters and word times. The counter array contains expansion count, joint searches, joint and expanded beam sizes and low-confidence windows. Live rows instead end with events, first confirmation and final cursor in audio milliseconds. File segment and word bounds are in seconds. Parity rows give voice, target, mode, PCM digest, transcript, joint searches, expansions and warnings. The two written negative variants produced identical PCM.

### Reproduce

Use the [CPU setup and model prerequisites](../README.md). Run from the repository root on macOS with Samantha, Daniel, Karen, ffmpeg, Tiny English Q8 and the Moonshine files. The audio directory caches synthetic raw PCM for reuse. Use a fresh output directory for saved logs.

```sh
set -eu
D=review/round10
A="$D/completion"
F=zig-out/r11/replay
mkdir -p "$F"
export ASR="$PWD/zig-out/bin/asr"
M="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
python3 "$A/fixtures.py"
python3 "$A/replay.py" pairs return > "$F/speakers.jsonl"
python3 "$A/replay.py" moon > "$F/moon.jsonl"
python3 "$A/replay.py" commands > "$F/padding.jsonl"
python3 "$A/replay.py" suffix lists > "$F/controls.jsonl"
python3 "$A/replay.py" live > "$F/live.jsonl"
python3 "$A/replay.py" edges > "$F/edges.jsonl"
python3 "$D/beat-grid.py" > "$F/beats.jsonl"
python3 "$D/calibration.py" --commands-only > "$F/commands.jsonl"
python3 "$D/calibration.py" --screening > "$F/screening.jsonl"
python3 "$D/calibration.py" > "$F/calibration.jsonl"
python3 "$D/speech.py" > "$F/speech.jsonl"
bun "$D/parity.ts" "$M" > "$F/parity.jsonl"
```

For paired timings run `python3 review/round10/completion/performance.py EARLIER_CLI CANDIDATE_CLI` with two equally compiled executables. To trace recovery, run `instrument.py SRC FRESH_COPY` on each source directory. Build the CLIs with the copied source trees, transcribe the Senum PCM wrapped as mono 16 kHz WAV with verbose JSON, four threads and word timestamps. In each results directory capture stdout as `out` and stderr as `log`. Run `windows.py BEFORE_DIR AFTER_DIR` for half-open sample spans. The instrumented runs are excluded from latency measurements.

The [verification record](verification.txt) describes the build constraints. All voice tests are local synthetic examples. They do not estimate accuracy on human speakers.
