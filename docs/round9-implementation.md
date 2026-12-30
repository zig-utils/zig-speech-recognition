# Round 9 implementation and verification

The [ranked review](../review/round9/findings.csv) describes the original
behavior. Its [probe data](../review/round9/README.md) is preserved. This
page maps the 189 ranks to the implementation and records the local checks.
Recognition results are specific to the named model, voice and input.

## Verification summary

The local macOS arm64 build used Zig 0.17.1 and Bun 1.4.4. Both optimized
CLI and library builds succeeded. The Zig suite passed 179 tests with
three skipped and ran the C99 smoke program. All 16 Bun tests passed
with 189 assertions. CLI and loopback HTTP integration, package checks,
distribution fixtures, formatting and whitespace checks passed.

The individual reruns covered 80 CLI cases, 40 file and pipe cases,
109 HTTP cases, 62 Bun interface comparisons and 30 training probe rows.
Those counts include negative controls expected to fail. Registry tests
used disposable archives and local responses. The speaker and command
examples use synthesized speech and do not estimate population accuracy.

All 60 checks in the [extended speech run](../review/round9/after/speech.jsonl)
passed. The [48 live transcripts](../review/round9/after/live.jsonl),
[continued-speech redaction results](../review/round9/after/trail.txt)
and [rhythm baseline](../review/round9/after/rhythm.jsonl) are available
for comparison. The rhythm baseline includes both passes and misses.

## Results that affect users

- In the 34 continued-speech redaction cases, all 2,438 chunk schedules
  produced the same masks as a single pass. The tests include the IP-only
  and combined-category paths. Across 99 scalar-by-scalar deliveries, two
  CJK examples differed only by spaces inserted by the probe when joining
  fragments. The masks were unchanged. Dictated English digits and card verification
  codes require explicit switches.
- Tiny English Q8 preserved the four repetitions and one following request
  for the original Left, Right, Red and Don't clips, offline and live.
  It preserved the real change of direction, the genuine double No and
  the genuine Still, still controls. The isolated Help result ended with an
  ellipsis. Resume produced one “Museum” instead of two copies. The word
  itself remains wrong.
- The 48 live runs covering repeated answers and two opening or closing
  commands matched the complete expected word sequences. Three, six and nine Yes/No
  pairs also retained their counts at 75, 300 and 800 ms gaps. All 20
  opening-gap and step combinations kept two Stops. First confirmation
  can still occur at flush. A shorter step is no guarantee of earlier text.
- The local Moonshine checkpoint preserved Stop, No, Stop at the original
  600 ms gap. Its other short-word errors remain model-dependent.
- All 21 gain and labeling combinations kept the returning speaker on
  Yes, No, Yes. The three-voice example produced A B C A B C. The mixed
  short and long replies produced A B A B. The counted list with two
  instructions stayed with one voice. A separate recording with a new voice
  at the instruction produced two speaker runs. A speaker boundary follows
  aligned words and can differ from the waveform splice.
- The wider rhythm measurement produced 49 exact results in 57 cases.
  Two five-beat Wait clips lost one word. Two curly-apostrophe Don’t
  clips lost a repetition. Other misses were Wade under a greedy cap,
  Ride for Right, stock for Stop and an extra run of write after Right.
  Keep these cases in the sweep. The strict baseline comparison tests for
  new regressions and does not erase pre-existing misses.

## Coverage by original rank

| Ranks | Change and evidence |
| --- | --- |
| 1–4, 11, 43 | [Incremental redaction](../src/decode/redact.zig) retains incomplete identifiers, introductory cues and crossing matches. Multi-push tests compare publication plus empty flush with one-shot masking. |
| 16–20, 30–36 | Phone extensions, local and international introductions, phonetic digit groups, cued SSNs and optional card-code masking share the same matching path. |
| 37–42, 175 | International mailbox boundaries, domain separators, spoken URLs and IPs, date pauses and ordinary prose have separate controls. Display grouping suppresses continuation markers but retains timed masks and distinct subsequent identifiers. |
| 5, 12, 13, 22–24, 44, 45, 156 | [Offline recognition](../src/decode/Transcriber.zig) scopes search to the triggering audio, checks repeated runs before accepting timestamp cuts, aligns short attacks and corroborates loop recovery. Explicit beam caps bound automatic search. |
| 7, 8, 21, 46, 47, 115–117, 176 | [Live recognition](../src/decode/stream.zig) holds provisional split hypotheses, retains unconsumed audio, and reports the publication clock, reason and first confirmation. CLI failure messages include the processing phase and consumed position. [Speech controls](../tests/speech-controls.ts) report the largest unconfirmed span and first confirmation independently of final words. |
| 48 | [Moonshine](../src/model/MoonshineModel.zig) gives short initial speech the same small lead-in as a later turn without advancing the input clock. |
| 49, 157 | [Rhythm tests](../tests/rhythm-controls.ts) cover commands, colors, numbers and negations, separate substitutions from count error, check the model digest and support ordinary and stress budgets. |
| 50–55 | [Diarization](../src/decode/diarize.zig) uses local gain and overlap-normalized pitch. Repeated beats share context, with a separate pitch and timbre check for a handoff. Verbose output counts usable windows, clusters, visible labels and unlabeled segment time. |
| 6, 25–27, 56–66 | [Scoring](../src/eval.zig) keeps signs and decimal magnitudes, distinguishes observations, ranges, subtraction, ordinals and fractions, and interprets cued prices and identifiers. Paired positive and negative cases guard against false matches. |
| 67–81, 158, 159 | Contextual clocks, years, decades, names, initials, contractions, tags, rates and units are tested alongside Indian grouping, kana width and Thai boundaries. The CLI accepts a repeatable sound-tag vocabulary. |
| 28, 82–94, 160, 161 | [Timed export](../src/export/formats.zig) binds prefixes, suffixes, punctuation, ranges, lexical joiners and grapheme sequences to the correct timed pieces. Strict and diagnostic modes distinguish missing alignment from an indivisible timed phrase. The caption probe produced 152 outputs from 38 alignments. |
| 95–103, 162–164 | [Bun](../ts/index.ts), [native validation](../src/capi.zig) and the [C header](../include/zig_speech_recognition.h) cover language trimming, pre-conversion bounds, timing opt-outs, recoverable partial frames, greedy conflicts, strict cue limits, no-wrap and case-insensitive formats. A Zig test checks 1, 9, 10 and 199 ms steps sample by sample. |
| 9, 14, 29, 104–107 | [Training input](../src/main.zig) checks digital silence and padding, normalizes target whitespace, reports both conflicting rows and distinguishes repeated labels from cross-split recording overlap. Validation weights repeated tokens. |
| 165–168 | Training output distinguishes the adapter, restored state and published snapshot. Exact duplicate examples reuse mel data. The duplicate probe recorded one reuse for two updates. Completed resume restored ZSRTRAIN4, published the new snapshot and made zero updates. |
| 108–114, 169–174 | [CLI validation](../src/main.zig) checks file aliases, language conflicts, declared silence, conflicting scalars, numeric precision, empty redaction entries, destinations, model limits and capabilities. [Integration tests](../tests/integration.ts) cover aliases, options and help. The [README](../README.md) lists PCM limits by surface. |
| 118–122, 177–179 | [WAV ingestion](../src/audio/ingest.zig) checks format extensions, fact, LIST, RF64 counts and printable chunk IDs. Bounded inputs can report trailing bytes. Streaming inputs need no read beyond the declared container. Unsupported WAV codecs have a separate diagnostic. |
| 10, 123–128, 180–183 | [HTTP](../src/server.zig) checks byte order, decimal integers, search bounds and media preferences. Strict WAV is available on direct and multipart uploads. A one-byte raw frame fails before SSE. Three bytes yield one terminal error after the stream starts. Tests check delivery counters. |
| 129–142, 184, 185 | [Corpus version 6](../scripts/corpus.ts) checks transcripts, intervals, lexical labels, speaker IDs and scoring mass. It retains confidence, language, recovery, drift and timing anomalies. Baseline validation covers promotion metadata and configuration. Repeat and budget failures have separate diagnostics. |
| 143–150, 186, 187 | [Contention measurements](../scripts/contention.ts) validate speech expectations, duration, inference timing, response type, complete SSE events and concurrency. Delta latency and warmup drift are separate from final comparisons. A one-thread ceiling reported six profiles and six collapsed comparisons. The explicit speech check rejected empty output. |
| 15, 151–155, 188, 189 | [Package read-back](../scripts/verify-published.py) checks staged identity, the release matrix, command wrappers, Zig entry points, registry shape and optional file counts. [Disposable archives](../tests/distribution.py) and a simulated registry exercise missing artifacts and bounded retries. No package was published. |

## Reproduction

Run the standard checks from the repository root with the pinned Zig toolchain.

```sh
zig build test -Dstrip=true -j1 --summary all
zig build -Dstrip=true -Doptimize=fast -j1
zig build lib -Dstrip=true -Doptimize=fast -j1
bun test ./ts
bun tests/integration.ts
python3 tests/distribution.py
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
zig fmt --check build.zig build.zig.zon src bench tools
git diff --check
```

Use the [review instructions](../review/round9/README.md) for the individual
probes. Keep results under `zig-out`. The old corpus mock omits lexical
labels, so run it with `ASR_ALLOW_UNLABELED_WORDS=1`. The original package
mock contains just one dummy platform. The positive read-back control now
requires binary and library entries for all seven release targets.

The local audio checks require macOS speech voices, ffmpeg, Bun and the
cached Tiny English Q8 weights. Capture a baseline only after reviewing it.
Keep the existing file separate when running a comparison.

```sh
M="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$M"
ASR_RHYTHM_STRICT=1 ASR_RHYTHM_BASELINE=review/round9/after/rhythm.jsonl \
  bun tests/rhythm-controls.ts "$M" > zig-out/rhythm-current.jsonl
```

Strict mode uses zero allowed misses by default. With a baseline it counts
newly failing rows. Set `ASR_RHYTHM_ORDINARY_LIMIT` and
`ASR_RHYTHM_STRESS_LIMIT` to permit a specific number in each group.
