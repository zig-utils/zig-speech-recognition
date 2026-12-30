# Round 5 implementation and verification

All 128 findings are mapped below in the original priority order. The four P0 changes protect model and output files and handle bracketed HTTP redaction requests. The [CLI and API guide](../README.md) describes the new options.

## Compatibility decisions

- The CLI rejects output stems that differ only by Unicode case or canonical form, including on case-sensitive volumes. Existing files are compared by filesystem and file identity.
- The CLI streaming minimum is 200 ms. Library clients can request smaller steps. Default endpointing can commit on shorter natural pauses during a long turn.
- Manifest paths are relative to the manifest by default. Use `--paths-from-cwd` for old lists. Validation overlap needs `--allow-validation-overlap`. Older training states require a fresh run because `ZSRTRAIN2` verifies the data and weights.
- An encoded media type is a hint. Raw PCM uses the declared layout. Compact JSON expands to preserve requested annotations. Successful regular transcription responses now close the HTTP connection after writing the body.
- Custom width and words-per-cue limits are unsupported for ASS and produce an error. The new `tsv_speakers` format leaves the original TSV schema unchanged.
- The corpus checker compares content, model, scoring configuration and individual recordings. Re-measure old baselines before using check mode. Release checks compare packed members and modes with the archive that passed the smoke jobs.

## Recognition checks

The [165-case results](round5-quality.csv) compare the prior local review with the updated decoder. The 24 generated English utterances used three system voices and eight prompts. Counts use the original probe’s lowercase English word tokenizer and edit distance. Other probes cover gain, pauses, silence, noise and repeated utterances. These are local regression checks. The same clips informed the changes, so a held-out human corpus is still needed to estimate general accuracy.

| Decoder | Before | After |
| --- | ---: | ---: |
| Whisper tiny.en Q8 | 29 edits / 258 words | 23 / 258 |
| Whisper tiny.en Q5 | 37 / 258 | 28 / 258 |
| Live Q8 | 17 / 249 and one failed clip | 14 / 258 and no failures |
| Full-context Q8 control | 23 / 258 | 23 / 258 |
| Moonshine | 15 / 258 | 15 / 258 |

On the final build the full-context control improved five examples, tied 14 and degraded five relative to the default Q8 decoder. All three modes tested on the 34.8-second repeat recognized 112 of 112 words. The live stream emitted one terminal event. Automatic and fixed two-speaker runs assigned the complete first sentence, including “morning”, to the first voice. The 0.1% gain clip still had one or two edits depending on the model, and the Q8 quiet-middle example with 80 ms gaps had one edit. No tested noise-only input produced speech.

## Verification scope

- Zig 0.17.1 on macOS arm64. The test target ran the strict C99 smoke program and passed 152 Zig tests with three skips. The CLI and native libraries built locally. CLI semantic checks also passed for x86-64 Linux, Windows and FreeBSD.
- Bun ran 10 binding tests with 104 assertions, the CLI and loopback HTTP integration suite and the embedded viewer script with simulated DOM and clipboard behavior. A separate loopback probe exercised 42 requests. The contention runner completed serial and shared-thread profiles at one, two and four clients. Seven active chunked uploads alongside one buffered request all returned HTTP 200. The seven timed results reconciled within 0.01 ms after rounding.
- The checkpoint probe interrupted training after epoch one and resumed a control successfully. Changed audio, changed weights and a nonfinite final float failed. Export from a complete state and saved-adapter validation succeeded. Duplicate recording contents were rejected by default and accepted with the explicit overlap flag.
- A locked model file remained in place and counted as busy. A lock path that was a directory left the file intact, incremented failed_files and produced a nonzero exit. A damaged preset produced a repair command.
- Tagged and bare FLAC produced matching frame counts and RMS for center, left and LFE roles through file, reader and memory input. A two-iteration CLI benchmark matched best and mean timings to the corresponding runs. The synthetic rolling benchmark completed.
- The distribution guard tests used disposable platform headers and archives. The local package smoke used the native macOS binary. No package was published. The hosted CI artifact download, real cross-platform package installation, online cache download and prolonged network stalls were not exercised here.

## Reproduction

Run the following commands at the repository root with the pinned dependencies. The quality and contention scripts need local media and models. Their optional settings are documented in the README.

```sh
zig build -j1 -Doptimize=fast
zig build lib -j1 -Dstrip=true
zig build test -j1 -Dstrip=true --summary all
zig build bench -j1 -Dstrip=true -- zig-out/bench.json
zig fmt --check build.zig build.zig.zon src tools bench
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
python3 tests/distribution.py
bun test ts
bun tests/integration.ts
ASR_COMPARE_CONTEXT=1 bun scripts/corpus.ts "$MANIFEST" "$MODEL"
ASR_SPEAKERS=2 bun scripts/corpus.ts "$MANIFEST" "$MODEL"
bun scripts/contention.ts "$MODEL" "$WAV" 5 4
```

## Implementation index

The numbers match the original ranked review. Each link opens a primary implementation file. Related tests and interfaces may span multiple files.

### P0

| Rank | Finding | Implementation |
| ---: | --- | --- |
| 1 | [Protect resolved model files during training and evaluation](../src/main.zig) | Check output identities against resolved presets, local weights and vocabulary sidecars before training or evaluation writes. |
| 2 | [Reject aliasing output names before files exist](../src/main.zig) | Resolve the longest existing parent, normalize remaining path components and compare aliases before creating either output. |
| 3 | [Detect batch collisions on case-insensitive filesystems](../src/main.zig) | Compare Unicode-normalized, case-folded stems before starting even a single batch worker. |
| 4 | [Fail closed on bracketed HTTP privacy fields](../src/server.zig) | Collect both bracketed and plain redaction categories. An invalid entry rejects the request before inference. |

### P1

| Rank | Finding | Implementation |
| ---: | --- | --- |
| 5 | [Parse regional dates using field lengths](../src/decode/redact.zig) | Choose year and month positions by field lengths and check the resulting calendar date. |
| 6 | [Keep IPv4 after a label colon eligible](../src/decode/redact.zig) | Distinguish a preceding label from an address prefix when scanning dotted quads. |
| 7 | [Mask the whole IPv4-mapped IPv6 address](../src/decode/redact.zig) | Recognize the mapped IPv6 form as a single span before the IPv4 matcher runs. |
| 8 | [Handle balanced parentheses in URL paths](../src/decode/redact.zig) | Keep balanced parenthesized path components and leave surrounding prose delimiters intact. |
| 9 | [Handle internationalized email domains](../src/decode/redact.zig) | Include international domain characters when finding the end of a mailbox. |
| 10 | [Avoid rejecting legitimate repeated utterances](../src/decode/Transcriber.zig) | Decode pause-separated turns independently before testing compressed text for runaway repetition. |
| 11 | [Detect missing repetitions without timestamps](../src/decode/Transcriber.zig) | Use the same acoustic cuts when timestamp tokens are disabled. |
| 12 | [Preserve a long repeated recording across rotations](../src/decode/stream.zig) | Commit at natural pauses and test a 34.8-second, seven-utterance stream at multiple cadences. |
| 13 | [Recover a quiet turn between two louder turns](../src/decode/Transcriber.zig) | Search each remaining span for another level transition so a quiet middle phrase gets its own context. |
| 14 | [Keep quiet speech after adaptive gating warms up](../src/decode/stream.zig) | Reset the live noise estimate at natural endpoints and track speech separately from trailing silence. |
| 15 | [Reject non-speech before assigning an English transcript](../src/model/MoonshineModel.zig) | Reject sustained, nearly stationary energy before Moonshine assigns a language or publishes a segment. |
| 16 | [Apply completion ranking to the early success branch](../src/decode/decoder.zig) | Preserve a complete fallback when the next attempt hits a cap or repetition stop. |
| 17 | [Report unresolved low-log-probability results consistently](../src/decode/Transcriber.zig) | Count retained weak windows in low_confidence_windows and keep the error path for unresolved high compression. |
| 18 | [Catch collapsed word boundaries before accepting text](../src/decode/decoder.zig) | Trigger re-evaluation of implausibly collapsed mixed-case tokens while retaining ordinary capitals and acronyms. |
| 19 | [Handle bursts of short repeated commands](../src/decode/decoder.zig) | Check local command echoes and short shifted repetitions before publishing busy hypotheses. |
| 20 | [Recover short intentional loops during split retries](../src/decode/stream.zig) | Allow short full-context timestamped recovery before the recursive split limit. Preserve the terminal error for an unresolved loop. |
| 21 | [Reject ambiguous multipart files](../src/server.zig) | Require exactly one multipart file and reject duplicate audio payloads. |
| 22 | [Stop dropping high-cost metadata in compact JSON](../src/server.zig) | Promote compact JSON to verbose JSON when requested word or speaker details need a structured result. |
| 23 | [Clarify ownership of whole-range subarrays](../ts/index.ts) | Document that full-range views detach all aliases. Partial views copy. Test full and partial transfers. |
| 24 | [Honor the documented C read cancellation sentinel](../src/capi.zig) | Honor UINT32_MAX as cancellation and exercise the sentinel in the C99 smoke test. |
| 25 | [Preserve channel roles on tagged FLAC](../src/audio/ingest.zig) | Skip ID3 headers before codec and channel-layout selection. Compare tagged and bare center, LFE and left-channel fixtures. |
| 26 | [Bound redundant work at very short steps](../src/main.zig) | Require a minimum CLI interval of 200 ms. Keep the low-level cadence configurable for existing callers. |
| 27 | [Bind resume to the actual training audio](../src/train/Trainer.zig) | Fingerprint actual features or source bytes and target tokens when computing checkpoint compatibility. |
| 28 | [Check base weights on resume](../src/train/Trainer.zig) | Include model weight bytes in the resume signature, beyond architecture and dimensions. |
| 29 | [Recover the final adapter after an interrupted export](../src/train/Trainer.zig) | Persist losses and permit a completed state to export the adapter with no additional update. |
| 30 | [Make checkpoint rejection leave the model unchanged](../src/train/Trainer.zig) | Validate all state, including late floating-point values, before applying it. Verify unchanged adapter bytes after a rejected restore. |
| 31 | [Preserve metric selection for regional language tags](../src/eval.zig) | Resolve supported primary language subtags for regional and script tags. Reject unknown scoring languages in the CLI. |
| 32 | [Score references in their declared language](../src/main.zig) | Accept a per-row reference language independently of recognition settings. |
| 33 | [Detect a changed benchmark even when totals match](../scripts/corpus.ts) | Fingerprint recording contents, labels, model and scoring configuration. Record the executable digest separately so new builds can be compared. |
| 34 | [Prevent blank subtitle lines from ending a cue early](../src/export/formats.zig) | Normalize line endings and remove empty or whitespace-only caption lines before serialization. |
| 35 | [Renumber only genuine SRT cue IDs](../src/export/formats.zig) | Split exported SRT at cue boundaries and change only a leading cue ID. Keep numeric lyrics intact. |
| 36 | [End a Markdown speaker section when labels become unknown](../src/export/formats.zig) | Reset the active Markdown speaker heading when a label becomes unknown. |

### P2

| Rank | Finding | Implementation |
| ---: | --- | --- |
| 37 | [Handle quoted email local parts](../src/decode/redact.zig) | Match a complete quoted local part before the address separator. |
| 38 | [Reduce false positives for spoken email](../src/decode/redact.zig) | Exclude navigation phrases such as “visit us at” from the spoken mailbox pattern. |
| 39 | [Treat international trunk prefixes as one number](../src/decode/redact.zig) | Recognize optional parenthesized trunk codes and international prefixes as part of one phone span. |
| 40 | [Account for dotted national identifiers](../src/decode/redact.zig) | Recognize dotted three-two-four digit groups as a national identifier. |
| 41 | [Disambiguate adjacent numbers before choosing a category](../src/decode/redact.zig) | Check neighboring groups before extending a phone or identifier match into a second number. |
| 42 | [Cover spoken schemes and bare web addresses](../src/decode/redact.zig) | Recognize spoken scheme separators and www forms, including across streamed fragments. |
| 43 | [Make full-context retries observable](../src/decode/Transcriber.zig) | Report exclusive retry causes, actual expanded search settings and inclusive encoding and decoding times in verbose JSON. |
| 44 | [Keep an initial prompt until text is accepted](../src/decode/Transcriber.zig) | Retain prompt eligibility through empty hypotheses until text is accepted. |
| 45 | [Lock language on endpoint-only confirmations too](../src/decode/stream.zig) | Apply language locking when an endpoint publishes a tail or split recovery confirms text. |
| 46 | [Recheck the final hypothesis on an exact step boundary](../src/decode/stream.zig) | Carry pending final validation across a step boundary to flush, including when no extra sample arrives. |
| 47 | [Expose audio-time intermediate events on the CLI](../src/main.zig) | Feed converted CLI samples through the per-step event receiver and publish changed hypotheses on the audio clock. |
| 48 | [Keep a control set where full context loses](../scripts/corpus.ts) | Add ASR_COMPARE_CONTEXT to report paired full-context wins, ties, losses, edit differences and elapsed time per clip. |
| 49 | [Handle more than one gain boundary per region](../src/decode/Transcriber.zig) | Advance a strictly increasing cut position and rescan the remaining audio for the next transition. |
| 50 | [Make step callback failure semantics explicit](../src/decode/stream.zig) | Mark the stream failed on a receiver error. A regression test fails callback two and verifies that replay requires reset. |
| 51 | [Keep accepted recovery text in future context](../src/decode/stream.zig) | Re-encode accepted split text into the next prompt history and discard failed hypotheses. |
| 52 | [Make every advertised model retrievable](../src/server.zig) | Decode percent escapes in model IDs before comparing them with the advertised name. |
| 53 | [Flag unknown query and form fields](../src/server.zig) | Validate both form and query names against the endpoint schema. |
| 54 | [Resolve inverse VAD flags together](../src/server.zig) | Resolve no_vad and vad_filter together and reject contradictory values. |
| 55 | [Compare duplicate options after type conversion](../src/server.zig) | Compare typed scalar values, including alternate spellings of the same boolean or number. |
| 56 | [Give detection its own option schema](../src/server.zig) | Restrict detection to model and audio controls plus JSON output. |
| 57 | [Specify media-type mismatch handling](../src/server.zig) | Document encoded types as hints and raw sample types as binding. Unrecognized media types return 415. |
| 58 | [Support raw PCM inside multipart explicitly](../src/server.zig) | Use the part media type and parameters to decode multipart PCM and L16 audio. |
| 59 | [Avoid treating every chunked upload as a stalled client](../src/server.zig) | Use recent decoded input progress to admit additional active uploads while keeping capacity for complete requests. |
| 60 | [Expose compute queue latency separately from dispatch](../src/server.zig) | Record separate cumulative dispatch and compute wait histograms. Every compute admission has its own observation. |
| 61 | [Preserve body-reader errors while draining](../src/server.zig) | Propagate drain failures and distinguish upload size and cancellation from ordinary read errors. |
| 62 | [Separate recognition success from HTTP delivery success](../src/server.zig) | Count completed regular response writes, preparation failures and interrupted writes separately from recognition. |
| 63 | [Avoid counting output backpressure as recognition work](../src/server.zig) | Release the compute slot during SSE writes. Account for header time, reacquisition, dispatch and input without adding queue time twice. |
| 64 | [Validate requests before detaching data](../ts/index.ts) | Validate options, PCM shape and readiness before posting a transferable buffer. |
| 65 | [Handle empty typed arrays before FFI](../ts/index.ts) | Reject empty media before FFI. An empty live push preserves the previous cursor. |
| 66 | [Expose the effective inference thread limit](../ts/index.ts) | Export zsr_max_threads_v1 and validate thread counts against the native capacity in Bun. |
| 67 | [Apply a common speaker-count limit](../ts/index.ts) | Apply the same 1024 speaker ceiling across public paths. |
| 68 | [Align caption option bounds across clients](../ts/index.ts) | Bound width and words per cue at 4096 and map zero width to 42 for CLI, C, HTTP and Bun. |
| 69 | [Reject unsupported export formats before inference](../ts/index.ts) | Check canonical format names and supported aliases before worker dispatch or native inference. |
| 70 | [Classify empty reader EOF as invalid media](../src/capi.zig) | Map empty encoded reader input to invalid audio, including track selection. |
| 71 | [Preserve delivered counts when reformatting native summaries](../src/capi.zig) | Retain the delivered count independently of the native segment array for verbose formatting. |
| 72 | [Name structured speech exceptions accurately](../ts/index.ts) | Set SpeechError.name and preserve status and message when crossing the worker boundary. |
| 73 | [Expose detection and adapter management in workers](../ts/worker.ts) | Expose worker model information, language detection and adapter attachment. Refuse replacement while speech is buffered. |
| 74 | [Avoid building both native and JSON results for verbose JSON requests](../src/capi.zig) | Reuse existing verbose JSON for a verbose request to avoid duplicate serialization and retained results. |
| 75 | [Reject track IDs on single-stream formats](../src/audio/ingest.zig) | Reject explicit track IDs on single-stream media. Keep MP4 and Matroska selection. |
| 76 | [Explain text changes when enabling speaker labels](../src/decode/Transcriber.zig) | Use identical VAD settings with and without labels. Compare the same pair under automatic and fixed speaker counts. |
| 77 | [Accept the explicit stdin marker for streaming](../src/main.zig) | Accept a literal dash for streaming stdin and keep positional argument validation. |
| 78 | [Make the batch CPU budget predictable](../src/main.zig) | Limit effective file concurrency by thread budget, requested jobs and batch size. |
| 79 | [Flag overlap between training and validation](../src/main.zig) | Compare content identities across training and validation and require an explicit opt-in for in-sample validation. |
| 80 | [Make adapter format unambiguous](../src/main.zig) | Identify Safetensors in training output and warn when the filename suggests another container. |
| 81 | [Eliminate backward-pass allocations from validation](../src/train/Trainer.zig) | Skip training matrix materialization, optimizer storage and gradient work during forward-only evaluation. |
| 82 | [Release training resources before reloading the saved adapter](../src/main.zig) | Release the training model, backing storage and samples before loading the saved adapter for validation. |
| 83 | [Avoid an extra decode of every uncached training clip](../src/main.zig) | Defer uncached decoding to the training read. Checkpoint and overlap checks may still read encoded bytes. |
| 84 | [Connect explicit preset downloads to offline use](../src/main.zig) | Install or replace a preset using models get --cache and report the offline invocation. |
| 85 | [Give a targeted repair path for a broken cached preset](../src/model/hub.zig) | Include the failed cache path and replacement command in the preset diagnostic. |
| 86 | [Make cache cleanup failures observable](../src/main.zig) | Report busy locks and failures separately, and fail the command on cleanup errors. |
| 87 | [Validate the whole numeric literal before removing separators](../src/eval.zig) | Parse and validate the whole group and decimal sequence before removing thousands separators. |
| 88 | [Handle space grouping in French numbers](../src/eval.zig) | Handle French three-digit groups separated by ordinary, no-break or narrow no-break spaces. |
| 89 | [Compare decimal digits across writing systems](../src/eval.zig) | Map Unicode 17.0 decimal digit sets to their ASCII equivalents before numeric comparison. |
| 90 | [Use Turkish case rules for dotted and dotless I](../src/eval.zig) | Handle Turkish and Azerbaijani dotted and dotless I before general case folding. |
| 91 | [Make whitespace treatment explicit for character scoring](../src/eval.zig) | Ignore spaces for CER-primary languages by default and allow an explicit count_cer_spaces override. |
| 92 | [Keep spoken arithmetic distinct from unrelated digits](../src/eval.zig) | Retain arithmetic plus as a separate spoken operator instead of eliding it between digits. |
| 93 | [Score major and minor currency units together](../src/eval.zig) | Combine major and minor currency units and compare them to written decimal amounts. |
| 94 | [Support mixed written and spoken magnitudes](../src/eval.zig) | Apply spoken scale words to an adjacent written number. |
| 95 | [Resolve manifest audio paths consistently](../src/main.zig) | Resolve paths from the manifest directory for both training and evaluation. Keep an explicit working-directory switch. |
| 96 | [Report primary metrics per language for mixed corpora](../src/main.zig) | Aggregate the selected primary metric, errors and denominator by language in text and JSON. |
| 97 | [Retain per-clip regressions when totals cancel](../scripts/corpus.ts) | Pair per-item failures and edit counts by stable identity and list wins and regressions independently. |
| 98 | [Check for newly added language groups](../scripts/corpus.ts) | Compare the union of language keys and require matching coverage in both directions. |
| 99 | [Give measured latency a regression policy](../scripts/corpus.ts) | Record runner and repeats. Enforce an optional p95 ratio budget only on comparable repeated runs. |
| 100 | [Exclude simple confirmation extensions from revision counts](../bench/main.zig) | Check whether a confirmation extends the previous tentative prefix before counting a revision. |
| 101 | [Match stage timings to the reported benchmark run](../src/main.zig) | Capture stages at the best wall time and calculate a separate mean over timed runs. |
| 102 | [Bound startup waits in the contention test](../scripts/contention.ts) | Race server readiness against exit and a startup deadline. Drain stderr and reap on every exit path. |
| 103 | [Exercise shared compute under the highest client load](../scripts/contention.ts) | Run both serial and shared-thread configurations at four clients, with admission cap, sample count and queue p95. |
| 104 | [Make the manual quality job runnable on a clean checkout](../.github/workflows/ci.yml) | Download the specified versioned corpus artifact in the manual workflow. Check mode requires the baseline and measure mode produces one. |
| 105 | [Publish the package that passed the platform smoke tests](../scripts/compare-packages.py) | Compare candidate and smoke-tested archive members, bytes and modes before release. |
| 106 | [Check packaged binary identity and permissions](../scripts/check-pin.ts) | Inspect file format, architecture, library type and executable permissions. Negative fixtures exercise the guard. |
| 107 | [Measure loss of labels at the end of a turn](../scripts/corpus.ts) | Extend acoustic context near the final recognized word. Report unknown-word coverage at pauses and EOF in speaker corpus mode. |
| 108 | [Reset display width at explicit line breaks](../src/export/formats.zig) | Wrap each logical caption line separately and reset display width at every explicit break. |
| 109 | [Bound accumulated ASS timing drift](../src/export/formats.zig) | Group events that cannot fit into separate ticks instead of displacing later events. Test 100 successive 3 ms events. |
| 110 | [Resolve LRC timestamp collisions](../src/export/formats.zig) | Join lyrics whose timestamps occupy the same centisecond while retaining their words. |
| 111 | [Avoid silently ignoring ASS caption controls](../src/export/formats.zig) | Reject nondefault ASS width and word limits before CLI or HTTP inference and in the shared renderer. |
| 112 | [Preserve literal multiline Markdown transcripts](../src/export/formats.zig) | Escape Markdown delimiters and preserve multiline text as indented continuations. |
| 113 | [Represent unavailable confidence in CSV](../src/export/formats.zig) | Write an empty CSV confidence value for segments without recognition scores. |
| 114 | [Search the original transcript independently of annotations](../src/export/formats.zig) | Filter original segment text so confidence markers and timing annotations never participate. |
| 115 | [Mark transcript language for assistive technology](../src/export/formats.zig) | Set language and automatic direction on the transcript region while keeping controls in English. |
| 116 | [Only confirm clipboard writes that succeeded](../src/export/formats.zig) | Await clipboard writes and show a recovery message on rejection or missing API support. |
| 117 | [Size per-segment caption buffers to the segment](../src/export/formats.zig) | Size temporary SRT rendering from the individual segment text. |
| 118 | [Keep full-text download spacing consistent](../src/export/formats.zig) | Use the canonical transcript when no filters are active. Keep filtered output limited to matching segments. |
| 119 | [Compare file identity within its filesystem](../src/main.zig) | Include device or volume identity alongside the inode on supported distribution platforms. |

### P3

| Rank | Finding | Implementation |
| ---: | --- | --- |
| 120 | [Include speaker changes in live text](../src/main.zig) | Include the speaker prefix in the settled live text callback. |
| 121 | [Separate random streams by seed and epoch](../src/train/Trainer.zig) | Derive independent deterministic shuffle and augmentation streams from seed, epoch and purpose. |
| 122 | [Complete portable filename handling](../src/model/hub.zig) | Reject reserved device stems, including mixed-case, suffixed and percent-decoded variants. |
| 123 | [Complete common spelling families](../src/eval.zig) | Normalize the common inflections and variant spellings covered by the review. |
| 124 | [Preserve manifest line numbers on failures](../scripts/corpus.ts) | Retain physical row numbers when skipping comments and blank lines. |
| 125 | [Verify exact sets of release targets and loader mappings](../scripts/check-pin.ts) | Check unique targets and exact loader maps against parsed release matrix entries, excluding comments. |
| 126 | [Offer a speaker-aware TSV schema](../src/export/formats.zig) | Add tsv_speakers with explicit start_ms and end_ms columns. Preserve existing TSV output. |
| 127 | [Distinguish short segments in the visible time range](../src/export/formats.zig) | Display millisecond precision on both ends of a segment interval. |
| 128 | [Label the transcript controls explicitly](../src/export/formats.zig) | Label search and speaker controls and announce how many segments match. |
