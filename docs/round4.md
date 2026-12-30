# Round 4 verification record

The numbers below follow the original review. Each row describes the implemented change. Validation is grouped by test surface. The scope section identifies experiments that still need external data or runners.

## Local evidence

| Check | Observed result |
| --- | --- |
| Zig 0.17.1 debug and safe | 15 of 15 build steps succeeded, including the C smoke executable. 145 tests passed and 3 skipped in each build. The safe run used stripped debug symbols after the host killed the unstripped compiler processes. |
| Bun and integration | 9 tests with 85 assertions. Strict TypeScript 5.9.3 checks passed for the binding, worker and three validation scripts. CLI, multipart, raw audio, SSE, half-close, truncated body and model-cache cleanup passed. |
| Admission control | Held six incomplete PCM uploads open. The seventh received 503 and the rejection counter increased by one. A buffered request completed while all six uploaders were idle. |
| Input bounds | Exactly 480,000 samples trained. One more sample returned InvalidAudioLength and left no adapter. Detection found speech after 31 and 119 seconds of silence and returned und after 121 seconds. |
| Audio fixtures | Compared decoded PCM from files, memory and pipes. ID3-prefixed AAC and FLAC matched. Center-only ALAC, FLAC and WAV completed. LFE-only WAV output was zero for 2, 3 and 6 channels. Unsupported 5.1 AAC and WebM Opus returned a specific error on all three paths. |
| Word errors | On 18 generated English utterances with 180 reference words, the earlier dynamic run had 65 edits. The revised dynamic run had 9, with 5 for full context. Median command time in the paired run was 328 ms dynamic and 1015 ms full context. Other host workloads can affect these times. |
| Recognition stress cases | Four selected clips across six modes each had zero word edits. The 132-word beam failure returned the 11 reference words. Repeated speech survived agreement depths 2–8. Both engines recognized a second turn at 1% of the first turn's amplitude. |
| Diarization | Swept five context widths and five thresholds on two individual voices, their concatenation and a rapid exchange. Each single voice went from eight segments to one, or roughly 85 apparent changes per minute to zero. The pair had one change and the rapid exchange had three. Rapid word boundaries and text still contained errors. |
| Training | An interrupted and resumed test reproduced the uninterrupted weights. The CLI wrote an adapter and a distinct checkpoint. Reloading the adapter for a separate synthetic recording yielded token loss 0.292347. The two clips shared a script, so this only checks the pipeline. |
| Benchmarks | The synthetic stream benchmark completed and recorded flush and last confirmation times. The local contention run finished all 1, 2 and 4-client profiles. |
| Packaging | Installed a staged archive in a clean macOS arm64 consumer without zig-out. The packaged CLI and synthetic Bun FFI model ran. Metadata checks covered all seven platform pairs. |

## Scope and remaining validation

- Recognition and speaker experiments used generated English clips and local checkpoints. No held-out human benchmark, bilingual lock study or international phone coverage study was available. Timing-based retries can add latency and still permit substitutions and short extra phrases.
- Redaction is pattern-based. Review sensitive material manually. The bare-number exception for account labels is heuristic. The 16 KiB and 256-segment caps fail closed.
- The pinned AAC decoder can report the same header error for unsupported channels and malformed MP4. Unknown channel roles use a mean. A layout change in chained Opus requires separate decoding.
- Cancellation is cooperative. A TCP FIN alone cannot distinguish a client waiting for a response from one that discarded its receiving side. Deadline, shutdown, I/O and inference checks bound work. A client that leaves a short body open can wait for the HTTP deadline.
- The contention harness measures end-to-end HTTP and queue latency. It does not isolate internal compute-pool lock time. Allocation changes and VAD shortcuts have functional checks but no isolated before-and-after speedup claim.
- The manual quality job requires an approved versioned corpus and model in the checkout. Baseline comparison is optional. No user recordings or model weights are bundled. Native release smoke jobs outside this Mac have not run locally. FreeBSD has archive coverage only.
- A locked download part survived cleanup and was removed on a second pass after unlocking. A failed transcription preserved an existing output file. No remote concurrent-download race or disk-full fault injection was performed. Training snapshots require the same model, data and planned schedule. The data signature does not hash the audio files.

## Reproduction

Run these checks from the repository root with the pinned compiler.

```sh
zig build test -j1 --summary all
zig build test -j1 -Doptimize=safe -Dstrip=true --summary all
zig build -j1 -Doptimize=fast
zig build lib -j1
bun test ts
bun tests/integration.ts
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
zig fmt --check build.zig build.zig.zon src tools bench
zig build bench -j1 -- zig-out/bench.json
```

See the [README](../README.md) for the local corpus, contention, streaming and training commands. Local benchmark inputs and transient build logs are outside the package.


## Publication, privacy and recognition

| ID | Finding | Resolution |
| --- | --- | --- |
| 1 | Prevent a transcript from replacing its source | Preflight destinations by file identity against the batch, model, adapters and sidecars. Integration tests use direct, normalized and hard-linked paths. |
| 2 | Honor redaction on multipart uploads | Parse multipart privacy fields and query options before decoding. Invalid categories on either side fail. |
| 3 | Combine repeated privacy categories consistently | Combine repeated lists and deduplicate categories. Reject a blank occurrence even alongside a valid one. |
| 4 | Reject embedded NULs before packing Bun options | Reject embedded NUL in Bun option strings and list elements before calling C. |
| 5 | Stop publishing exhausted low-quality beam results as ordinary text | Retry a failed beam through a fresh full-context greedy pass. Report unresolved exhausted quality as LowQualityTranscript. |
| 6 | Retry short clips selectively with full encoder context | Use short-window timing, word rate and loop evidence to trigger the expensive pass. Keep ordinary windows dynamic. |
| 7 | Recover live speech at a clean end of input | At EOF or a forced cut, expand context before splitting an incomplete decode. A clean flush emits one final event. |
| 8 | Reject implausibly fast repeated timestamp spans | Check closing timestamp duration and unusually early cuts before advancing. Use acoustic rescoring instead of deleting repeated text. |
| 9 | Detect long and approximate phrase loops | Compare adjacent phrases with punctuation and case normalized. Allow limited differences and require timing evidence. |
| 10 | Preserve genuine repeats during agreement and window shifts | Preserve repeated words during agreement and defer sliding short windows. Replayed agreement depths 2 through 8. |
| 11 | Protect a quiet second speaker after a loud turn | Separate sustained drops in speech level at a pause before trimming. Replayed 1%, 3% and equal-gain second turns. |

## Transport and audio

| ID | Finding | Resolution |
| --- | --- | --- |
| 12 | Allow clients to finish sending and continue reading | Allow a complete upload followed by a TCP write half-close. Socket tests cover ordinary JSON and SSE. |
| 13 | Verify upload completion before reporting success | Drain the declared HTTP body before success. Short FIN cannot produce a done event. |
| 14 | Decode L16 with the advertised byte order | Read audio/L16 as signed big-endian samples. The original audio/pcm remains little-endian. |
| 15 | Respect PCM rate and channel parameters | Share rate, sample_rate and channels across media parameters and query parsing. Reject conflicts. |
| 16 | Route HTTP track selection into ingestion | Pass track_id through buffered and direct audio ingestion. Missing IDs fail with a client error. |
| 17 | Keep slow uploads from monopolizing inference workers | Reserve transport slots, cap incomplete uploads and schedule three compute permits in FIFO order. Release permits on SSE writes. |
| 18 | Respect two-channel WAV speaker masks | Apply two-channel extensible WAV masks before stereo phase protection. Center plus LFE has a regression test. |
| 19 | Make tagged AAC and FLAC work from memory | Route ID3-prefixed memory inputs through reader probing. Compare tagged FLAC with the embedded bare fixture. |

## Streaming, scoring and training input

| ID | Finding | Resolution |
| --- | --- | --- |
| 20 | Make confirmed text safe to concatenate across pushes | Remember the last published scalar and supply any needed separator in each confirmed delta. |
| 21 | Stop applying English substitutions to every language | Restrict English vocabulary substitutions and number expansion to English scoring. |
| 22 | Keep decimal commas distinct from thousands separators | Check decimal and grouping conventions by language. Keep comma fractions distinct from digit strings. |
| 23 | Reject asynchronous segment callbacks explicitly | Reject thenables returned by synchronous Bun segment callbacks. Preserve deliberate false cancellation. |
| 24 | Avoid invented speech near ten-second cuts | Check residual activity after a cut and skip unvoiced tails. Swept leading silence across Moonshine window edges. |
| 25 | Reject oversized training clips during decoding | Cap resampled training input at the model context plus one sample during validation and later uncached reads. |
| 26 | Publish transcripts and adapters atomically | Write complete transcript and adapter files to synced sibling temporaries before replacement. |
| 27 | Make short silence commits robust | Clamp positive silence-commit requests below 125 ms to 125 ms. Zero disables the trigger. |

## Redaction patterns and limits

| ID | Finding | Resolution |
| --- | --- | --- |
| 28 | Handle phone digits separated by ASR pauses | Handle separated phone digits and recognized extension markers. Retain unfinished numbers across callbacks. |
| 29 | Support international phone patterns | Recognize plus-prefixed international numbers and selected local forms with length checks. |
| 30 | Recognize spoken email separators | Recognize spoken at and dot separators with domain evidence. Keep unfinished spoken suffixes private. |
| 31 | Mask the whole email local part | Extend email local-part scanning to apostrophes and UTF-8. Test holdback at character boundaries. |
| 32 | Cover SSNs produced without hyphens | Recognize spaced, hyphenated and bare SSNs. Exclude bare digits following the literal account label. |
| 33 | Parse plausible IP addresses | Validate IPv4 and IPv6 candidates and handle spaces around IPv4 separators. |
| 34 | Recognize URL schemes regardless of case | Match mixed-case HTTP and HTTPS schemes during both detection and partial-prefix withholding. |
| 35 | Handle ISO and regional birth dates | Validate ISO and regional dates against calendar rules including leap years. |
| 36 | Catch privacy lists that contain no categories | Reject nonempty privacy specifications without any categories. Preserve omission as the opt-out. |
| 37 | Make the private suffix limit diagnosable | Differentiate 16 KiB private suffix and 256 pending segment errors. Test both bounds without including sensitive text. |

## HTTP contracts

| ID | Finding | Resolution |
| --- | --- | --- |
| 38 | Check requested model identity | Check the served model ID for lookups and requests. Unknown lookup IDs return 404. |
| 39 | Resolve multipart settings in one place | Merge multipart fields and query values in one parser. Reject conflicting scalar values. |
| 40 | Validate search options for raw uploads | Use common typed search validation for direct and multipart inputs, including the seed. |
| 41 | Dispatch by parsed media type | Dispatch on a case-insensitive base media type. Explicit octet-stream allows container sniffing. |
| 42 | Support direct uploads in language detection | Accept direct PCM and encoded uploads for detection alongside multipart files. |
| 43 | Reject incompatible response settings | Require streaming JSON transcription or translation for delta_only. Reject document formats with streaming. |
| 44 | Carry the request ID into SSE | Carry X-Request-Id into the manually written SSE headers. |
| 45 | Preserve requested metadata in compact streams | Include a segment in compact deltas with speaker or aligned word metadata. |
| 46 | Distinguish unsupported audio from server faults | Map malformed media, size limits and unsupported formats to client errors before streaming begins. |
| 47 | Preserve the cause of an interrupted SSE response | Carry the failure name to the terminal SSE error with no subsequent successful completion. |
| 48 | Make detection cancellable like transcription | Register detection with deadline and shutdown monitoring. Pass cancellation into prefix reads, encoder and decoder workspaces. |

## Container and Moonshine behavior

| ID | Finding | Resolution |
| --- | --- | --- |
| 49 | Handle chained Opus links with new layouts | Report a layout-changing chained Ogg Opus link as StreamFormatChanged. Same-layout links use the decoder as before. |
| 50 | Define multichannel compressed audio support | Identify unsupported 5.1 AAC and WebM Opus. Widen interleaved indexing for multichannel ALAC. See the README support matrix. |
| 51 | Carry compressed channel roles to dialogue mixing | Use standard native FLAC channel roles for center weighting and LFE exclusion. Preserve a mean for unknown layouts. |
| 52 | Preserve the same decoder errors on every source | Share the compressed decoder error mapping. Compare file, byte and pipe samples and error names. |
| 53 | Report unknown language for silent Moonshine recordings | Use accepted segment count to return und and zero probability on silent Moonshine recordings. |
| 54 | Inspect and verify Moonshine checkpoints | Inspect and verify Moonshine weights and sidecars through the architecture loader. Accept model directories. |
| 55 | Start captions at speech onset after long leading silence | Seek active waveform onset with a short pre-roll and retain absolute caption positions. |
| 56 | Report meaningful Moonshine timing data | Measure Moonshine wall and inference time and flag unavailable recognition confidence. |
| 57 | Validate the full Moonshine option surface | Check Moonshine capabilities before transcription. Reject incompatible Whisper settings. |

## CLI, workers and C ABI

| ID | Finding | Resolution |
| --- | --- | --- |
| 58 | Keep live output machine-readable when requested | Emit settled JSON lines for live JSON requests. Preserve speaker fields and reject incompatible live formats. |
| 59 | Reject conflicting destinations | Reject conflicting output flags before loading a model. |
| 60 | Frame structured multi-file output | Require separate destinations for multi-input structured documents. Detect duplicate stems. |
| 61 | Stop silently defaulting invalid integer options | Use bounded unsigned parsing for speaker counts, caption limits, threads and other numeric options. |
| 62 | Validate decoder thresholds by meaning | Check probability, compression, log-probability, hotword boost and penalty ranges. |
| 63 | Escape paths in model command JSON | Escape model paths in structured list, inspection and verification output. |
| 64 | Diagnose a track selection on single-stream inputs | Reject explicit track selection on single-stream formats instead of silently ignoring it. |
| 65 | Protect buffered speech when replacing a worker stream | Protect a worker stream with pending speech until an explicit flush or reset. |
| 66 | Validate runtime task names | Validate JavaScript task names before encoding the native enum. |
| 67 | Make repetition-penalty values below one meaningful | Reject repetition penalties below one consistently. The accepted range is 1 through 10. |
| 68 | Distinguish unset options from explicit zero | Add size-gated presence bits for zero hotword boost and zero VAD durations. Keep old layout defaults. |
| 69 | Separate user cancellation from I/O failure | Give cancellation a distinct C status and preserve that status through Bun. |
| 70 | Keep the delivered segment count in callback summaries | Keep retained C array length separate from delivered count. Add a C accessor and JSON count. |
| 71 | Standardize output values after failed calls | Clear valid output slots before validating arguments, including early failures. |
| 72 | Check the actual extended FFI layout | Check extended option, result and update sizes and offsets in C. Exercise explicit zeros and high seed bits. |

## Live recognition and speakers

| ID | Finding | Resolution |
| --- | --- | --- |
| 73 | Signal actual tentative text changes | Compute tentative_changed from the previous visible suffix, including disappearance and suppressed private content. |
| 74 | Offer intermediate events for large pushes | Expose borrowed per-step updates through Zig pushPcmEvents for large PCM pushes. |
| 75 | Define a live language policy | Offer an opt-in live language lock through Zig, CLI, C and Bun. Default live language remains adaptive. |
| 76 | Lock language only after accepted text exists | Delay offline language selection until accepted nonempty text. Live locking waits for confirmation. |
| 77 | Prefer complete candidates when choosing retries | Prefer complete candidates over fluent capped ones. Add a direct comparison regression. |
| 78 | Detect language on speech rather than the opening clock interval | Seek activity within a bounded two-minute prefix and return und when no speech is found. |
| 79 | Calibrate speaker fragmentation on single-voice speech | Use 1.5 seconds of evidence every 250 ms for automatic clustering. Keep narrower windows for explicit counts. |
| 80 | Recompute scores for speaker-split text | Recalculate split segment mean log probability from its words and compression from its own text. |

## Training and evaluation

| ID | Finding | Resolution |
| --- | --- | --- |
| 81 | Make zero-learning-rate training explicit | Reject zero learning rate in normal CLI training. Keep evaluation-only and numerical paths available. |
| 82 | Test word-initial tokenization for LoRA targets | Use initial-space BPE targets for spaced text and unprefixed targets for unspaced scripts. Check exact fixture IDs. |
| 83 | Avoid repeatedly decoding unchanged training inputs | Reuse up to 64 MiB of pre-augmentation features with bounded reads for overflow examples. |
| 84 | Offer reproducible epoch shuffling | Shuffle stable sample indices by optional seed and absolute epoch. |
| 85 | Distinguish resumable training state from inference exports | Save separate atomic epoch snapshots with adapter weights, Adam moments and schedule identity. Test resumed weights against uninterrupted training. |
| 86 | Measure the actual saved model after the last update | Label training loss online. Reload the exported adapter to score a separate validation manifest without updates. |
| 87 | Canonicalize language aliases for scoring | Resolve language names and aliases. Direct text scoring defaults to English and corpus auto scoring follows recognized language. |
| 88 | Normalize singular currencies | Normalize singular and plural currency units. Check dollar, pound and euro forms. |
| 89 | Define meaningful word scoring for unsegmented scripts | Report whitespace word tokenization and select CER as the primary metric for common unsegmented scripts. |

## Captions and performance

| ID | Finding | Resolution |
| --- | --- | --- |
| 90 | Preserve pauses in karaoke timing | Anchor ASS karaoke to word starts so pauses do not collapse. |
| 91 | Apply one Unicode spacing rule across renderers | Use the shared Unicode spacing policy when rebuilding visible caption text. |
| 92 | Keep short ASS events visible | Ensure positive ASS event duration after centisecond quantization. |
| 93 | Keep multiline lyrics synchronized | Normalize embedded line endings in LRC lyrics so each line stays timed. |
| 94 | Reuse alignment bookkeeping between windows | Reuse text IDs, probabilities and interval arrays in the alignment workspace. |
| 95 | Avoid copying tentative text for unchanged pushes | Offer change-only tentative output to skip allocating the same visible suffix every push. |
| 96 | Retain diarization workspaces across turns | Retain the diarization scratch arena in the recording speaker bank. |
| 97 | Avoid rescanning a full segment for each speaker turn | Use a weighted majority candidate and verification over overlapping cells. Skip the segment fallback when words exist. |
| 98 | Measure contention between concurrent recognizers | Add a contention harness for 1, 2 and 4 concurrent clients under a thread budget. Report throughput, queue time and p95 latency. |
| 99 | Reduce repeated VAD segmentation work on continuous speech | Track uninterrupted activity incrementally in both VAD paths and defer span construction until a cut can be needed. |

## Distribution, benchmarks and application bindings

| ID | Finding | Resolution |
| --- | --- | --- |
| 100 | Recheck the preset cache after acquiring the download lock | Recheck the destination under the download lock for automatic preset fills. Explicit downloads retain refresh behavior. |
| 101 | Derive URL download filenames from the URL path | Derive filenames from the decoded last URL path component. Exclude query and fragment and reject invalid separators. |
| 102 | Prevent misleading model export extensions | Limit native model exports to .bin, .ggml and .gguf suffixes. |
| 103 | Clean abandoned download parts by their actual naming scheme | Clean only recognized preset files and randomized 32-hex parts while holding the shared nonblocking lock. |
| 104 | Count revisions that coincide with confirmation | Subtract newly confirmed text when comparing revisions in the streaming benchmark. |
| 105 | Include end-of-stream cost in latency reports | Measure flush latency, last confirmation, total wall time and successful completion separately. |
| 106 | Track recognition quality alongside kernel and synthetic benchmarks | Add offline corpus scoring and an opt-in CI comparison to a versioned baseline by language. |
| 107 | Emit per-file stats in parallel mode | Collect batch statistics by index and print in input order after joining workers. |
| 108 | Use one thread-count policy for CLI commands | Require a positive bounded thread count across CLI commands. |
| 109 | Expose all returned fields in TypeScript | Describe callback segments, word timing, confidence availability, counts and timing fields in TypeScript. |
| 110 | Preserve every callback exception | Track callback failure separately from the thrown value. Preserve undefined and null. |
| 111 | Keep structured error information across the worker boundary | Serialize worker error details and restore the original class or status on the calling side. |
| 112 | Offer opt-in ownership transfer for large input buffers | Offer opt-in transfer for whole input buffers. Copy subviews and preserve copy-by-default behavior. |

## Viewer, observability and release checks

| ID | Finding | Resolution |
| --- | --- | --- |
| 113 | List actual speaker IDs in the HTML filter | Populate the viewer filter from actual distinct speaker IDs including sparse and unknown labels. |
| 114 | Distinguish estimated word times in the viewer | Identify estimated word times separately from confidence in the HTML viewer. |
| 115 | Account for visible speaker prefixes in line limits | Budget visible speaker prefixes when wrapping captions. |
| 116 | Keep viewer downloads consistent with native captions | Use native caption output for filtered viewer SRT downloads and renumber the selected cues. |
| 117 | Generate non-ASCII casing variants for hotwords | Preserve original hotwords, use Unicode case folding and generate title variants for supported Latin, Greek and Cyrillic initials. |
| 118 | Expose pending work and rejected requests | Expose pending depth, inference waiters, rejection count and cumulative wait buckets in JSON and Prometheus. |
| 119 | Verify the compiler that actually runs | Check the running Zig version after toolchain setup and retain a metadata-only pin check. |
| 120 | Check platform identifiers across distribution paths | Compare all seven target identifiers, executable and library names across build, release, launcher and binding. |
| 121 | Exercise packaged artifacts on their target systems | Stage and unpack the package, check every file pair, and smoke-test the installed CLI and FFI on six matching release runners. |
