# Speech recognition review

Reviewed revision `2463e07` of version `0.1.28`. This is a backlog for the existing implementation. The companion [diagnostic probes](probes.zig) use synthetic inputs and require no model download.

## What to fix first

1. **Make redaction consistent across output paths.** The plain transcript can look clean while word timestamps reveal an address. Fix overlap selection and word projection together, then check every exporter and streaming path before claiming complete coverage.
2. **Stop losing speech on stream boundaries.** The same sound can reach the decoder or disappear depending on how the caller divides the samples. Process every elapsed step and track which audio has already been committed.
3. **Restore decoder confidence and repetition reporting.** Both feed decisions about retries, silence and whether to reuse previous text. Compute the statistics before transferring token ownership.
4. **Make model and stream lifetimes explicit.** A stream borrows the model even when its caller can independently free it. Address that alongside cleanup during failed allocations and model loads.
5. **Verify the training gradient end to end.** The isolated linear backward pass has a numerical test. The trainer supplies different activations and gradients from those of the actual forward pass.

## Reproduced behavior

These are observations from running Zig 0.17.1 on macOS arm64. The Zig probes and the Bun example at the end print measurements. A successful test process means the experiment ran, even when the output shows a defect.

| Probe | Observed | Expected after the fix |
| --- | --- | --- |
| All categories, synthetic card `4111111111111111` | `[REDACTED:PHONE]111111` | One card placeholder and no digits |
| `bob@example.org,ann@example.com` as one timed word | `[REDACTED:EMAIL],ann@example.com`. Plain text masks both. | Identical masking in both representations |
| Push 16,000 samples at 0.2 followed by 16,000 zeros in one call | Only 16,000 zeros retained. The decoder cache was never initialized. | The first second reaches decoding before silence handling |
| Two byte tokens forming 中 | Two timed words, both invalid UTF-8 | One valid character with the combined time span |
| Greedy and speculative decoding, same model, four tokens | Both emitted token 22 four times. Mean log probability was −3.4516 versus 0.0000. | Matching scores within floating-point tolerance |
| Both paths, six identical tokens | Loop detector returned true, both results reported `fallback_triggered=false` | Neither loop enters the following prompt |
| Zero token budget | Greedy returned zero tokens. Speculative returned one. | All decoding modes respect the same budget |
| Bun translation with `format: "verbose_json"` | The result said `translate` and 2.1 ms of encoding. The rendered copy said `transcribe` and 0 ms. | Identical task and timing metadata |

## Findings and acceptance checks

**P0** means I would fix this before relying on the affected feature. **P1** affects correctness or reliability under a specific condition. **P2** covers performance, usability and coverage. The eight observations above are runtime results. Other findings below come from source review, and the proposed checks describe how to verify a fix. Line numbers refer to the reviewed revision.

### Redaction and privacy

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 01 | P0 | [redact.zig L17–58, L110–121](../src/decode/redact.zig#L17) runs the phone pattern before the card pattern. A partial phone replacement prevents the full card match. | Resolve overlapping matches against the original string, favoring the complete sensitive span. Test contiguous and spaced cards with both category orders. |
| 02 | P0 | [redact.zig L186–218](../src/decode/redact.zig#L186) consumes a whole word after one match and copies its suffix verbatim. A second match in that word survives. | Apply every intersecting match before advancing the word cursor. Compare text, words, ASS and word-based subtitle cues on the two-address probe. |
| 03 | P0 | [main.zig L105–108, L428–457](../src/main.zig#L105) dispatches Moonshine before parsing redaction. Raw greedy output goes to both the transcript and the segment. | Apply the shared redactor before rendering or reject the option explicitly. Exercise Moonshine JSON and text output with a synthetic address. |
| 04 | P0 | [Transcriber.zig L319–352](../src/decode/Transcriber.zig#L319) redacts each subsegment separately, then joins them. A phone split as `555 867` and `5309` can become complete only in the final transcript. Word redaction also depends on the segment text changing. | Track matched ranges across segment boundaries and project them into words and callbacks. Test a phone across two timestamp pairs and across two audio chunks. |
| 05 | P0 | [capi.zig L394–400](../src/capi.zig#L394) and [server.zig L293, L518–522, L644–648](../src/server.zig#L293) swallow failures copying or parsing requested categories. Output can silently lose redaction. | Propagate errors before emitting text. Inject failure at each copy and require a non-success status and no transcript. |
| 06 | P1 | [redact.zig L32–49](../src/decode/redact.zig#L32) silently ignores unknown names. A misspelled list can select zero categories. | Reject unknown nonempty entries with the offending name. Test `emial`, `email,phoen`, duplicates and aliases across CLI, C and HTTP. |
| 07 | P1 | [stream.zig L314–324](../src/decode/stream.zig#L314) independently redacts each hypothesis. A partial number can be published and confirmed before the complete pattern exists. | Offer a bounded holdback for sensitive suffixes or a delayed mode with documented limits. Test successive hypotheses of a growing number, including tentative events. |

### Streaming and audio

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 08 | P0 | [stream.zig L116–149](../src/decode/stream.zig#L116) processes at most one step per push, resets the counter and checks only the final step for silence. This discarded the active first second in the probe. | Consume steps in a loop, keep the remainder and aggregate confirmed output. Compare a single large push, regular pushes and irregular partitions of identical PCM. |
| 09 | P0 | [stream.zig L194–202, L281–284](../src/decode/stream.zig#L194) applies a byte count from an older hypothesis to revised text. After `hello` is confirmed, a revision to `hi` makes the slice invalid. A longer revision can split a character. | Reconcile the committed words against the new hypothesis before slicing. Test shorter, divergent and multibyte revisions during push and flush. |
| 10 | P1 | [stream.zig L222–254](../src/decode/stream.zig#L222) commits all tentative text but retains half the audio and clears the confirmation history. The retained speech can be emitted again. | Keep a time or token watermark for overlap. Feed unique numbered phrases through two rotations and require each exactly once. |
| 11 | P1 | [stream.zig L336–356](../src/decode/stream.zig#L336) uses ASCII spaces and a few punctuation marks as boundaries. Growing unspaced hypotheses can stay tentative until an endpoint. | Use tokenizer-aware Unicode boundaries for non-space-delimited languages. Check incremental Japanese and Chinese hypotheses with punctuation changes. |
| 12 | P1 | [capi.zig L863–868](../src/capi.zig#L863) and [main.zig L590–599](../src/main.zig#L590) resample each buffer independently. C also removes each buffer's mean by default, while the CLI disables this. | Keep resampler history, fractional phase and a consistent DC policy per session. Compare a 44.1 kHz waveform split at uneven offsets against one continuous conversion. |
| 13 | P1 | [main.zig L593–627](../src/main.zig#L593) emits JSON only for new confirmations, including at EOF. Consumers miss tentative-only changes and may never receive a final event. | Emit changed tentative text and exactly one final event, including for silence and already-committed text. Parse every line as JSON. |
| 14 | P1 | [main.zig L58, L593–596](../src/main.zig#L593) treats read failures like EOF and discards a trailing odd PCM byte. Partial transcriptions can look successful. | Handle EOF separately, surface other errors and diagnose incomplete frames. Test an interrupted reader and a three-byte PCM file. |
| 15 | P2 | [stream.zig L293–307](../src/decode/stream.zig#L293) and [Engine.zig L65–98](../src/model/Engine.zig#L65) grow encoder scratch to exactly the current window. Cross-KV grows in exact increments beyond 512 frames. | Grow in bounded buckets up to the model context. Measure allocation count, peak memory and p95 step time over 24 seconds before changing defaults. |

### Decoder, alignment and transcript quality

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 16 | P0 | [decoder.zig L718–728](../src/decode/decoder.zig#L718) calls `tokens.toOwnedSlice` before using `tokens.items.len` for speculative confidence. The list is now empty. A zero score can bypass low-confidence fallback. | Calculate confidence before moving storage. Compare token IDs, probabilities and retry decisions against greedy decoding with the same model as draft. |
| 17 | P0 | [decoder.zig L548–558, L718–728](../src/decode/decoder.zig#L548) inspects the emptied list again for repetition. [Transcriber.zig L258–271](../src/decode/Transcriber.zig#L258) can carry a detected loop into the next prompt. | Capture the stop reason when breaking the loop. Test that the second chunk gets a clean prompt after a six-token stutter in both paths. |
| 18 | P1 | [decoder.zig L623–652, L842–871](../src/decode/decoder.zig#L623) selects a first speculative or beam token before enforcing the budget. Beam expansion also starts its range at one. | Check the effective budget before every strategy starts. Test zero, one and exhausted context with greedy, draft and beam modes. |
| 19 | P1 | [decoder.zig L652–684](../src/decode/decoder.zig#L652) stops speculative generation when a full batch no longer fits even if there are usable positions left. | Shrink the last verification batch or fall back to a target step. Use a nearly full prompt and compare with greedy until EOT. |
| 20 | P1 | [decoder.zig L658–674, L710–713](../src/decode/decoder.zig#L658) advances the target by K+1 after full acceptance, but the draft has consumed K inputs. [truncate](../src/tensor/kv_cache.zig#L96) cannot add the missing input. | Track the draft's consumed position and replay missing accepted tokens. Compare the next draft logits with a fresh prefill after two fully accepted batches. |
| 21 | P2 | [Transcriber.zig L215–225](../src/decode/Transcriber.zig#L215) encodes the draft even when [decoder.zig L470–475](../src/decode/decoder.zig#L470) selects beam search or nonzero-temperature sampling. | Share one eligibility check. Count draft encoder calls for greedy, beam and positive temperature. Expect zero for the latter two. |
| 22 | P1 | [decoder.zig L597–599, L665–670](../src/decode/decoder.zig#L597) passes target token IDs directly to the draft and compares IDs across vocabularies. [Engine.zig L402–405](../src/model/Engine.zig#L402) clamps out-of-range IDs. | Validate vocabulary, special-token mapping and context compatibility or translate IDs explicitly. Try English-only and multilingual pairs and report when speculation is disabled. |
| 23 | P1 | [Transcriber.zig L153–160, L241](../src/decode/Transcriber.zig#L241) drops the explicit user prompt whenever previous-text conditioning is off. | Separate the initial prompt from generated history. Test both prompt settings across two chunks with conditioning disabled. |
| 24 | P1 | [Transcriber.zig L185–186](../src/decode/Transcriber.zig#L185) skips every sub-350 ms span when there is more than one, even with VAD disabled. A 30.25-second input loses its last quarter second. | Restrict noise filtering to VAD or merge small fixed-window tails. Assert complete sample coverage for 30.25 and 60.2 seconds. |
| 25 | P1 | [Transcriber.zig L314–337](../src/decode/Transcriber.zig#L314) drops equal adjacent text regardless of time or speaker. It also skips advancing the aligned-word cursor. | Require evidence of an overlapping echo. Test two distinct “yes” responses followed by a different sentence and verify word ownership. |
| 26 | P1 | [Transcriber.zig L229–255, L289](../src/decode/Transcriber.zig#L289) lets each chunk detect its language, but groups words with the first retained language. | Pass the current decoded language into alignment. Test English followed by Chinese and document how the recording-level language is selected. |
| 27 | P1 | [align.zig L329–361](../src/decode/align.zig#L329) treats a token boundary as a possible character boundary. The split-character probe produced two invalid UTF-8 strings. | Accumulate byte pieces through a complete code point before classifying punctuation or flushing. Test split CJK and emoji bytes in words, JSON and subtitle output. |
| 28 | P1 | [Transcriber.zig L464–485](../src/decode/Transcriber.zig#L464) builds an alignment pass with SOT and text only, omitting task and language. The context check reserves four positions despite adding one. | Define the intended alignment prefix, derive row offsets and context limits from its actual length, and compare known word boundaries on multilingual and translated clips. |
| 29 | P1 | [tokenizer.zig L338–363](../src/model/tokenizer.zig#L338) encodes via greedy longest match and silently skips unmapped bytes. A round trip alone cannot establish the same token IDs used by a ranked BPE tokenizer. | Add reference token-ID fixtures for contractions, leading spaces, accents and hotwords. Implement rank-based merges where they diverge and report unmapped input. |
| 30 | P2 | [hotwords.zig L108–155](../src/decode/hotwords.zig#L108) scans every prefix of every sequence on every step. After 128 distinct continuation IDs, subsequent IDs can receive repeated boosts. | Index continuations by prefix and deduplicate with a reusable vocabulary-sized bitset. Test 129 continuations with a repeated final ID and benchmark large lists. |

### Model loading and training

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 31 | P0 | [hub.zig L202–207, L250–257](../src/model/hub.zig#L202) supplies no vocabulary for Safetensors bytes and treats sidecar read failures as absence. [safetensors.zig L231–234](../src/model/safetensors.zig#L231) substitutes test tokens such as `<t123>`. | Require a real tokenizer for production, support supplying one with byte loads and look in the current directory for bare filenames. Test missing, unreadable and valid sidecars. |
| 32 | P0 | [ggml.zig L111–178](../src/model/ggml.zig#L111), [gguf.zig L215–238](../src/model/gguf.zig#L215) and [safetensors.zig L231–252](../src/model/safetensors.zig#L231) keep earlier error cleanups active after the model takes ownership. [Model cleanup](../src/model/WhisperModel.zig#L183) frees those same resources. | Use a scoped initializer with a single owner after each transfer. Check allocation failure at every construction step and a normal late tensor-load failure with the testing allocator. |
| 33 | P1 | [safetensors.zig L84–113, L254–274](../src/model/safetensors.zig#L84) checks file offsets separately from dimensions and skips unsupported types. Loaders can return a model without verifying the complete expected tensor set. | Validate byte counts, ranks, required tensors and cross-layer dimensions before publishing a model. Cover missing projections, wrong shapes and unsupported required types. |
| 34 | P1 | [hub.zig L511–566](../src/model/hub.zig#L511) gives simultaneous downloads the same temporary filename and promotes nonempty data before checking its identity as the requested model. | Use distinct temporary files and one publisher per destination. Validate expected format and available preset metadata before rename. Simulate two writers and an interrupted replacement. |
| 35 | P1 | [hub.zig L367–386](../src/model/hub.zig#L367) constructs the entire quantized file in memory and directly writes the destination. An interrupted save can replace an existing working model with a partial one. | Stream tensors into a sibling temporary file and rename after successful close. Verify the old file survives a failed write and measure peak memory on a large export. |
| 36 | P0 | [Trainer.zig L384–410](../src/train/Trainer.zig#L384) feeds token embeddings and a head gradient into the final cross-attention adapter. [Engine.zig L472–492](../src/model/Engine.zig#L472) actually projects attention output, then applies residual, MLP and final normalization stages. | Cache the actual projection input and differentiate the remaining layers. Compare A and B gradients to finite differences of the full token loss on a tiny model with nonzero B and augmentation disabled. |
| 37 | P1 | [main.zig L724](../src/main.zig#L724) accepts arbitrary ranks, [safetensors.zig L437–460](../src/model/safetensors.zig#L437) can attach rank 65, and [gemm.zig L852–856](../src/tensor/gemm.zig#L852) silently skips it. Rank zero also divides by zero during initialization. | Enforce one supported range at training, loading and initialization or implement dynamic scratch. Verify ranks 0, 1, 64 and 65 and require every accepted nonzero adapter to affect predictions. |
| 38 | P1 | [main.zig L76–80](../src/main.zig#L76) discards the number of attached adapters. [Trainer.zig L479–504](../src/train/Trainer.zig#L479) writes custom names and `zsr-lora-v1` metadata while the README advertises Hugging Face compatibility. | Fail clearly on zero matches, report partial matches and document the exact schema. Round-trip through the advertised external consumer before claiming compatibility. |
| 39 | P1 | [main.zig L756–783](../src/main.zig#L756) pairs entire references with recordings. [Engine.zig L147–166](../src/model/Engine.zig#L147) limits the encoder to its context, and [L389](../src/model/Engine.zig#L389) rejects excessive text length later. | Validate both lengths with manifest line numbers before training. Reject or split overlong aligned pairs. Check a 45-second example and a reference longer than the decoder context. |
| 40 | P2 | [main.zig L735–784](../src/main.zig#L735) retains every padded Mel matrix. At 80 × 3,000 float32 values per clip, 10,000 short examples need about 9.6 GB just for features. | Load examples through a bounded cache or disk-backed feature store. Compare peak memory across corpus sizes with a fixed training order. |
| 41 | P1 | [Trainer.zig L317–318, L356–357, L427–434](../src/train/Trainer.zig#L427) skips unusable samples but includes them in the schedule, average loss and samples seen. | Validate once and count completed updates. Test one valid and one skipped sample, then reject an all-skipped dataset. |
| 42 | P1 | [main.zig L766–772](../src/main.zig#L766) uses the first language token on every multilingual training row. [The table starts with English](../src/model/tokenizer.zig#L14). | Accept and validate a manifest language field or training default. Inspect the teacher-forcing prompts for English, Spanish and mixed-language rows. |

### C ABI and Bun

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 43 | P0 | [capi.zig L345–350, L793–806](../src/capi.zig#L793) stores a borrowed model pointer in a stream. [index.ts L475–498](../ts/index.ts#L475) lets callers dispose of the model independently of open streams. | Have streams retain the native model until their own release. Document the C ownership contract and test both disposal orders, including a stream returned from a Bun `using` scope. |
| 44 | P1 | [capi.zig L352–377, L491–499](../src/capi.zig#L352) reads the option fields without checking the supplied `size`. The [Bun layout comments](../ts/index.ts#L241) still describe active fields as reserved. | Validate the size before preprocessing and option conversion. Check C offsets and TS packing against Zig, including byte 11 and offsets 64–95. |
| 45 | P1 | [capi.zig L606–629](../src/capi.zig#L606) reconstructs a transcript without task, timings or segment compression ratios. [Bun](../ts/index.ts#L303) can return both the original and a contradictory formatted copy. | Serve stored verbose JSON directly and retain metadata for other renderers. Compare the parsed result and rendered JSON on a translation, including all timing fields. |
| 46 | P1 | [capi.zig L418–449](../src/capi.zig#L418) frees outer arrays on construction failure but leaves earlier per-segment strings, word strings and word arrays allocated. | Track initialized entries or allocate a result arena. Fail each allocation while building two populated segments and require clean teardown. |
| 47 | P1 | [Engine.zig L73–97, L281–302](../src/model/Engine.zig#L73) frees partially initialized workspace slices on error while the fields still hold them. [Stream cache replacement](../src/decode/stream.zig#L303) also destroys old storage before a fallible replacement. | Construct replacements in locals, swap on success and leave one valid owner on failure. Inject allocation failure during growth, then retry and deinitialize. |
| 48 | P1 | [capi.zig L138–147, L509–513](../src/capi.zig#L138) clears the diagnostic and then directly returns many invalid-argument statuses. Unclassified failures default to I/O errors. | Centralize failure reporting. Test an invalid sample rate, unsupported output and bad model separately. Check status, meaningful error text and clearing on success. |
| 49 | P2 | [index.ts L258–292](../ts/index.ts#L258) narrows JS numbers directly into unsigned fields. Negative or fractional values can change meaning before Zig sees them. | Validate ranges and finiteness at the binding boundary. Cover negative `bestOf`, fractional thread counts, oversized beams and non-finite floats. |
| 50 | P2 | [index.ts L178–189, L262](../ts/index.ts#L178) does not infer word timestamps for ASS or per-word cue limits, unlike [the CLI](../src/main.zig#L236). | Apply the same automatic alignment rule to Bun or explicitly reject combinations that need it. Check karaoke timing and cue word limits without an extra flag. |

### HTTP, CLI and evaluation

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 51 | P1 | [server.zig L276–315, L506–525, L774](../src/server.zig#L276) spawns a thread per job and can decode multiple full recordings before waiting on one inference mutex. | Bound admission before decoding, use a worker queue, and return an explicit busy response when full. Track queue delay, decoded bytes and thread count under concurrent requests. |
| 52 | P1 | [server.zig L729–740, L774–783](../src/server.zig#L729) writes SSE from the segment callback while holding the shared inference lock. A failed write silences future callbacks but computation continues. | Separate socket writes from inference with bounded buffering and cancellation between chunks. Test a slow reader beside a short request and a disconnected reader during a long job. |
| 53 | P1 | [server.zig L721–745, L775–801](../src/server.zig#L775) can silently fall back to a regular response when SSE setup fails, or close an established stream without reporting a decoder error. | Define separate start-failure and midstream-error behavior. Simulate both and require exactly one terminal success or error when transport remains writable. |
| 54 | P1 | [server.zig L732–738, L790–800](../src/server.zig#L732) emits trimmed deltas without the spaces used by [the transcript join](../src/decode/Transcriber.zig#L394). Concatenating “hello” and “world” yields “helloworld”. | Share the text-joining rule. Require concatenated deltas to equal the final text on two segments, punctuation and non-space-delimited speech. |
| 55 | P1 | [server.zig L765–770, L790–801](../src/server.zig#L765) accepts diarization in streaming mode. [Labels are added after callbacks](../src/decode/Transcriber.zig#L368), and the done event omits them too. | Send final labeled segments keyed by stable IDs or reject this combination. Verify a two-speaker request delivers the same final labels as offline output. |
| 56 | P1 | [server.zig L601–608, L650–685](../src/server.zig#L601) silently substitutes defaults on malformed fields. Parsed values such as `best_of` can drive an unrestricted [sampling loop](../src/decode/decoder.zig#L362). | Use shared finite ranges and explicit errors for invalid fields. Test typo, zero, excessive and non-finite values before starting inference. |
| 57 | P1 | [main.zig L317–329, L360–373, L460–473](../src/main.zig#L317) maps different paths with the same stem to one destination. Multiple inputs with one explicit output also write repeatedly to that file. | Preflight destinations before starting workers. Test `a/take.wav` and `b/take.mp3` in serial and parallel, plus two inputs with one output path. |
| 58 | P1 | [main.zig L296–315, L344](../src/main.zig#L296) silently skips stdin in parallel batches and collapses file-specific failures into `BatchFailed`. | Reject or route stdin through one reader. Collect and report each failed path, stage and cause while preserving successful files. |
| 59 | P1 | [main.zig L839–879](../src/main.zig#L839) skips malformed evaluation rows and empty references. A corpus with no valid rows reports zero error. Silence examples cannot measure false speech. | Fail an empty evaluation, report skipped lines and accept explicit silence references. Report false positives on silence separately and include insertion counts in corpus scoring. |
| 60 | P2 | [formats.zig L517–565, L633–678](../src/export/formats.zig#L517) writes spoken text into WebVTT and ASS alongside formatting syntax. Literal brackets, cue separators and control sequences can alter rendering. | Escape text for each format without changing generated speaker and karaoke tags. Round-trip captions with literal markup, braces, arrows and newlines. |

### Performance and test coverage

| ID | Priority | Evidence and impact | Change and check |
| --- | --- | --- | --- |
| 61 | P2 | [diarize.zig L420–483](../src/decode/diarize.zig#L420) uses a full similarity matrix and scans pairs after each merge. At 10,000 segments the matrix alone takes about 400 MB, and merge selection is cubic. | Benchmark a packed triangle and nearest-neighbor chain for average linkage. Compare partitions on deterministic fixtures, including ties, and measure memory at 1,000 and 10,000 segments. |
| 62 | P1 | [diarize.zig L485–507](../src/decode/diarize.zig#L485) silently assigns further distinct clusters to speaker zero once the 64-entry relabeling table fills. | Size the map to actual clusters or reject unsupported counts. With 65 segments and 65 requested speakers, require 65 IDs or a clear error. |
| 63 | P2 | [diarize.zig L362–416](../src/decode/diarize.zig#L362) creates its own threads independently of the inference thread budget and [pool platform checks](../src/tensor/thread_pool.zig#L12). | Pass through the caller's budget and share dispatch policy while preserving per-worker FFT storage. Verify one-thread runs and simultaneous batch jobs. |
| 64 | P2 | [mel.zig L121–161](../src/audio/mel.zig#L121) regenerates missing filters and scans sparse ranges for each chunk. Safetensors models start with empty filters. | Prepare filter coefficients and nonzero ranges once per model. Compare features numerically for both Mel sizes and measure allocator calls in repeated streaming steps. |
| 65 | P2 | [server.zig L428–453](../src/server.zig#L428) and [capi.zig L725–739](../src/capi.zig#L725) run a complete encoder and build cross-KV for language detection even when [the model always returns English](../src/model/Engine.zig#L517). | Short-circuit after audio validation for English-only models. Share detection setup across the CLI and APIs. Verify the same output with zero encoder calls. |
| 66 | P2 | [bench/main.zig L66–100](../bench/main.zig#L66) reuses the same weight rows and inputs for all inner iterations and mutates the GELU input across calls. | Add distinct rows, reset mutable inputs outside timed work and consume outputs. Publish hot-cache and model-sized results separately with compiler, CPU, backend and thread count. |
| 67 | P2 | [tools/fuzz.zig L15–68](../tools/fuzz.zig#L15) mostly generates uniform bytes. Safetensors only reaches the header parser and the arena resets can hide missing per-object cleanup. | Add valid synthetic round-trip fixtures and a separate allocation-accounting test. Track successful parses and how often model construction and teardown actually run. |
| 68 | P2 | [server.zig L839](../src/server.zig#L839) tests host parsing and [main.zig L1506](../src/main.zig#L1506) tests command construction. Neither asserts end-to-end HTTP or CLI behavior. | Run the synthetic model on an ephemeral local port. Cover raw audio, multipart, SSE completion, JSON errors, CLI piping and output collisions. |
| 69 | P2 | [CI](../.github/workflows/ci.yml#L31) tests CPU variants but does not enable the optional macOS backends. [GEMM](../src/tensor/gemm.zig#L358) can use several distinct implementations. | Exercise Accelerate on macOS and run Metal parity where hardware permits. Compare numerical outputs against the portable implementation and report which backend actually ran. |
| 70 | P2 | [README](../README.md#L9) lists eight formats while [the renderer](../src/export/formats.zig#L112) dispatches twelve. Its speedup claims lack reproducible workload details in the quick start. | Generate the format list from a single registry. Publish reproducible accuracy and latency results with model, hardware, clip lengths and baseline flags, or qualify the estimates. |

## Verification and reproduction

The package pin check, Zig formatting, 29 core tests, one Zig C ABI test, one server test, the linked C99 smoke program, both Bun tests and 20,000 deterministic fuzz iterations with seed 1 passed. I used the pinned compiler, compiled the test roots directly and linked the smoke and Bun checks against a temporary shared library. The initial build reported insufficient disk space. Subsequent aggregate builds and the direct CLI test compilation exited with status 137 without a diagnostic. The cause of those exits is unconfirmed. I did not measure recognition accuracy on real speech, hardware speedups or external adapter compatibility.

### Zig probes

Run from the repository root in zsh with Zig 0.17.1 and the pinned Pantry dependencies already fetched into `zig-pkg`. These diagnostics are separate from the project's test suite.

```zsh
(
  set -e
  scratch=$(mktemp -d)
  trap 'rm -f "$scratch/options.zig" && rmdir "$scratch"' EXIT
  echo 'pub const use_accelerate = false; pub const use_metal = false; pub const version = "0.1.28";' > "$scratch/options.zig"
  audio=(zig-pkg/zig_audio-0.1.0-*/src/audio.zig)
  mime=(zig-pkg/zig_mime-0.1.3-*/src/root.zig)
  regex=(zig-pkg/zig_regex-0.5.4-*/src/root.zig)
  zig test -j1 -fstrip --dep speech -Mroot=review/probes.zig \
    --dep audio --dep mime --dep regex --dep build_options -Mspeech=src/lib.zig \
    -Maudio="$audio" -Mmime="$mime" -Mregex="$regex" -Mbuild_options="$scratch/options.zig"
)
```

### Bun formatting probe

Run after building the native library with `zig build lib`. Absolute timings vary by machine. The two views of the same result should agree.

```sh
bun -e '
import { SpeechModel } from "./ts/index.ts"
using model = SpeechModel.synthetic()
const samples = Float32Array.from({ length: 4000 }, (_, i) => 0.2 * Math.sin(i * 0.1))
const result = model.transcribePcm(samples, 16000, 1, {
  useVad: false, threads: 1, task: "translate", format: "verbose_json"
})
const rendered = JSON.parse(result.formatted)
console.log(result.task, rendered.task, result.timings.encode_ms, rendered.timings.encode_ms)
'
```
