# Round 6 implementation and verification

The numbers follow the [original findings](../review/round6/findings.csv). Each entry names the implementation decision. The verification notes below distinguish measured behavior from checks that require release infrastructure. The original recordings and observations remain the comparison point.

## Inputs, speech and delivery

| Rank | Change |
| ---: | --- |
| 1 | Compare redirected standard input with destinations by file identity, including hard links. Pipes have no regular-file reservation. |
| 2 | Expand A-law and µ-law samples to signed 16-bit PCM before channel mixing and resampling. |
| 3 | Revisit internal pauses in a pending live window at commit. Decode each side independently and reconcile with the immutable prefix. |
| 4 | Remember the native model's source identity and reject an alias before saving. |
| 5 | Check the complete checkpoint header and payload before mutating any parameter. The checksum detects accidental changes. |
| 6 | Use decoded sample identity for training and validation overlap, independent of media tags. |
| 7 | Reserve a preset's eventual cache path before a cold fill. |
| 8 | Recognize a Safetensors header under another extension when reserving adjacent files. |
| 9 | Include parenthesized area codes following a country prefix. |
| 10 | Map typographic separators to ASCII for matching and retain byte offsets into the original text. |
| 11 | Validate dotted birth dates with the same calendar rules as other numeric dates. |
| 12 | Retain spaced web prefixes in the private streaming suffix. |
| 13 | Walk back through dictated local-part components before publishing an email mask. |
| 14 | Stop international email matches at clause punctuation. |
| 15 | Clear prompt history at a sustained speech handoff and preserve the new onset. |
| 16 | Reset the live noise estimate at an endpoint so a soft trailing question can start its own turn. |
| 17 | Separate resumed speech after a gain dip before reconciling repeated text. |
| 18 | Recognize persistent single-carrier signals using periodicity across the recording. |
| 19 | Shift speaker windows inward over short utterances to prevent isolated final syllables becoming identities. |
| 20 | Promote compact CLI JSON when explicit metadata requires segments or speakers. |
| 21 | Reject a track ID for raw worker PCM before posting a transferable. |
| 22 | Track accepted stream format, reject incompatible pushes locally and clear the format on successful reset or flush. |
| 23 | Return HTTP 415 for unsupported WAV lists. |
| 24 | Validate baseline counts, flags, rates, samples and per-language totals, with row or language diagnostics. |
| 25 | Default corpus recognition to automatic language selection. Include the opt-in reference hint in baseline identity. |
| 26 | Use the Moonshine inference path during manifest evaluation. |
| 27 | Check alignment coverage before using timed words as caption or viewer text. Preserve the entire segment on incomplete coverage. |
| 28 | Consume telephone URI extensions within the phone mask. |
| 29 | Use speech context to distinguish local numbers from unrelated numeric sequences. |
| 30 | Keep expiry dates separate from card matches. |
| 31 | Resolve calendar-valid spans before competing long numeric matches. |
| 32 | Recognize spelled-out month dates and hold partial month names across updates. |
| 33 | Recognize the date portion of an ISO date and time. |
| 34 | End a URL before multilingual clause punctuation. |
| 35 | Exclude conversational and time expressions from spoken address matching. |
| 36 | Separate the adaptive endpoint switch from the user-specified silence duration. |
| 37 | Bound speaker feature windows by audible samples instead of padding length. |
| 38 | Use both fixed and automatic speaker controls and count word centers against reference intervals. |
| 39 | For short repeated edge runs, check independent acoustic pulses and exact word alignment before removing an unsupported occurrence. |
| 40 | Require speech evidence for an extremely short multiword closing segment after an earlier caption. |

## Training, serving and worker behavior

| Rank | Change |
| ---: | --- |
| 41 | Require finite parameters, nonnegative losses and nonnegative optimizer variances before restore. |
| 42 | Resolve regional language codes through the tokenizer for training. |
| 43 | Emit a JSON training summary with sample counts, losses, epoch and output details. |
| 44 | Bind resume identity to source samples regardless of feature caching. |
| 45 | Compute recording identity during decoding and check the same identity when uncached audio is used again. |
| 46 | Borrow unmodified features when augmentation is disabled. |
| 47 | Reload the serialized adapter and complete validation before replacing the output. |
| 48 | Identify each file in multi-input live output. |
| 49 | Explain when a requested job count cannot run concurrently. |
| 50 | Report discarded annotations in CLI diagnostics or HTTP warning headers. |
| 51 | Explain how to populate the speaker TSV column. |
| 52 | Canonicalize language names and codes before comparing HTTP fields. |
| 53 | Compare HTTP format aliases by renderer. |
| 54 | Resolve primary language subtags at recognition entry points. |
| 55 | Return eligible buffered multipart replies to the HTTP worker for reuse. Streamed uploads and SSE retain bounded direct writes. |
| 56 | Separate detection counts from transcription, including buffered replies. |
| 57 | Serialize request ID, origin and additional response headers through shared code. |
| 58 | Track completion encoding errors separately. Send an error event only while the event framing is intact. |
| 59 | Check translation capability before worker transfer. |
| 60 | Validate language tags against the loaded vocabulary before transfer. |
| 61 | Reject hotword elements containing delimiters or no text. |
| 62 | Require a compatible renderer for nondefault caption controls. |
| 63 | Copy only a partial view's byte range and transfer its bounded owned copy. |
| 64 | Omit a zero major amount when a nonzero subunit is spoken. |
| 65 | Interpret a single currency fraction digit as tenths. |
| 66 | Allow a connector within a major and minor currency phrase. |
| 67 | Compose decimal magnitudes with their numeric multiplier. |
| 68 | Apply the currency after the complete scaled amount. |
| 69 | Normalize Arabic grouping and decimal characters. |
| 70 | Fold fullwidth Latin letters before comparison. |
| 71 | Report primary metric equality independently of exact normalized text. |
| 72 | Preserve ampersands as spoken conjunctions in English. |
| 73 | Check manifest structure and language metadata before running inference. |
| 74 | Treat undetermined reference language as neutral scoring without prompting. |
| 75 | Route row diagnostics through the CLI JSON error writer. |
| 76 | Emit null rates for empty denominators while preserving insertion and false-speech data. |

## Measurements, models and audio

| Rank | Change |
| ---: | --- |
| 77 | Require unique baseline IDs and an exact match to the current item set. |
| 78 | Compare the pause proxy's coverage and unknown words before accepting an improvement. |
| 79 | Compare full-context control scores by identity and expose an advisory mode. |
| 80 | Resolve names and regional tags once for grouping, identity and scoring. |
| 81 | Check score components and denominators before aggregation. |
| 82 | Preserve successful primary results when a control fails. |
| 83 | Alternate primary and full-context runs under the same repeat policy. |
| 84 | Accept timed speaker intervals and report missed and spurious transitions separately from pause coverage. |
| 85 | Store individual timing samples on the corresponding clip. |
| 86 | Read configured compute slots and peak simultaneous admissions from the server. |
| 87 | Retain dispatch, compute wait, reacquisition and processing samples under load. |
| 88 | Compare each response with the serial transcript and duration. Count mismatches and support explicit silence controls. |
| 89 | Classify recognized unsupported WAV compression separately from malformed streams. |
| 90 | Preserve media failure categories in native status codes. |
| 91 | Document lossless extraction of Matroska FLAC to a supported native stream. |
| 92 | Require sustained activity before opening the detection window. |
| 93 | Maintain a bounded circular pre-roll and rotate it once on activation. |
| 94 | Carry normalization gain across windows with a bounded transition and amplitude cap. |
| 95 | Resolve checkpoint directories before inspecting or loading models. |
| 96 | Accept neutral shared options for Moonshine. |
| 97 | Distinguish absent, empty and unverified cache entries without loading weights. |
| 98 | Report the detected container and count loaded matrices by actual storage type. |
| 99 | Serialize quantization paths, sizes, type and container in JSON mode. |
| 100 | Fall back to a preset only on a missing path. |
| 101 | Let automatic fill waiters skip a redundant digest and load the published model directly. |
| 102 | Include HTTP status and attempt counts in download diagnostics. |
| 103 | Record input kind, model, quantization, warmups, iterations and effective benchmark options. |
| 104 | Report compute RTF, elapsed RTF samples, median elapsed time and elapsed throughput. |
| 105 | Limit dispatched workers by the number of chunks. |
| 106 | Expose the native effective thread limit separately from the compiled maximum. |

## Export and distribution

| Rank | Change |
| ---: | --- |
| 107 | Keep trailing punctuation with the previous lexical word at cue limits. |
| 108 | Move a speaker label onto its own line when necessary without splitting the label. |
| 109 | Compare consecutive speaker IDs within a merged ASS dialogue. |
| 110 | Insert a word joiner before bracket-leading lyrics. |
| 111 | Encode literal SRT markup after wrapping visible characters. |
| 112 | Add versioned nullable confidence data while retaining legacy numeric fields. |
| 113 | Isolate speech direction from left-to-right time and speaker labels. |
| 114 | Cache folded text and row references, updating visibility and counts together. |
| 115 | Distinguish a reader callback summary from a complete Bun transcript. |
| 116 | Add track, threads and preprocessing to native and Bun detection while retaining the original C function. |
| 117 | Defer native loading until the first FFI call. |
| 118 | Ship C smoke, fuzz and benchmark sources needed by the Zig build graph. |
| 119 | Run the synthetic worker and stream lifecycle in the installed-package matrix. |
| 120 | Compare standalone archive names, file modes and bytes with the prebuilt tree. Exercise swapped archives locally. |
| 121 | Record FreeBSD as cross-build and archive coverage pending a native runner. |
| 122 | Read back exact public versions after publication and compare against the staged files. |
| 123 | Expose repeat, p95, context, reference prompt and speaker settings to manual quality runs. |
| 124 | Isolate manual measurements from automatic branch cancellation. |
| 125 | Check renderer enumeration, runtime parsing, CLI and HTTP help, generated binding data and dispatch. |
| 126 | Map exhausted decoding to a consistent HTTP recognition error. |
| 127 | Return a dedicated recognition failure status across C and Bun. |
| 128 | Serve both TSV formats with the tab-separated media type. |
| 129 | Document CLI-compatible steps and short-step costs for C and Bun. |
| 130 | Test disabled silence commits and values around the 125 ms floor. |
| 131 | Validate worker arguments without constructing native pointer buffers on the caller. |
| 132 | Normalize the cents sign next to digits. |
| 133 | Provide an optional initialism normalization policy. |
| 134 | Provide optional acoustic marker filtering. |
| 135 | Report sample counts, range and median. Flag small profiles and require sufficient observations for p95 gates. |
| 136 | Preserve milliseconds in Markdown timestamps. |
| 137 | Normalize viewer search text and queries to NFC. |
| 138 | Include generated catalogs, tests, pin scripts and their input files in the Bun package. |

## Verification

These local checks ran at different stages of development on macOS with Zig 0.17.1. The table above tracks the code changes. Some findings share a test and some require release infrastructure.

| Area | Observed result |
| --- | --- |
| Files and audio | Redirected input, hard links, a cold preset cache destination and a renamed Safetensors sidecar were protected. Each G.711 variant decoded to 79,513 samples with matching nonzero RMS across file, byte and reader inputs. Both ADPCM fixtures reported unsupported compression. |
| Training | A tiny.en Q8 training run and resume produced the same adapter. A changed coefficient, negative loss, negative variance and validation data with changed metadata but identical audio were rejected. Regional language tags and JSON output worked. |
| Recognition | All 12 pause controls retained both clauses. Four 1,700 ms endpoint cases first lost the second clause and later retained it at 0, 1,199, 1,200 and 1,201 ms. Nine modulated-tone controls yielded no speech. The 1,400 ms A–B–A control returned three turns with the first identity restored. |
| Repeated words | Three Q8 voices produced three occurrences each of “no” and “now”. The unit test preserves a distinct fourth pulse. Longer four-repeat phrases still produced recognition errors on tiny.en, so pulse coverage alone cannot establish general word accuracy. |
| Models and corpus | Quantized GGML and GGUF outputs reloaded. Moonshine directory evaluation worked. The corpus comparison rejected duplicate IDs, missing samples, broken pause coverage and a full-context regression. |
| Service and distribution | Six contention profiles matched serial controls. The unpacked package passed 11 Bun tests with 120 assertions. Local archive checks rejected swapped payloads. No release was published. Registry readback, other operating systems and native FreeBSD execution remain unverified. |

### Local build limits

An earlier core run passed 150 tests and skipped three. The C smoke test also passed. After the final change to closing captions, the CLI passed Zig semantic analysis and all four focused Zig checks passed. An isolated run of the revised energy check on the two recorded endings rejected both decaying fragments and accepted the spoken phrase. The preceding decoder build inserted an extra “Thank you” in both recordings. End-to-end confirmation of that last correction is still pending.

The host repeatedly killed compiler processes during single-job builds. The complete Zig suite, optimized build and updated CLI integration suite could not be confirmed on the final revision. The new speech control script bundled successfully. Its component cases were run separately during development.

### Reproducing the speech checks

With the native library built, run `bun tests/speech-controls.ts /path/to/ggml-tiny.en-q8_0.bin` on macOS with FFmpeg and the Samantha, Karen and Daniel voices installed. The script synthesizes temporary recordings, measures insertions and deletions for each repeated word, checks both endings of the same question and verifies the returned speaker sequence and all four streaming thresholds. Results depend on the model and the installed voices.

### Compatibility

Start a fresh training run for older checkpoints. Restore now requires `ZSRTRAIN3`. Measure a new version 3 corpus baseline with the same hint policy as the comparison. Native consumers with exhaustive error handling should recognize `ZSR_RECOGNITION_FAILED` (8). For streaming, explicitly selecting a silence interval uses a fixed threshold unless adaptive endpoint detection is requested.
