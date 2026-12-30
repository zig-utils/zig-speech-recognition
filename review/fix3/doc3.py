from pathlib import Path
p=Path("README.md")
s=p.read_text().replace('Complete transcript APIs and the final SSE event retain text and segment\nmetadata proportional to output size. The `loadMono16k*` helpers explicitly\nreturn an owned waveform. HTTP buffers the request body up to its configured\nlimit (128 MiB by default).','''Complete transcript APIs and the default final SSE event retain text and
segment metadata proportional to output size. The `loadMono16k*` helpers
return an owned waveform. Raw PCM and encoded HTTP uploads stream directly
into the decoder. Multipart requests use buffered parsing. The default
limits are 128 MiB per body, 256 MiB of shared request buffers and four
hours of decoded audio per request.''').replace('WebM with unlaced Opus blocks','WebM with laced or unlaced Opus blocks').replace('limits each Ogg packet, MP4 access unit and MP4 movie or fragment index to\n16 MiB. Each WebM track entry and Opus block is limited to 1 MiB.', '''pages seekable MP4 sample tables from the source. Each Ogg packet, MP4
access unit, retained forward-only movie index and fragment index has a
16 MiB limit. Each WebM track entry and Opus block is limited to 1 MiB.''')
i=s.index('The recording language and probability')
j=s.index('## Training and evaluation',i)
s=s[:i]+'''The first accepted speech window sets the recording language. A silent
recording reports `und`. Word probabilities reflect recognition confidence.
An `approximate` word time indicates estimated alignment or insufficient
room at a timestamp cut. C callers can query `zsr_word_approximate_v1`.

Use `--track-id` to select an MP4 track ID or a Matroska track number.
The default is the first supported audio track. WAV input shares a single
resampler across data chunks. WAV lists (`wavl`) are rejected. Zig callers
can choose `.mean`, `.{ .channel = 0 }` or the default `.dialogue` mix.
Dialogue mixing protects stereo speech against phase cancellation and uses
the extensible WAV speaker mask to favor front center and exclude LFE.

At zero temperature, `--beam-size` selects greedy or beam search. Positive
temperatures use `--best-of` independent samples, including during fallback.
Use `--seed` to reproduce sampling across windows. A beam width above one
requires a zero-temperature pass. Patience applies only to beam search.

With redaction enabled, callbacks hold back text that can still form a
sensitive identifier. Live sessions suppress tentative text. An unresolved
private suffix exceeding 16 KiB stops delivery with an error. Review
transcripts before sharing sensitive recordings.

Use `?stream=true&delta_only=true` for raw HTTP audio, or set both multipart
fields to `true`, to receive transcript deltas followed by a summary with
`duration_ms` and `segment_count`. Concatenate each `transcript.text.delta`
exactly as received. Omit `delta_only` for a complete `transcript.text.done`
event. An interrupted inference can emit `transcript.text.error` while the
connection is writable. A full inference queue returns HTTP 503.

### Bun and C input

`model.transcribeReader(readInto, options, onSegment)` fills a borrowed
Uint8Array synchronously. Return a byte count, return zero at EOF, or throw
to abort. The optional segment callback receives one settled segment at a
time. Returning false cancels delivery. With a callback, the final transcript
contains summary metadata and empty text and segments. The C equivalent is
`zsr_transcribe_reader_v1`. Reader callbacks must return for cancellation
to take effect. The extended C options support native-only and JSON-only
results, a sampling seed and a track ID.

For nonblocking inference, use a `SpeechWorker`. Each worker owns a model
and accepts one operation at a time. Await every push before sending more
audio. Closing waits for pending work and releases the stream and model.

```ts
import { SpeechWorker } from 'zig-speech-recognition'

await using worker = await SpeechWorker.loadFile('model.bin')
const transcript = await worker.transcribeFile('speech.flac')
console.log(transcript.text)
```

### Streaming measurements

`zig build bench -- zig-out/bench.json` also writes
`zig-out/bench.json.stream.json`. It feeds a deterministic synthetic
recognizer 20 ms blocks with one 10 ms producer stall. The report separates
audio consumed before the first hypothesis and first confirmation from
wall time, push latency, revision count, allocation traffic and peak bytes
retained between pushes. Use real recordings to evaluate recognition quality.

'''+s[j:]
p.write_text(s)
