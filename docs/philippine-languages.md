# Philippine languages

This guide covers Filipino and Tagalog (`tl`, `fil`), Cebuano or Bisaya
(`ceb`), Philippine English (`en-PH`) and code-switched Taglish and Bislish.

## Choosing a language

`-l` / `--language` on the CLI, the `language` field of
`/v1/audio/transcriptions` (multipart or raw query), the C `language` option
and the Bun `language` option all go through one resolver. Matching ignores
case. Region, script and variant subtags are accepted and ignored, with `-`
or `_` as the separator.

| You pass | Decoder token | Reported language | Extra prompt |
| --- | --- | --- | --- |
| `tl`, `tagalog`, `fil`, `filipino`, `pilipino`, `tgl`, `tl-PH`, `fil-PH` | Tagalog | `tl` | none |
| `taglish` | Tagalog | `tl` | Taglish prompt |
| `ceb`, `cebuano`, `bisaya`, `binisaya`, `visayan`, `sugbuanon`, `ceb-PH` | Tagalog | `ceb` | Cebuano prompt |
| `bislish` | Tagalog | `ceb` | Bislish prompt |
| `en`, `english`, `eng`, `en-PH`, `en-US` | English | `en` | none |
| `tl,en`, `ceb,en`, any comma list | detected among the list | the winning entry | that entry's prompt |
| `auto` or nothing | detected among all languages | detected code | none |

Unknown names fail with `UnsupportedLanguage` (HTTP 400, C
`ZSR_INVALID_ARGUMENT`) instead of falling back to detection.

### Cebuano strategy

Whisper's 100-language table has no Cebuano token. Left to automatic
detection, Cebuano often scores as Tagalog, Malay, Indonesian, Javanese or
Spanish, and the transcript drifts into that language's spelling. Requesting
`ceb` instead:

1. conditions the decoder on the Tagalog token, the closest Central
   Philippine language Whisper was trained on, so it never selects Malay,
   Indonesian or Spanish;
2. starts each window that has no caller prompt and no history with a short
   Cebuano sentence as `<|startofprev|>` context, so spelling and function
   words (`ang`, `sa`, `ug`, `kaayo`) stay Cebuano;
3. reports `ceb` in transcripts, `X-Detected-Language`, C and
   Bun results, and evaluation reports.

A `--prompt` you pass replaces the built-in prompt. Training rows labeled
`ceb` use the same Tagalog token, so a LoRA adapter trained on Cebuano is
conditioned exactly as inference conditions it.

### Code-switched speech

For Taglish and Bislish, prefer a fixed language over `auto`:

- `-l taglish` or `-l bislish` keeps the Tagalog token and adds a short
  code-switched prompt, so English words stay in English spelling.
- `-l tl,en` (or `ceb,en`) still detects, but only among the listed
  languages, with the probability renormalized over them. The first window
  with speech fixes the language for the rest of the recording.

## Scoring Filipino and Cebuano

`asr eval --language tl` (or `fil`, `ceb`, `taglish`, `tl,en`, ...) applies
the Philippine normalizer to both the reference and the hypothesis. Corpus
evaluation without `--language` uses each recording's reported language, so
Cebuano recordings decoded with `-l ceb` score with Cebuano rules.

| Rule | Example | Normalized |
| --- | --- | --- |
| Elisions and contractions expand | `'yung`, `sa'n`, `n'yo`, `ba't`, `'pag`, `'wag` | `iyong`, `saan`, `ninyo`, `bakit`, `kapag`, `huwag` |
| Bare ASR spellings match | `yung`, `nyo`, `niyo`, `bat`, `pag`, `wag` | same full forms |
| Tagalog `'di` and Cebuano `di'` | `'di ko alam`, `di' ko` | `hindi` (tl), `dili` (ceb) |
| Cebuano `wa'y` | `wa'y problema` | `walay problema` |
| `'t` and `'y` linkers | `bata't matanda`, `ako'y` | `bata at matanda`, `ako ay` |
| Hyphenated affixes join | `mag-aral`, `nag-usap`, `pag-ibig` | `magaral`, `nagusap`, `pagibig` |
| Reduplication is one word | `araw-araw`, `araw araw`, `isa-isa` | `arawaraw`, `isaisa` |
| Accents and `ñ` fold | `Parañaque`, `bakâ`, `pô` | `paranaque`, `baka`, `po` |
| Tagalog numbers | `dalawampu't isa`, `apat na raan`, `labing-isa` | `21`, `400`, `11` |
| Cebuano numbers | `napulog usa`, `kawhaan ug lima`, `usa ka gatos` | `11`, `25`, `100` |
| Spanish loans | `alas singko`, `bente singko` | `alas 5`, `25` |
| Ordinals | `ika-5`, `ikalima`, `ikalawa`, `pangatlo` | `5th`, `5th`, `2nd`, `3rd` |
| Peso amounts | `₱25`, `bente singko piso` | `25 pesos` |

English words keep the English rules, so Taglish `I'll` still becomes
`i will` and `twenty five` becomes `25`. Words that look like Philippine
forms but are English (`to`, `no`) only expand with the apostrophe (`'to`,
`'no`). Cebuano `daan` (old) and Tagalog `tulo` (drip) are left alone in the
other language. Pass `--accents preserve` to score `ñ` and accents as
distinct letters.

## Hotwords for names and places

`--hotword` (HTTP `hotwords`, C `hotwords`, Bun `hotwords`) boosts the BPE
continuation of each phrase as the decoder spells it. Philippine names are
usually several tokens, and `ñ` or accented vowels can split across byte
tokens. The trie only holds whole phrases, so the boost after a lead byte
goes to the byte that completes the letter, and every boosted path ends on a
complete UTF-8 word.

Each phrase is added as written, with a leading space, in lowercase and with
a capital first letter. Case changes cover Latin-1 letters, so `ÁNGELES`
also matches `ángeles` and `ñora` also matches `Ñora`.

```bash
asr transcribe -m large-v3-turbo -l fil-PH \
  --hotword "Parañaque,Lapu-Lapu,Barangay San Isidro,Mandaue" \
  --hotword-boost 3 meeting.m4a
```

Keep hotwords to names the model misspells. A larger boost (default 2.5)
also pulls similar ordinary words toward the list, so check a few clips with
`asr eval` before raising it.

## Streaming

`asr stream` and `zsr_stream_*_v1` confirm a word only when two consecutive
hypotheses agree on it as a whole word, ignoring case and trailing
punctuation. Code switching does not change this rule:

- `Kumain na ako, then I went` confirms word by word across the switch.
- A spelling that flips between steps (`Nag-meeting` and `Nagmeeting`, or
  `Parañaque` and `Paranaque`) stays tentative until it settles, and part of
  a word or a multibyte letter is never confirmed.
- With `-l tl,en` or `ceb,en`, the stream detects once, on the first step
  with speech, and keeps that language until `reset`. Re-detecting each step
  could switch tokens mid-utterance and revise text you already saw.
- Use `-l taglish` or `-l bislish` for the steadiest output. The steering
  prompt applies until the stream has its own confirmed history.
- Confirmed words are never sent twice. When a later hypothesis respells
  them (`matas` to `matakas`) or splits one (`nangahimbawa` to
  `nangang himbawa`), the stream lines the new text up with what it already
  confirmed and continues after it. A merged pair (`na ang` to `naang`)
  no longer anchors on an earlier `ang` and repeats half the sentence.
- When the confirmed text primes the model to skip ahead and write a
  phrase of three or more words twice, the span is decoded again without
  that history, and the stream keeps the reading that does not repeat.
- A short clip that Whisper reads back in a loop at the end of the stream
  keeps its first reading, and a loop in a span under half a second keeps
  its first copy, so the stream finishes instead of failing with
  `RepetitionLoop`.
- Multilingual models use fixed endpoints by default in `asr stream`, and
  never split a buffered span at a short reply. Readers pause 140 to 700 ms
  inside a sentence, and the adaptive endpoint committed each half as its
  own sentence. Pass `--endpoint adaptive` to choose it anyway; the C and
  Bun constructors keep their documented adaptive default.

| `small`, 25 clips, streamed | Adaptive endpoint | Fixed endpoint |
| --- | ---: | ---: |
| `ceb_ph`, one-epoch Cebuano adapter | 45.33% | 38.90% |
| `fil_ph`, no adapter | 39.05% | 33.74% |

With fixed endpoints, also splitting at short replies scored 42.42% on the
Cebuano set. Offline decoding of the same clips scores 37.98% and 28.98%.
The shipped two-epoch Cebuano adapter streams at 37.21% with fixed
endpoints (36.91% offline), and `fil_ph` without an adapter at 33.61%.
Before the two repeat fixes above they scored 40.28% and 33.74%; the fixes
improved 3 Cebuano clips and 1 Filipino clip and worsened none.

## Benchmarking on Apple Silicon

`scripts/ph-bench.ts` builds a release binary with
`zig build -Doptimize=fast -Daccelerate=true -Dmetal=true` (plain
`-Doptimize=fast` elsewhere, or with `--cpu-only`) and runs `asr eval` for
every model and set, one at a time so a 16 GB machine never holds two models.
It records WER, CER, the S/I/D counts, real-time factor and peak resident
memory from `/usr/bin/time`.

```bash
# FLEURS fil_ph and ceb_ph test splits from Hugging Face, into bench/ph/data
bun scripts/ph-bench.ts prepare --download
# or reuse a FLEURS copy you already have
bun scripts/ph-bench.ts prepare --fleurs ~/datasets/fleurs

# small, medium and large-v3-turbo on every set that exists
bun scripts/ph-bench.ts run --models small,medium,large-v3-turbo

# a quick pass, or your own clips (see bench/ph/custom.example.tsv)
bun scripts/ph-bench.ts run --models small --limit 25
bun scripts/ph-bench.ts run --sets custom --custom bench/ph/data/my-clips.tsv --custom-language taglish
```

| Set | Source | Language flag |
| --- | --- | --- |
| `fil_ph` | FLEURS Filipino | `fil` |
| `ceb_ph` | FLEURS Cebuano | `ceb` |
| `en_ph` | your clips in `bench/ph/data/en_ph.tsv` | `en-PH` |
| `taglish`, `bislish` | your clips in `bench/ph/data/<set>.tsv` | `taglish`, `bislish` |
| `custom` | `--custom <tsv>` | `--custom-language` (default `tl,en`) |

Each run writes `bench/ph/results/<time>/summary.md`, `summary.json` and one
`asr eval --report` JSONL per model and set, with every hypothesis and its
decoding settings. Models download on first use to
`~/.cache/zig-speech-recognition/models` (small about 0.5 GB, medium and
large-v3-turbo about 1.5 GB each). Audio, manifests and results stay out of
git.

RTF is processing time over audio time, so lower is faster. Compare runs
from the same machine, thread count (`--threads`, default 8) and power
state.

### Reference baseline

`small` (f16) on the first 25 clips of each FLEURS test split, Apple M2 Pro
with 16 GB, 8 threads, Accelerate and Metal, measured 2026-12-28 with
`bun scripts/ph-bench.ts run --models small --limit 25` (add
`--without-timestamps` for the untimestamped rows):

| Set | Flags | WER | CER | S/I/D | RTF | Peak RSS |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `fil_ph` | `-l fil` | 28.57% | 9.87% | 160/35/15 | 0.188 | 1117 MB |
| `fil_ph` | `-l fil --without-timestamps` | 28.16% | 9.84% | 162/32/13 | 0.202 | |
| `ceb_ph` | `-l ceb` | 50.38% | 14.96% | 254/25/50 | 0.288 | 1303 MB |
| `ceb_ph` | `-l ceb --without-timestamps` | 50.08% | 14.90% | 254/23/50 | 0.150 | |
| `ceb_ph` | `-l tl --without-timestamps` | 50.69% | 13.64% | 261/21/49 | 0.143 | |

Before window advancing was fixed, the timestamped rows read 55.92% for
`fil_ph` and 78.56% for `ceb_ph`, almost all insertions: when a window
closed its last segment before the end of the clip, the remaining second or
two was decoded again and `small` repeated the sentence it had just written.
A window that ends on a single closing timestamp is now consumed whole, as
in OpenAI's reference decoder.

On these clips the Cebuano steering prompt (`-l ceb`) and plain `-l tl` are
within a point of each other; measure on your own data before relying on it.

### Model comparison

Same 25 clips per set and machine, measured 2026-12-28 and 2026-12-29 with
`bun scripts/ph-bench.ts run --models <model> --limit 25`. RTF and memory
vary between runs, so they are given as ranges:

| Model | `fil_ph` WER | `fil_ph` CER | `ceb_ph` WER | `ceb_ph` CER | RTF | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 68.16% | 22.97% | 77.18% | 28.04% | 0.03 to 0.04 | |
| `small` | 28.57% | 9.87% | 50.38% | 14.96% | 0.19 to 0.29 | 1.1 to 1.3 GB |
| `medium` | 19.05% | 6.40% | 43.95% | 12.56% | 0.83 to 0.96 | 1.6 GB |
| `large-v3-turbo` | 13.06% | 4.49% | 40.12% | 12.26% | 0.75 to 1.11 | 2.0 to 2.3 GB |

`large-v3-turbo` is the most accurate model for both languages, and `small`
is the fastest one that is still usable. Cebuano stays far behind Filipino on
every model because Whisper has no Cebuano training label. A LoRA adapter
trained on FLEURS (below) brings `small` to 36.91% on the same clips
(50.08% without it on the current build).

Multilingual models with a shallow decoder (`tiny`, `base` and
`large-v3-turbo`, under 12 decoder layers) always encode the full 30 s window. Trimming it to the
speech made `large-v3-turbo` invent text, Greek letters included, and scored
36.46% and 54.82% on these sets. `small` and larger still trim, but never
below 8 s, because Whisper needs to see silence after a short phrase to
stop. English-only models keep a 3 s minimum, because their
[recovery checks](recognition.md#full-context-for-uncertain-sentences)
compare the trimmed reading with a full-context one. `--no-dynamic-ctx`
forces the full window for every model.

## Adapting Whisper to Cebuano and Taglish with LoRA

`asr train` fits a small LoRA adapter on the decoder's final cross-attention
output projection. It runs natively, with no Python, and the adapter loads
with `--lora` on `transcribe`, `stream`, `eval` and `serve`.

1. Write a training manifest. The third column overrides `--language` per
   row. Rows labeled `ceb` train with the Tagalog token that inference uses
   for Cebuano, so training and decoding see the same prefix. Each clip must
   be 30 seconds or less, and each transcript must fit the text context.

   ```text
   clips/sugbo-001.wav	Maayong buntag sa tanan, unsa may atong hisgotan karon?	ceb
   clips/sugbo-002.wav	Wa'y problema, ugma na lang nato i-check ang schedule.	ceb
   clips/opis-001.wav	Nag-meeting kami kanina, then I'll send the report bukas.	tl
   ```

2. Hold out separate clips for evaluation, and measure the base model first:

   ```bash
   asr eval -m small -l ceb --manifest dev.tsv --report base.jsonl
   ```

3. Train. Small is the practical base on a 16 GB Mac. Rank 8 and alpha 16
   are the defaults.

   ```bash
   asr train -m small -l ceb --manifest train.tsv -o adapters/ceb-small.safetensors \
     --epochs 5 --rank 8 --alpha 16 --lr 1e-3 -t 4
   ```

   `--no-spec-augment` turns off random masking and caches the frozen
   encoder output (up to 128 MiB), which is faster for small sets but
   overfits sooner. Training encodes the same trimmed window inference
   uses; `--no-dynamic-ctx` encodes the full 30 s window instead, about
   three times slower on `small` with no accuracy gain in our runs.

4. Compare with the adapter, and keep it only if held-out WER drops:

   ```bash
   asr eval -m small -l ceb --manifest dev.tsv --lora adapters/ceb-small.safetensors --report lora.jsonl
   bun scripts/ph-bench.ts run --models small --sets custom --custom dev.tsv --custom-language ceb \
     --lora adapters/ceb-small.safetensors
   ```

### Measured: Cebuano adapter from FLEURS

The FLEURS Cebuano training split (3,261 clips of 1,502 sentences, none of
them in the test split) is enough to train a useful adapter with no data
of your own. The adapter measured below ships as
[`adapters/ceb-small-fleurs.safetensors`](../adapters/README.md):

```bash
asr transcribe -m small -l ceb --lora adapters/ceb-small-fleurs.safetensors clip.wav
```

To train your own:

```bash
bun scripts/ph-bench.ts prepare --download --split train --configs ceb_ph
# writes bench/ph/data/ceb_ph.train.tsv, skipping the 16 clips over 30 s
asr train -m small -l ceb --manifest bench/ph/data/ceb_ph.train.tsv -o adapters/ceb-small.safetensors --epochs 2 -t 8 --shuffle-seed 7
```

Two epochs over 3,245 clips took 118 minutes on the M2 Pro (1.1 s per clip
per epoch, 1.3 GB peak) and produced a 49 KB adapter. On the first 100
FLEURS test clips with `-l ceb`, all measured on the same build:

| Adapter | WER | CER | S/I/D |
| --- | ---: | ---: | --- |
| none | 49.46% | 14.19% | 1041/87/161 |
| 3,243 clips, 1 epoch (first release) | 38.26% | 11.92% | 749/146/102 |
| 3,245 clips, 2 epochs (shipped) | 36.15% | 11.16% | 726/129/87 |

On an earlier build, 200 clips for one epoch scored 42.75% against a
50.31% base, so most of the gain comes from more data.

The shipped adapter improved 84 of the 100 clips and worsened 6. Against
the one-epoch adapter it improved 39 and worsened 27, and on the 225 dev
clips it scores 34.66% against 37.20% (1448/204/224 against 1538/226/249).
It mostly teaches Cebuano function words the base model writes in Tagalog
or drops: across the test clips `nga` rose from 28 to 170 (175 in the
references) as Tagalog `ng` fell from 60 to 1, `og` from 2 to 27 (41) and
`usa` from 3 to 36 (37). It also raises insertions, mostly by splitting a
word in two (see below), though the second epoch halved immediate repeats
such as `nga nga` from 15 to 7. On the 25-clip benchmark set it scores
36.91% against the base 50.08%, ahead of `medium` (43.95%) and
`large-v3-turbo` (40.12%) without an adapter, at `small`'s speed.

A leading space on training targets, matching how Whisper writes text,
made no measurable difference, so targets are encoded as written.

### Measured: Filipino adapter from FLEURS

The same recipe on the FLEURS Filipino training split (1,884 clips, 13 over
30 s skipped, no sentence shared with the test split) ships as
[`adapters/fil-small-fleurs.safetensors`](../adapters/README.md):

```bash
bun scripts/ph-bench.ts prepare --download --split train --configs fil_ph
asr train -m small -l fil --manifest bench/ph/data/fil_ph.train.tsv -o adapters/fil-small.safetensors --epochs 1 -t 4
```

One epoch over 1,871 clips took 49 minutes with 4 threads (486 MB peak).
On the first 100 FLEURS `fil_ph` test clips with `-l fil`, measured on
the same build:

| Adapter | WER | CER | S/I/D |
| --- | ---: | ---: | --- |
| none | 26.21% | 8.10% | 576/114/73 |
| Filipino, 1 epoch | 23.39% | 7.08% | 517/96/68 |

It improved 48 of the 100 clips and worsened 13, and on the 25-clip
benchmark set it scores 25.99% against 28.98%. Unlike the Cebuano adapter
it lowers insertions too: Whisper already writes Filipino well, so the
adapter only tightens spelling rather than teaching a new set of function
words.

#### Sentence splits and "Thank you." on multilingual models

The English reply detection splits a VAD region at a 400 ms pause or at a
short phrase between pauses. It was measured only on English-only
checkpoints. FLEURS readers pause that long inside a sentence, so on
`small` each half was decoded alone: the halves lost words, gained a
period at the cut, and a faint tail decoded alone often read "Thank you."
Multilingual models now keep the region whole, as they did before the
detector existed. Separate speakers and level changes still split on any
model. A piece of 2.5 s or less also counts as silence when its no-speech
probability is above the threshold, whatever its log probability.

| 25 or 100 clips, `small` | Before | After |
| --- | ---: | ---: |
| `ceb_ph` 25, one-epoch Cebuano adapter | 42.11% | 37.98% |
| `ceb_ph` 25, no adapter | 51.15% | 50.08% |
| `fil_ph` 100, no adapter | 27.41% | 26.21% |
| `fil_ph` 100, Filipino adapter | 24.15% | 23.39% |
| `fil_ph` 100 with a stray "Thank you." | 10 | 1 |

#### Where the extra Cebuano insertions come from

This analysis and the rejected fixes below were measured with the
one-epoch adapter on an earlier build. Aligning each hypothesis against its
reference (hyphens joined, as the scorer does) splits the adapter's
insertions on the 100 test clips into:

| Insertion | Base | Adapter |
| --- | ---: | ---: |
| Word split in two (`si hag` for `sihag`, `makasak si` for `makasaksi`) | 45 | 74 |
| Immediate repeat (`nga nga`) | 1 | 6 |
| Other | 65 | 77 |

The adapter learned to write Cebuano function words, and it also carves
them out of longer words (`kinahang nga` for `kinahanglan`). Repeats are a
small share, and most are the model writing a real repeated sound: the
reference `lain-laing` comes out as `laing laing`.

Two fixes were measured on the 225 dev clips and rejected:

| Change | WER | S/I/D |
| --- | ---: | --- |
| One-epoch adapter | 36.59% | 1528/206/246 |
| Damp a repeated word or word pair, logit penalty 2 | 36.44% | 1522/205/245 |
| Same, penalty 4 | 36.53% | 1523/208/246 |
| Same, penalty 8 | 36.64% | 1522/216/245 |
| Weaker adapter, alpha 12 | 37.60% | 1558/195/282 |
| Weaker adapter, alpha 8 | 39.73% | 1651/170/329 |

Damping cut adjacent repeats from 19 to 2 but not insertions: the decoder
wrote a near copy instead (`matag matad` for `matag matag`, `laing laeng`).
On the 100 test clips penalty 8 scored 38.87% (167 insertions) against
38.26%, and penalty 2 left one clip decoding until the token budget ran
out, because the loop guard only recognizes exact repeats. A weaker
adapter trades insertions for more deletions and substitutions. The
adapter therefore ships at full strength with plain decoding; fewer splits
will need better training data or targets, not a decoding rule.

An adapter only fits the model it was trained on. It mostly corrects
spelling and word choice the base model already almost gets right. It does
not teach acoustics the encoder never learned, so start with clean clips
that match how your users speak, and expect larger gains from more data than
from more epochs: a second epoch over the same Cebuano clips gained about
2 points, against 12 from the first.
