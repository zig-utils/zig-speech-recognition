# Recognition on human speech

[Rechecking one word before a split syllable](#one-uncertain-word-before-a-split-syllable) corrected “width” to “wit” and removed an extra “sight” on one Tiny English Q8 recording. All 86 Q5 trials stayed unchanged.

[Checking for a quiet reply](#a-quiet-reply-after-the-last-sentence) recovered 43 one-word answers on edited audiobook audio across two Tiny English checkpoints. The preceding captions stayed intact. A [follow-up on longer pauses](../review/recognition/answers/README.md#measuring-the-pause-separately) recovered 30 answers on a partially overlapping set.

[Checking cuts inside a syllable](#a-caption-cut-inside-a-syllable) removed 12 word errors across 68 selected audiobook trials. Quiet replies remain a frequent source of omissions.

[Checking when the final word was spoken](#a-final-word-read-twice) removed six word errors across 44 selected English audiobook trials. All 16 deliberate repeats kept their previous transcripts.

[Checking repeated speech](#when-a-caption-repeats) removed extra words from two original recordings and recovered two deliberately repeated sentences on both English checkpoints.

[Checking a possible word split](#a-weak-word-after-an-early-timestamp) recovered “Gates at” in one recording on both Tiny English checkpoints. The same correction recurred when we paired the recording with other speech.

[Leveling quiet openings](#quiet-speech-before-a-louder-sentence) recovered “Poor Alice” at two recording levels on both English checkpoints. Many quieter commands still go unrecognized.

[Checking quiet audio around sentences](#quiet-audio-around-sentences) removed repeated endings and false words at the start of speech. On 380 recordings selected for the ending check, Tiny English Q8 made **11 fewer word errors** and Q5 made **three fewer**. On a separate check of 21 short openings, each checkpoint made **seven fewer errors**. These comparisons overlap.

[An empty first reading with a prompt](#an-empty-first-reading-with-a-prompt) cost both Tiny English checkpoints 15 missing words on one recording. The new check recovered the sentence with one remaining difference, “10” for “ten.” A separate waveform check stopped both checkpoints from returning words for a repeated digital chord.

[Rechecking one uncertain word](#one-uncertain-word) corrected four readings across three of 1,505 English recordings. Tiny English Q8 made **two fewer word errors** and Q5 made **three fewer**. Both used extra searches on about 5% of the recordings. The last 120 recordings showed no change on either model.

[Checking the retained caption](#confidence-after-extending-a-caption) restored five lost warnings and flagged 15 other incorrect results in a targeted replay. No exact transcript gained a warning. The words and their timing stayed unchanged.

[Rechecking fading endings and short replies](#fading-endings-and-short-replies) reduced word errors on 1,265 English audiobook recordings from **1,607 to 1,593 on Tiny English Q8** and **1,693 to 1,670 on Q5**. On 120 additional recordings, Q8 fixed one repeated ending and Q5 returned the same results. Some recordings with mistakes lost their only warning.

[Checking repeated clauses against word times](#repeated-clauses-and-compressed-word-times) reduced word errors from **1,524 to 1,513 on Tiny English Q8** and **1,609 to 1,593 on Q5**. Two recordings improved on Q8 and three on Q5. All 1,145 recordings were available during development. On 120 additional recordings, both checkpoints kept the same words and caption times. Q8 added one warning on a correct sentence.

[Speech crossing a caption boundary](#speech-crossing-a-caption-boundary) accounts for a small share of errors in the 1,145 English audiobook recordings we reused for development. Checking those cuts reduced word errors from **1,528 to 1,524 on Tiny English Q8** and **1,619 to 1,609 on Q5**. No recording had more errors. A few transcripts lost their only warning while still containing mistakes.

[Full context for uncertain sentences](#full-context-for-uncertain-sentences) reduced word errors on 873 English audiobook recordings without vocabulary hints. Tiny English Q8 went from **1,295 to 1,279** and Q5 from **1,357 to 1,348**. Each checkpoint made three fewer errors on a separate 272-recording replay. Both groups informed the final rule. The extra search raised CPU time by 23% on a separate timing sample of 40 recordings.

[Focused spelling checks](#focused-spelling-checks) recovered **seven more names** across 873 Tiny English Q8 recordings with caller-supplied lists. The decoder made ten fewer word errors and ran 421 spelling searches, down from 911. It still missed 32 of 99 listed name occurrences.

In the earlier build, [checking caller-supplied name spellings](#checking-name-spellings) reduced overall word errors from **610 to 569 on Tiny English Q8** and **626 to 601 on Q5** across 393 recordings. The stricter check lost one name match on Q8 and two on Q5. Most gains came in speech without the listed names.

[The default detector on very quiet speech](#very-quiet-speech-and-noise) reduced Tiny English Q8 word error rate from **44.83% to 12.99%** on 240 recordings attenuated by 58 dB. On 80 other recordings at 56 dB attenuation it fell from **21.93% to 9.79%**. Both comparisons include every empty result.

In the preceding build, [optional normalization](#optional-normalization-on-faint-speech) reduced Tiny English Q8 word errors from **935 to 495** on 80 recordings attenuated by 58 dB. At 50 dB attenuation the default settings still had fewer errors than either normalized build.

[Caption warnings](#reviewing-uncertain-wording) now identify **222 of 511** incorrect transcripts on 873 original Q8 recordings, up from 41. Warnings on exact transcripts increased from six to 29. The words and caption times stayed the same.

[Recovering faint parts of a turn](#recovering-faint-parts-of-a-turn) reduced Tiny English Q8 errors from **279 to 209** on 80 quiet recordings and from **299 to 265** on 160 additional recordings at the same attenuation. Both groups had fewer omissions and more substitutions.

The [earlier quiet speech comparison](#quiet-speech-and-gain-changes) reduced Tiny English Q8 word errors from **184 to 157** on 80 recordings attenuated by 40 dB. The default decoder preserved all 873 original-volume transcripts. Some quiet recordings got worse.

The [sentence comparison](#confirming-uncertain-sentences) measures automatic decoding on 873 English audiobook recordings. Word error rate fell from **7.02% to 6.89% on Tiny English Q8** and from **7.30% to 7.22% on Q5**. The [earlier comparison](#checking-sentence-endings-and-wider-searches) covers automatic decoding and two explicit beam widths.

In the earlier automatic search comparison on 713 clean English audiobook recordings, the sentence-ending change reduced Tiny English Q8 word errors from **1,145 to 1,120**. Word error rate fell from 7.40% to 7.23%. Fifteen recordings improved, 698 tied and none had more total errors. Exact transcripts increased from 278 to 286 after normalization. These results do not establish accuracy for spontaneous conversations, noisy rooms or other languages.

## One uncertain word before a split syllable

Tiny English Q8 ended a caption in the middle of “insight” and decoded “sight” again. A longer reading fixed the timing but disagreed on “wit” earlier in the sentence. The decoder can now accept the timing evidence when only one uncertain word is disputed. Changing that word requires three matching readings of the longer audio and stronger scores. The caption retains a warning.

Word errors fell from 48 to 46 on 28 selected Q8 recordings. The same sentence also improved on 21 of 28 edits with appended replies. The change preserved the later captions, including their word times. Ten additional recordings and 14 repeat and speaker change controls per checkpoint kept their previous results. The [paired replay](../review/recognition/crossing/README.md) separates the original recordings from edits that reuse the same sentence.

## A quiet reply after the last sentence

A loud first speaker can raise the detector’s threshold above the next speaker’s voice. At the end of input, the default detector now checks for a quieter voice after a clear pause beyond the last speech span. The decoder reads that audio separately and flags accepted replies for review.

On 48 trials with “Ah” or “Dark” attenuated by 24 dB, final word matches rose from 8 to 14. The 48 trials at the recorded reply level stayed unchanged. On 60 additional trials with six other words, matches rose from 3 to 40. Overall, word errors fell from 207 to 172 on these 156 trials. The decoder processed 4.8% more samples. Both checkpoints still missed “Emil” on every edit.

The first check counted a pause against the 800 ms reply limit. Measuring from voice onset now lets the decoder consider up to 1,050 ms including silence. Across 60 trials, final word matches rose from 9 to 39, word errors fell from 65 to 41 and exact transcripts rose from 7 to 31. No transcript gained errors. The decoder processed 9.1% more samples. Twelve trials reused the initial “Venice” edits. Neither detector scheduled an extra reply on the 2,620 original test-clean recordings.

The [paired reply replay](../review/recognition/answers/README.md) gives the thresholds, results and limitations. This development set reuses the reply controls from the following comparison.

## A caption cut inside a syllable

Both Tiny English checkpoints used to add “App” after “He dropped a handful into her lap.” The decoder now checks whether the final syllable continues across the proposed cut. It compares word alignments and requires several readings to agree before moving the end.

Across 68 selected original trials, errors fell from 159 to 147 and exact transcripts rose from 14 to 21. No trial gained word errors. With a second speaker appended, both versions matched the final word in 25 of 48 trials at the recorded level and only 8 of 48 at 24 dB attenuation. Removing an extra word sometimes left a real reply missing.

The [paired replay](../review/recognition/syllables/README.md) gives the selection, examples, controls and build limitations. These development trials overlap earlier evaluations.

## A final word read twice

Both Tiny English checkpoints sometimes returned “Goliath makes another discovery. Discovery.” The decoder now checks whether the final word has enough time to be spoken before the first caption ends. When the alignment moves later and three new readings agree on the words, the decoder can revise the caption. A separate speaker saying “Dark” immediately afterward still appears in the transcript.

In the [paired replay](../review/recognition/displaced/README.md), word errors on selected originals fell from 32 to 30 on Q8 and 49 to 45 on Q5. Two additional trials with a change in speaker improved. No trial gained errors. Only five of the 16 deliberate repeats were correctly transcribed. A wider check of 125 more trials kept the same words and caption times and added one warning on an incorrect reading. These development examples overlap with previous tests.

## When a caption repeats

In the [paired replay](../review/recognition/clause_runs/README.md), Tiny English Q8 removed two extra copies of “always irritable, cold, indifferent.” Q5 removed an extra “Today I shouted.” Across 25 selected trials on unedited recordings, word errors fell from 71 to 61. The two corrected readings retained disagreement warnings.

Four genuine copies of the same sentence can also trigger the compression limit. On two edited recordings that both models previously rejected, the decoder checked each caption against its own audio and recovered all four copies with their quality warnings. Each model kept the same results on 20 controls with a missing copy or a change of speaker.

The 105 trials include reused recordings chosen during development. They do not give a general error rate. Both models still made mistakes on deliberate repetitions, especially when the copies had no pause between them.

## A weak word after an early timestamp

The decoder recognized “Maybe see Gator once as Kenneth” for “May we see Gates at once asked Kenneth.” The first timestamp ended the sentence at two seconds. The existing check recovered the last syllable. That left a weak word in the middle of a sentence that had missed its usual full-context check.

After verifying the ending, the decoder can recheck a single uncertain word with at least two stable words on each side. A timed reading and an untimed search must agree on the new wording. The weakest word and the whole sentence must both improve in confidence. The corrected caption carries a disagreement warning.

The [paired study](../review/recognition/splits/README.md) found one correction among 148 selected unedited recordings on Tiny English Q8 and one among 150 on Q5. Both corrections were on the same audio. Both checkpoints now hear “Maybe see Gates at once as Kenneth.” The remaining errors are “Maybe” for “May we” and “as” for “asked.” They count as two substitutions and one deletion.

The other gains came from edited copies of this recording. They show that the correction survives different levels, pauses and adjacent speech. They provide limited evidence about other words and speakers.

## Quiet speech before a louder sentence

The [paired replay](../review/recognition/quiet_turns/README.md) tests a quiet opening followed by another speaker. A loud sentence can set a threshold that hides a much quieter word. The decoder can now measure the first turn separately. It keeps the original audio for the following sentence and leaves already isolated short commands alone.

On 48 constructed word and sentence pairs, word errors fell from 52 to 44 on Tiny English Q8 and from 74 to 47 on Q5. Each checkpoint recovered four more first words. Some larger error reductions came from keeping the second sentence intact when the first word was still wrong. “Soup” sometimes became “soon.”

On 76 combinations of two recordings, errors fell from 250 to 246 on Q8 and from 254 to 250 on Q5. Both recovered “Poor Alice” twice. One corrected opening lost its only warning while five errors remained in the following sentence. The [earlier opening results](#quiet-audio-around-sentences) are the baseline for the 48 word pairs.

Neither checkpoint gained word errors on any tested input. A further 24 commands rendered after choosing the detector showed no change. Each model recognized 12 of the 24 opening words. These groups reuse voices and sentences, and the first two groups informed development. They do not measure accuracy on natural conversations.

## Quiet audio around sentences

A timestamp can close a caption before the speaker has finished saying words already in it. On one recording, Q8 assigned “around the world” just 100 ms and repeated it in the next window. Three other readings supported the ending. Accepting the confirmed timestamp at the last sample gave the words 880 ms and removed the extra copy. A second check uses word alignment to distinguish a compressed three-word duplicate from a real repetition.

The [ending replay](../review/recognition/overlap/README.md#selection-and-scoring) includes short follow-up captions, earlier boundary reviews and two complete 120-recording batches. Both models used the same 380 recordings with 6,937 reference words. Word errors fell from 566 to 555 on Q8 and from 555 to 552 on Q5. On 480 edited controls, errors fell from 1,130 to 1,127 and from 1,220 to 1,215 respectively.

The [opening replay](../review/recognition/overlap/README.md#quiet-openings) checks a different problem. A fraction of a second of faint background before a pause can be mistaken for an isolated command. Keeping that audio with the sentence reduced errors on 21 recordings from 38 to 31 on Q8 and from 44 to 37 on Q5. Both models kept the same results on 32 word pairs and 48 quiet-word controls. They still missed most of the quiet first words.

No example gained word errors in either final comparison. A few recordings with errors lost their only warning along with a spurious caption. We used these examples during development. These results describe the selected cases. Performance on new speech remains unmeasured.

## Closing timestamps inside a spoken word

In “What? Already here? They said to her.” the original caption ended at 2.00 seconds. The decoder took the remaining audio as a new utterance and added “Do you hear?” The updated caption ends at 2.40 seconds and contains only the spoken words.

In that earlier version, the automatic English-only Whisper decoder checked up to 900 ms after a closing timestamp. If the audio continues without a new onset after 50 ms of quiet, it can reuse the encoder output for one greedy reading without timestamp tokens. Both readings must complete, pass the quality checks, have the same word count and agree on at least the last three words. The first transcript stays intact. Only the end of its last caption and the audio used for word alignment can extend. An explicit beam size, prompt, hotwords or diarization disabled that version of the check. Short commands, endings with a repeated final word, failed decodes and expanded retries also bypass it.

[Reproduction instructions](../review/recognition/context/README.md) include the previous decoder and checks for timed words. These comparisons start from the decoder used for the repeated-command results below. The 320 additional recordings were selected by ID before scoring and use the same 40 speakers as the two multi-speaker samples. Their utterances are new to this evaluation. The original reserved group has been measured before.

| Tiny English Q8 | Recordings | Word errors before → after | WER before → after | Better / tied / worse | Second readings / extensions |
| --- | ---: | ---: | ---: | ---: | ---: |
| [One development speaker](../review/recognition/context/read.csv) | 73 | 128 → 126 | 11.13% → 10.96% | 1 / 72 / 0 | 2 / 1 |
| [20 development speakers](../review/recognition/context/tune.csv) | 160 | 244 → 233 | 6.60% → 6.30% | 6 / 154 / 0 | 9 / 9 |
| [20 previously reserved speakers](../review/recognition/context/hold.csv) | 160 | 242 → 238 | 6.72% → 6.61% | 2 / 158 / 0 | 3 / 3 |
| [320 additional recordings](../review/recognition/context/extra.csv) | 320 | 531 → 523 | 7.55% → 7.44% | 6 / 314 / 0 | 12 / 11 |

The decoder made 26 additional readings and extended 24 captions. With word timestamps enabled, all 26 recordings retained the same normalized words and all word intervals stayed inside their captions. The gain came from reducing insertions from 187 to 162. Substitutions fell from 853 to 851 and deletions rose from 105 to 107. On development clip `4507-16021-0020`, the reference has “and” where the decoder once inserted “Again.” It now omits that word. On additional clip `7176-92135-0019`, the reference splits “HAL LO” into two words. “Hello? Oh…” became “Hello?” and the scorer still counts two errors. Neither clip gained a correct reference word.

In development, adding 240 ms of leading silence to every recording increased errors by 63. Using a fixed beam width of two or three rejected the same two recordings. The automatic decoder retains its previous search width. These measurements compare whole outputs, including the effects of segmentation and retries.

## Earlier evaluation of pauses and timestamp recovery

On 160 English recordings from 20 reserved speakers, the earlier decoder reduced word errors from 271 to 242. That lowered word error rate from 7.53% to 6.72%. Nine speakers had fewer errors, eleven tied and none had more overall. One recording still regressed.

Each link opens a table with per-recording counts and WAV hashes. The first two groups informed the changes. The reserved group used different speakers. Its first scores were recorded before an additional noisy-handoff correction prompted by the synthetic controls. The final build was evaluated on the same recordings. Base English uses the same 73 recordings as Tiny's first row.

| Model and sample | Clips | Words | Word errors before → after | WER before → after | Perfect clips before → after | Better / tied / worse |
|---|---:|---:|---:|---:|---:|---:|
| [Tiny, one development speaker](../review/recognition/read.csv) | 73 | 1,150 | 144 → 128 | 12.52% → 11.13% | 22 → 24 | 12 / 57 / 4 |
| [Tiny, 20 development speakers](../review/recognition/tune.csv) | 160 | 3,697 | 286 → 244 | 7.74% → 6.60% | 56 → 63 | 21 / 136 / 3 |
| [Tiny, 20 reserved speakers](../review/recognition/hold.csv) | 160 | 3,601 | 271 → 242 | 7.53% → 6.72% | 64 → 68 | 14 / 145 / 1 |
| [Base, one development speaker](../review/recognition/base-en.csv) | 73 | 1,150 | 149 → 133 | 12.96% → 11.57% | 21 → 21 | 10 / 60 / 3 |

The reserved set had 191 → 185 substitutions, 23 → 18 deletions and 57 → 39 insertions. The decoder processed 21,201,803 samples including retries, down from 21,561,259. The Base model processed 1.3% more samples on its smaller set. Concurrent jobs varied during the runs, so these counts give no reliable wall-clock speed comparison.

## Decoder changes

* A breath between two longer phrases can discard useful context. The [Whisper session](../src/decode/Transcriber.zig) keeps comparable levels together across brief pauses. A pause with a nearly constant, audible noise floor still permits a split. This preserved the first word of a new speaker in three noisy handoffs. The separate checks for isolated replies, substantial gain changes, longer gaps and speaker separation still apply.
* A closing timestamp can land before the end of a word. A new check scans up to 800 ms of remaining audio in 10 ms frames. If activity ends within 250 ms without a fresh onset, the final caption includes the release. This avoids decoding a partial syllable as another word. Incomplete decodes still retry. The tests cover a much softer answer, a sustained continuation and a change in gain.
* A low-confidence decode can alternate fragments without repeating a token sequence. The default search gives a dense failed hypothesis one full-context retry if it used a reduced context, lasted less than eight seconds and has at least six words at over four words per second. The existing expansion option and bounds still apply. On development clip `672-122797-0049` this recovered two repeated words from eleven incorrect fragments.

These checks use PCM, timestamps and decoder evidence. No reference words, speaker IDs or clip IDs enter the decoder.

## Limits and negative results

* Tiny lost four more words on the larger development set in aggregate. On `4992-41806-0014` it missed the opening phrase. On reserved clip `5639-40744-0022` it added a spurious “thank you” and scored one more error. Inspect insertions and deletions separately when changing endpoint rules.
* On the single development speaker, unconditionally joining regions and skipping completed timestamp retries produced 124 errors but 26 deletions. The chosen rules produced 128 errors with 15 deletions. The baseline had 19 deletions.
* An exploratory sweep of 108 unprompted synthetic words tested the original anchor and four alternative pre-rolls. The original got 77 right. Fixed pre-rolls of 30, 60, 100 and 140 ms got 73, 76, 77 and 70 right. Choosing the highest average segment score across all five got 78, including one new miss. This extra search remains outside the default path.
* The 57 original synthetic rhythm transcripts were unchanged. Three lexical misses remain in that subset, including “ride” for “right”. A correct word count alone cannot verify the command.

[Replay instructions and scoring conventions](../review/recognition/README.md) include the fixture sources, the baseline patch and offline checks. The same model file, four threads and default transcription options were used within each pair. The CLI and shared library were built with the pinned Zig 0.17.1 frontend and partitioned LLVM compilation on macOS arm64.

## Command vocabulary

For a voice control with known actions, provide the same list for every recording. In [108 earlier synthetic single-word trials](../review/recognition/commands.csv), the following list increased exact matches from **77 to 86** on the final build. This measures the effect of the optional hint. The decoder changes above were evaluated with no hint.

```sh
asr transcribe -m "$MODEL" -t 4 --word-timestamps \
  --hotword "stop,resume,play,pause,save,send,call,help,cancel,turn,left,right,end,start" \
  command.wav
```

The 53 trials whose reference was in the list improved from 39 to 48 correct. The other 55 stayed at 38 correct. No previous match was lost, but one wrong result went unflagged with hints enabled. In row 231, “Call” was still heard as “Cool”. Treat this as an exploratory result on familiar voices and words. Test both in-vocabulary and unrelated speech before choosing hints for a new application.

## Speaker matching across short and long turns

Short replies carry two pitch features that longer utterances lack. Comparing the whole vector could make one voice sound like two different speakers. The persistent matcher now checks shared acoustic features when those two features dominate only one side. It requires agreement on mean spectral shape and flags matches that depend on this adjustment in `speaker_stats.ambiguous_windows`. This change affects speaker identity after decoding. The word error rates above come from the earlier decoder evaluation.

The [human speech trials](../review/recognition/voices/replies.json) compare a reply of up to 500 ms against a different recording of up to 2.2 seconds. Each row has 2,240 trials. They reuse 320 audiobook recordings from 40 people. Both groups informed this work, including the one previously reserved for word accuracy. These are development results.

| Known voices | Outcome | Before | After |
| --- | --- | ---: | ---: |
| Same speaker | Correctly reused label | 133 | 262 |
| Different speaker | Incorrectly reused label | 71 | 82 |
| Both | Correctly reused label | 128 | 253 |
| Both | Picked the wrong speaker | 69 | 78 |
| Both | Created a new label | 2,043 | 1,909 |

All 275 changed decisions carried an ambiguity warning. Return accuracy remains low at 11.7% with only the correct speaker known. A warning counts an uncertain assignment and does not identify which voice is speaking.

The [60 synthetic mixtures](../review/recognition/voices/mixtures.csv) had 37 missed returns before and 30 after, counting pairs of turns. False joins rose from 82 to 85 pairs. Exact speaker patterns stayed at 15/60. The two speakers in `pair01` now keep their labels, while `new12` incorrectly merges two of four voices. The [five repeated exchanges](../review/recognition/voices/repeated.csv) had 25 missed returns before and 9 after, with false joins rising from zero to four. Two of five patterns were exact on each build. Text was unchanged on all 65 recordings. [Replay instructions](../review/recognition/voices/README.md) explain how the checks align captions to turns and where that measure can miss errors.

## Repeated commands with a change of word

For “Left, left, left, left. Right. Please listen.” the short and full searches both had the correct words. The recovery step counted five separate beats, assumed five copies of “Left”, split the audio and changed the first three words to “Last”.

The file decoder now compares the spectral shape of the attack, middle and release of each beat. A distinct final beat can move the repetition boundary if at least three earlier beats agree. The comparison uses existing log-Mel features and discounts uniform level shifts. The decoder can also retain a prefix at a complete token boundary and retry the final beats with the instruction. A different emphasis on the last repetition can also change its spectrum. Before removing an extra copy, the decoder now checks whether the next timed word starts at least 100 ms before the connected clause. This protects a genuine fourth “No” that was lost in an earlier trial.

When timestamp decoding exceeds the compression limit on a long run, the automatic search can try one candidate without timestamp tokens. It must be complete, pass quality checks, keep the same first word and closing instruction, and have a shorter run that still covers the measured beats. The four previous rejections in the [development recordings](../review/recognition/openings/cases.csv) all came back with the correct words and an uncertainty warning.

| Recordings | Exact before | Exact after | Word errors before | Word errors after |
| --- | ---: | ---: | ---: | ---: |
| [Development](../review/recognition/openings/cases.csv) | 107/270 | 148/270 | 415 | 333 |
| [Additional voices and phrases](../review/recognition/openings/transfer.csv) | 29/54 | 36/54 | 50 | 41 |

The largest gain was on changed words, from 25 to 62 exact transcripts out of 90 in development. None of the 136 previously exact recordings across the two sets regressed. Two already incorrect recordings gained one error each. The decoder repeated “Please listen” in development case 051 and produced five copies of “Girl” for “Go” in additional case 004. In case 035 the final alignment check restored the previous five copies of “Red”, still one short of the six spoken. Counting every word of a rejected request as a deletion accounts for 32 of the 82 fewer development errors. Unflagged misses fell from 18 to 9 and from 2 to 1.

These synthetic results concern short, patterned commands. [Replay and scoring details](../review/recognition/openings/README.md) include the comparison groups and failure handling.

## Similar words in repeated commands

A misheard first word can steer the model through an entire repeated command. For example, Daniel’s four copies of “Stop” all became “stock”. A comparison search stopped before “Please listen.” The decoder now treats the missing instruction as evidence that the readings disagree. It still requires a complete recording-level result before changing the output.

The automatic English-only file decoder can check an uncertain first word when at least four measured beats match the decoded run and a short instruction follows. It requires disagreement between searches or a change of repetition count on expansion. The first two isolated beats must support the same alternative, and restoring the original timing of the second beat must yield no credible conflict. A new search on the whole recording gives that alternative extra weight only at the first text token. It must pass quality checks, preserve the count and leave the instruction unchanged. The disagreement warning stays visible. No command list supplies candidate words.

A separate retry handles stuttered spellings and repeated fragments in a crowded ending. When a loop resolves to the measured count, the decoder can also check the closing words independently before splitting a coherent phrase. These extra checks cost encoder and decoder work on eligible audio. Prompts, hotwords, diarization, draft decoding and explicit search schedules bypass the new isolated checks.

| [Similar-word recordings](../review/recognition/repeats/pairs.csv) | Exact before | Exact after | Word errors before | Word errors after |
| --- | ---: | ---: | ---: | ---: |
| Development | 32/40 | 36/40 | 33 | 17 |
| Additional voices | 16/24 | 16/24 | 21 | 21 |
| Challenge | 20/24 | 20/24 | 16 | 16 |
| Reserved voices | 15/32 | 16/32 | 58 | 55 |
| Total | 83/120 | 88/120 | 128 | 109 |

Across these 120 clips, the total number of samples sent through the encoder rose from 10,840,139 to 11,130,322 (+2.7%). The retry counter rose from 72 to 119. These figures measure work, and latency will depend on the device.

No recording in this comparison gained a word error. One incorrect transcript still lacked a warning. A trial version changed Eddy’s correct “Stock” to “Stark” even though the initial and expanded searches had agreed on the opening count. This led to the count check, so those 24 challenge recordings informed development. On the 32 reserved recordings, one more transcript became exact. Two other clips improved by one edit each and remained incorrect. One still said “start though” for “start now” and another said “Light” for “Ride”.

The [243-setting rhythm sweep](../review/recognition/repeats/rhythm.csv) improved from 210 to 222 exact results and from 103 to 62 word errors. Ordinary settings went from 40/42 to 42/42 exact. Stress settings went from 170/201 to 180/201. No setting gained an error and all explicit search limits held. Every remaining miss carried a low-confidence warning, as did 186 of 222 correct transcripts. Warnings alone do a poor job of separating correct and incorrect commands.

On the [270 original openings](../review/recognition/repeats/cases.csv), exact transcripts rose from 148 to 152 and errors fell from 333 to 319. The four gains corrected “stock” to “stop”, “ride” to “right” twice and “rice” to “right”. The 90 changed-word examples retained their scores. The [54 additional openings](../review/recognition/repeats/transfer.csv) stayed at 36 exact with 41 errors. No opening gained an error.

On all 713 clean audiobook recordings, the text, segment boundaries, reported scores, warnings and encoded sample counts were unchanged. The error rate remained 1,120 edits in 15,481 words (7.23%). On three of the improved commands, the [15 caller-selected comparisons](../review/recognition/repeats/options.py) preserved the previous results for explicit beams, prompting, hotwords and diarization.

### Offline and live output on the same 120 commands

The [earlier binding](../review/recognition/repeats/bindings-before.csv) and [updated binding](../review/recognition/repeats/bindings.csv) used the same PCM samples as the CLI. Each live trial used one push followed by a flush. This does not measure partial results or microphone latency.

| Path | Exact before | Exact after | Word errors before | Word errors after |
| --- | ---: | ---: | ---: | ---: |
| CLI with timed words | 83 | 88 | 128 | 109 |
| Offline PCM without timed words | 83 | 88 | 125 | 106 |
| Live stream | 79 | 79 | 111 | 111 |

Live wording was unchanged after normalization. It still used “ride” for Karen’s “right” and “stock” for Daniel’s “stop”. The new offline search produced fewer edits than the live stream on 20 recordings. The stream did better on 16.

The same five recordings differed between the CLI and offline binding on both builds. These were Karen’s “Stock”, Rishi’s “Stop”, Shelley’s “Last”, Tara’s “Last” and Tessa’s “Go”. On those five recordings, enabling word alignment in the current binding and passing a WAV file instead of PCM both reproduced the binding’s result. The CLI also kept its own wording with word alignment disabled. The [macOS link comparison](#matching-the-macos-cli-and-shared-library) below identifies the cause and measures the effect of resolving it.

[Reproduction instructions](../review/recognition/repeats/README.md) describe the decoder versions, voices, hashes and scoring. Fifteen of the 120 waveforms also occur in the rhythm sweep. The synthetic comparisons overlap and should be read separately.

## Short commands

The decoder could lose agreement between a looping search and a completed one-word candidate. It now preserves that agreement when a single short attack produces at least three copies in the loop. The chosen word can still carry an uncertainty warning. Daniel’s isolated “Help” changed from “Hell.” to “Help...” in the extended controls.

In the [64 single-word trials](../review/recognition/openings/singles.csv), exact matches rose from 42 to 43. Two other outputs changed only in punctuation. One incorrect result still carried no warning. In 112 earlier Tiny control cases, the only two transcript changes were recordings of “Save” with different trailing silence. Both went from “See you!” to “Safe.” and retained a warning. The 108-command comparison with and without hints had identical exact-match and warning outcomes.

One of the 393 human recordings changed after the isolated-word correction. Development clip `1272-141231-0001` fell from seven to six errors but still missed the ending “garment he wore”. The decoder produced “german cure”. The reserved speakers had no change in word error rate.

## Matching the macOS CLI and shared library

On Apple silicon with Zig 0.17.1, the optimized CLI and shared library used different implementations of math functions including `log10f` and `expf`. The CLI already linked Zig’s compiler runtime because it parses 128-bit floating-point values. The shared library used macOS system math. Relinking the same compiled library objects with Zig’s runtime reproduced the CLI’s words on the five affected recordings. The macOS shared library now requests the same runtime symbol. This change leaves the CLI, static archive and other platforms alone.

The [five recordings](../review/recognition/parity/mismatch-after.jsonl) now agree on transcript text, segment and word timing, warnings, retries and encoder sample counts. The [12 generated checks](../review/recognition/parity/auto-after.jsonl) also agree. Karen’s “Stock” appears in both groups. These checks detect disagreements between interfaces even when both choices have the same word error rate. They do not establish that the resulting words are correct.

### Recognition changes in the optimized shared library

On 713 recordings the updated library matched the prior CLI records on transcript text, caption boundaries, reported scores, warning counts and encoder workload. Here the comparison is between two shared library builds. The CLI's word error rate at that stage was 7.23%.

| Audiobook group | Word errors before | Word errors after | Improved | Regressed |
| --- | ---: | ---: | ---: | ---: |
| [Single speaker](../review/recognition/parity/read.csv) | 124 | 126 | 2 | 3 |
| [Development speakers](../review/recognition/parity/tune.csv) | 246 | 233 | 7 | 3 |
| [Reserved speakers](../review/recognition/parity/hold.csv) | 234 | 238 | 1 | 3 |
| [Additional utterances](../review/recognition/parity/extra.csv) | 542 | 523 | 9 | 6 |
| Total | 1,146 | 1,120 | 19 | 15 |

Word error rate fell from 7.40% to 7.23% over 15,481 reference words. There were 25 fewer insertions, one fewer deletion and the same total number of substitutions. Exact matches rose from 285 to 286. Of 713 clips, 679 tied on edit count. This comparison reuses previously evaluated clean speech. Some gains came from avoiding long incorrect phrases. A low-confidence warning was absent on 394 incorrect clips before and 400 after.

On the [120 similar-word recordings](../review/recognition/parity/bindings.csv), normalized differences between the CLI and offline PCM fell from five to zero. The CLI's words did not change. Offline exact matches stayed at 88, while errors rose from 106 to 109. Karen’s “Stock” gained two errors and Tara’s “Last” gained one. Both were already incorrect. Live output stayed at 79 exact and 111 errors overall. Daniel’s “Go” improved, Moira’s “Stop” and Reed’s “Ride” regressed, and Shelley’s “Stock” changed wording with the same edit count.

The [rhythm sweep](../review/recognition/parity/rhythm.csv) retained all 42 ordinary matches. Across 201 stress settings, exact matches fell from 180 to 179. The combined edit count across all 243 settings fell from 62 to 59. Karen’s five “Wait” commands and slower “Red” improved. The three regressions were Samantha’s “Don’t” and Daniel’s “Red” at beam width two, and Daniel’s “Don’t” at width one. All explicit caps held. All 22 misses had warnings, as did 185 of 221 correct results.

All 62 extended speech controls passed, including the direction changes and repeated commands. Each of three seeded noisy handoffs retained “please bring” in both offline and live output. [Build and replay instructions](../review/recognition/parity/README.md) explain how to check the link settings and repeat the comparisons.

## Verification of repeated commands

All 17 Zig build steps passed with 241 tests passed and three skipped. The four Apple checks also passed. Both fuzz seeds completed 20,000 iterations each. CLI integration and all 26 binding and contention tests passed. All 62 named extended speech checks passed, including “Stop” and “Right” with and without word alignment and with warnings preserved. The three noisy handoffs retained “please bring” offline and live.

## Earlier verification

All 17 Zig build steps succeeded. Across the unit and remaining tests, 234 passed and three were skipped. The four Apple checks passed separately. Two fuzz seeds each completed 20,000 iterations. The Bun binding and contention suite passed 26 tests. CLI integration and basic speech controls passed.

All 60 named checks in the optional extended speech suite passed, up from 58. The direction change now passes offline and live, and the isolated “Help” passes. For the direction change, repeated “Still” and the double “No”, the suite also checks the timed word sequence, ordering and recording bounds. The three additional noisy handoffs all retained “please bring” offline and live. The measured offline onset was 93 ms early on all three.

The [extended rhythm sweep](../review/recognition/openings/rhythm.csv) includes those 57 original settings. It checks 243 combinations drawn from 144 distinct waveforms. With ordinary settings, 40 of 42 transcripts were exact. Across 201 stress settings, 170 were exact. The 33 misses all carried uncertainty warnings, as did 174 of the 210 correct transcripts. All explicit search limits held. Strict lexical gating was disabled, so the successful command exit does not imply perfect recognition.

## Live repeated commands

On **424 distinct synthetic recordings**, the live Tiny English Q8 decoder reduced word errors from **464 to 454** out of 2,988 reference words. Word error rate fell from 15.53% to 15.19%. Three transcripts became exact and 421 stayed identical. The 444 test rows include 20 recordings shared between the first two groups. The combined score counts each PCM hash once.

| Adaptive streaming, four threads | Rows | Exact before → after | Word errors before → after |
| --- | ---: | ---: | ---: |
| [Similar words](../review/recognition/live/pairs.csv) | 120 | 79 → 81 | 111 → 109 |
| [Repeated openings](../review/recognition/live/cases.csv) | 270 | 143 → 144 | 324 → 316 |
| [Additional voices](../review/recognition/live/transfer.csv) | 54 | 36 → 36 | 40 → 40 |
| Distinct recordings | 424 | 243 → 246 | 464 → 454 |

* With the Flo voice, “Left. Left. Left. Live.” became “left, left, left, left.” With Grandpa, “Go! Go! Go! dull.” became “Go, go, go, go.” Both retained the closing command. The [streaming decoder](../src/decode/stream.zig) can recheck four to eight short turns at an endpoint when each turn supplies one alphabetic word and exactly one differs. The number of acoustic beats must match. Each pair of beats must have similar log-Mel spectra across the attack, middle and release. The check uses a complete joint reading only when it reproduces the common word exactly once per beat. Ties, incomplete readings and failed quality checks retain the separate readings.
* On Aman’s six repetitions of “last” followed by “please listen”, the old stream stopped at flush without confirming a word. Recursive splitting had reached a 451 ms fragment that still looped. If a short turn and its shorter retries both end in repetition loops, a final full-context pass compares searches with and without timestamps. Both must finish, pass quality checks and agree on the repeated word, its count and the closing phrase. This recovered all eight words. The original failure counts as eight deletions. Substitutions fell from 288 to 286 and insertions stayed at 96.

Both checks require automatic deterministic decoding on an English-only model with a recovery beam of at least two. They skip confirmed prefixes, explicit prompts, hotwords and draft models. Neither delays the adaptive endpoint. They add computation on eligible turns. The repeat check allows at most 32 tokens and the final loop recovery allows at most 40 per search. Both respect a smaller caller limit.

All 117 deliberate word changes retained their previous transcripts, including 54 that were already wrong. Flo’s and Reed’s “ride” still came out as “right, right, ride, right”. The spectral cutoff was selected while inspecting this synthetic material. These recordings cannot establish accuracy on human speech or in other languages. [Reproduction and scoring](../review/recognition/live/README.md) include the prior decoder, matching PCM checks and packet sizes.

## Checking sentence endings and wider searches

On a 36-word recording the decoder closed a caption partway through “tears”. It tried to transcribe the remaining 930 ms as a separate utterance. Both wider searches rejected that fragment and lost the whole passage. They now keep the caption through the end of the word and transcribe the following audio through “with prayers for his safety”. Both still mishear “march” as “much”.

The [decoder](../src/decode/Transcriber.zig) can check for a consonant after a brief closure. It requires strong speech across the timestamp, at least 100 ms of continuation and either a weak fluctuation or a compact burst consistent with a consonant. For tails over 650 ms it requires high-frequency frication, a single weak frame and at least 300 ms of trailing background. The limit for that case is 1.2 seconds. A sustained second onset keeps the separate window. A complete reading without timestamps must still agree on the word count and the final three words. Automatic search and explicit beam widths of at least two can use the check.

When the timestamp search fails its quality check, the decoder can reuse the encoded audio in three cases.

* If the failed transcript repeats its opening at the end, two complete searches without timestamps must agree. The replacement must preserve at least two thirds of the words in their original positions, and the entire excess must repeat its opening.
* A rejected single word can keep its original timing when a search without timestamps passes the quality check with the same word.
* For a rejected two-word reply, a greedy reading without timestamps and a timed beam search must agree on both words and preserve the original final word. The name in “Conseil appeared” still comes out as “Conse”.

These checks leave a warning on recovered text. They use the same model and encoded audio, so the searches can share errors. They skip explicit greedy limits, prompts, hotwords, draft models, diarization, multilingual models and nonzero initial temperatures. Each additional search costs decoder time.

### Paired results

The [replay](../review/recognition/sentences/README.md) uses Tiny English Q8 with four threads on macOS arm64. Each row compares the same audio before and after the change. A request rejected with `LowQualityTranscript` contributes one deletion per reference word. The replay fails on other errors. Exact matches ignore punctuation and case under the [English scoring rules](../review/recognition/README.md). A tie can include different mistakes.

**Additional recordings.** We froze the decoder before scoring four more utterances from each of the same 40 LibriSpeech test-clean speakers. These 160 recordings contain 3,319 words. None shares a recording ID or WAV digest with the earlier 713. Both builds accepted all 160 recordings at each setting.

| Search | Word errors before → after | WER before → after | Exact before → after | Better / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| [Automatic](../review/recognition/sentences/fresh-auto.csv) | 209 → 209 | 6.30% → 6.30% | 73 → 73 | 0 / 160 / 0 |
| [Width two](../review/recognition/sentences/fresh-2.csv) | 191 → 181 | 5.75% → 5.45% | 74 → 75 | 4 / 156 / 0 |
| [Width three](../review/recognition/sentences/fresh-3.csv) | 192 → 184 | 5.78% → 5.54% | 73 → 74 | 4 / 156 / 0 |

All gains on the fresh sample came from fewer insertions on the same four recordings. In “And then there was Broad Street” the earlier width-two result added “and street” twice. The last caption now ends at 2.54 seconds instead of 2.00 and the transcript matches all six reference words. Automatic search confirmed seven endings with no change in normalized text. The additional recordings contain no successful recoveries after failed quality checks, so the evidence for those recoveries comes from the earlier recordings.

**Earlier recordings.** These 713 recordings contain 15,481 words. We first developed the changes on 233 of them. Before inspecting the remaining failures, the error counts were 1,113 for automatic search, 1,107 for width two and 1,087 for width three. We then used the three remaining rejections from the additional 320 in that collection to refine the long-tail and short-reply checks. The following results include those examples.

| Search | Word errors before → after | WER before → after | Exact before → after | Better / tied / worse | Rejections before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](../review/recognition/sentences/auto.csv) | 1,120 → 1,110 | 7.23% → 7.17% | 286 → 286 | 5 / 708 / 0 | 0 → 0 |
| [Width two](../review/recognition/sentences/2.csv) | 1,175 → 1,071 | 7.59% → 6.92% | 281 → 286 | 18 / 695 / 0 | 5 → 1 |
| [Width three](../review/recognition/sentences/3.csv) | 1,158 → 1,051 | 7.48% → 6.79% | 283 → 289 | 19 / 694 / 0 | 5 → 1 |

At each wider setting, four recovered recordings went from 92 deletions to nine word errors. That accounts for 83 fewer errors. On the 708 recordings accepted by both builds, errors fell from 1,081 to 1,060 at width two and from 1,064 to 1,040 at width three across 15,387 reference words. The remaining rejection is “Marie sighed”. Competing readings disagreed on both the name and the verb. Automatic search still returns a repeated, incorrect phrase with a warning on that recording.

The automatic result includes nine fewer insertions and one fewer substitution. Each wider setting had five more substitutions overall, partly because recovered text can contain wrong words where a rejected transcript previously contributed only deletions. Two recordings at each wider setting changed wording without changing their edit count. The comparisons use clean read English from familiar speakers. They do not establish a preferred search width for other models, conversational speech, noise or other languages.

### Verification of this comparison

All 151 successful recording and search combinations with changed words or extra checks were replayed with word timestamps. The words matched the untimed output, the caption and word times stayed in bounds, and the reported recovery counts agreed. The [caller controls](../review/recognition/sentences/options.py) confirmed the warning for the repaired chapter heading in all three search settings and verified five opt-outs. On the 120 [similar-word recordings](../review/recognition/repeats/README.md), offline and live binding text matched the corresponding previous outputs exactly. Equal output includes prior mistakes.

The optimized CLI and libraries built successfully. The Zig suite passed 249 tests with three skips and included the C smoke test. Two fuzz seeds each completed 100,000 iterations. All 65 extended speech checks, 26 Bun tests and 12 interface comparisons passed, along with CLI integration, PCM uploads, multipart validation and SSE.

## Confirming uncertain sentences

In “The poor little things, cried Cynthia, think of them having been turned to the wall all these years”, the Q8 decoder used to turn “cried Cynthia” into “Kritesintia”. Two wider readings now agree on the spoken phrase. The whole recording matches the reference.

The [automatic decoder](../src/decode/Transcriber.zig) checks a complete greedy sentence when the mean log probability of its text tokens is below −0.30. Timing and end tokens do not contribute. It reuses the encoded audio for a timed beam search of width three. A second search of the same width without timestamp tokens must agree on the words before the decoder accepts the timed result. Every accepted change carries a disagreement warning.

* The timed beam must improve the mean text log probability by at least 0.06. Both closing timestamps must be within 800 ms of the end of the window and within 300 ms of each other.
* Both readings must contain 6 to 32 words and end on the same word. Their counts can differ by at most two. At least two thirds of the longer word sequence must occur in the same order in the other reading. Digits and immediately repeated words exclude a reading.
* In that version the check applied to deterministic English-only Whisper decoding with no prompt or previous text in the search, no hotwords or draft model, and at most 15 seconds of audio in the window. It skipped short commands, detected rhythms, diarization, explicit CLI beam settings, disabled timestamps and expanded retries. Both automatic fallback and expansion must be enabled.

### Results by model

The two rows cover the same 873 recordings and 18,800 reference words. All requests produced transcripts on both builds. The [replay guide](../review/recognition/selection/README.md) includes the preceding decoder, checks for warnings and timestamps, the per-recording tables and the exact model hashes in the runner.

| Model | Word errors before → after | WER before → after | Exact before → after | Better / tied / worse | Recordings checked | Extra searches | Revisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Tiny English Q8](../review/recognition/selection/q8.csv) | 1,319 → 1,295 | 7.02% → 6.89% | 359 → 362 | 11 / 862 / 0 | 106 | 134 | 15 |
| [Tiny English Q5](../review/recognition/selection/q5.csv) | 1,373 → 1,357 | 7.30% → 7.22% | 340 → 341 | 10 / 862 / 1 | 116 | 144 | 15 |

Q8 had 21 fewer substitutions, two fewer deletions and one fewer insertion. Q5 had 15 fewer substitutions and three fewer deletions, with two additional insertions. On Q5 recording `1272-128104-0011`, both wider searches agreed on “Phyllis of this” for “felicitous”. The earlier transcription was already wrong, and the revision added two errors. The two searches can make the same mistake because they share model weights and encoded audio.

We explored search choices on 233 Q8 recordings. A 0.025 score margin reduced total errors but made three other recordings worse, including two previously exact transcripts. Increasing the margin to 0.06 preserved those readings at the cost of some improvements. The final margin was fixed before inspecting the last 160 results or the Q5 changes. On those 160 recordings, Q8 errors fell from 209 to 204 and Q5 errors from 210 to 201. The recordings were used in an earlier evaluation and share speakers with the other groups. They offer limited evidence about other speakers or recording conditions.

### Processing time and verification

A [four-pass comparison](../review/recognition/selection/cost.csv) alternated the two builds on the first recording from each of 40 test-clean speakers. Each pass covered 373.875 seconds of audio. Q8 ran five additional searches and revised one transcript per pass. Across the four passes, the CLI reported 62.979 seconds of processing before and 76.617 seconds after, an increase of 21.7%. The updated build took longer in all four pairs. Total child CPU time including model loading rose from 114.531 to 114.843 seconds. These timings were measured on a busy shared Mac. The difference between elapsed and CPU time makes the precise overhead uncertain. An explicit `--beam-size 1` skips the review and also limits other automatic retries.

All 222 recording and model combinations that triggered a lexical check were replayed with timed words. The [interface checks](../review/recognition/selection/README.md#comparing-revised-results-across-interfaces) matched the CLI, file and PCM results for all 30 revised transcripts across both models. The 12 standard interface comparisons, 65 extended speech checks, seven search controls, 26 Bun tests and CLI integration passed. The Zig suite passed 251 tests with three skipped, and a fuzz run completed 100,000 iterations.

## Quiet speech and gain changes

On 80 English audiobook recordings, Tiny English Q8 made 132 word errors at the original level. Making the audio 50 dB quieter increased that count to 363. Adjusting the level for the decoder brought it down to 279. Of the 84 fewer errors, 43 were substitutions, 26 were deletions and 15 were insertions.

The [offline comparison](../review/recognition/levels/offline.csv) uses two recordings from each of 40 speakers, with 1,914 reference words. Each row below uses the same speech at a different level. Signed 16-bit samples were scaled and rounded without adding noise. These trials measure sensitivity to low recording levels and quantization. They do not measure recovery in a noisy room.

| Q8 attenuation | Word errors before → after | WER before → after | Exact before → after | Better / tied / worse | Changed caption times |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 dB | 163 → 140 | 8.52% → 7.31% | 22 → 27 | 18 / 52 / 10 | 51 |
| 40 dB | 184 → 157 | 9.61% → 8.20% | 24 → 26 | 21 / 50 / 9 | 61 |
| 50 dB | 363 → 279 | 18.97% → 14.58% | 13 → 16 | 37 / 31 / 12 | 70 |

The same 40 development recordings had fewer errors at all three levels, as did the 40 from the other speakers. Individual regressions matter. At 50 dB, development clip `237-134500-0027` changed “Marie's face fell” to “Paris face foul.” At that level 102 reference words were still missing across the sample. Late gain changes cannot recover samples already discarded during segmentation.

[Tiny English Q5](../review/recognition/levels/q5.csv) also improved at 40 dB attenuation on these same recordings. Word errors fell from 212 to 150 (11.08% to 7.84%). Exact transcripts increased from 23 to 29. Twenty-seven recordings improved, 46 tied and seven regressed.

[Live delivery](../review/recognition/levels/live.csv) used one recording per speaker at 40 dB attenuation, 100 ms per push. Errors fell from 134 to 113 on 959 words (13.97% to 11.78%). Nine recordings improved, 29 tied and two got worse. Exact transcripts increased from nine to ten. Substitutions fell from 90 to 70 and deletions from 20 to 16, while insertions rose from 24 to 27. The live sample is a subset of the offline sample.

### When gain changes

The English-only Whisper decoder examines an already detected region or live buffer of at least one second. It looks for a peak from 0.0006 up to but excluding 0.0625 of full scale and requires both sustained activity and a varying envelope. It applies a single power-of-two gain up to 128× to a separate buffer. The sample clock stays fixed. Later acoustic splits, word choices and caption times can still change. A gain change invalidates live spectral features, pause tracking and cached turns. It leaves already confirmed words intact.

Offline diarization and `--no-vad` bypass this adjustment. In the [option controls](../review/recognition/levels/controls.csv), disabling VAD on the first 40 development recordings yielded 60 errors at original volume and 90 with 40 dB attenuation on **both** builds. This means the effect of low amplitude persists even without pause-aware chunking.

The separate `--normalize` option adjusts RMS before detection. The DC and high-pass filters now retain gain history for a smooth transition over the first 20 ms of the next one-second block, or the remaining tail if shorter. With normalization requested, ordinary-volume errors **rose from 130 to 132** on the 80 clips. Two recordings improved and three regressed. With 40 dB attenuation and normalization requested, errors fell from 182 to 167. The decoder applied additional gain on 62 recordings. These figures include both changes.

### Checks on original and quiet recordings

[Reproduction and per-recording counts](../review/recognition/levels/README.md) include WAV or PCM digests. The original-volume Q8 replay used default settings. No gain buffer was allocated on any of the 873 recordings. Text, segment times and scores, decoded samples and warning counts matched the previous build, with 1,295 errors on 18,800 words (6.89%). Across the 240 quiet trials, normalized words changed in 131 cases. Another 62 changed caption times alone. All 193 passed the timed-word replay, as did all 69 Q5 cases with changes in words or times. The largest retained gain buffer was 2,681,408 bytes.

The optimized CLI and shared library agreed on text, timed words, warnings, retries, decoded sample counts and search counters for 12 standard commands and the 40 quiet WAVs used for live delivery. These checks compare offline file and PCM transcription. The live results above measure incremental output separately. All 72 speech controls passed, including quiet speech, silence, a click, a tone and hiss. The Zig suite passed 256 tests with three skipped, and the fuzz run completed 100,000 iterations. The 26 Bun tests and CLI integration checks passed.

## Recovering faint parts of a turn

On the 80 recordings attenuated by 50 dB, the earlier gain adjustment helped the decoder understand what it received. It still missed 102 reference words. Keeping weaker parts of the same turns during speech detection reduced those omissions to 35. Substitutions rose from 150 to 152 and insertions fell from 27 to 22. Total word errors fell from 279 to 209.

The [paired Q8 results](../review/recognition/faint/q8.csv) use the preceding build as the baseline. Both builds apply the same gain after detection. The first three rows repeat the same speech at different levels. The last row uses different recordings from the same 40 speakers. All 240 distinct recordings have been evaluated before at their original level.

| Attenuation | Clips | Words | Errors before → after | WER before → after | Exact before → after | Better / tied / worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 dB | 80 | 1,914 | 140 → 140 | 7.31% → 7.31% | 27 → 27 | 0 / 80 / 0 |
| 40 dB | 80 | 1,914 | 157 → 155 | 8.20% → 8.10% | 26 → 26 | 1 / 77 / 2 |
| 50 dB | 80 | 1,914 | 279 → 209 | 14.58% → 10.92% | 16 → 19 | 19 / 53 / 8 |
| 50 dB, additional recordings | 160 | 3,319 | 299 → 265 | 9.01% → 7.98% | 56 → 61 | 31 / 110 / 19 |

[Tiny English Q5](../review/recognition/faint/q5.csv) on the first 80 clips at 50 dB attenuation went from 274 errors to 206 (14.32% to 10.76%). Omissions fell from 102 to 39 and exact transcripts increased from 17 to 19. Twenty-two clips improved, 50 tied and eight got worse.

On the additional recordings, omissions fell from 73 to 34, substitutions rose from 193 to 198 and insertions stayed at 33. Eleven recordings became exact and six lost an exact result. Clip `1221-135766-0005` recovered seven missing words including “from the spiritual world” and matched the full normalized reference. On `6930-76324-0016`, “much to Cynthia’s delight” became “much just sent the as delight.” The error count on that clip rose from one to five. These measurements use digitally attenuated, quantized audiobook speech. Real microphone noise, clipping, distant speakers and competing voices can have different effects.

**Before the [caption warning change](#reviewing-uncertain-wording), warnings missed most errors.** Across the 240 Q8 recordings at 50 dB attenuation, 160 had at least one incorrect word. Only 22 of those carried a low-confidence warning. Six of the 27 regressions were flagged. The detector measures speech activity, and a missing warning does not establish that the words are correct.

### Which frames return

The default offline English-only Whisper energy detector keeps a history of up to 200 recent frame decisions at 10 ms intervals. A frame with RMS between 0.000025 and the ordinary 0.0001 floor can qualify only if it passed the existing noise and zero-crossing checks. Recovery requires at least eight frames above the original floor that passed those checks. Previously recovered frames cannot qualify other frames as speech.

The detector also requires at least one second of audio, a peak from 0.0006 up to but excluding 1/256 of full scale, sustained activity and a varying envelope. It rejects a single steady carrier. The extra history is fixed in size. The detector uses existing buffered audio and counts recovered frames once, even after moving samples in the buffer. The live stream decoder, diarization, Silero VAD, multilingual models and Moonshine retain their previous detection paths.

### Verification

The [replay instructions](../review/recognition/faint/README.md) include per-recording error counts and the before-build patch. At 24 dB no frames were recovered. At 40 dB, 53 recordings had recovered frames, 24 changed caption times and five changed normalized words. At 50 dB the corresponding counts were 80, 72 and 31 in the first group and 159, 148 and 58 in the additional group. All 244 Q8 trials and all 72 Q5 trials with changes to words or caption times passed the timed-word replay.

For all 80 recordings at 50 dB in the first group, `--vad-threshold 0.0001` restored the preceding results, including caption bounds, scores and warnings. The HTTP and CLI checks on `672-122797-0006` agreed on the transcript, timed segments and frame counts. The default recovered 330 frames. The fixed threshold recovered zero.

On all 873 original-volume recordings the detector recovered zero faint frames. Text, caption times, scores, decoded samples and warnings matched the preceding Q8 build. The error count remained 1,295 on 18,800 words (6.89%).

The optimized CLI and shared library agreed on all 80 quiet WAVs at 50 dB attenuation and the 12 standard commands. Each comparison checked file and PCM transcription, timed words, warnings, retries, active and recovered frames and decoder counters. All 75 speech controls, 26 Bun tests and the CLI and HTTP integration checks passed. The Zig suite passed 258 tests with three skipped. The fuzz run completed 100,000 iterations.

## Reviewing uncertain wording

On the 640 original recordings outside the two development groups, the previous decoder flagged 30 of 368 incorrect transcripts and four of 272 exact transcripts. The new check flagged **157 incorrect and 23 exact**. That leaves 211 incorrect transcripts unflagged. The new warnings select 180 of 640 recordings for review. Those recordings contain 524 of the 950 word errors.

The [paired trials](../review/recognition/confidence/README.md) count a transcript as incorrect when it has any substitution, deletion or insertion after normalization. "Mean" adds a warning when any exported caption average log probability is below −0.30. Each entry under a warning policy gives the number of incorrect transcripts flagged followed by the number of exact transcripts flagged.

| Sample | Incorrect | Exact | Previous | Mean | New | Word errors on clips flagged by the new rule |
|---|---:|---:|---:|---:|---:|---:|
| Q8 development, original | 143 | 90 | 11 / 2 | 62 / 12 | 65 / 6 | 195 of 345 |
| Q8 other recordings, original | 368 | 272 | 30 / 4 | 145 / 31 | 157 / 23 | 524 of 950 |
| Q8 all original | 511 | 362 | 41 / 6 | 207 / 43 | 222 / 29 | 719 of 1,295 |
| Q8 attenuated 50 dB | 160 | 80 | 22 / 3 | 81 / 18 | 78 / 6 | 298 of 474 |
| Q5 attenuated 50 dB | 61 | 19 | 8 / 0 | 34 / 2 | 36 / 1 | 148 of 206 |

On quiet Q8 speech, using the mean caught three more incorrect transcripts than the new rule, with 12 more false alarms. The new rule also flagged 18 of the 27 regressions from faint frame recovery, up from six. The quiet recordings reuse the same speech. These results measure whether a recording merits review. An alert cannot locate the exact error or establish that every other word is correct.

### How the check works

For English-only Whisper with at least 1,000 audio context positions, each unedited caption outside the short-command path contributes its own evidence. A token beginning with whitespace starts a new word position. The lowest selected token probability among pieces containing an ASCII letter or digit represents that position. Pure punctuation, timing tokens and special tokens do not supply evidence. Positions can repeat the same word. Multiple uncertain pieces in one name count once.

The decoder sets warning bit 128 when there are at least three positions and the geometric mean of the two lowest probabilities is below 0.40. On the 233 development recordings a cutoff of 0.35 added 42 correct alerts and four false alarms. At 0.40 those counts were 54 and four. At 0.45 they were 71 and nine. The 0.40 cutoff was fixed before checking the other recordings. Probabilities depend on the model and search settings. The comparison covers Tiny English Q8 and Q5, with automatic search and four threads.

This check consumes the existing token scores without requesting alignment or another decode. It counts a window at most once and adds just the affected caption intervals to the warned duration when no wider warning exists. Across all 1,193 paired runs, transcript text, caption times, exported scores and recorded search decisions stayed unchanged. One quiet Q8 recording produced no caption in either build. All five missing words count as deletions.

### Export checks

The C API now keeps segment warnings, candidate score margins and redaction display boundaries when reconstructing exports. The public C layout is unchanged. In a timed-word replay of all 84 flagged quiet Q8 recordings, 55 had multiple captions and 67 carried bit 128. The CLI, file and PCM calls agreed on words, times, flags and window warning statistics. The JSONL segments also matched the structured file results.

## Optional normalization on faint speech

The measurements in this section precede the [default detector changes](#very-quiet-speech-and-noise).
The one-second RMS normalizer used to skip every block at or below 0.0001 RMS. This could leave a quiet phrase partly amplified or entirely below the activity detector's floor. On the five-word recording `3729-6852-0010` attenuated by 50 dB, the peak was just 16 counts in signed 16-bit PCM. The earlier normalized result was empty. The revised option returned “I never had any family.”

The [paired comparison](../review/recognition/normalize/README.md) uses the same quantized waveforms for the default settings and both versions of `--normalize`. Each error count includes substitutions, deletions and insertions. The last three columns compare only the two normalized runs.

| Model and attenuation | Clips | Words | Default errors | Previous errors | Revised errors | Exact before → after | Improved | Worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8, 50 dB | 240 | 5,233 | 474 | 650 | 495 | 54 → 73 | 63 | 17 |
| Q8, 58 dB | 80 | 1,914 | 934 | 935 | 495 | 6 → 12 | 56 | 10 |
| Q5, 50 dB | 80 | 1,914 | 206 | 273 | 231 | 17 → 19 | 19 | 4 |

At 58 dB attenuation the Q8 word error rate dropped from 48.85% to 25.86%. Deletions fell from 739 to 231, substitutions rose from 179 to 229 and insertions rose from 17 to 35. Ten empty results fell to three. Only one of the seven newly audible transcripts matched its entire reference. One 55-word recording still had 45 errors. This comparison reuses the first 80 recordings at a second level.

At 50 dB attenuation, Q8 deletions fell from 186 to 72, substitutions fell from 393 to 345 and insertions rose from 71 to 78. On `908-31957-0025`, the model repeated “I love thee with the breath” and errors rose from four to 11. Warnings identified 12 of 17 regressions at this level and eight of ten at 58 dB. For Q5, omissions fell from 75 to 42. The default settings remain a better starting point at 50 dB on both models.

### When the extra gain applies

The change only applies with RMS normalization enabled. At or below the old cutoff, a block must last at least half a second, measure at least half a 16-bit count RMS and reach four counts at its peak. It must also pass the existing test for a varying voiced envelope and the single-tone rejection check. The same tenfold gain ceiling, clipping limit, 20 ms transition and one-second buffer still apply. The default decoder's gain adjustment after detection remains separate.

### Verification and remaining misses

All 40 original-level Q8 recordings in the normalization control matched the previous normalized build on text, caption times, scores and recorded search statistics. Both had 65 errors. All eight Q8 recordings that went from empty to nonempty across the two attenuations agreed across CLI, file and PCM calls with word timing enabled. Silence, an impulse, a low tone and quiet hiss all stayed empty without decoding.

At 58 dB attenuation, `121-127105-0019` and `1580-141084-0028` still never reached the decoder. Their detected activity totaled six and zero 10 ms frames respectively. The decoder received 23,680 samples on `5683-32865-0000` but returned no text. These three clips account for 20 missing words.

As a diagnostic, I reran only those three known speech recordings with `--normalize --no-vad`. Two matched exactly. On `121-127105-0019` the model returned “This is Griffin” for an eleven-word sentence, still scoring eleven errors without a warning. The table excludes these retries. Disabling detection automatically on every empty recording would also send non-speech to the model.

The trials use digital attenuation of English audiobook speech. They do not model real microphone noise, clipping or reverberation.

## Very quiet speech and noise

The previous detector needed at least eight frames above its usual energy floor to restore nearby quiet activity. A recording could contain whole sentences without enough frames clearing that floor. Meanwhile, some very quiet pulses and filtered noise cleared it and produced words. The revised detector uses the repeating waveform of voiced speech as additional evidence.

### Word errors with default settings

The [Q8 results](../review/recognition/subfloor/q8.csv) and [Q5 results](../review/recognition/subfloor/q5.csv) use automatic decoding with four threads. Each row compares the same 16-bit WAVs on the two builds. The 50 and 58 dB groups repeat the same recordings. Q5 uses 80 of those recordings. The 56 dB row uses 80 other recordings, two per speaker, after fixing the gain and voicing thresholds. The repeating-tone check was added later. These speakers occur in earlier studies.

| Model | Attenuation | Clips | Words | Errors before → after | Exact before → after | Empty before → after | Improved | Worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny English Q8 | 50 dB | 240 | 5,233 | 474 → 456 | 80 → 82 | 1 → 0 | 7 | 3 |
| Tiny English Q8 | 56 dB | 80 | 1,614 | 354 → 158 | 25 → 31 | 6 → 0 | 29 | 2 |
| Tiny English Q8 | 58 dB | 240 | 5,233 | 2,346 → 680 | 28 → 56 | 31 → 0 | 162 | 11 |
| Tiny English Q5 | 50 dB | 80 | 1,914 | 206 → 199 | 19 → 19 | 0 → 0 | 1 | 1 |
| Tiny English Q5 | 58 dB | 80 | 1,914 | 918 → 292 | 10 → 16 | 11 → 0 | 49 | 4 |

At 58 dB attenuation Q8 deletions fell from 1,852 to 94. Substitutions increased from 430 to 485 and insertions from 64 to 101. Eight of the 31 previously empty recordings matched every word. The short reply on `672-122797-0033` came back as “A story.” On `3729-6852-0010`, the final word was “sampling” instead of “family”. Warnings covered eight of the 11 regressions and 110 of the 184 incorrect transcripts.

At 56 dB attenuation, deletions fell from 221 to 19, substitutions rose from 107 to 108 and insertions from 26 to 31. All six previously empty recordings still had errors. Neither regression triggered a warning. At 50 dB attenuation, `5639-40744-0013` went from three errors to six.

With [optional RMS normalization](../review/recognition/subfloor/normalized.csv) on the first 80 Q8 recordings at 58 dB attenuation, errors fell from 495 to 378. Default settings on the same 80 recordings yielded 281 errors. The default is a better starting point on this sample.

### What changed

* The default offline English-only Whisper energy detector still checks adaptive background noise and zero crossings. With ordinary speech nearby it retains the previous quarter-floor rule. Otherwise it can recover frames down to one eighth of the usual RMS floor. The recent audio must contain at least one second of evidence, four quiet 20 ms blocks and a peak that rounds to at least six 16-bit counts but stays below 0.001 of full scale.
* At least four of the 40 ms frames evaluated every 20 ms must show evidence of voicing. Each candidate needs enough energy across the frame and excursions on both sides of zero. Normalized autocorrelation checks for a peak inside a 40–224 sample pitch period and rejects near-inverted half cycles common in simple tones.
* A separate check rejects periodic sounds such as repeated bell strikes. For regions at least one second long it checks for attacks separated by four consecutive quiet 20 ms blocks and a stable repeating waveform. The strongest estimated period must reach 0.88 correlation in a subsampled scan and at least 0.90 at the original sample rate. A sustained vowel without a break bypasses this rejection.
* The same voicing check filters very quiet detected regions before decoding. When estimating the level, the detector accounts for a possible spike during the first 50 ms of DC filtering. Confirmed speech below 0.001 peak can receive gain even when the retained region lasts under one second. Gain is 512× below 0.0006 peak and 128× up to the 0.001 threshold. It applies to the separate decoder buffer.
* Explicit energy thresholds, Silero, live transcription, diarization, multilingual models and Moonshine bypass this new path. A whispered, unvoiced or very brief reply can still lack enough periodic evidence. These digital attenuation tests do not establish accuracy in a noisy room.

### Noise controls

On [116 synthetic non-speech trials](../review/recognition/subfloor/noise.csv), the preceding build decoded 82 and returned text on 42, including two punctuation-only outputs. The revised detector decoded two and returned no text. The two remaining decoder runs were a switching waveform and simulated mains hum, each with a peak of 29 signed 16-bit counts.

The first 60 trials helped develop the voicing checks. Two static bursts among the next 32 exposed brief startup spikes. The last 24 initially yielded four false transcripts of repeated “thank you” on bell strikes. The whole-region periodicity test was developed after seeing those failures. These are regression controls, including four copies of digital silence. They provide no estimate of false alarms on field recordings. The [replay instructions](../review/recognition/subfloor/README.md) include signal generation, audio checksums and per-clip results.

### Final replay

The final build matched the previous default on all 873 original-volume Q8 recordings, including text, caption bounds, scores and recorded search statistics. Both had 1,295 errors on 18,800 reference words. Elapsed time was excluded. The repeating-tone check left all 720 attenuated default trials and 80 normalized trials unchanged relative to the preceding voicing check.

All 38 Q8 and 11 Q5 trials that went from empty to nonempty passed the timed-word comparison across CLI, file and signed 16-bit PCM inputs. The JSONL and structured file results agreed on the complete segments. This confirms consistency across those interfaces. The word errors above still apply.

## Checking name spellings

This section describes the preceding build. The [focused spelling comparison](#focused-spelling-checks) follows it.

Compared with unhinted decoding, a list of names changed “Colter's” to “Quilter's”. In another passage the decoder had split “Montrose” into “Man Troze”. Both models now return the supplied spelling. The Q8 result still merges “here lined” into “herelined”.

The [paired comparison](../review/recognition/continuity/README.md) uses the same name list for every recording in a speaker group. Each model transcribed the same 393 English audiobook recordings with 8,448 reference words. This measures the effect of changing **how the decoder uses supplied lists**. The lists were chosen from the group references.

| Tiny English | Word errors | Word error rate | Exact recordings | Better / worse | Name matches out of 73 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q8](../review/recognition/continuity/q8.csv) | 610 → 569 | 7.22% → 6.74% | 156 → 161 | 23 / 5 | 46 → 45 |
| [Q5](../review/recognition/continuity/q5.csv) | 626 → 601 | 7.41% → 7.11% | 148 → 150 | 21 / 6 | 48 → 46 |

Most of the improvement came on the **326 recordings without any listed name**. Errors fell from 435 to 397 on Q8 and from 463 to 436 on Q5. On the 67 recordings containing a listed name, errors fell from 175 to 172 on Q8 and rose from 163 to 165 on Q5. Neither version added an extra full occurrence of any listed name in these trials. A caller who needs ordinary prefix boosting can select an explicit beam width. This also changes the automatic recovery settings.

The stricter check can reject a useful correction. For “Thank you, Dorcas dear”, the unboosted reading had “Darkest year”. The boosted reading changed both words. The decoder kept the original because “year” to “dear” was outside the list. The Q5 decoder also missed “Brontes” in a sentence where the boosted reading changed the spelling and spacing of a place name.

In development the first check required equal word counts. On the 160 recordings called `hold`, Q8 then made 232 errors against 231 before. Those recordings informed the join rule and the change to short trailing fragments. The final count of 229 is a regression check. Treat all three groups as development data.

On [160 additional recordings](../review/recognition/continuity/transfer.csv), Q8 used the same lists by speaker. Errors fell from 216 to 204 across 3,319 reference words. Nine recordings improved and one got worse. No proposed spelling changes passed the check. The normalized text matched the earlier unhinted run on all 160 recordings. Only six names from the lists occurred here. Matches fell from four to three because “Servadac” became “served the deck”. These results do not establish recall on new speakers, other languages or spontaneous conversations.

### Why the extra search runs

A name such as “Quilter” spans several tokens. Raising the probability of its first token can change a word that begins the same way. The old decoder also skipped some endpoint and sentence checks whenever the caller supplied a vocabulary. Even a zero boost could change the transcript.

The [offline decoder](../src/decode/Transcriber.zig) now reads eligible speech without the name list first. It checks the spelling on the same encoded audio only if a word could plausibly match one of the names. That requires at least three shared letters, at least half the length of the longer word in shared letters, and one adjacent pair of letters in common. Repeated letters count only up to their frequency in the other word. A possible split name can also trigger the check.

* A second reading uses the requested boost. A completed reading must pass the quality checks and end within 300 ms of the original closing timestamp. A change must introduce a name from the list and preserve existing listed names and possessives. In a sentence of three or more words, at least two words must stay the same for each substitution. A one- or two-word reply allows one substitution.
* A separate check can join two adjacent alphabetic words into one name. Each piece must have at least two letters. The first and last letters, combined length and at least three quarters of letter positions must match the name. The rest of the sentence must agree apart from case and spacing or hyphens between letters. This check is narrow enough to reject a different ending or a missing number.
* Accepted changes carry a disagreement warning. The final consonant and caption ending can still be checked without the hint. A short leftover fragment of the same region no longer receives another boost. A separate short command still follows its own recognition path.
* This applies to lists of 2–32 individual words with 4–32 ASCII letters each, an initial capital and lowercase remainder. It requires automatic deterministic English-only Whisper search, timestamps and recovery enabled, no explicit prompt, no draft, no diarization and no detected rhythm. Other lists keep ordinary prefix boosting. A zero boost validates the list and leaves automatic recovery enabled. For a directly managed Zig session, keep the option strings and list alive through the session.

### Separate decoder checks

A [beam search](../src/decode/decoder.zig) can run out of tokens before any hypothesis has a complete ending. A repetition loop on the last step previously won by score even if another prefix was usable. The decoder now prefers the highest-scoring nonlooping prefix. If every path loops it keeps the best loop for the normal recovery path. Unit tests cover both cases. The spelling results do not isolate the effect of this fix.

As a separate experiment, forcing a full audio context with `--no-dynamic-ctx` on all 233 unhinted Q8 development recordings raised errors from 345 to 363. The decoder retains its dynamic default.

### Cost and verification

The decoder ran 404 spelling checks and accepted 11 changes on Q8. On Q5 it ran 396 and accepted 12. A [timing check](../review/recognition/continuity/timing.csv) reversed the run order for two pairs of 40 recordings, each covering 373.875 seconds of audio. The revised Q8 decoder ran 45 spelling checks per pass. Across both passes, child CPU time including model loading increased from 54.259 to 64.642 seconds, about 19%. CLI processing time totaled 28.856 seconds before and 28.935 after. The direction of the elapsed-time difference reversed with run order, so these shared-machine timings do not establish a stable latency change.

All 109 changed or revised recording and model combinations passed the timed-word replay. For the 23 accepted spelling revisions, CLI, file and PCM results agreed, including caption and word boundaries. Four recordings also passed [zero-boost and caller controls](../review/recognition/continuity/controls.py). The Zig suite passed 267 tests with three skips. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed. The [build](../build.zig) now propagates the strip and tracing settings to the fuzz executable and its separate safe-mode module.

## Focused spelling checks

With the same [caller-supplied lists](../review/recognition/spellings/README.md) as the preceding comparison, Tiny English Q8 recovered seven more name occurrences and made ten fewer word errors across **873 recordings**. Name matches rose from 60 to 67 out of 99. Overall word error rate went from 6.82% to 6.77% across 18,800 reference words. The 781 recordings without any of these names retained their normalized words. No listed name appeared more often in the output than in the reference for any clip.

| Model and recordings | Word errors | Name matches | Exact clips | Better / worse | Spelling searches |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q8, main 393](../review/recognition/spellings/q8.csv) | 569 → 563 | 45 → 50 of 73 | 161 → 164 | 5 / 0 | 404 → 183 |
| [Q5, same 393](../review/recognition/spellings/q5.csv) | 601 → 596 | 46 → 50 of 73 | 150 → 151 | 4 / 0 | 396 → 183 |
| [Q8, further 160](../review/recognition/spellings/transfer.csv) | 204 → 201 | 3 → 4 of 6 | 73 → 73 | 1 / 0 | 168 → 74 |
| [Q8, further 320](../review/recognition/spellings/extra.csv) | 510 → 509 | 12 → 13 of 20 | 130 → 130 | 1 / 0 | 339 → 164 |

The 393 main recordings and the next 160 informed the changes. The last 320 recordings had appeared in earlier studies without these lists. They contain the same speakers. The single improvement there was “Mrs. Poiser” becoming “Mrs. Poyser”. Three other word errors remained on that recording. In the 160-clip sample, “served the deck” became “Servadac” and “Exlam” still missed “exclaimed”. These tests measure optional vocabulary hints for English audiobook speech. They do not estimate performance without hints or on new speakers.

### When the decoder retries

The [decoder](../src/decode/Transcriber.zig) still starts from the unboosted transcript in eligible windows. It first checks for a likely spelling, including capitalized words with enough letters in common, a one-letter mismatch on a lowercase word, the beginning of a longer name or a likely split. This skips many searches triggered by a few shared letters in ordinary text. The first retry uses the full list. The previous rules for a direct substitution or a two-word join still apply.

If the first retry fails those rules, the decoder can make **one** further search using the same encoded audio.

* **Across a word boundary**, the timed and timestamp-free results must agree on all words. The timed reading may correct a capitalized word and just the first letter of its neighbor, as in “Darkest year” becoming “Dorcas dear”. A long name may also replace three fragments when the opening letters and closing consonants agree. The change cannot cross punctuation in the fragments, consume a number or replace a listed name. At least two surrounding words must stay the same.
* **For one close spelling**, the decoder can isolate a single hint. If the full list never produced the name, the decoder also tries it as temporary context. This requires an empty prompt, a boost of at least 2.5 and a unique match at one capitalized word. The original word’s mean token probability must be below 0.75. The focused retry excludes spellings that differ only by an added or removed final letter. The decoder accepts just one substitution and requires at least two unchanged words. It preserves possessives and rejects changes to existing listed names. This recovered “Brontes” on Q5 while preserving the spelling of “Haworth”.

Both paths require a complete timed reading that passes the quality checks. Its end must stay within 300 ms of the original closing time. When a focused reading has a start timestamp and a complete phrase without a closing timestamp, the caption writer ends that phrase at the edge of the window. The comparison uses the same end only if the timestamps are ordered, within the window and leave at least 80 ms for the last phrase. Each accepted change gets a warning. The decoder uses the selected model output without rewriting transcript strings.

### Misleading hints

In a [stress test](../review/recognition/spellings/distractors.csv) the caller supplied close but incorrect spellings. An early version introduced “Quiltere” in place of a correct “Quilter”. The unboosted word had a mean token probability of 0.867. This example motivated the extra confidence check. The check protected that recording. Another correct “Quilter” scored lower and still changed. That led to the additional restriction on endings. Both the threshold and this restriction were developed with the stress test. Both builds already produced “Sylvia” twice for “Silvia”. A recording alone can leave the written form ambiguous.

On the 37 stress recordings the final decoder retained all of the earlier normalized words. A [further 13 recordings](../review/recognition/spellings/additional.csv) met the same selection criteria after freezing the decoder. Both builds made 22 errors in 388 words and neither introduced a listed name on these recordings. These groups overlap the main comparisons and are scored separately.

### Timing and verification

Across all Q8 recordings, the decoder ran 421 spelling searches, down from 911. It accepted 18 spelling revisions. Warned windows increased from 283 to 285. On the [40-recording timing sample](../review/recognition/spellings/timing.csv), both builds made 53 word errors in each pass. Each pair used the opposite run order. Total child CPU time across the two passes fell from 43.696 to 36.743 seconds, about 16%. CLI processing time totaled 17.916 and 13.845 seconds respectively. These timings include two passes over the same 373.875 seconds of audio on a shared machine. The CPU measurement includes process startup and model loading.

The CLI, file and PCM interfaces agreed on all 34 revised recording and model combinations, including word timings. Four control recordings retained their results with hints disabled and in nine caller-selected modes. The Zig suite passed 271 tests with three skipped. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed.

## Full context for uncertain sentences

[Paired measurements and replay instructions](../review/recognition/contextual/README.md) compare automatic Tiny English decoding without prompts or vocabulary hints. The same recordings are scored once on each checkpoint. The reference lengths and errors count normalized words. Exact means that a recording has no word errors.

### When another reading helps

Earlier, forcing full context on all 233 initial development recordings increased Q8 errors from 345 to 363. Selective review reduced them to 333. On `1272-135031-0013` it recovered “inquired Shaggy” from “and choir shaggy.” On `237-134500-0027` both checkpoints recovered “Marie's face fell.” On `4992-23283-0003` Q8 recovered “added” and Q5 recovered “sneer,” but both still missed the spelling of Sandford.

The decoder first tries [a wider search on the original encoding](#confirming-uncertain-sentences). If it keeps the original reading, a second check can use the same PCM padded to the model's full audio context. This applies only to unprompted, time-stamped automatic decoding on small English-only Whisper models with dynamic context and a recovery beam of at least three. It skips active vocabulary hints, diarization, rhythmic commands and expanded windows. A check requires a complete 6–12 word reading, a window of 1.8–5 seconds, a final boundary within 300 ms of the end and mean text token log probability below −0.32. Digits and consecutive repeated words disqualify a reading.

* A timed search with beam width two must improve that score by at least 0.05, pass the quality checks and finish within 300 ms of the end. The readings must have at least six words each and differ in length by at most one. Pure insertions or deletions cannot replace the sentence.
* Normally the last two words must agree and at least two thirds of the longer reading must match in order. An alternative with the same first two words and at least 40% ordered overlap needs a gain of 0.15. The higher threshold also applies if the proposal adds a word or if equal-length readings differ only in words of at most three bytes.
* If the word counts match, a proposed substitution must preserve an apparent name after the first word. The decoder treats a capitalized ASCII word of at least two letters, optionally ending in a possessive, as a possible name. It also rejects changes limited to case, hyphenation or common punctuation. This cannot protect lowercase names or reliably identify names across languages.
* A separate search with beam width three and timestamps disabled must confirm all the proposed words. The comparison ignores ASCII case and common punctuation. The timed reading supplies the boundaries. Alignment uses the corresponding full-context encoder output. An accepted correction carries a warning.

`timings.windows.context_checks` counts the additional encodings, including rejected proposals. `context_revisions` counts accepted readings. Retrying also increases `retry_count` and `decoded_samples`. Rejected proposals must preserve the transcript, segment times and warning count.

### Development replay

The initial filters came from 73 `read` and 160 `tune` recordings. An intermediate build improved eight Q8 and five Q5 recordings across all 873, but made two recordings worse on each checkpoint. Q8 split “tourleaf” and “bear.” Q5 added “is” and changed “the” to “a.” Those errors prompted the safeguards for insertions, word splits and short substitutions. All 873 recordings therefore count as development evidence.

| Tiny English, 18,800 words | Word errors | Word error rate | Exact recordings | Better / worse | Full encodings / accepted |
|---|---:|---:|---:|---:|---:|
| [Q8](../review/recognition/contextual/q8.csv) | 1,295 → 1,279 | 6.89% → 6.80% | 362 → 367 | 7 / 0 | 43 / 8 |
| [Q5](../review/recognition/contextual/q5.csv) | 1,357 → 1,348 | 7.22% → 7.17% | 341 → 343 | 4 / 0 | 53 / 4 |

The seven Q8 improvements came from seven readers. Substitutions fell by 13 and insertions by three. The four Q5 improvements came from four readers. Substitutions fell by seven, deletions by one and insertions by one.

On the 640 recordings beyond the initial sample, Q8 went from 950 to 946 errors and Q5 went from 980 to 976. Each checkpoint improved two recordings there. Q5 recovered “at his silence” from “or asylance.” There were no refusals. Warned windows across all 873 rose from 279 to 281 on Q8 and from 310 to 311 on Q5. Both checkpoints still miss the name Uncas on `1320-122612-0016`.

[Quieter copies](../review/recognition/contextual/quiet.csv) of the 14 initial Q8 recordings that triggered a check yielded 30 → 26 errors at 24 dB attenuation and 45 → 45 at 58 dB. Those results cover 131 words per level, with one revision at the first level and none at the second.

### Additional short recordings

The first test after the development replay used 272 previously unused recordings of 1.8–5 seconds from 39 of the same readers. The selection used recording IDs and durations. It excluded the first 20 recordings per test-clean speaker in the original ordering. The 2,553 words in this test cover shorter speech than the full sample.

* [Initial Q8](../review/recognition/contextual/initial-q8.csv) went from 252 to 250 errors. Two recordings improved and one got worse. “Solon” became “Solomon” on `2961-961-0005`, losing a previously exact transcript.
* [Initial Q5](../review/recognition/contextual/initial-q5.csv) went from 274 to 273 errors. Two recordings improved and one got worse. Errors rose from two to four on `3729-6852-0016` when “Madame Kunso” became “Madam quençon.” The reference has “Madame Quinson.”

These regressions motivated the protection for capitalized words. It kept “Solon” and prevented the further damage to “Madame Kunso.” It still missed “Quinson.” The same safeguard cost one correction per checkpoint on the development sample. On Q8 it blocked “Cataclysm” becoming “Catechism.” On Q5 it blocked “Master” becoming “masters.”

| Tiny English, 2,553 words | Word errors | Word error rate | Exact recordings | Better / worse | Full encodings / accepted |
|---|---:|---:|---:|---:|---:|
| [Final Q8](../review/recognition/contextual/short-q8.csv) | 252 → 249 | 9.87% → 9.75% | 156 → 156 | 2 / 0 | 22 / 2 |
| [Final Q5](../review/recognition/contextual/short-q5.csv) | 274 → 271 | 10.73% → 10.61% | 142 → 142 | 2 / 0 | 15 / 2 |

Both final comparisons are retrospective. The last change only affects acceptance after a full encoding. We replayed all 127 recording and checkpoint pairs that reached this check across the two groups and kept the original results for unaffected recordings. The small number of changed clips limits what we can infer for other speakers and environments.

### Timing and verification

The [40-recording timing comparison](../review/recognition/contextual/timing.csv) alternated which executable ran first. Each pair covered 373.875 seconds of Q8 audio per build. Errors fell from 54 to 51 on each pass. Three windows triggered checks and two revisions were accepted per pass. Total child CPU time for both passes rose from 33.081 to 40.764 seconds (+23.2%), including startup and model loading. Summed CLI processing time rose from 11.715 to 14.219 seconds (+21.4%). Both pairs took longer with the extra checks. These shared-machine measurements are a cost estimate for this sample.

Turning on word timestamps preserved the words, word error totals and warning counts for all 127 pairs that triggered a context check. The CLI, file and PCM interfaces agreed on all 16 revised recording and checkpoint combinations, including word times. On four selected Q8 recordings, word alignment matched a separate full-context decode at beam width two. Nine caller-selected modes retained their results and a vocabulary boost of zero matched the unhinted decoder. The Zig suite passed 275 tests with three skipped. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed.

## Speech crossing a caption boundary

In recording `672-122797-0012`, the first caption closed at 5.92 seconds, about 200 ms into the next phrase. The Q5 transcript stopped at “I’d” after “career.” Q8 continued with “I’d the tree rejoicing.” Both now read “cried the tree rejoicing.” Both still hear “think, though” for “fain know.”

Two checks use the same encoded audio as the first reading. They apply to automatic, timestamped English-only Whisper decoding with a recovery beam limit of at least three. They skip prompts, active vocabulary hints, earlier text carried into the window, speaker labels, short commands and rhythm recovery.

* **Cut inside a word.** The decoder checks for continuing sound in 10 ms frames relative to the preceding second. A new burst after a pause can be a separate reply and blocks the extension. Both a greedy reading and a three-beam reading without timestamps must agree with the original word count and final three words. The caption then runs through the end of the sound. This removed a second “Death” from “as still as the hand of death” and an extra “Yes” after “against its practice.”
* **Cut inside a new phrase.** The decoder looks for at least 240 ms of quiet followed by speech beginning 50–300 ms before the cut and continuing beyond it. A three-beam reading must extend the previous clause by three to ten words, preserve its last three words and change at most one earlier word. It must meet the score and timing checks. The decoder flags the disagreement and keeps the wider search for the immediate remainder. Switching back to short-command decoding there had added “Missing” after “rejoicing” in a trial build.

### Matched recordings

The [replay](../review/recognition/omissions/README.md) combines 873 English audiobook recordings and 272 shorter clips from the previous comparison. The 41 readers and 21,353 reference words were the same for both checkpoints. We used errors from these recordings to develop the checks. The results describe this sample and cannot establish accuracy on new speakers or spontaneous conversations.

| Tiny English | Word errors | Word error rate | Exact recordings | Better / worse | Extra searches | Extended endings / resumed phrases |
|---|---:|---:|---:|---:|---:|---:|
| [Q8](../review/recognition/omissions/q8.csv) | 1,528 → 1,524 | 7.16% → 7.14% | 523 → 524 | 4 / 0 | 13 | 4 / 1 |
| [Q5](../review/recognition/omissions/q5.csv) | 1,619 → 1,609 | 7.58% → 7.54% | 485 → 486 | 6 / 0 | 19 | 6 / 1 |

Q8 made three fewer insertions and one fewer substitution. Q5 made six fewer insertions, three fewer deletions and one fewer substitution. Each checkpoint also extended one caption without changing its words. Neither changed a transcript in the 272 shorter recordings. The Q8 transcript still repeats “things” in `4970-29095-0000` and “tonight” in `5683-32866-0000`.

The extra words sometimes carried the only warning on a recording. Removing them left **two more incorrect transcripts without warnings on Q8** (347 → 349) and **three more on Q5** (351 → 354). For example, removing the extra “Yes” left the earlier mistake “Pearl marriage” for “plural marriage” without a warning. The recovered phrase about the tree retained its warning on both checkpoints.

The last revision changed only the handling of speech immediately after a resumed phrase. We replayed all nine Q8 and 13 Q5 recordings that triggered either check and retained the unaffected rows from the preceding run. Enabling word timestamps preserved the text, caption times and warning counts on all 22 checks. The CLI, file and PCM interfaces agreed on the 12 adjusted results, including word times. The counters measure extra searches. They do not measure latency.

### Quiet speech and replies

On the two development recordings about the tree and the hand of death, we tested eight levels from the original amplitude to 58 dB below it. [Q8](../review/recognition/omissions/levels-q8.csv) improved on 13 of 16 trials, reducing errors from 44 to 24. [Q5](../review/recognition/omissions/levels-q5.csv) improved on 12, reducing errors from 54 to 26. No trial got worse. Neither check fired at 58 dB attenuation. These are repeated measurements of two examples.

We also appended real speech to four source recordings with different pauses and reply levels. This produced 96 different-answer trials and 24 trials with the source repeated. All improvements came from variants of the same source ending in “death.”

| Appended speech | Errors on different answers | Correct answer endings | Errors on repeats | Exact transcripts across all 120 |
|---|---:|---:|---:|---:|
| [Q8](../review/recognition/omissions/replies-q8.csv) | 137 → 130 | 77 → 77 | 43 → 41 | 34 → 38 |
| [Q5](../review/recognition/omissions/replies-q5.csv) | 151 → 140 | 77 → 77 | 44 → 42 | 19 → 19 |

Neither checkpoint lost a previously correct answer ending. Both still missed 19 of the 96 different answers. In two quiet “Venice” trials per checkpoint, the earlier transcript ended with an extra “Death.” The new one drops the echo but still misses “Venice.” The score changes from a substitution to a deletion, leaving the error count unchanged.

Nine explicit decoding settings preserved the previous results on the two Q8 development cases. A vocabulary boost of zero matched automatic decoding without hints. The Zig suite passed 278 tests with three skipped. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed.

## Repeated clauses and compressed word times

Both Tiny English checkpoints transcribed “I am going to the court ball, answered Anders” twice in `7021-85628-0006`. The second copy, including an extra “and,” added ten words. The alignment assigned just 20 ms to many of them. Both checkpoints now return the sentence once. When we played the recording twice in succession, both kept two copies and removed a spurious third.

The [paired evaluation](../review/recognition/clauses/README.md) used the same 1,145 English audiobook recordings, 41 readers and 21,353 reference words as the boundary review. All were available during development. The scorer and reference text stayed fixed. Exact matches use normalized words. No recording had more errors or failed to decode.

| Checkpoint | Word errors | Word error rate | Exact recordings | Fewer errors | Wording changed | Timing changed |
|---|---:|---:|---:|---:|---:|---:|
| [Q8](../review/recognition/clauses/q8.csv) | 1,524 → 1,513 | 7.14% → 7.09% | 524 → 526 | 2 | 3 | 3 |
| [Q5](../review/recognition/clauses/q5.csv) | 1,609 → 1,593 | 7.54% → 7.46% | 486 → 489 | 3 | 4 | 5 |

* Both checkpoints dropped the extra “Things.” after “She was tired of other things.” in `4970-29095-0000`. The caption now ends at 2.43 s, after the final consonant.
* Q5 also recovered “Thus, in Chaucer’s dream.” in `1188-133604-0035`, removing “that’s in Chaucer’s dream. fame.” Q8 already had the correct words.
* Both stopped repeating “tonight” in `5683-32866-0000`. The first caption now ends at 2.44 s instead of 2.00 s. The reference spells it “TO NIGHT,” so the score stays at two errors. In total, Q8 had 11 fewer insertions and Q5 had 16 fewer. Each had one fewer substitution and one more deletion.

Some errors survive even when the timing changes. In `3575-170457-0009`, Q5 extended the caption by 400 ms but still rendered “Southey” as “selfie.” In `4992-41797-0003`, Q5 still repeats “down his brush” across captions. Incorrect transcripts without a warning fell from 349 to 348 on Q8 and stayed at 354 on Q5.

### What triggers another reading

The clause check runs during automatic decoding on small English-only Whisper models with a shortened audio context. It requires an unprompted, complete first reading with timestamps. The decoder checks a single caption of at most eight seconds for two similar clauses of at least four words each. It skips digits and adjacent repeated words. The alignment must match the words in order and assign positive, nonoverlapping times. The second part must occupy at most half the first part’s duration and average at most 60 ms per word.

Two searches with the full audio context must agree on the entire shorter reading. The search with timestamps supplies the text and times. A wider search without timestamps confirms the words. Both must meet probability and quality checks. A gap of 300–500 ms after a confirmed clause is accepted only if the signal stays close to silence relative to both full scale and the preceding sound.

A separate check handles a final word of at least six letters compressed into at most 120 ms. It requires a continuing sound, a whole-sentence loop in an untimed retry and agreement on a reading that ends at least 180 ms later. For a final “s” or “z,” a high-frequency ending followed by quiet can also trigger the existing two checks of the word count and last three words. A new voiced onset rules out this extension.

### Repetitions and quiet replies

The [Q8](../review/recognition/clauses/controls-q8.csv) and [Q5](../review/recognition/clauses/controls-q5.csv) controls use 14 sources, including the two repeated clauses that motivated the change. We varied speed, silence and level. These trials informed the quiet-gap rule. All improvements came from the two motivating sources.

| Edited speech | Trials | Q8 errors | Q5 errors |
|---|---:|---:|---:|
| One reading | 56 | 89 → 85 | 89 → 89 |
| Two readings, both required | 112 | 434 → 414 | 495 → 475 |
| [Appended replies on Q8](../review/recognition/clauses/answers-q8.csv) and [Q5](../review/recognition/clauses/answers-q5.csv) | 120 | 171 → 165 | 182 → 176 |

None of these trials got worse. Only 35 of the 112 doubles on Q8 and 30 on Q5 were completely correct. On the appended speech, both checkpoints removed six extra copies of “Things” before quieter replies. Both retained all 77 previously correct endings among the 96 distinct replies and still missed 19. The 24 deliberate repeats in this group were unchanged.

### Additional recordings and cost

We selected 120 additional test-clean recordings of 1.8–5 seconds from 29 familiar readers, excluding the earlier recording IDs. Selection used duration, speaker and hashed recording ID. Both checkpoints returned the same words and caption times as before on all 1,071 reference words. [Q8](../review/recognition/clauses/unseen-q8.csv) made 94 errors with 74 exact recordings. [Q5](../review/recognition/clauses/unseen-q5.csv) made 100 errors with 69 exact recordings. This check did not show an accuracy gain outside the development material.

Q8 added one warning on an already correct sentence, “But I have occasionally done the same thing at other times.” In this case (`1580-141083-0046`), the old build retried an implausible reading. The new build flagged a disagreement between searches. Q5 warnings stayed unchanged.

Full-context checks increased from 65 to 68 on Q8 and 68 to 73 on Q5 across the original 1,145 recordings. Boundary checks increased from 13 to 16 on Q8 and 19 to 22 on Q5. We timed only the recordings where review counts changed, reversing the order of the two builds across four trials. Mean batch CPU time rose from 4.79 to 7.21 seconds on the [five Q8 recordings](../review/recognition/clauses/timing-q8.csv) and from 6.97 to 11.09 seconds on the [eight Q5 recordings](../review/recognition/clauses/timing-q5.csv). These timings include process startup on a busy machine. They cannot estimate the slowdown for a typical recording.

Word timestamps preserved the text, caption intervals and warning counts on 34 recording and checkpoint pairs whose review counts changed. The CLI, file and PCM interfaces agreed on those results, including word times. Nine explicit settings preserved the earlier results on four selected examples per checkpoint. The [Round 13 replays](../review/round13/README.md#repeat-speech-checks) matched between builds on the text, warnings and recorded intervals of 273 speech trials and 146 controls. Both builds matched 196 of the 260 frozen utterances and 73 of the 146 controls. Processing times and PCM buffer counters varied.

All 287 Zig tests passed with Accelerate and Metal enabled. The default build passed 284 with three skipped. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed.

## Fading endings and short replies

Both Tiny English checkpoints sometimes recognize the whole sentence and then start another caption inside the last word. A new search on that fragment can invent a reply, echo the last word, or replace a missing word with several guesses. The [matched comparison](../review/recognition/tails/README.md) uses the same audio, checkpoint, default automatic decoding and four CPU threads on both sides of each trial.

| Human recordings | Reference words | Q8 errors | Q5 errors | Q8 exact recordings | Q5 exact recordings |
|---|---:|---:|---:|---:|---:|
| [Earlier Q8](../review/recognition/tails/q8.csv) and [Q5](../review/recognition/tails/q5.csv), 1,265 recordings | 22,424 | 1,607 → 1,593 | 1,693 → 1,670 | 600 → 603 | 558 → 563 |
| [Additional Q8](../review/recognition/tails/additional-q8.csv) and [Q5](../review/recognition/tails/additional-q5.csv), 120 recordings | 2,011 | 138 → 136 | 129 → 129 | 54 → 55 | 54 → 54 |

The earlier group includes the 120 recordings added in the preceding study. Its word error rate fell from 7.17% to 7.10% on Q8 and from 7.55% to 7.45% on Q5. Eight recordings improved on Q8 and nine on Q5. No recording had more word errors. We used this group for development. The additional recordings come from 40 familiar readers, using duration and hashed IDs for selection. Q8 stopped adding “and leash” after “like a catapult in leash” in `4446-2275-0012`. One correction gives little evidence about performance on new speakers.

### How the decoder checks an ending

* For a short fade, the [decoder](../src/decode/Transcriber.zig) measures 10 ms frames around the cut. It checks for sustained sound and rejects a new onset or a gap followed by more speech. Two searches without timestamps must confirm the word count and last three words. Moving the closing time removed an invented “Thank you” after “I'm not electioneering just now.”
* When 550–1,200 ms remain and speech continues through a cut, two searches must agree before the small English model re-encodes the audio at full context. A timed reading must extend the cut by at least 300 ms and reach within 250 ms of the end. To supply one missing final word, all three searches must agree while preserving the original prefix. This recovered “inheritance of gentility” on both models. When only the closing time is supported, the decoder keeps the original words. In `4992-41797-0003` the caption now ends at 2.51 seconds. Both models kept their different misreadings of “Mister Popham” and still made three errors.
* Two sustained bursts of high-frequency sound followed by voiced frames can trigger a separate check on a 1.1–2.5 second window with default voice detection. A weak reading can be replaced by a complete two-word result from a timed beam of width three. An accepted replacement uses the matching encoder output for word times and carries a disagreement warning. The decoder never inserts a fixed reply or strips a phrase by spelling.

### Constructed speech

| Test | Trials per model | Q8 errors | Q5 errors |
|---|---:|---:|---:|
| Speed, level and repeat controls on [Q8](../review/recognition/tails/controls-q8.csv) and [Q5](../review/recognition/tails/controls-q5.csv) | 168 | 499 → 497 | 564 → 563 |
| Earlier replies on [Q8](../review/recognition/tails/answers-q8.csv) and [Q5](../review/recognition/tails/answers-q5.csv) | 120 | 165 → 111 | 176 → 148 |
| Different short replies on [Q8](../review/recognition/tails/challenges-q8.csv) and [Q5](../review/recognition/tails/challenges-q5.csv) | 96 | 305 → 300 | 302 → 299 |
| Recorded “Thank you” replies on [Q8](../review/recognition/tails/thanks-q8.csv) and [Q5](../review/recognition/tails/thanks-q5.csv) | 64 | 187 → 178 | 177 → 169 |
| Synthetic pairs on [Q8](../review/recognition/tails/pairs-q8.csv) and [Q5](../review/recognition/tails/pairs-q5.csv) | 32 | 44 → 44 | 41 → 41 |

The repeat controls improved on versions of “How came you to leave the key in the door?” Both spoken copies survived while a third “Door” disappeared. Among the earlier replies, 96 trials use different speakers and 24 repeat the source. Correct endings on the 96 rose from 77 to 91 on Q8 and from 77 to 89 on Q5. **All newly correct reply endings came from variants of one recording of “Squeak, squeak.”** Changing the pause or level tests robustness on that example.

With four different replies following the fading endings, Q8 still recovered only 39 of 96 complete replies and Q5 40 of 96. The Q8 deletion count rose from 65 to 70 as some substitutions and insertions disappeared. Q5 deletions rose from 68 to 72. Neither model gained or lost a complete reply on these trials.

The spoken “Thank you” controls each contain the phrase once. Q8 returned exactly one copy on 58 of 64 trials, up from 53. It still missed the phrase once and repeated it five times. Q5 returned one copy on 60 trials, up from 55, with two omissions and two duplicates. Neither model lost a previously recognized occurrence. Correct full replies stayed at 39 on Q8 and 36 on Q5. The synthetic pairs include “Soup, suit.” An earlier attempt turned this into “See you soon.” The final search kept the previous words on every synthetic pair. Many remain wrong, and the scorer also counts digits such as “6” as different from “six.”

### Warnings and verification

The number of earlier recordings with at least one wrong word and no warning rose from 372 to 375 on Q8 and from 382 to 383 on Q5. Both models lost their only warning on `4970-29095-0010`. Q8 also lost it on `1188-133604-0027` and `4446-2275-0011`, and Q5 on `6829-68771-0017`. Removing a spurious caption removed its warning while an earlier error remained. An absent warning cannot establish that a transcript is correct.

Across the 1,265 earlier recordings, additional decoder searches counted by `boundary_checks` rose from 17 to 50 on Q8 and from 22 to 60 on Q5. Full-context checks rose from 77 to 85 and from 81 to 90 respectively. Total decoded samples increased by 0.24% on Q8 and 0.28% on Q5. These sample counts exclude the cost of additional searches on the same encoding. The results do not establish a latency change.

Enabling word timestamps preserved text, edits, caption intervals, processed samples, boundary counters and warning counts on all 115 recording and checkpoint pairs with a changed response. The CLI, file and raw PCM interfaces agreed on those results, including word times. On six examples per checkpoint, nine explicit caller settings retained their previous results and a zero vocabulary boost matched decoding without hints. The [Round 13 replays](../review/round13/README.md#repeat-speech-checks) matched the preceding build on words, warnings and recorded caption intervals across 273 trials and 146 controls. Processing times and PCM buffer measurements varied. Both builds matched 196 of the original 260 utterances and 73 of the 146 controls.

The default Zig suite passed 288 tests with three skipped. All 291 passed with Accelerate and Metal enabled. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed.

## Confidence after extending a caption

The [previous change](#fading-endings-and-short-replies) removed extra captions, including “Air” after “Bartley bent lowered over the fire.” The transcription still said “lowered” where the speaker said “lower.” The only warning had been on “Air.” Checking confidence on the surviving caption restored the warning in that example and in all four other recording and model pairs where the same problem occurred.

The [decoder](../src/decode/Transcriber.zig) still requires two untimed searches to confirm the word count and ending before it treats a continued final word as part of the same caption. That agreement is weaker evidence for the rest of the sentence. For the final caption of such a window, warning bit 128 now uses a geometric mean below 0.65 for the two least certain word positions in captions of three to eight words. Longer captions use 0.50 because they have more opportunities to contain low scores. Other captions keep the 0.40 cutoff. Edited captions and short commands retain their existing handling. No additional decoding or alignment is required.

### Matched replay

The [comparison](../review/recognition/agreement/README.md) covers every recording that used this extension in the previous 1,865 trials per checkpoint. The table includes only the 104 recording and checkpoint pairs that used the extension. An alert counts if any window in the recording has a warning. Exact transcripts match the normalized reference.

| Sample | Trials | Incorrect | Incorrect flagged before → after | Exact flagged before → after |
|---|---:|---:|---:|---:|
| [Q8 audiobook speech](../review/recognition/agreement/q8.csv) | 17 | 8 | 1 → 8 | 0 → 0 |
| [Q5 audiobook speech](../review/recognition/agreement/q5.csv) | 20 | 12 | 2 → 10 | 0 → 0 |
| Q8 edited speech | 33 | 14 | 7 → 10 | 6 → 6 |
| Q5 edited speech | 34 | 24 | 10 → 12 | 3 → 3 |

This added warnings on **20 incorrect results**, including 15 on unedited recordings. The newly flagged results contained 59 word errors. A warning cannot identify the precise error. Eighteen incorrect results in this table still had no warning. No exact result gained a warning. These examples informed the cutoff, and multiple tests reuse the same audio. The first trial with 0.65 for all caption lengths flagged seven more correct Q8 results. Lowering the cutoff on long captions avoided those false alarms at the cost of missing some incorrect results.

The 26 negative controls were unchanged. Both models also returned unchanged results on [120 further recordings on Q8](../review/recognition/agreement/next-q8.csv) and [the same recordings on Q5](../review/recognition/agreement/next-q5.csv) from 35 familiar speakers. Neither model used the extension there. This checks for unrelated changes and gives no independent estimate of how well the cutoff identifies errors.

The comparison checked 370 recording and checkpoint pairs with word timestamps. Transcripts, caption and word times, scores and search counters matched. The CLI, file and PCM interfaces agreed on all 20 modified results. Seven caller-selected settings preserved the old results on the five motivating cases. A vocabulary hint with zero boost retained the new warning.

The standard optimized CLI reproduced the recorded word error totals, warning counts, warning event counts and warned durations on all 370 pairs with word timestamps disabled. The default Zig suite passed 290 tests with three skipped. All 293 passed with Accelerate and Metal enabled. The C smoke test, 100,000 fuzz iterations, 26 Bun tests, CLI integration, 83 extended speech checks and 12 standard interface checks passed.

### Search experiment

We also tested the idea of revisiting a sentence with a single low word score even when its overall score passed the existing threshold. In a diagnostic run on 505 earlier recordings per model, some wider timed and untimed readings agreed with each other on a worse transcript. This included turning “Thirty” into “30” under the shared scorer as well as changing actual words. We kept the automatic search unchanged in that version.

## One uncertain word

Q5 heard “Is she not afraid that I will thwart her in clinicians?” Two wider readings of the same audio agreed on “inclinations.” The revised sentence matches the reference and keeps its original caption interval of 0–3.18 seconds.

The [decoder](../src/decode/Transcriber.zig) now checks a word with a text piece below 0.25 probability even when the sentence mean log probability is at least −0.30. It uses the [existing automatic sentence review](#confirming-uncertain-sentences) with no active vocabulary hints. Both wider readings must agree, the timed score must improve and the edit must cover the weakest word. A substitution can change one letter of a word with at least four letters. Joining two final fragments requires a larger gain and matching letters from both. Numbers written with digits must stay intact. The [replay instructions](../review/recognition/phrases/README.md) give the thresholds, restrictions and model settings.

### Paired results

Each checkpoint processed the same 1,505 original recordings with 26,432 reference words. The error counts use the [original scoring rules](../review/recognition/README.md). Exact matches ignore case, punctuation and apostrophes.

| Tiny English | Word errors | Word error rate | Exact recordings | Extra searches | Recordings improved / worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Q8](../review/recognition/phrases/q8.csv) | 1,883 → 1,881 | 7.124% → 7.116% | 708 → 708 | 81 on 79 recordings | 2 / 0 |
| [Q5](../review/recognition/phrases/q5.csv) | 1,937 → 1,934 | 7.328% → 7.317% | 669 → 670 | 71 on 69 recordings | 2 / 0 |

| Recording | Q8 | Q5 |
| --- | --- | --- |
| `4992-41806-0009` | Bill Harman → Bill Harmon | Bill Harron → Bill Harmon |
| `7176-92135-0008` | Lind me your ear → lend me your ear | Unchanged |
| `4992-23283-0015` | Unchanged | in clinicians → inclinations |

Both checkpoints still heard “light at all” for “lighted hall.” The Q8 reading of “lend me your ear” still writes “10” where the reference uses “ten.” No caption interval changed. All four revisions kept a warning and gained the search disagreement flag.

All changes came from the 272 short recordings used during development. The 120 recordings excluded from the exploratory search cost eight extra searches per checkpoint and returned identical transcripts. With so few changes on familiar voices, the measured reduction gives little evidence about accuracy on new speakers or noisy audio.

On the 480 edited and synthetic controls for each model, word errors stayed at 1,130 on Q8 and 1,220 on Q5. Q8 ran 43 extra searches on 41 controls. Q5 ran 10 on 10. We measured search counts separately from latency. Neither model changed a caption interval or warning count on the controls.

## An empty first reading with a prompt

With the prompt “A reading.”, Tiny English Q8 and Q5 returned no words for `7176-92135-0008`. Raising the silence threshold did not help. A wider search with the prompt heard “Lind me your ear.” The two wider readings without the prompt agreed on “lend me your ear” and the rest of the sentence. The decoder returned the complete timed sentence and flagged the disagreement. The scorer counted “10” for “ten” as one error.

The [prompted replay](../review/recognition/phrases/README.md#prompt-and-tone-controls) is separate from the unprompted scores above. It includes 45 recordings per model. We deliberately included the recording that exposed the problem. The other 44 recordings and four paired commands kept their previous words and timestamps on both checkpoints. The result demonstrates recovery of this one case. How often it helps with other prompts or other speakers remains unknown.

| Tiny English with “A reading.” | Reference words | Errors before | Errors after | Changed recordings |
| --- | ---: | ---: | ---: | ---: |
| [Q8](../review/recognition/phrases/prompt-q8.csv) | 677 | 71 | 57 | 1 of 45 |
| [Q5](../review/recognition/phrases/prompt-q5.csv) | 677 | 77 | 63 | 1 of 45 |

The table excludes the paired commands and non-speech signals. Both checkpoints also kept the spelling “Lind” when that spelling appeared in the prompt in three separate trials. With “A short reading.” both returned “lend.” These trials reuse the same audio.

This check applies to an empty first decode on English-only Whisper with a prompt, automatic deterministic search, timestamps enabled and a recovery budget of at least three beams. The window must be 1.8–15 seconds long, below the caller’s silence threshold and outside short command, rhythmic, joint and expanded searches. Active hints and diarization disable it.

1. A timed three-beam search keeps the prompt. A second three-beam search omits both the prompt and timestamps. If the readings agree including punctuation, ignoring case and whitespace, the decoder can return the first.
2. A disagreement can trigger a third search only for a single letter in a 4–16 letter word. That word must have the lowest token probability in the prompted sentence, below 0.25 with no tie. If the prompt contains its original spelling, the decoder abstains.
3. A timed search without the prompt must then confirm the complete unprompted reading. Capitalization and surrounding punctuation on ordinary words can differ. Tokens containing digits must match, including punctuation. The decoder returns this third reading.

All extra searches reuse the original encoding. Each candidate must finish cleanly, stay below the silence threshold, contain 6–32 words, stay within four words per second and reach a mean text log probability of at least −0.40. Timed readings must reach within 300 ms of the end of the window. The third search must have an explicit closing timestamp. The decoder keeps a low-confidence warning on a recovery.

### Digital loop control

The same prompt produced “I'm...” on Q8 and “thaaaaaa...” on Q5 over a four-second chord at 220, 330 and 440 Hz. Neither model returned words without the prompt. With the waveform check, both rejected all 64,000 samples before decoding, with either the default DC filter or the optional 80 Hz high-pass filter.

[The detector](../src/audio/vad.zig) looks for a period of at most 100 ms repeated for at least one second. The end must repeat exactly. Earlier samples must repeat too or differ only by the decay of a single input filter, within floating-point rounding tolerance. A change of one signed 16-bit step in the opening, middle or end of the test waveform prevented rejection. This rule can miss ordinary music, noise and recordings of tones through a microphone. An intentionally looped short sample can be rejected. Offline callers can bypass this check with `--no-vad`.

### Verification

The unprompted comparison used two optimized builds and 7,940 transcriptions. After adding prompt recovery and the loop detector, we checked the input regions again on both sets of 1,985 inputs and ran the separate prompted comparison. The final CLI, native file and native PCM interfaces agreed on 12 standard cases, all four unprompted revisions and both prompted recoveries. See the [replay instructions and test scripts](../review/recognition/phrases/README.md#replay).

The final default Zig suite passed 297 tests with three skipped. All 300 passed with Accelerate and Metal enabled. Both optimized libraries passed the C99 smoke test. The 100,000-iteration fuzz run, 26 Bun tests, CLI integration, 87 extended speech checks and 121 offline recognition tests also passed.
