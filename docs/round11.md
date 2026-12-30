# Round 11 review

[Implementation results](round11-implementation.md) · [205-row ledger](../review/round11/implementation.csv)

[Search 205 findings](../review/round11/index.html) · [Ranked CSV](../review/round11/findings.csv) · [Reproduce the probes](../review/round11/README.md) · [Round 10 completion](../review/round10/completion/README.md)

**Start with masking and command meaning.** The masking probes left extension digits visible after a phone marker. An isolated “Stock” became “Stop” in three search modes without a warning. The scorer also accepted reversed comparisons as identical. These failures affect what a reader sees, which command an application might act on and whether tests catch a mistake.

The review contains **28 P1, 132 P2 and 45 P3** recommendations. Of these, **163** link to captured output and **42** come from source inspection. A probe shows what happened on a specific input. Some recommendations concern optional policies or diagnostics. Each row names the relevant code and proposes a check. This document records the findings before implementation.

## Suggested order

1. **Check what remains visible after redaction.** [Findings 6–21](../review/round11/index.html#r6) cover telephone extensions, domestic prefixes, dictated digit groups, date cues, verification codes, spoken addresses and URL boundaries. Start with exact expected output on both targeted and combined categories. Repeat those tests across segment and chunk boundaries. [Finding 22](../review/round11/index.html#r22) covers unrecognized masking options accepted by JavaScript preflight. Check local and worker behavior together.
2. **Protect polarity and command count.** [Findings 24–28](../review/round11/index.html#r24) include extra negatives on one voice, lost negatives on another, Stop and Stock substitutions in both directions, and a repeated instruction rescued by full context. Evaluate the same waveform across search settings with separate controls for genuine repetition. Test held-out voices before changing thresholds. In the latest 72 single-word trials, warnings missed three errors and fired on 31 correct results.
3. **Make score changes explainable.** [Findings 1–5](../review/round11/index.html#r1) include reversed comparisons, missing scale marks and a contracted negative. Add distinct positive and negative examples before expanding normalization. Preserve the original tokens in reports so that added equivalences remain auditable. Several [language cases](../review/round11/index.html?area=Language) involve optional equivalences that should be selectable by locale.
4. **Check numerical behavior independently.** [Finding 23](../review/round11/index.html#r23) concerns gradient norm accumulation. The vector path squares values in single precision while the tail uses double precision. Move the same large finite component between them and compare the clipped direction. This was identified in source review.

## Coverage

| Area | Findings | What to check |
| --- | ---: | --- |
| Scoring and language | 73 | Meaningful symbols, number readings, abbreviations, contractions and script-specific equivalence |
| Redaction | 34 | Missed spans, partial matches, excessive masking and interaction between categories |
| Recognition, streaming, Moonshine and speaker labels | 28 | Repetitions, polarity, warning precision, confirmation delay and word timing |
| CLI and bindings | 30 | Option handling, output contracts, stream state, worker behavior and transferred buffers |
| Exports | 10 | Speaker changes, marker continuation, timestamps and record formatting |
| Training | 8 | Gradient clipping, evaluation settings, adapter allocation and checkpoint identity |
| Serving and load tests | 17 | Queue admission, metrics, steady concurrency and result validation |
| Measurement and distribution | 5 | Calibration oracles, return labels and package comparison diagnostics |

## Reading the evidence

The [direct library log](../review/round11/probe.txt) contains 141 scoring comparisons, 98 masking examples run under two category configurations and 13 renderings. The [CLI log](../review/round11/interfaces.jsonl) includes help excerpts and command results. The [binding log](../review/round11/bindings.jsonl) covers local and worker calls including deliberately untyped options.

The [final live checks](../review/round10/completion/edges.jsonl) retained four negatives in three step configurations. They also emitted six occurrences of “Wait” for five spoken words in each configuration, while the [offline control](../review/round10/completion/controls.jsonl) retained all five. The [speaker tests](../review/round10/completion/speakers.jsonl) show why a correct speaker switch and a correct transcript need separate assertions.

These are targeted local CPU tests with synthetic voices and fixtures. Similar spellings can be indistinguishable in audio. A different output may also reflect a deliberate formatting policy. The counts describe review opportunities, including multiple cases that could share one implementation change. Timing is sensitive to host load. Hardware backends, other operating systems and population-level accuracy were outside this review.
