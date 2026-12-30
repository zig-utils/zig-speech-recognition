# Adapters

LoRA adapters for `--lora` on `transcribe`, `stream`, `eval` and `serve`.
An adapter only fits the base model it was trained on.

## `ceb-small-fleurs.safetensors`

Cebuano (Bisaya) adapter for Whisper `small` (`-m small`, `ggml-small.bin`).

```bash
asr transcribe -m small -l ceb --lora adapters/ceb-small-fleurs.safetensors clip.wav
```

| | |
| --- | --- |
| Base model | `small` (`ggml-small.bin`, f16, SHA-256 `1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b`) |
| Target | `decoder.blocks.11.cross_attn.out`, rank 8, alpha 16 |
| Training data | FLEURS `ceb_ph` train split, 3,243 clips of 30 s or less |
| Training | `asr train -m small -l ceb --epochs 1 -t 8`, 2026-12-29 |
| Size | 49 KB, SHA-256 `70308c1f10ca9f944db00295cefcecfd8db8b954afb2ce69f1b6eec3939627c7` |

On the first 100 FLEURS `ceb_ph` test clips with `-l ceb`, WER drops from
50.31% to 38.26% and CER from 14.74% to 11.70%. Insertions rise from 106
to 144, mostly words split in two. See
[docs/philippine-languages.md](../docs/philippine-languages.md) for the
recipe and full results.

## `fil-small-fleurs.safetensors`

Filipino and Tagalog adapter for Whisper `small` (`-m small`, `ggml-small.bin`).

```bash
asr transcribe -m small -l fil --lora adapters/fil-small-fleurs.safetensors clip.wav
```

| | |
| --- | --- |
| Base model | `small` (`ggml-small.bin`, f16, SHA-256 `1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b`) |
| Target | `decoder.blocks.11.cross_attn.out`, rank 8, alpha 16 |
| Training data | FLEURS `fil_ph` train split, 1,871 clips of 30 s or less |
| Training | `asr train -m small -l fil --epochs 1 -t 4`, 2026-12-30, 49 minutes, 486 MB peak |
| Size | 49 KB, SHA-256 `3fc0ded446004950b66eeeb2b6dd5499048757c462e74b8e9d2ae08597ec755c` |

On the first 100 FLEURS `fil_ph` test clips with `-l fil`, WER drops from
27.41% to 24.15% and CER from 8.70% to 7.77%, with fewer substitutions,
insertions and deletions alike (589/130/79 to 517/116/70).

## Attribution

Both adapters are trained on FLEURS by Google (Conneau et al., 2022, "FLEURS: Few-shot
Learning Evaluation of Universal Representations of Speech"), distributed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) at
<https://huggingface.co/datasets/google/fleurs>. The adapters are derived
works and are shared under the same license. The base Whisper weights are
OpenAI's, released under the MIT license.
