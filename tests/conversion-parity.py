"""Compare GGML/GGUF repacks on one or more mono 16 kHz WAVs.

An optional sibling .txt file supplies a human reference for each WAV.
Without it WER and CER measure drift relative to the source model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('model', type=Path)
parser.add_argument('wav', type=Path, nargs='+')
args = parser.parse_args()


def run(*argv):
    command = [os.environ.get('ASR', 'zig-out/bin/asr'), *argv, '--json']
    return json.loads(subprocess.check_output(command))


def decode(model, wav):
    tr = run('transcribe', '-m', model, '-t', '1', '-f', 'verbose_json', wav)
    segments = [[s['text'], s['start'], s['end']] for s in tr['segments']]
    if not segments or not tr['text'].strip():
        raise ValueError(f'Expected a speech fixture with a transcript for {wav}')
    return tr['text'], tr['duration'], segments


def dimensions(path):
    return {k: v for k, v in run('models', 'info', path).items() if k.startswith('n_') or k == 'params'}


shape = dimensions(args.model)
baseline = [decode(args.model, wav) for wav in args.wav]
failed = False
with TemporaryDirectory() as tmp:
    for kind in ('q8_0', 'f16', 'bf16', 'q5_0', 'q5_1', 'q4_0', 'q4_1', 'f32'):
        first = {}
        for container in ('ggml', 'gguf'):
            path = Path(tmp, 'converted.' + container)
            summary = run('models', 'quantize', args.model, path, '--type', kind)
            info = run('models', 'info', path)
            if summary['matrix_counts'] != info['matrix_counts'] or info['format'] != container:
                raise ValueError(f'Unexpected storage for {path}')
            if dimensions(path) != shape:
                raise ValueError(f'Model shape changed for {path}')
            for i, (wav, (original, duration, original_segments)) in enumerate(zip(args.wav, baseline)):
                text, seconds, segments = decode(path, wav)
                score = run('eval', '--ref', original, '--hyp', text, '--language', 'en')
                label = wav.with_suffix('.txt')
                gold = run('eval', '--ref', label.read_text().strip(), '--hyp', text, '--language', 'en') if label.exists() else None
                identical = first.setdefault(i, (text, segments)) == (text, segments)
                exact = text == original
                normalized = score['wer'] == 0 and score['cer'] == 0
                print(json.dumps(dict(container=container, quantization=kind, fixture=wav.name, exact=exact,
                                      normalized=normalized, segments_match=segments == original_segments,
                                      containers_agree=identical, wer=score['wer'], cer=score['cer'],
                                      reference_wer=gold['wer'] if gold else None, duration=seconds,
                                      segment_sha256=hashlib.sha256(json.dumps(segments).encode()).hexdigest(),
                                      matrix_counts=info['matrix_counts'], text=text)), flush=True)
                failed |= seconds != duration or not identical
                if kind == 'q8_0':
                    failed |= not exact or not normalized or segments != original_segments
            path.unlink()
raise SystemExit(int(failed))
