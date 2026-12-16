#!/usr/bin/env python3
"""Blind SROIE inference with equal batch structure, all-page logging and timing."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

score = import_module('05_score_sroie')
OUT = score.OUT
sys.path.append(str(score.edit.P4 / 'exp_method_probe/scripts/probe_b'))
from model import attach, merge

sc = score.edit.sc
sc.OUT = OUT
os.environ['HF_MODULES_CACHE'] = str(OUT / 'hf_modules')
ocr = import_module('21_run_ocr')


class Runner(ocr.Runner):
    def infer_options(self, mode, anti):
        return dict(super().infer_options(mode, anti), output_path=str(OUT / 'scratch'))

    def _ds(self, pages, mode, anti, kwargs, official, replay):
        torch.cuda.synchronize()
        start = perf_counter()
        result = super()._ds(pages, mode, anti, kwargs, official, replay)
        torch.cuda.synchronize()
        self.inference_seconds = perf_counter() - start
        return result


def pages(split, manifest, truth):
    return [dict(id=page['id'], index=i, kind='sroie_' + split, truth=truth,
                 image=str(score.ROOT / split / 'img' / (page['id'] + '.jpg')))
            for i, page in enumerate(manifest)]


def load_adapter(runner, adapter):
    weights = torch.load(adapter, map_location='cpu', weights_only=True)
    lora = weights.get('adapter', weights)
    modules = attach(runner.model)
    assert len(modules) == 48 and modules.keys() == lora.keys()
    assert not weights.get('projector_delta')
    with torch.no_grad():
        for name, module in modules.items():
            module.a.copy_(lora[name]['a'])
            module.b.copy_(lora[name]['b'])
        merge(runner.model, modules)
    runner.model.eval()


def save_records(path, rows):
    temporary = path.with_suffix('.part')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)
    reloaded = list(sc.jsonl(path))
    assert reloaded == rows


def run(model):
    protocol = score.verify()
    gpu = ocr.require_free(f'sroie_{model}')
    mode = 'Small' if model == 'Small' else 'Tiny'
    checkpoint = OUT / 'checkpoint_verification.json'
    if checkpoint.exists():
        assert score.read(checkpoint) == protocol['checkpoint_sha256']
    else:
        hashes = {name: score.sha(sc.DS / name) for name in protocol['checkpoint_sha256']}
        assert hashes == protocol['checkpoint_sha256']
        score.write(checkpoint, hashes)
    runner = Runner('deepseek')
    if model in score.ADAPTERS:
        weights = score.ADAPTERS[model]
        assert score.sha(weights) == protocol['weights_sha256'][model]
        load_adapter(runner, weights)
    no_reference = OUT / 'inference_placeholder.txt'
    no_reference.touch()
    dev = score.read(OUT / 'development_mapping.json')['detail'][:score.BATCH_SIZE]
    dev_pages = pages('train', dev, str(no_reference))
    for page in dev_pages:
        page['truth'] = str(OUT / f"development_reference_{page['id']}.txt")
        boxes = score.page_lines((score.ROOT / f"train/box/{page['id']}.txt").read_bytes())
        Path(page['truth']).write_text('\n'.join(b['text'] for b in boxes), encoding='utf-8')
    serial = [runner.run([page], mode, False, 1.0, official=True)[0] for page in dev_pages[:5]]
    warmup = runner.run(dev_pages, mode, False, 1.0, replay=True)
    for row in serial + warmup:
        ocr.assert_saved(row, mode)
        assert row['official_text'].strip() == row['text'].strip()
    save_records(OUT / f'preflight_{model}.jsonl', serial + warmup)
    exact = sum(a['text'] == b['text'] for a, b in zip(serial, warmup))
    print(f'{model} development preflight passed, five official passes and eight batch replay checks; {exact}/5 serial-to-batch text matches', flush=True)

    test = score.read(OUT / 'test_manifest.json')
    test_pages = pages('test', test, str(no_reference))
    folder = OUT / f'raw_{model}'
    folder.mkdir(exist_ok=True)
    timing = []
    for i in range(0, len(test_pages), score.BATCH_SIZE):
        sample = test_pages[i:i + score.BATCH_SIZE]
        path = folder / f'{i:04d}.jsonl'
        receipt = folder / f'{i:04d}.json'
        if path.exists() and receipt.exists():
            stats = score.read(receipt)
            assert stats['hardware_uuid'] == gpu['uuid'] and stats['pages'] == len(sample)
        else:
            assert shutil.disk_usage(OUT).free >= 4 * 2**30
            for page, manifest in zip(sample, test[i:]):
                assert score.sha(Path(page['image'])) == manifest['image_sha256']
            torch.cuda.reset_peak_memory_stats()
            rows = runner.run(sample, mode, False, 1.0)
            torch.cuda.synchronize()
            stats = dict(pages=len(sample), elapsed_seconds=runner.inference_seconds,
                         peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                         hardware_uuid=gpu['uuid'])
            for row in rows:
                ocr.assert_saved(row, mode)
                # Reference-dependent length and page-failure fields are computed after inference.
                for key in ('truth_tokens', 'length_over2x', 'runaway'):
                    del row[key]
                row['sroie_model'] = model
            save_records(path, rows)
            score.write(receipt, stats)
        timing.append(stats)
        print(f'{model} {i + len(sample)}/{len(test_pages)} pages, {stats["elapsed_seconds"]:.2f}s/batch', flush=True)
    rows = [row for path in sorted(folder.glob('*.jsonl')) for row in sc.jsonl(path)]
    assert [r['page_id'] for r in rows] == [p['id'] for p in test]
    save_records(OUT / f'predictions_{model}.jsonl', rows)
    full = [r for r in timing if r['pages'] == score.BATCH_SIZE]
    seconds = [r['elapsed_seconds'] for r in full]
    score.write(OUT / f'performance_{model}.json', dict(
        gpu=gpu, batch_size=score.BATCH_SIZE, full_batches=len(full),
        final_partial_batch=len(test) % score.BATCH_SIZE,
        median_latency_seconds=float(np.median(seconds)), p95_latency_seconds=float(np.percentile(seconds, 95)),
        mean_amortized_seconds_per_page=float(np.mean(seconds) / score.BATCH_SIZE),
        throughput_pages_per_second=score.BATCH_SIZE * len(full) / sum(seconds),
        peak_cuda_allocated_bytes=max(r['peak_cuda_allocated_bytes'] for r in timing),
        peak_cuda_reserved_bytes=max(r['peak_cuda_reserved_bytes'] for r in timing), batches=timing,
    ))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=score.MODELS)
    run(parser.parse_args().model)
