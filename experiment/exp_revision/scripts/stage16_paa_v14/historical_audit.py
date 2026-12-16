"""Trace frozen WER, receipt protocol, timing and model identity to source artifacts."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib
import itertools
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_revision/outputs/stage16_paa_v14'
HIST = ROOT / 'exp_revision/outputs/stage15_paa_evidence'
SRC = ROOT / 'exp_revision/scripts'
sys.path.insert(0, str(SRC / 'stage9_posthoc'))
score = importlib.import_module('05_score_sroie')
S = score.OUT
from rapidfuzz.distance import Levenshtein

read = score.read
sha = score.sha


def count_weights(folder):
    result = Counter()
    for file in sorted(folder.glob('*.safetensors')):
        with file.open('rb') as f:
            length = struct.unpack('<Q', f.read(8))[0]
            specs = json.loads(f.read(length))
        for key, spec in specs.items():
            if key != '__metadata__':
                result['total'] += math.prod(spec['shape'])
                result[spec['dtype']] += math.prod(spec['shape'])
    assert result['total']
    return dict(result)


def dense_wer():
    align = score.edit.align
    full = score.edit.FULL
    pages = {r['id']:r for r in score.edit.sc.jsonl(ROOT / 'ocr3/p4_results/p4_pages_table.jsonl')}
    assert len(pages) == 120
    all_refs = {}
    truth_paths = {}
    for pid, page in pages.items():
        truth = Path(page['truth']).read_text(encoding='utf-8')
        truth_paths[pid] = truth
        all_refs[pid] = align.norm(score.edit.sc.NUMBER.sub('',truth)).split()
    metric = read(full / 'metrics.json')['groups']['tables']['all_pages']['table']
    models = ('Tiny','Base','M0','M1-Para','M1','M2','M1-2ep','M1-Proj')
    results = []
    for model in models:
        if model in ('Tiny','Base'):
            source = ROOT / 'ocr3/p4_results/p4_outputs_tables.jsonl'
            raw = [r for r in score.edit.sc.jsonl(source)
                   if r['mode']==model and r['prompt_kind']=='free' and r['page_id'] in pages]
            sources = [source]
        else:
            folder = full / model / 'tables'
            completion = read(folder / 'complete.json')
            sources = [folder/'eval.jsonl']
            if completion['reuse_rows']:
                sources.insert(0,Path(completion['reuse_source']))
            raw = [r for source in sources for r in score.edit.sc.jsonl(source) if r['group']=='tables']
        assert len(raw)==len({r['page_id'] for r in raw})==len(pages)
        counts = Counter()
        for row in raw:
            ref = all_refs[row['page_id']]
            hypothesis = align.norm(score.edit.sc.NUMBER.sub('',row['text'])).split()
            counts['ref_words'] += len(ref)
            counts['output_words'] += len(hypothesis)
            counts['word_edits'] += Levenshtein.distance(ref,hypothesis)
            counts['markup_words'] += sum(any(mark in word for mark in ('<','>','|')) for word in hypothesis)
            counts['failure_pages'] += int(row.get('runaway') or row.get('truncated'))
        expected = metric[model]['counts']
        assert counts['word_edits']==expected['word_edits'] and counts['ref_words']==expected['words']
        point = 100*counts['word_edits']/counts['ref_words']
        assert math.isclose(point,100*metric[model]['estimates']['wer']['value'])
        results.append(dict(model=model, **counts, pct=point, sources=[str(s.relative_to(ROOT)) for s in sources]))
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify-weight-bytes', action='store_true')
    args = cli.parse_args()
    first, lock = [read(S/n) for n in ('FIRST_LOCK_RECEIPT.json','FROZEN_PROTOCOL.json')]
    score.verify()
    differing = [key for key in first if first[key]!=lock[key]]
    assert set(differing)=={'timestamp_utc','source_sha256'}
    source_changes = {k:(first['source_sha256'].get(k),v) for k,v in lock['source_sha256'].items()
                      if first['source_sha256'].get(k) != v}
    assert sha(HIST/'work/receipts/sroie_by_page.jsonl') == sha(S/'sroie_by_page.jsonl')
    timing=read(S/'development_timing.json')
    test_timing={}
    for m in ('Tiny','Small'):
        raw=list(score.edit.jl(S/f'predictions_{m}.jsonl'))
        frozen=[r for r in score.edit.jl(S/'sroie_by_page.jsonl') if r['model']==m]
        assert [r['page_id'] for r in raw]==[r['page_id'] for r in frozen]
        full_batches=raw[:344]
        token_lengths=[r['new_tokens'] for r in full_batches]
        test_timing[m]=dict(output_mean_tokens=sum(token_lengths)/len(token_lengths),
                           batch_max_mean_tokens=sum(max(token_lengths[i:i+8]) for i in range(0,344,8))/43,
                           repeats=sum(r['repeat_31gram'] for r in frozen[:344]),
                           truncated=sum(r['truncated'] for r in frozen[:344]),
                           throughput_pages_per_second=read(S/f'performance_{m}.json')['throughput_pages_per_second'])
    model_meta={}
    sources = [
        ('deepseek-ai/DeepSeek-OCR', score.edit.sc.DS, ROOT/'ocr/p4_models/p4_deepseek_verified.json'),
        ('deepseek-ai/DeepSeek-OCR-2', score.edit.sc.DS2, ROOT/'ocr3/p4_results/p4_deepseek2_provenance.json'),
        ('Qwen/Qwen2.5-VL-7B-Instruct', score.edit.sc.QWEN, ROOT/'ocr3/p4_results/p4_qwen_provenance.json')]
    for model, folder, provenance in sources:
        metadata=read(provenance)
        files=metadata.get('records',metadata.get('files'))
        key=next(f for f in files if (f.get('file') or f.get('Path','')).endswith('.safetensors'))
        model_meta[model]=dict(weights=count_weights(folder), provenance=str(provenance.relative_to(ROOT)),
                               revision=metadata.get('revision') or metadata.get('modelscope_weight_revision') or key['Revision'],
                               hf_revision=metadata.get('hf_revision'),
                               weight_shards={f.get('file') or f['Path']:f.get('sha256') or f['Sha256']
                                              for f in files if (f.get('file') or f.get('Path','')).endswith('.safetensors')})
        if args.verify_weight_bytes:
            expected = model_meta[model]['weight_shards']
            actual = {p.name:sha(p) for p in sorted(folder.glob('*.safetensors'))}
            assert actual == expected, model
            model_meta[model]['weight_bytes_verified'] = True
            print('Verified all weight shards for', model, flush=True)
    dense=dense_wer()
    bindings=read(HIST/'v12_bindings.json')['inputs_sha256']
    missing = []
    for name, h in bindings.items():
        path=HIST.parent/name
        if not path.is_file() or sha(path)!=h:
            missing.append(name)
    assert not missing, missing
    out=dict(locks=dict(fields_changed=differing, first=first['timestamp_utc'], expanded=lock['timestamp_utc'],
                        source_changes=source_changes, source_verified=True,
                        frozen_score_sha256=sha(S/'sroie_by_page.jsonl')),
             dense=dense,timing=timing,test_decode_length=test_timing,models=model_meta,
             v12_bound_inputs_verified=len(bindings))
    (OUT/'historical_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    data=[]
    for row in dense:
        data.append(dict(row, sources=';'.join(row['sources'])))
    with (OUT/'dense_wer_counts.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print('Replayed dense-table nonnumeric WER and verified frozen sources.')


if __name__ == '__main__':
    main()
