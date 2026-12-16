"""Score fresh predictions and matched historical comparators with frozen rules."""
import argparse
from collections import Counter
import csv
import importlib
import os
from pathlib import Path
import statistics
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_revision/outputs/stage16_paa_v14'
FULL = ROOT / 'exp_method_probe/outputs/probe_b_full'
PROBE = FULL.with_name('probe_b')
EVIDENCE = OUT.with_name('stage15_paa_evidence')
OLD_SEED = 20261206
SEEDS = (OLD_SEED, 20261207, 20261208)
RECIPES = ('M0', 'M1-Para', 'M1', 'M1-Linear')
CONTRASTS = (('M0', 'M1-Para'), ('M1', 'M1-Linear'),
             ('M1-Para', 'M1-Linear'), ('M0', 'M1-Linear'))
sys.path.insert(0, str(ROOT / 'exp_method_probe/scripts/probe_b_full'))
import common

os.environ['MPLCONFIGDIR'] = str(OUT / 'matplotlib')
score = importlib.import_module('40_metrics')
evaluator = importlib.import_module('30_evaluate')
spec = importlib.util.spec_from_file_location(
    'numeric_edit', ROOT / 'exp_revision/scripts/stage9_posthoc/02_fullpage_numeric_edit.py')
edit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edit)

RATES = {
    **{m: score.METRICS[m] for m in ('substitution', 'deletion', 'error', 'failure', 'cer', 'wer')},
    'sequence_substitution': ('sequence_substitution', 'reference_numbers'),
    'sequence_deletion': ('sequence_deletion', 'reference_numbers'),
    'sequence_insertion': ('sequence_insertion', 'reference_numbers'),
    'numeric_edit': ('sequence_edits', 'reference_numbers'),
}


def archived(model, seed):
    if seed == OLD_SEED and model in ('M0', 'M1', 'M1-Para'):
        return PROBE / model if model != 'M1-Para' else FULL / model
    return None


def fresh(model, seed):
    return OUT / 'runs' / str(seed) / model


def score_page(page, raw, truth, group):
    row = score.align.analyze(page, raw)
    nums = [n for n in row['numbers'] if group not in ('permuted', 'scan')
            or page['numbers'][n['index']]['permutable']]
    counts = Counter(n['status'] for n in nums)
    sub = counts['format_substitution'] + counts['other_substitution']
    assert counts['correct'] + sub + counts['deletion'] == len(nums)
    reference = score.align.norm(common.NUMBER.sub('', truth))
    prediction = score.align.norm(common.NUMBER.sub('', raw['text']))
    seq = edit.sequence_edits(truth, raw['text'])
    numbers = [(n['index'], n['truth'], n['status']) for n in nums]
    return dict(page_id=page['id'], source=page['index'], kind=page['kind'],
                truth=len(nums), correct=counts['correct'], substitution=sub,
                deletion=counts['deletion'], error=sub+counts['deletion'], pages=1,
                chars=len(reference), words=len(reference.split()),
                char_edits=Levenshtein.distance(reference, prediction),
                word_edits=Levenshtein.distance(reference.split(), prediction.split()),
                failure=int(raw['runaway'] or raw['truncated']),
                repetitions=int(raw['repeat_31gram']), truncations=int(raw['truncated']),
                generated=raw['new_tokens'], unmatched=row['n_inserted_numbers'],
                reference_numbers=seq['truth_numbers'], sequence_substitution=seq['substitutions'],
                sequence_deletion=seq['deletions'], sequence_insertion=seq['insertions'],
                sequence_edits=seq['edit_errors'], numbers=numbers)


def score_model(model, seed, cohorts):
    history = archived(model, seed)
    folder = history or fresh(model, seed)
    receipt = common.read(folder / 'complete.json')
    adapter_sha256 = common.sha(folder / 'adapter.pt')
    assert receipt['adapter_sha256'] == adapter_sha256
    out = OUT / 'scored' / str(seed) / model
    out.mkdir(parents=True, exist_ok=True)
    for group, pages in cohorts.items():
        cache = out / (group+'.json')
        where = FULL/model/group if history else folder/'fresh'/group
        status = where/'complete.json'
        if not status.is_file():
            continue
        complete = common.read(status)
        assert complete['visual_positions'] == 73 and complete['adapter_sha256'] == adapter_sha256
        if not history:
            preflight = common.read(where/'preflight.json')
            assert preflight['adapter_sha256'] == adapter_sha256
            assert preflight['gpu']['uuid'] == complete['gpu']['uuid']
            assert preflight['official_pages'] == preflight['batch_pages'] == 5
            assert complete['new_pages'] == len(pages) and complete['reuse_rows'] == 0
        sources = [where/'eval.jsonl']
        if complete['reuse_rows']:
            assert history
            sources.insert(0, Path(complete['reuse_source']))
        sources = [p for p in sources if p.is_file()]
        inputs = {str(p.relative_to(ROOT)): common.sha(p) for p in sources}
        inputs[str(status.relative_to(ROOT))] = common.sha(status)
        for dependency in (__file__, score.__file__, score.align.__file__, edit.__file__, evaluator.__file__):
            inputs[str(Path(dependency).relative_to(ROOT))] = common.sha(dependency)
        if cache.is_file() and common.read(cache)['inputs'] == inputs:
            continue
        raws = [r for source in sources for r in common.jsonl(source) if r['group']==group]
        by_id = {r['page_id']:r for r in raws}
        assert len(by_id)==len(raws)==len(pages)==complete['pages']
        assert by_id.keys() == {p['id'] for p in pages}
        records = []
        timed_batches = []
        for index, page in enumerate(pages):
            raw = by_id[page['id']]
            evaluator.ocr.assert_saved(raw, 'Tiny')
            assert raw['runaway'] == (raw['repeat_31gram'] or raw['length_over2x'])
            assert raw['prompt_kind'] == 'free' and raw['repetition_penalty'] == 1.0
            assert raw['kind'] == page['kind'] and raw['index'] == page['index']
            if not history:
                assert raw['page_id'] == raws[index]['page_id']
                assert str(raw['gpu']) == str(complete['gpu']['index'])
                assert raw['batch_size'] == min(8, len(pages) - index // 8 * 8)
                if index % 8 == 0:
                    timed_batches.append(raw['batch_seconds'])
                else:
                    assert raw['batch_seconds'] == timed_batches[-1]
            records.append(score_page(page, raw, Path(page['truth']).read_text(), group))
        common.write(cache.relative_to(OUT), dict(inputs=inputs, adapter_sha256=adapter_sha256,
                                                 evaluation=complete, records=records,
                                                 formal_batch_seconds=sum(timed_batches) if timed_batches else None))
        print('scored', seed, model, group, len(pages), flush=True)


def secondary_pairs(records):
    rows = {r['kind']:r for r in records}
    assert len(rows) == 2 and len(records) == 2
    original = next(r for kind,r in rows.items() if 'original' in kind)
    changed = next(r for kind,r in rows.items() if 'original' not in kind)
    assert original['source'] == changed['source']
    assert [n[0] for n in original['numbers']] == [n[0] for n in changed['numbers']]
    pairs = [(a,b) for a,b in zip(original['numbers'], changed['numbers']) if a[1]!=b[1]]
    return len(pairs), sum(a[2] == b[2] == 'correct' for a,b in pairs)


def scope_vectors(records):
    by_source = {}
    for row in records:
        by_source.setdefault(row['source'], []).append(row)
    sources = sorted(by_source)
    w = score.weights(len(sources), seed=20261210)
    kinds = sorted({r['kind'] for r in records})
    rates = {}
    totals = {}
    for kind in kinds:
        for metric, (numer, denom) in RATES.items():
            per_source = [[sum(r[k] for r in by_source[p] if r['kind']==kind) for k in (numer,denom)]
                          for p in sources]
            counts = w @ np.asarray(per_source)
            keys = kind, metric
            rates[keys] = score.divide(counts[:,0], counts[:,1])
            totals[keys] = tuple(int(a) for a in counts[0])
    if len(kinds) == 2:
        counts = w @ np.asarray([secondary_pairs(by_source[p]) for p in sources])
        keys = 'both_versions', 'both_correct'
        rates[keys] = score.divide(counts[:,1], counts[:,0])
        totals[keys] = tuple(int(a) for a in counts[0, ::-1])
        original = next(kind for kind in kinds if 'original' in kind)
        changed = next(kind for kind in kinds if kind != original)
        for metric in RATES:
            rates['gap', metric] = rates[changed, metric]-rates[original, metric]
    return sources, rates, totals


def load_runs(archives_only):
    scores = {}
    for seed in SEEDS:
        for model in RECIPES:
            if archives_only and not archived(model, seed):
                continue
            root = OUT / 'scored' / str(seed) / model
            for path in sorted(root.glob('*.json')):
                scores[seed, model, path.stem] = common.read(path)['records']
    return scores


def verify_historical(scores):
    paired = common.read(EVIDENCE/'states.json')
    sequence = common.read(EVIDENCE/'edits.json')
    for model in ('M0', 'M1-Para', 'M1'):
        for cohort, condition in (('validation', 'Random'), ('permuted', 'Permuted')):
            records = scores[OLD_SEED, model, cohort]
            _, _, totals = scope_vectors(records)
            ref = paired[condition+'_all']
            assert totals['both_versions','both_correct'] == (ref['models'][model]['ABCD'][3], ref['N'])
        permuted = [r for r in scores[OLD_SEED,model,'permuted'] if 'original' not in r['kind']]
        fields = ('reference_numbers','sequence_substitution','sequence_deletion','sequence_insertion',
                  'sequence_edits','unmatched')
        assert [sum(r[field] for r in permuted) for field in fields] == sequence[model]['N_S_D_I_E_unmatched']


def export(scores, groups):
    data = []
    result = []
    vectors = {}
    for (seed,model,cohort), rows in scores.items():
        sources, rates, totals = scope_vectors(rows)
        vectors[seed,model,cohort] = sources, rates
        data.extend(dict(seed=seed, model=model, cohort=cohort, condition=k, metric=m,
                         numerator=totals.get((k,m),(None,None))[0],
                         denominator=totals.get((k,m),(None,None))[1], **score.interval(samples))
                    for (k,m),samples in rates.items())
    for seed in SEEDS:
        for cohort in groups:
            for a,b in CONTRASTS:
                if (seed,a,cohort) not in vectors or (seed,b,cohort) not in vectors:
                    continue
                rows = scores[seed,a,cohort], scores[seed,b,cohort]
                signatures = [sorted((r['page_id'],r['source'],r['kind'],
                                      tuple(x[:2] for x in r['numbers'])) for r in group) for group in rows]
                assert signatures[0]==signatures[1]
                bad = {r['source'] for group in rows for r in group if r['failure']}
                for scope in ('all_pages','common_success'):
                    if scope=='all_pages':
                        (ia, va), (ib, vb) = vectors[seed,a,cohort], vectors[seed,b,cohort]
                    else:
                        selected = [[r for r in group if r['source'] not in bad] for group in rows]
                        if not selected[0]:
                            continue
                        (ia, va, _), (ib, vb, _) = map(scope_vectors, selected)
                    assert ia==ib and va.keys()==vb.keys()
                    result.extend(dict(seed=seed, baseline=a, candidate=b, cohort=cohort, scope=scope,
                                       source_pages=len(ia), condition=k, metric=m,
                                       **score.interval(vb[k,m]-va[k,m])) for k,m in va)
    summaries = {}
    for row in result:
        if row['scope']=='all_pages' and row['value'] is not None:
            key = tuple(row[k] for k in ('baseline','candidate','cohort','condition','metric'))
            summaries.setdefault(key, []).append((row['seed'],row['value']))
    stable = [dict(zip(('baseline','candidate','cohort','condition','metric'),k),
                   n=len(v), seed_estimates=dict(v), mean=statistics.mean(x[1] for x in v),
                   sd=statistics.stdev(x[1] for x in v) if len(v)>1 else None,
                   low_seed=min(v,key=lambda x:x[1]), high_seed=max(v,key=lambda x:x[1]),
                   sign_agreement=len({np.sign(x[1]) for x in v})==1) for k,v in summaries.items()]
    for key, rows in [('seed_rates',data),('seed_contrasts',result)]:
        if rows:
            with (OUT/(key+'.csv')).open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    common.write('seed_results.json', dict(bootstrap=5000, seed=20261210,
                                            rates=data, contrasts=result, across_seeds=stable))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archives-only', action='store_true')
    args = parser.parse_args()
    common.sc.OUT = OUT
    groups = common.cohort()
    for seed in SEEDS:
        for recipe in RECIPES:
            if archived(recipe,seed) or (not args.archives_only and (fresh(recipe,seed)/'complete.json').is_file()):
                score_model(recipe,seed,groups)
    scores = load_runs(args.archives_only)
    verify_historical(scores)
    export(scores, groups)


if __name__ == '__main__':
    main()
