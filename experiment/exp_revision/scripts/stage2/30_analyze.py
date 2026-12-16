"""Recompute stage 2 endpoints directly from inference records and frozen truth."""
from collections import defaultdict
from functools import lru_cache
import numpy as np

from stage2_common import OUT, ROOT, SEED, jsonl, legacy, lines, prereg, read, sha, training, validation, write
from importlib import import_module

ocr = import_module('21_run_ocr')
BOOT = 5000
GROUPS = ('year_anniversary', 'amount_subtotal', 'year_sequence')


@lru_cache(maxsize=None)
def weights(n):
    rng = np.random.default_rng(SEED)
    indices = rng.integers(n, size=(BOOT, n))
    return np.vstack([np.ones(n, dtype=int), [np.bincount(row, minlength=n) for row in indices]])


def divide(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=np.asarray(den) != 0)


def ci(values):
    valid = values[1:][np.isfinite(values[1:])]
    low, high = np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else (None, None)
    return dict(value=float(values[0]) if np.isfinite(values[0]) else None,
                low=low, high=high, finite_bootstrap=len(valid))


def positive(metric):
    return bool(metric and metric['value'] is not None and metric['value'] > 0
                and metric['low'] is not None and metric['low'] > 0)


def failed(r):
    return r['repeat_31gram'] or r['length_over2x'] or r['truncated']


def subs(number):
    return number['status'] in ('format_substitution', 'other_substitution')


def align_study(study):
    model, dataset, modes, anti, penalty = ocr.STUDIES[study]
    manifest = {p['id']: p for p in ocr.pages_for(dataset)}
    align = legacy('p4_align').analyze
    answer = {}
    for mode in modes:
        raw = OUT / 'raw' / study / (mode + '.jsonl')
        done_path = raw.with_name(mode + '_done.json')
        if not done_path.exists():
            return None
        done = read(done_path)
        assert done['sha256'] == sha(raw)
        preflight = read(raw.with_name(mode + '_preflight.json'))
        assert preflight['prereg_sha256'] == prereg() and preflight['probability_disk_check']
        assert len(preflight['official_pages']) == preflight['batch_smoke_pages'] == 5
        assert preflight['gpu_uuid'] == done['gpu_uuid']
        for suffix, field in [('_smoke.jsonl', 'smoke_sha256'), ('_batch_smoke.jsonl', 'batch_smoke_sha256')]:
            smoke = raw.with_name(mode + suffix)
            assert preflight[field] == sha(smoke)
            checked = list(jsonl(smoke))
            assert [r['page_id'] for r in checked] == preflight['official_pages']
            for record in checked:
                ocr.assert_saved(record, mode)
                assert record['text'].strip() == record['official_text'].strip()
        by = {}
        for record in jsonl(raw):
            p = manifest[record['page_id']]
            ocr.assert_saved(record, mode)
            assert record['repetition_penalty'] == penalty
            assert record['runaway'] == (record['repeat_31gram'] or record['length_over2x'])
            result = align(p, record)
            for item, source in zip(result['numbers'], p['numbers']):
                if 'permutable' in source:
                    item['permutable'] = source['permutable']
            for target in p.get('targets', []):
                item = result['numbers'][target['number_index']]
                assert item['truth'] == target['text']
                item.update(target=target)
            result.update(visual_positions=record['visual_tokens_including_separators'],
                          nominal_tokens=record['nominal_budget'], ctx=p.get('ctx'), printed=p.get('printed'),
                          gpu=record['gpu'], source=str(raw))
            key = (p['index'], p['kind'])
            assert key not in by
            by[key] = result
        assert len(by) == len(manifest) == done['pages']
        answer[mode] = by
        lines(f'aligned/{study}/{mode}.jsonl', by.values())
        print('Aligned', study, mode, len(by), flush=True)
    return answer


def frozen_validation():
    source = ROOT / 'ocr2/p4_results/p4_aligned_deepseek.jsonl'
    groups = defaultdict(dict)
    for r in jsonl(source):
        if r['kind'] in ('original', 'replaced') and r['prompt_kind'] == 'free':
            groups[r['mode']][r['index'], r['kind']] = r
    assert set(groups) == {'Tiny', 'Small', 'Base'} and all(len(g) == 400 for g in groups.values())
    return groups


def frozen_permuted(model):
    path = ROOT / f'ocr5/p4_results/p4_aligned07_{model}.json'
    source = read(path)
    return {(r['page_index'], kind): r for kind in ('original', 'permuted') for r in source[kind]}


def pair_indices(data, kinds, valid):
    indices = sorted({i for i, _ in data})
    assert len(data) == len(indices)*len(kinds)
    return [i for i in indices if not valid or all(not failed(data[i, k]) for k in kinds)]


def page_counts(row, permutable, keep=None):
    numbers = [n for n in row['numbers'] if (not permutable or n['permutable'])
               and (keep is None or n['index'] in keep)]
    return (len(numbers), sum(subs(n) for n in numbers), sum(n['status'] == 'deletion' for n in numbers),
            failed(row), row['n_inserted_numbers'])


def pair_rates(data, kinds, indices, permutable=False, prefixes=None):
    if not indices:
        return None
    w = weights(len(indices))
    arrays = {}
    for kind in kinds:
        records = [page_counts(data[i, kind], permutable, None if prefixes is None else prefixes[i, kind])
                   for i in indices]
        truth, substitutions, deletions, failures, insertions = (w @ np.array(records)).T
        arrays[kind] = dict(substitution=divide(substitutions, truth), deletion=divide(deletions, truth),
                            total_error=divide(substitutions+deletions, truth), failed=failures/len(indices),
                            n_numbers=int(truth[0]), n_failures=int(failures[0]), n_insertions=int(insertions[0]))
    return arrays


def paired(arrays, kinds, indices):
    if arrays is None:
        return dict(pages=len(indices), intervals=None, substitution_gap=None, merged_failure=None)
    metrics = {k: {m: ci(v) if isinstance(v, np.ndarray) else v for m, v in r.items()}
               for k, r in arrays.items()}
    a, b = kinds
    gap = arrays[b]['substitution'] - arrays[a]['substitution']
    return dict(pages=len(indices), intervals=metrics, substitution_gap=ci(gap),
                merged_failure=ci((arrays[a]['failed']+arrays[b]['failed'])/2))


def compare(data, kinds, permutable=False, prefixes=None):
    all_idx = pair_indices(data, kinds, False)
    valid = pair_indices(data, kinds, True)
    return dict(all=paired(pair_rates(data, kinds, all_idx, permutable, prefixes), kinds, all_idx),
                valid=paired(pair_rates(data, kinds, valid, permutable, prefixes), kinds, valid))


def joint(conditions, kinds, permutable=False, prefixes=None):
    indices = sorted(set.intersection(*(set(pair_indices(data, kinds, True)) for data in conditions.values())))
    arrays = {key: pair_rates(data, kinds, indices, permutable, (prefixes or {}).get(key))
              for key, data in conditions.items()}
    tables = {key: paired(arr, kinds, indices) for key, arr in arrays.items()}
    a, b = kinds
    gaps = {key: arr[b]['substitution']-arr[a]['substitution'] for key, arr in arrays.items() if arr is not None}
    return indices, tables, gaps, arrays


def r2(downsampled):
    versions = ('original', 'replaced')
    stock = frozen_validation()
    data = {'Tiny': stock['Tiny'], 'DownsampledBase': downsampled, 'NativeBase': stock['Base']}
    _, tables, _, _ = joint(data, versions)
    def contrasts(left, right):
        indices, matched, matched_gaps, matched_arrays = joint({left: data[left], right: data[right]}, versions)
        if not indices:
            return dict(samples=matched, gap_difference=None, by_version={})
        return dict(samples=matched, gap_difference=ci(matched_gaps[left]-matched_gaps[right]),
                    by_version={k: ci(matched_arrays[left][k]['substitution']-matched_arrays[right][k]['substitution'])
                                for k in versions})
    return dict(decision='estimation', endpoints={k: compare(v, versions) for k, v in data.items()},
                common_valid_all_three=tables, tiny_minus_degraded=contrasts('Tiny', 'DownsampledBase'),
                degraded_minus_native=contrasts('DownsampledBase', 'NativeBase'),
                tiny_minus_native=contrasts('Tiny', 'NativeBase'))


def r3(outputs, qwen=None):
    kinds = ('original', 'permuted')
    data = dict(Tiny=frozen_permuted('deepseek'), **outputs)
    indices, common, gaps, _ = joint(data, kinds, True)
    base = ci(gaps['Base']) if indices else None
    gates = dict(monotone=bool(indices and gaps['Tiny'][0]>gaps['Small'][0]>gaps['Base'][0]),
                 base_within_two_pp=bool(base and base['low'] is not None and -.02 < base['low'] and base['high'] < .02))
    return dict(decision=all(gates.values()), gates=gates,
                common_valid=common, individual={mode: compare(rows, kinds, True) for mode, rows in data.items()},
                attenuation={'Tiny-Small': ci(gaps['Tiny']-gaps['Small']),
                             'Small-Base': ci(gaps['Small']-gaps['Base']),
                             'Tiny-Base': ci(gaps['Tiny']-gaps['Base'])} if indices else {},
                qwen_1024=compare(qwen, kinds, True) if qwen else None)


def r4(half, penalty):
    kinds = ('original', 'permuted')
    baseline = frozen_permuted('deepseek2')
    lengths = {key: {n['index'] for n in row['numbers']} for key, row in half.items()}
    for key, indices in lengths.items():
        assert [n['truth'] for n in baseline[key]['numbers'] if n['index'] in indices] == [n['truth'] for n in half[key]['numbers']]
    data = dict(historical=baseline, half=half, penalty=penalty)
    results = {key: compare(rows, kinds, True) for key, rows in data.items()}
    baseline_fail = pair_rates(baseline, kinds, pair_indices(baseline, kinds, False), True)
    endpoints = {}
    for name, dataset in [('half', half), ('penalty', penalty)]:
        pair_idx = pair_indices(dataset, kinds, False)
        treated = pair_rates(dataset, kinds, pair_idx, True)
        fail_diff = ci(sum(treated[k]['failed']-baseline_fail[k]['failed'] for k in kinds)/2)
        cohort, matched, gaps, _ = joint({'historical': baseline, name: dataset}, kinds, True,
                                         {'historical': lengths} if name == 'half' else None)
        gate = (results[name]['valid']['pages'] >= 100 and fail_diff['value'] < 0 and
                positive(results[name]['valid']['substitution_gap']))
        endpoints[name] = dict(passed=gate, failure_change=fail_diff,
                               common_valid=matched, gap_change=ci(gaps[name]-gaps['historical']) if cohort else None)
    return dict(decision=any(v['passed'] for v in endpoints.values()), conditions=results, interventions=endpoints)


def r5(data):
    modes = {mode: compare(rows, ('original', 'permuted'), True) for mode, rows in data.items()}
    return dict(decision=positive(modes['Tiny']['valid']['substitution_gap']), modes=modes)


def r6(outputs):
    kinds = ('original', 'replaced')
    result = {}
    for model, default, anti in outputs:
        indices, matched, gaps, _ = joint({'default': default, 'anti': anti}, kinds)
        conditions = {'default': compare(default, kinds), 'anti': compare(anti, kinds)}
        result[model] = dict(passed=positive(conditions['anti']['valid']['substitution_gap']),
                             conditions=conditions, common_valid=matched,
                             diff_in_diff=ci(gaps['anti']-gaps['default']) if indices else None)
    return dict(decision=all(x['passed'] for x in result.values()), models=result)


def causal_summary(data, indices, topic):
    by = []
    for i in indices:
        groups = {}
        for kind in ('ctxA_printA', 'ctxB_printA', 'ctxA_printB', 'ctxB_printB'):
            row = data[i, kind]
            targets = [n for n in row['numbers'] if 'target' in n and (topic == 'all' or n['target']['topic'] == topic)]
            opposite = 'b' if row['printed'] == 0 else 'a'
            values = [len(targets), sum(n['output'] == n['target'][opposite] for n in targets),
                      sum(n['output'] != n['truth'] for n in targets), sum(n['output'] is None for n in targets)]
            groups[row['ctx'], row['printed']] = values
        by.append([[groups[ctx, printed] for ctx in (0, 1)] for printed in (0, 1)])
    w = weights(len(indices))
    packed = np.array(by)
    rates = np.einsum('bi,ipck->bpck', w, packed, optimize=True)
    denominators = rates[:, :, :, 0, None]
    return divide(rates[:, :, :, 1:], denominators)


def causal_records(rates, indices):
    delta = ((rates[:, 0, 1]-rates[:, 0, 0]) + (rates[:, 1, 0]-rates[:, 1, 1]))/2
    names = ('exact', 'error', 'deletion')
    cells = {f'ctx{"AB"[ctx]}_print{"AB"[printed]}': {name: ci(rates[:, printed, ctx, j]) for j, name in enumerate(names)}
             for printed in (0, 1) for ctx in (0, 1)}
    return dict(pages=len(indices), cells=cells, symmetric={name: ci(delta[:, j]) for j, name in enumerate(names)},
                A_to_B={name: ci(rates[:, 0, 1, j]-rates[:, 0, 0, j]) for j, name in enumerate(names)},
                B_to_A={name: ci(rates[:, 1, 0, j]-rates[:, 1, 1, j]) for j, name in enumerate(names)}), delta


def r1(outputs):
    kinds = ('ctxA_printA', 'ctxA_printB', 'ctxB_printA', 'ctxB_printB')
    valid = {mode: pair_indices(data, kinds, True) for mode, data in outputs.items()}
    paired = sorted(set(valid['Tiny']) & set(valid['Base']))
    report = {}
    for topic in ('all', *GROUPS):
        recorddata = dict(individual={}, all={}, common_valid={})
        deltas = {}
        for mode, data in outputs.items():
            recorddata['all'][mode] = causal_records(causal_summary(data, sorted({i for i, _ in data}), topic), sorted({i for i, _ in data}))[0]
            if valid[mode]:
                recorddata['individual'][mode] = causal_records(causal_summary(data, valid[mode], topic), valid[mode])[0]
            if paired and (mode != 'Small' or all(i in valid[mode] for i in paired)):
                recorddata['common_valid'][mode], deltas[mode] = causal_records(causal_summary(data, paired, topic), paired)
        if paired:
            recorddata['tiny_minus_base'] = {label: ci(deltas['Tiny'][:, j]-deltas['Base'][:, j])
                                            for j, label in enumerate(('exact', 'error', 'deletion'))}
        common3 = sorted(set.intersection(*(set(v) for v in valid.values())))
        recorddata['all_modes_common_valid'] = {mode: causal_records(causal_summary(data, common3, topic), common3)[0]
                                               for mode, data in outputs.items()} if common3 else {}
        report[topic] = recorddata
    manipulation = read(OUT/'manipulation.json')
    gate = bool(paired and manipulation['passed'] and
                positive(report['all']['common_valid']['Tiny']['symmetric']['exact']) and
                positive(report['all']['tiny_minus_base']['exact']))
    return dict(decision=gate if manipulation['passed'] else None, manipulation=manipulation, endpoints=report,
                cell_failure={mode: {k: ci(weights(120) @ np.array([failed(data[i, k]) for i in range(120)])/120)
                                     for k in kinds} for mode, data in outputs.items()})


def main():
    prereg()
    results = {study: align_study(study) for study in ocr.STUDIES}
    ready = lambda *keys: all(results.get(k) is not None for k in keys)
    out = {}
    if ready('causal_ds'):
        out['R1'] = r1(results['causal_ds'])
    if ready('downsampled'):
        out['R2'] = r2(results['downsampled']['Base'])
    if ready('permuted_ds'):
        out['R3'] = r3(results['permuted_ds'], results['permuted_qwen']['Q1024'] if ready('permuted_qwen') else None)
    if ready('half', 'penalty'):
        out['R4'] = r4(results['half']['D768'], results['penalty']['D768'])
    if ready('scan'):
        out['R5'] = r5(results['scan'])
    if ready('prompt_ds_default', 'prompt_ds_anti', 'prompt_qwen_default', 'prompt_qwen_anti'):
        out['R6'] = r6([(model, results[f'prompt_{prefix}_default'][mode], results[f'prompt_{prefix}_anti'][mode])
                         for model, prefix, mode in [('deepseek', 'ds', 'Tiny'), ('qwen', 'qwen', 'Q576')]])
    optional = {}
    if ready('causal_qwen'):
        data = results['causal_qwen']['Q576']
        kinds = ('ctxA_printA', 'ctxA_printB', 'ctxB_printA', 'ctxB_printB')
        optional['causal_qwen'] = {}
        for name, valid in [('all', False), ('valid', True)]:
            indices = pair_indices(data, kinds, valid)
            optional['causal_qwen'][name] = {
                topic: causal_records(causal_summary(data, indices, topic), indices)[0]
                for topic in ('all', *GROUPS)
            } if indices else {}
    write('stage2_results.json', dict(rules=out, ready=[k for k in results if ready(k)], optional=optional))
    print('Computed rules', list(out), flush=True)


if __name__ == '__main__':
    main()
