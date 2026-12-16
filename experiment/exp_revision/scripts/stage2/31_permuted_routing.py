"""Reapply the stage 1 deployable confidence policy to real Tiny/Base pairs."""
import os
import sys
from pathlib import Path
from importlib import import_module
from stage2_common import OUT, ROOT, jsonl, prereg, read, write, sha

analysis = import_module('30_analyze')


def main():
    prereg()
    done = OUT/'raw/permuted_ds/Base_done.json'
    if not done.exists():
        print('Permuted routing awaits all 200 Base pairs', flush=True)
        return
    aligned = OUT/'aligned/permuted_ds/Base.jsonl'
    if not aligned.exists():
        analysis.align_study('permuted_ds')
    raw_path = ROOT/'ocr5/p4_results/p4_outputs_deepseek_permuted.jsonl'
    raw_base = OUT/'raw/permuted_ds/Base.jsonl'
    assert read(done)['sha256'] == sha(raw_base)
    keys = {r['page_id']: (r['visual_tokens_including_separators'], r['nominal_budget'])
            for r in jsonl(raw_path) if r['mode'] == 'Tiny' and r['prompt_kind'] == 'free'}
    base_budget = {r['page_id']: (r['visual_tokens_including_separators'], r['nominal_budget'])
                   for r in jsonl(raw_base) if r['kind'] == 'permuted'}
    old = {p['page_id']: p for (_, k), p in analysis.frozen_permuted('deepseek').items() if k == 'permuted'}
    new = {r['page_id']: r for r in jsonl(aligned) if r['kind'] == 'permuted'}
    assert set(keys) == set(base_budget) == set(old) == set(new) and len(keys) == 200
    assert set(keys.values()) == {(73, 64)} and set(base_budget.values()) == {(273, 256)}

    os.environ['P4_REVISION_OUTPUT_DIR'] = str(OUT)
    sys.path.append(str(ROOT/'exp_revision/scripts/stage1_v3'))
    router = import_module('04_adaptive_routing_sim')
    rows = []
    for page in sorted(old):
        tiny, base = old[page], new[page]
        emitted = [d['min_probability'] for d in tiny['numbers'] if d['output'] is not None]
        emitted.extend(d['min_probability'] for d in tiny['inserted_numbers'])
        assert len(emitted) == tiny['n_output_numbers']
        assert [n['truth'] for n in tiny['numbers']] == [n['truth'] for n in base['numbers']]
        truth = [{**r, 'numbers': [n for n in r['numbers'] if n['permutable']]} for r in (tiny, base)]
        rows.append(dict(page_id=page, confidence=min(emitted, default=None),
                         tiny=truth[0], base=truth[1], budget=[keys[page], base_budget[page]]))
    valid = [r for r in rows if not (analysis.failed(r['tiny']) or analysis.failed(r['base']))]
    output = router.simulate('training_permuted', rows, 'all_pages')
    output += router.simulate('training_permuted', valid, 'tiny_base_valid')
    from common import write_csv
    write_csv('permuted_routing_thresholds.csv', output)
    write_csv('permuted_routing_pareto.csv', [r for r in output if r['pareto']])
    write_csv('permuted_routing_with_direct_base.csv', [r for r in output if r['pareto_including_direct_base']])
    write('permuted_routing_coverage.json', dict(pages=len(rows), valid=len(valid), tiny_positions=73,
          base_positions=273, tiny_source=str(raw_path), base_source=str(raw_base), truth_digits='permutable'))
    print('Verified 200 Tiny/Base source pairs, nominal and actual budgets', flush=True)


if __name__ == '__main__':
    main()
