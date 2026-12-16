#!/usr/bin/env python3
"""Post-hoc source-page paired analysis of whether OCR follows changed print values."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

P4 = (Path(__file__).resolve().parents[3])
OUT = P4 / 'exp_revision/outputs/stage9_posthoc'
FULL = P4 / 'exp_method_probe/outputs/probe_b_full/aligned'
B = 5000
SEED = 20261210
MODELS = ['Tiny', 'M0', 'M1-Para', 'M1', 'Small']
CONDITIONS = [('validation', 'replaced', 'Random'), ('permuted', 'permuted', 'Permuted')]


def json_rows(path):
    return json.loads(path.read_text())


def jsonl_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rows_for(model, cohort):
    if model != 'Small':
        return json_rows(FULL / f'{model}_{cohort}.json')
    if cohort == 'validation':
        raw_path = P4 / 'ocr2/p4_results/p4_aligned_deepseek.jsonl'
        return [r for r in jsonl_rows(raw_path)
                if r.get('mode') == 'Small' and r.get('prompt_kind', 'free') == 'free'
                and r.get('kind') in ('original', 'replaced')]
    raw_path = P4 / 'exp_revision/outputs/stage2/aligned/permuted_ds/Small.jsonl'
    return [r for r in jsonl_rows(raw_path)
            if r.get('kind') in ('original', 'permuted')]


def as_page_map(rows):
    out = {}
    for row in rows:
        key = (int(row['index']), row['kind'])
        assert key not in out, key
        out[key] = row
    return out


def positions_for_pair(original, changed):
    orig = {int(n['index']): n for n in original['numbers']}
    edit = {int(n['index']): n for n in changed['numbers']}
    assert orig.keys() == edit.keys(), (original['page_id'], changed['page_id'])
    for target_id, before in orig.items():
        after = edit[target_id]
        if before['truth'] == after['truth']:
            continue
        orig_correct = before['status'] == 'correct' and before.get('output') == before['truth']
        changed_correct = after['status'] == 'correct' and after.get('output') == after['truth']
        yield dict(target_id=target_id, original_value=before['truth'], changed_value=after['truth'],
                   original_output=before.get('output'), changed_output=after.get('output'),
                   original_status=before['status'], changed_status=after['status'],
                   original_correct=orig_correct, changed_correct=changed_correct,
                   both_correct=orig_correct and changed_correct,
                   still_original=after.get('output') == before['truth'])


def bootstrap_rates(pages, seed):
    rng = np.random.default_rng(seed)
    n = len(pages)
    picks = rng.integers(0, n, size=(B, n))
    keys = ['both_correct', 'still_original', 'still_original_given_original_correct']
    draws = {}
    for key in keys:
        numerator = np.array([p[key] for p in pages], dtype=float)
        denominator_key = 'original_correct' if key.endswith('given_original_correct') else 'changed_positions'
        denominator = np.array([p[denominator_key] for p in pages], dtype=float)
        sample_n = numerator[picks].sum(axis=1)
        sample_d = denominator[picks].sum(axis=1)
        values = np.divide(sample_n, sample_d, out=np.full(B, np.nan), where=sample_d > 0)
        observed = numerator.sum() / denominator.sum() if denominator.sum() else float('nan')
        draws[key] = (observed, values)
    return draws


results = {'analysis': 'post-hoc', 'bootstrap_replicates': B, 'seed': SEED,
           'bootstrap_unit': 'source page; paired versions resampled together', 'cohorts': {}}
page_rows = []
position_rows = []
for cohort, changed_kind, label in CONDITIONS:
    cohort_result = {'label': label, 'models': {}, 'pairwise_differences': {}}
    per_model_pages = {}
    signatures = {}
    for model in MODELS:
        rowmap = as_page_map(rows_for(model, cohort))
        source_ids = sorted({idx for idx, kind in rowmap if kind == 'original'})
        paired_pages = []
        for source_id in source_ids:
            orig = rowmap[(source_id, 'original')]
            changed = rowmap[(source_id, changed_kind)]
            assert orig['index'] == changed['index']
            # The manifest pair/index is the source_page_id. Number index is target_id.
            printed = [{int(n['index']): n['truth'] for n in row['numbers']} for row in (orig, changed)]
            assert printed[0].keys() == printed[1].keys()
            signature = (orig['page_id'], changed['page_id'], tuple(
                (i, printed[0][i], printed[1][i]) for i in sorted(printed[0])
                if printed[0][i] != printed[1][i]
            ))
            assert signatures.setdefault(source_id, signature) == signature, (model, cohort, source_id, signatures[source_id], signature)
            positions = list(positions_for_pair(orig, changed))
            m = {key: sum(row[key] for row in positions)
                 for key in ('original_correct', 'changed_correct', 'both_correct', 'still_original')}
            m['changed_positions'] = len(positions)
            m['still_original_given_original_correct'] = sum(
                p['original_correct'] and p['still_original'] for p in positions)
            paired_pages.append({
                'source_page_id': source_id, 'original_page_id': orig['page_id'],
                'changed_page_id': changed['page_id'],
                'original_failure': bool(orig['counts']['failure'] if 'counts' in orig else orig['runaway'] or orig['truncated']),
                'changed_failure': bool(changed['counts']['failure'] if 'counts' in changed else changed['runaway'] or changed['truncated']), **m,
            })
            position_rows.extend(dict(cohort=label, model=model, source_page_id=source_id, **p) for p in positions)
        assert len(paired_pages) == 200, (model, cohort, len(paired_pages))
        per_model_pages[model] = paired_pages
        rates = bootstrap_rates(paired_pages, SEED)
        model_out = {'pages': len(paired_pages)}
        for key, (point, boot) in rates.items():
            model_out[key] = {
                'numerator': int(sum(p[key] for p in paired_pages)),
                'denominator': int(sum(p['original_correct' if key.endswith('given_original_correct') else 'changed_positions'] for p in paired_pages)),
                'rate': float(point),
                'ci95': [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
            }
        model_out['changed_positions'] = int(sum(p['changed_positions'] for p in paired_pages))
        model_out['original_correct_positions'] = int(sum(p['original_correct'] for p in paired_pages))
        cohort_result['models'][model] = model_out
        page_rows.extend({'cohort': label, 'model': model, **p} for p in paired_pages)

    for i, left in enumerate(MODELS):
        for right in MODELS[i + 1:]:
            lp, rp = per_model_pages[left], per_model_pages[right]
            assert [p['source_page_id'] for p in lp] == [p['source_page_id'] for p in rp]
            for metric in ('both_correct', 'still_original', 'still_original_given_original_correct'):
                dl = np.array([p[metric] for p in lp], dtype=float)
                dr = np.array([p[metric] for p in rp], dtype=float)
                denom_key = 'original_correct' if metric.endswith('given_original_correct') else 'changed_positions'
                nl = np.array([p[denom_key] for p in lp], dtype=float)
                nr = np.array([p[denom_key] for p in rp], dtype=float)
                rng = np.random.default_rng(SEED)
                picks = rng.integers(0, len(lp), size=(B, len(lp)))
                diff = (dr[picks].sum(1) / nr[picks].sum(1)) - (dl[picks].sum(1) / nl[picks].sum(1))
                point = dr.sum() / nr.sum() - dl.sum() / nl.sum()
                cohort_result['pairwise_differences'][f'{right}_minus_{left}_{metric}'] = {
                    'difference': float(point), 'ci95': [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    results['cohorts'][label] = cohort_result

OUT.mkdir(parents=True, exist_ok=True)
position_keys = Counter((p['cohort'], p['model'], p['source_page_id'], p['target_id']) for p in position_rows)
assert all(count == 1 for count in position_keys.values())
assert sum(p['changed_positions'] for p in page_rows) == len(position_rows)
(OUT / 'counterfactual_following.json').write_text(json.dumps(results, indent=2) + '\n')
with (OUT / 'counterfactual_following_by_page.jsonl').open('w') as f:
    for row in page_rows:
        f.write(json.dumps(row) + '\n')
with (OUT / 'counterfactual_following_by_position.jsonl').open('w') as f:
    for row in position_rows:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')

# Main figure: changed print correct and original-value persistence.
colors = {'Tiny':'#94A3B8', 'M0':'#64748B', 'M1-Para':'#0284C7', 'M1':'#0F766E', 'Small':'#1E293B'}
fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.0))
for ax, metric, title in [(axes[0], 'both_correct', 'Both original and changed values correct'),
                          (axes[1], 'still_original', 'Changed print still read as original')]:
    for i, (cohort, _, label) in enumerate(CONDITIONS):
        offset = -0.12 if label == 'Random' else 0.12
        for j, model in enumerate(MODELS):
            item = results['cohorts'][label]['models'][model][metric]
            x = j + offset
            lo, hi = item['ci95']
            ax.errorbar(x, item['rate'], yerr=[[item['rate']-lo], [hi-item['rate']]],
                        marker='o' if label == 'Random' else 's', color=colors[model],
                        capsize=2.5, linewidth=1.1, markersize=4,
                        label=f'{label}' if j == 0 else None)
    ax.set_title(('(a) ' if ax is axes[0] else '(b) ') + title, fontsize=9, loc='left')
    ax.set_xticks(range(len(MODELS)), labels=MODELS, rotation=20, ha='right')
    ax.set_ylim(0, 1 if ax is axes[0] else .062)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', color='#E2E8F0', linestyle='--', linewidth=.6, zorder=0)
    ax.spines[['top','right']].set_visible(False)
    for label, marker in [('Random', 'o'), ('Permuted', 's')]:
        ax.plot([], [], linestyle='none', marker=marker, color='#334155', label=label)
    ax.legend(handles=ax.lines[-2:], frameon=False, loc='upper left' if ax is axes[0] else 'upper right', fontsize=8)
axes[0].set_ylabel('Share of changed target positions')
fig.tight_layout()
fig.savefig(OUT / 'fig_posthoc_counterfactual_following.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig_posthoc_counterfactual_following.png', dpi=300, bbox_inches='tight')
print(json.dumps(results, indent=2))
