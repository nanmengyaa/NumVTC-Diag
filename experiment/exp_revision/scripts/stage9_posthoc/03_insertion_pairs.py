#!/usr/bin/env python3
"""Replay table-5 page counts and decompose page-paired insertion differences."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'outputs/stage9_posthoc'


def main():
    replay = json.loads((OUT / 'p4align_insertions_by_page.json').read_text())
    frozen = json.loads((OUT.parent / 'stage8_paa_v6/insertions_by_page.json').read_text())
    models = ('M0', 'M1-Para', 'M1')
    pages = sorted(pid for pid, row in replay['M0'].items() if row['kind'] == 'permuted')
    assert len(pages) == 200
    counts, fails = {}, {}
    filename = OUT / 'permuted_insertions_by_page.csv'
    with filename.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['page_id', 'source_page_id', 'model', 'insertions', 'failure'])
        for model in models:
            rows = [replay[model][pid] for pid in pages]
            counts[model] = np.array([r['count'] for r in rows])
            fails[model] = np.array([r['failure'] for r in rows])
            for row in rows:
                assert row['count'] == len(row['inserted_numbers']) == frozen['permuted'][model][row['page_id']]
                writer.writerow([row['page_id'], row['index'], model, row['count'], row['failure']])
    assert [counts[m].sum() for m in models] == [301, 547, 268]
    picks = np.random.default_rng(20261210).integers(0, len(pages), (5000, len(pages)))
    pairs = {}
    for control, model in itertools.combinations(models, 2):
        delta = counts[model] - counts[control]
        failed_either = fails[model] | fails[control]
        strata = {
            'all_pages': np.full(len(pages), True),
            'either_failed_page_contribution': failed_either,
            'both_nonfailed_page_contribution': ~failed_either,
        }
        estimates = {}
        for label, mask in strata.items():
            # Fixed all-page denominator makes stratum contributions additive.
            values = np.where(mask, delta, 0)
            interval = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
            estimates[label] = dict(
                pages=int(mask.sum()), count_difference=int(values.sum()),
                difference_per_all_source_pages=float(values.mean()), ci95_per_all_source_pages=interval.tolist(),
            )
        ok = ~failed_either
        retained = ok[picks].sum(axis=1)
        draw = (delta * ok)[picks].sum(axis=1)
        estimates['both_nonfailed_only'] = dict(
            pages=int(ok.sum()), count_difference=int(delta[ok].sum()),
            difference_per_nonfailed_page=float(delta[ok].mean()),
            ci95_per_nonfailed_page=np.percentile(draw[retained > 0] / retained[retained > 0], [2.5, 97.5]).tolist(),
        )
        pairs[f'{model}_minus_{control}'] = estimates
    (OUT / 'permuted_insertion_pairs.json').write_text(json.dumps(pairs, indent=2) + '\n')


if __name__ == '__main__':
    main()
