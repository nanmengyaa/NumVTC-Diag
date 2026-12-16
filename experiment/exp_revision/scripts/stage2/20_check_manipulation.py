"""Verify the bidirectional cue with the frozen FP32 text-only decoder."""
import argparse
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from stage2_common import OUT, ROOT, SEED, jsonl, lines, prereg, read, write
from gpu_guard import require_free


def record(values):
    weights = np.random.default_rng(SEED).integers(0, len(values), (5000, len(values)))
    lo, hi = np.percentile(np.asarray(values)[weights].mean(axis=1), [2.5, 97.5])
    return dict(value=float(np.mean(values)), low=float(lo), high=float(hi), bootstrap=5000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    protocol = prereg()
    if args.device == 'cuda':
        require_free('manipulation')
    if (OUT/'manipulation.json').exists():
        print(read(OUT/'manipulation.json'), flush=True)
        return
    os.environ['P4_REVISION_OUTPUT_DIR'] = str(OUT)
    import sys
    sys.path.append(str(ROOT / 'exp_revision/scripts/stage1_v3'))
    from score_text_lm_required import TextDecoder, score_group, validate

    decoder = TextDecoder('deepseek', args.device, 'float32', 4)
    per_group = defaultdict(list)
    with decoder.torch.inference_mode():
        validate(decoder)
        for page in jsonl(OUT/'causal_pages.jsonl'):
            truth = Path(page['truth']).read_text(encoding='utf-8')
            jobs = []
            for target in page['targets']:
                prefix = truth[:target['span'][0]]
                for k in ('a', 'b'):
                    jobs.append(dict(id=f'{page["id"]}:{target["slot"]}:{k}', prefix=prefix,
                                     candidate=target[k], group=page['id']))
            scores = score_group(decoder, jobs, batch=12)
            for target, a, b in zip(page['targets'], scores[::2], scores[1::2]):
                delta = a['mean_log_probability'] - b['mean_log_probability']
                per_group[page['index']].append(dict(page=page['id'], ctx=page['ctx'],
                    printed=page['printed'], topic=target['topic'], per_slot=target['slot'],
                    margin=delta if page['ctx'] == 0 else -delta, score_a=a, score_b=b))
            if page['index'] % 30 == 0 and page['ctx'] == page['printed'] == 0:
                print('LM page groups', page['index'], flush=True)
    assert len(per_group) == 120 and all(len(x) == 24 for x in per_group.values())
    records = {}
    for topic in ('all', 'year_anniversary', 'amount_subtotal', 'year_sequence'):
        records[topic] = {
            f'ctx_{side}': record([np.mean([row['margin'] for row in per_group[g]
                                           if row['ctx'] == ctx and (topic == 'all' or row['topic'] == topic)])
                                    for g in sorted(per_group)])
            for ctx, side in enumerate('AB')
        }
    passed = all(x['low'] > 0 for x in records['all'].values())
    lines('manipulation_scores.jsonl', (r for rows in per_group.values() for r in rows))
    write('manipulation.json', dict(passed=passed, scores=records, prereg_sha256=protocol,
                                    device=args.device, gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print('Manipulation check', passed, records['all'], flush=True)


if __name__ == '__main__':
    main()
