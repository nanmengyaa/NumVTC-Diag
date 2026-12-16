"""Replay the development pilot's literal format errors at tokenizer boundaries."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_revision/outputs/stage16_paa_v14'
PILOT = OUT.with_name('stage15_paa_evidence') / 'pilot'
sys.path.insert(0, str(ROOT / 'exp_method_probe/scripts/probe_b_full'))
import common


def first_difference(tokenizer, truth, alternative):
    true = tokenizer(truth, add_special_tokens=False, return_offsets_mapping=True)
    alt = tokenizer(alternative, add_special_tokens=False, return_offsets_mapping=True)
    prefix = next((i for i, (a, b) in enumerate(zip(true.input_ids, alt.input_ids)) if a != b), None)
    if prefix is None:
        raise ValueError('The corrupted transcript has no different token in the shared-length prefix')
    for value, tokens in ((truth, true), (alternative, alt)):
        assert tokenizer.decode(tokens.input_ids, clean_up_tokenization_spaces=False) == value
    return prefix, true, alt


def replay(row, raw, tokenizer):
    assert row['text'] == raw['text'] and row['id'] == raw['page_id']
    target = row['expected'][0]
    start = row['truth'].index(target)
    match = re.search(r'(?:\d{3}[.,]\d{2}|\$\d{2}\.\d{2})', row['text'])
    assert match is not None, row['id']
    rendered = match.group()
    boundary = start
    if target.startswith('5') and rendered == '$' + target[1:]:
        kind = 'leading_5_to_dollar'
    elif rendered == target.replace('.', ','):
        kind = 'period_to_comma'
        boundary += target.index('.')
    else:
        raise ValueError((row['id'], target, rendered))
    alternative = row['truth'][:start] + rendered + row['truth'][start+len(target):]
    i, ref, alt = first_difference(tokenizer, row['truth'], alternative)
    lo, hi = ref.offset_mapping[i]
    assert lo <= boundary
    generated = raw['tokens']
    prefix_aligned = [t['id'] for t in generated[:i]] == ref.input_ids[:i]
    decision = generated[i] if prefix_aligned and i < len(generated) else None
    probability = None
    if decision is not None and ref.input_ids[i] in decision['top5_ids']:
        probability = decision['top5_probabilities'][decision['top5_ids'].index(ref.input_ids[i])]
    return dict(model=row['model'], id=row['id'], source=int(row['id'].split('_')[0]),
                error=kind, truth_amount=target, emitted_amount=rendered,
                shared_prefix_tokens=i, reference_token=ref.input_ids[i], emitted_token=alt.input_ids[i],
                reference_token_text=row['truth'][lo:hi],
                alternative_token_text=alternative[slice(*alt.offset_mapping[i])],
                first_difference_overlaps_character=lo <= boundary < hi,
                offset_before_changed_char=boundary-lo, free_output_prefix_match=row['prefix_match'],
                actual_generated_prefix_aligned=decision is not None,
                actual_generated_token=decision['id'] if decision else None,
                generated_first_difference_is_format_variant=bool(decision and decision['id'] == alt.input_ids[i]),
                generated_token_probability=decision['probability'] if decision else None,
                correct_candidate_top5_probability=probability)


def main():
    data = PILOT/'outputs.json'
    outputs = json.loads(data.read_text())
    raw_data = PILOT/'raw.jsonl.gz'
    with gzip.open(raw_data, 'rt') as stream:
        raws = {(row['checkpoint'], row['page_id']): row for row in map(json.loads, stream)}
    assert len(raws) == len(outputs)
    tokenizer = common.sc.tokenizer()
    rows = [replay(r, raws[r['model'], r['id']], tokenizer) for r in outputs if not r['correct'][0]]
    counts = Counter(r['error'] for r in rows)
    assert counts == {'period_to_comma': 21, 'leading_5_to_dollar': 4}
    with (OUT/'format_token_errors.csv').open('w', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        raw_sha256=hashlib.sha256(raw_data.read_bytes()).hexdigest(),
        evaluated_development_predictions=len(outputs), target_errors=len(rows),
        counts=counts, affected_source_groups=len({r['source'] for r in rows}),
        token_changed_before_character=sum(bool(r['offset_before_changed_char']) for r in rows),
        token_changed_ends_before_character=sum(not r['first_difference_overlaps_character'] for r in rows),
        generated_prefix_aligned=sum(r['actual_generated_prefix_aligned'] for r in rows),
        generated_first_difference_matches_format_candidate=sum(
            r['generated_first_difference_is_format_variant'] for r in rows),
        correct_alternative_in_top5=sum(r['correct_candidate_top5_probability'] is not None for r in rows),
        new_model_runs=0,
    )
    (OUT/'format_token_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
