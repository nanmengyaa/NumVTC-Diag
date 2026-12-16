#!/usr/bin/env python3
"""SROIE annotation-to-row mapping, blind test verification and scoring."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from rapidfuzz.distance import Levenshtein

edit = import_module('02_fullpage_numeric_edit')
OUT = edit.OUT / 'sroie'
ROOT = OUT / 'SROIE2019'
ARCHIVE = OUT / 'sroie_receipts_sparse.zip'
SCRIPT = Path(__file__).resolve().parent
PROTOCOL = OUT / 'FROZEN_PROTOCOL.json'
MODELS = ('Tiny', 'M0', 'M1-Para', 'M1', 'Small')
ADAPTERS = {
    'M0': edit.P4 / 'exp_method_probe/outputs/probe_b/M0/adapter.pt',
    'M1-Para': edit.FULL / 'M1-Para/adapter.pt',
    'M1': edit.P4 / 'exp_method_probe/outputs/probe_b/M1/adapter.pt',
}
MONTH = r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
DATE = re.compile(rf'(?<!\d)(?:\d{{1,4}}\s*[-./]\s*\d{{1,2}}\s*[-./]\s*\d{{1,4}}|\d{{1,2}}[\s./-]+{MONTH}[\s.,/-]+\d{{2,4}}|{MONTH}[\s./-]+\d{{1,2}}[\s.,/-]+\d{{2,4}}|\d{{8}})(?!\d)', re.I)
NEGATIVE_TOTAL = re.compile(r'\b(?:sub[\s-]*total|total\s+(?:tax|qty|items?|saving|discount|gst)|(?:gst|tax)\s+total|change|cash\s+tendered|rounding|total\s+excl\w*|cash|tunai|printed|print\s+date)\b', re.I)
STRONG_TOTAL = re.compile(r'\b(?:grand\s*total|net\s*total|total\s*(?:amount|due|payable)|(?:amount|balance)\s*(?:due|payable)|jumlah\s*(?:besar|bayar))\b', re.I)
WEAK_TOTAL = re.compile(r'\b(?:total|jumlah|amount|balance)\b', re.I)
DATE_LABEL = re.compile(r'\b(?:date|tarikh|bizdate|bill\s+dt|paid\s+time)\b', re.I)
BATCH_SIZE = 8
DRAWS = 5000
SEED = 20261210


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return edit.sc.sha(path)


def manifest():
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = {i.filename: dict(crc32=f'{i.CRC:08x}', size=i.file_size) for i in archive.infolist()}
    inventory = {}
    for split, count in [('train', 626), ('test', 347)]:
        base = f'SROIE2019/{split}'
        ids = sorted(Path(name).stem for name in members if name.startswith(f'{base}/img/') and name.endswith('.jpg'))
        assert len(ids) == len(set(ids)) == count
        inventory[split] = [
            dict(id=page_id, **{
                part: members[f'{base}/{part}/{page_id}.{suffix}']
                for part, suffix in [('img', 'jpg'), ('box', 'txt'), ('entities', 'txt')]
            }) for page_id in ids
        ]
    assert not ({p['id'] for p in inventory['train']} & {p['id'] for p in inventory['test']})
    for split, pages in inventory.items():
        for page in pages:
            page['image_sha256'] = sha(ROOT / split / 'img' / (page['id'] + '.jpg'))
    test_digests = {p['image_sha256'] for p in inventory['test']}
    inventory['excluded_development_duplicates'] = [
        p['id'] for p in inventory['train'] if p['image_sha256'] in test_digests
    ]
    inventory['train'] = [p for p in inventory['train'] if p['image_sha256'] not in test_digests]
    return inventory


def page_lines(box_bytes):
    """Group quadrilateral transcripts by vertical overlap, then sort within rows by x."""
    boxes = []
    for line in box_bytes.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        parts = line.split(',', 8)
        coordinates = [int(n) for n in parts[:8]]
        x = coordinates[::2]
        y = coordinates[1::2]
        if parts[8].strip():
            boxes.append((min(y), max(y), min(x), max(x), parts[8].strip(), coordinates))
    rows = []
    for box in sorted(boxes, key=lambda b: ((b[0] + b[1]) / 2, b[2])):
        top, bottom = box[:2]
        candidates = []
        for row in rows:
            low, high = row[0][:2]
            overlap = max(0, min(high, bottom) - max(low, top))
            if overlap >= .60 * max(1, min(high - low, bottom - top)):
                if abs((top + bottom) - (low + high)) <= .9 * max(high - low, bottom - top, 1):
                    candidates.append((abs((top + bottom) - (low + high)), len(candidates), row))
        if candidates:
            min(candidates)[2].append(box)
        else:
            rows.append([box])
    return [dict(text=' '.join(b[4] for b in sorted(row, key=lambda b: b[2])),
                 boxes=[b[5] for b in sorted(row, key=lambda b: b[2])]) for row in rows]


def slots(text, field):
    return list((edit.NUMBER if field == 'total' else DATE).finditer(text))


def entity_key(text, field):
    if field == 'total':
        return re.sub(r'[^\d.-]', '', text)
    return re.sub(r'[^a-z0-9]', '', text.lower())


def priority(line, previous_line, field, span):
    left = line[:span[0]]
    if field == 'date':
        if re.search(r'\b(?:print(?:ed)?(?:\s+date)?|entry\s+time|closed)\b', left, re.I):
            return -1
        if DATE_LABEL.search(left):
            return 3
        if re.search(r'\b(?:invoice|receipt|order)(?:\s+no)?\b', left, re.I):
            return 2
        return int(bool(DATE_LABEL.search(previous_line)))
    if NEGATIVE_TOTAL.search(left):
        return -1
    if re.search(r'\b(?:total|jumlah|amount|amt)\b.*\b(?:round(?:ed)?|payable|after\s+adj\w*)\b', left, re.I):
        return 8
    if STRONG_TOTAL.search(left):
        return 7
    if re.search(r'\btotal\s*[:(]?\s*(?:rm|myr)?\s*[:)]?\s*$', left, re.I):
        return 6
    if re.search(r'\btotal\b.*\b(?:incl\w*|gross|sales)\b', left, re.I):
        return 4
    if WEAK_TOTAL.search(left):
        return 3
    if not any(ch.isalpha() for ch in left) and not NEGATIVE_TOTAL.search(previous_line):
        if STRONG_TOTAL.search(previous_line):
            return 2
        if WEAK_TOTAL.search(previous_line):
            return 1
    if re.search(r'^\s*TO\s*:', left, re.I):
        return 1
    return 0


def locate(rows, value, field):
    key = entity_key(value, field)
    if not key:
        return dict(status='empty_entity')
    options = []
    for i, row in enumerate(rows):
        for j, match in enumerate(slots(row['text'], field)):
            if entity_key(match.group(), field) == key:
                rank = priority(row['text'], rows[i - 1]['text'] if i else '', field, match.span())
                options.append((rank, i, j, match))
    if not options:
        return dict(status='not_in_box_transcription')
    best_rank = max(option[0] for option in options)
    best = [pick for pick in options if pick[0] == best_rank]
    if best_rank < 0 or len(best) != 1:
        return dict(status='ambiguous_reference', candidate_rows=[p[1] for p in best])
    _, row_index, slot_index, match = best[0]
    return dict(status='mapped', row_index=row_index, slot_index=slot_index,
                printed=match.group(), span=list(match.span()), priority=best_rank)


def letters(text):
    return ' '.join(re.findall(r'[^\W\d_]+', text.lower()))


def align_rows(reference, output):
    """Monotone row alignment with numeric values masked. No cross-row value search."""
    refs, preds = list(map(letters, reference)), list(map(letters, output))
    n, m = len(refs), len(preds)
    dp = np.zeros((n + 1, m + 1))
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i, left in enumerate(refs, 1):
        for j, right in enumerate(preds, 1):
            # Exact short labels such as TOTAL anchor a row. Numeric-only rows
            # are mapped separately using the two surrounding row anchors.
            similarity = Levenshtein.normalized_similarity(left, right) if left and right else 0
            diag = dp[i - 1, j - 1] + 2 * similarity - .9 if similarity >= .70 else -1
            above, before = dp[i - 1, j], dp[i, j - 1]
            if diag > max(above, before):
                dp[i, j], back[i, j] = diag, 1
            elif above >= before:
                dp[i, j], back[i, j] = above, 2
            else:
                dp[i, j], back[i, j] = before, 3
    aligned = {}
    i, j = n, m
    while i and j:
        choice = back[i, j]
        if choice == 1:
            aligned[i - 1] = j - 1
            i -= 1
            j -= 1
        elif choice == 2:
            i -= 1
        else:
            j -= 1
    for i, left in enumerate(refs):
        if not left and i - 1 in aligned and i + 1 in aligned and aligned[i + 1] == aligned[i - 1] + 2:
            j = aligned[i - 1] + 1
            if not preds[j]:
                aligned[i] = j
    return aligned


def score_field(reference, output, aligned, field, location):
    if location['status'] != 'mapped':
        return dict(correct=False, reason=location['status'])
    i = location['row_index']
    if i not in aligned:
        return dict(correct=False, reason='no_corresponding_output_row')
    j = aligned[i]
    # Repeated labels in an unanchored block can align to the wrong amount.
    # Require the matched row to be unique between neighboring distinct anchors.
    signature = letters(reference[i])
    if signature:
        anchors = [(a, b) for a, b in aligned.items() if letters(reference[a]) != signature]
        lo = max((b for a, b in anchors if a < i), default=-1)
        hi = min((b for a, b in anchors if a > i), default=len(output))
        ref_lo = max((a for a, b in anchors if a < i), default=-1)
        ref_hi = min((a for a, b in anchors if a > i), default=len(reference))
        if (sum(letters(s) == signature for s in reference[ref_lo + 1:ref_hi]) != 1 or
                sum(letters(s) == letters(output[j]) for s in output[lo + 1:hi]) != 1):
            return dict(correct=False, reason='ambiguous_corresponding_row')
    ref_slots, out_slots = slots(reference[i], field), slots(output[j], field)
    if len(ref_slots) != len(out_slots):
        return dict(correct=False, reason='ambiguous_or_missing_output_slot', output_row_index=j, output_row=output[j])
    candidate = out_slots[location['slot_index']].group()
    # Verbatim apart from collapsing consecutive whitespace in a field.
    exact = ' '.join(candidate.split()) == ' '.join(location['printed'].split())
    return dict(correct=exact, reason='correct' if exact else 'value_mismatch',
                output_row_index=j, output_row=output[j], predicted=candidate)


def load_page(box, fields):
    rows = page_lines(box)
    assert rows
    entities = json.loads(fields.decode('utf-8-sig'))
    ref = [r['text'] for r in rows]
    locations = {}
    for field in ('total', 'date'):
        location = locate(rows, str(entities.get(field, '')), field)
        if location['status'] == 'mapped':
            location.update(reference_row=ref[location['row_index']], boxes=rows[location['row_index']]['boxes'])
        locations[field] = location
    return ref, locations


def develop():
    rows = []
    for page in manifest()['train']:
        pid = page['id']
        ref, mapped = load_page((ROOT / f'train/box/{pid}.txt').read_bytes(),
                                (ROOT / f'train/entities/{pid}.txt').read_bytes())
        aligned = align_rows(ref, ref)
        record = {'id': pid}
        for field, location in mapped.items():
            perfect = score_field(ref, ref, aligned, field, location)
            record[field] = dict(mapping=location, oracle_correct=perfect['correct'])
        rows.append(record)
    # A duplicated value on the wrong line never earns credit.
    for field, ref, out, value in [
        ('total', ['SUBTOTAL 44.90', 'TOTAL 44.90', 'CHANGE 5.10'],
         ['SUBTOTAL 44.90', 'TOTAL 44.00', 'CHANGE 5.10'], '44.90'),
        ('date', ['PRINT DATE 12/02/18', 'DATE 12/02/18', 'TIME 10:20'],
         ['PRINT DATE 12/02/18', 'DATE 12/03/18', 'TIME 10:20'], '12/02/18'),
    ]:
        location = locate([{'text': s} for s in ref], value, field)
        if field == 'date' and location['status'] != 'mapped':
            # The entity cannot resolve two explicitly date-labeled reference rows.
            # Test the scorer with a known target row in this synthetic check.
            location = dict(status='mapped', row_index=1, slot_index=0, printed=value)
        assert location['status'] == 'mapped'
        assert not score_field(ref, out, align_rows(ref, out), field, location)['correct']
    summary = {field: dict(mapping=Counter(p[field]['mapping']['status'] for p in rows),
                           identity_transcript_correct=sum(p[field]['oracle_correct'] for p in rows))
               for field in ('total', 'date')}
    write(OUT / 'development_mapping.json', dict(pages=len(rows), summary=summary, excluded_development_duplicates=manifest()['excluded_development_duplicates'], detail=rows))
    print(json.dumps(summary, indent=2))


def lock():
    assert not PROTOCOL.exists()
    assert not list(OUT.glob('raw_*'))
    inventory = manifest()
    dev = read(OUT / 'development_mapping.json')
    assert dev['pages'] == len(inventory['train'])
    write(OUT / 'test_manifest.json', inventory['test'])
    files = ['02_fullpage_numeric_edit.py', '04_fetch_sroie.py', '05_score_sroie.py', '06_infer_sroie.py',
                 '../../scripts/stage2/21_run_ocr.py', '../../scripts/stage2/stage2_common.py',
                 '../../scripts/stage2/gpu_guard.py', str(edit.P4 / 'exp_method_probe/scripts/probe_b/model.py')]
    protocol = dict(
        analysis='post-hoc external benchmark; test split and scoring locked before test inference/annotation access',
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        dataset='Kaggle urbikn/sroie-datasetv2 version 4, 626 training-partition pages before image deduplication, 347 test pages',
        development_exclusions=inventory['excluded_development_duplicates'],
        test_manifest_sha256=sha(OUT / 'test_manifest.json'),
        development_mapping_sha256=sha(OUT / 'development_mapping.json'),
        source_sha256={filename: sha((SCRIPT / filename).resolve()) for filename in files},
        weights_sha256={model: sha(path) for model, path in ADAPTERS.items()},
        checkpoint_sha256={p.name: sha(p) for p in sorted(edit.sc.DS.iterdir())
                           if p.is_file() and p.suffix in {'.py', '.json', '.safetensors'}},
        settings=dict(models=MODELS, primary_contrast='M1-Para minus M0', prompt='<image>\nFree OCR.',
                      greedy=True, dtype='bfloat16', max_new_tokens=2048, repetition_penalty=1,
                      crop_mode=False, batch_size=BATCH_SIZE, image_sizes={'Tiny': 512, 'Small': 640},
                      positions={'Tiny': 73, 'Small': 111}, bootstrap_draws=DRAWS, seed=SEED),
        outcomes=dict(
            primary='verbatim total amount at the corresponding aligned annotated row and numeric slot',
            secondary=['verbatim date at the corresponding aligned annotated row and date slot',
                       'numeric sequence substitutions + deletions + insertions over all annotated numeric tokens'],
            all_pages='all listed test pages stay in the denominator; unresolved fields score zero; failed outputs are scored as generated',
            hardware='single physical GPU, identical batches, after development warmup; full-batch wall latency and throughput from preprocessing through synchronized generation with score collection; excludes loading, file writes, token-probability formatting and scoring; peak CUDA allocated and reserved'),
    )
    write(PROTOCOL, protocol)
    print('Protocol locked:', protocol['timestamp_utc'], sha(PROTOCOL))


def verify():
    protocol = read(PROTOCOL)
    assert sha(OUT / 'test_manifest.json') == protocol['test_manifest_sha256']
    for filename, digest in protocol['source_sha256'].items():
        assert sha(SCRIPT / filename) == digest, filename
    return protocol


def compute():
    verify()
    pages = read(OUT / 'test_manifest.json')
    refs = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for page in pages:
            pid = page['id']
            for part in ('box', 'entities'):
                assert archive.getinfo(f'SROIE2019/test/{part}/{pid}.txt').CRC == int(page[part]['crc32'], 16)
            refs[pid] = load_page(archive.read(f'SROIE2019/test/box/{pid}.txt'),
                                  archive.read(f'SROIE2019/test/entities/{pid}.txt'))
    tokenizer = edit.sc.tokenizer()
    groups = {}
    for i, page in enumerate(pages):
        groups.setdefault(page['image_sha256'], []).append(i)
    clusters = list(groups.values())
    measures = ('total_correct', 'date_correct', 'edit_errors', 'failure')
    models = {}
    all_predictions = {m: list(edit.jl(OUT / f'predictions_{m}.jsonl')) for m in MODELS}
    with (OUT / 'sroie_by_page.jsonl').open('w', encoding='utf-8') as stream:
        for model, rows in all_predictions.items():
            assert [r['page_id'] for r in rows] == [p['id'] for p in pages]
            models[model] = []
            for row in rows:
                reference, mapped = refs[row['page_id']]
                output = [line.strip() for line in row['text'].splitlines() if line.strip()]
                aligned = align_rows(reference, output)
                details = {field: dict(reference=loc, **score_field(reference, output, aligned, field, loc))
                           for field, loc in mapped.items()}
                truth = '\n'.join(reference)
                edits = edit.sequence_edits(truth, row['text'])
                truth_tokens = len(tokenizer.encode(truth, add_special_tokens=False))
                overlong = row['new_tokens'] > 2 * truth_tokens
                record = dict(model=model, page_id=row['page_id'], total_correct=details['total']['correct'],
                              date_correct=details['date']['correct'], failure=bool(row['repeat_31gram'] or overlong or row['truncated']),
                              repeat_31gram=row['repeat_31gram'], overlong=overlong, truncated=row['truncated'],
                              details=details, **edits)
                models[model].append(record)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    picks = np.random.default_rng(SEED).integers(0, len(pages), (DRAWS, len(pages)))
    # Sensitivity: identical test images drawn together, while retaining all annotated page IDs.
    cluster_picks = np.random.default_rng(SEED).integers(0, len(clusters), (DRAWS, len(clusters)))
    summary, draws, clustered = {}, {}, {}
    for model, rows in models.items():
        summary[model], draws[model], clustered[model] = {}, {}, {}
        for metric in measures:
            numerators = np.array([row[metric] for row in rows])
            denominators = np.array([row['truth_numbers'] if metric == 'edit_errors' else 1 for row in rows])
            draws[model][metric] = numerators[picks].sum(1) / denominators[picks].sum(1)
            cluster_n = np.array([numerators[group].sum() for group in clusters])
            cluster_d = np.array([denominators[group].sum() for group in clusters])
            clustered[model][metric] = cluster_n[cluster_picks].sum(1) / cluster_d[cluster_picks].sum(1)
            summary[model][metric] = dict(numerator=int(numerators.sum()), denominator=int(denominators.sum()),
                                          rate=float(numerators.sum() / denominators.sum()),
                                          ci95=np.percentile(draws[model][metric], [2.5, 97.5]).tolist(),
                                          identical_image_cluster_ci95=np.percentile(clustered[model][metric], [2.5, 97.5]).tolist())
        metrics = read(OUT / f'performance_{model}.json')
        if model in ('Tiny', 'Small'):
            summary[model]['performance'] = metrics
        summary[model]['sequence_counts'] = {k: sum(row[k] for row in rows) for k in ('substitutions', 'deletions', 'insertions')}
    pairwise = {}
    for left, right in combinations(MODELS, 2):
        pairwise[f'{right}_minus_{left}'] = {
            metric: dict(difference=summary[right][metric]['rate'] - summary[left][metric]['rate'],
                         ci95=np.percentile(draws[right][metric] - draws[left][metric], [2.5, 97.5]).tolist(),
                         identical_image_cluster_ci95=np.percentile(clustered[right][metric] - clustered[left][metric], [2.5, 97.5]).tolist())
            for metric in measures
        }
    coverage = {field: Counter(mapped[field]['status'] for _, mapped in refs.values()) for field in ('total', 'date')}
    write(OUT / 'SROIE_RESULTS.json', dict(analysis='post-hoc', test_pages=len(pages), unique_test_images=len(clusters), field_mapping=coverage,
                                         models=summary, paired_differences=pairwise))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('develop', 'lock', 'score'))
    action = parser.parse_args().action
    {'develop': develop, 'lock': lock, 'score': compute}[action]()
