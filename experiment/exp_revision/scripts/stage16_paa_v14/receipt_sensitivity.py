"""Exploratory M1 vs M0 sensitivity functions. Flags are automated diagnostics."""
from decimal import Decimal
from importlib import import_module
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'exp_revision/scripts/stage9_posthoc'))
score = import_module('05_score_sroie')
MODELS = ('M0', 'M1')
RULES = ('frozen_exact_slot', 'normalized_aligned_slot',
         'context_supported_total', 'anywhere_exact_upper_bound')
CODES = {
    'E1': 'Digit character substitution',
    'E2': 'Decimal, grouping, or currency formatting',
    'E3': 'Missing amount field',
    'E4': 'Field location or reading order',
    'E5': 'Repeated generation or truncation',
    'E6': 'Alignment or scoring error',
    'E7': 'Reference annotation issue',
    'E8': 'Insufficient evidence',
}


def normalize(text):
    if re.fullmatch(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?', text):
        return Decimal(text.replace(',', ''))
    return None


def ref_boxes(archive, page, target):
    name = f'SROIE2019/test/box/{page["id"]}.txt'
    assert archive.getinfo(name).CRC == int(page['box']['crc32'], 16)
    raw = archive.read(name)
    try:
        lines = score.page_lines(raw)
    except UnicodeDecodeError:
        lines = score.page_lines(raw.decode('cp1252').encode('utf-8'))
    i = target['row_index']
    assert lines[i]['text'] == target['reference_row']
    return lines


def audit_model(lines, target, frozen, raw):
    i = target['row_index']
    rows = [s.strip() for s in raw['text'].splitlines() if s.strip()]
    aligned = score.align_rows([r['text'] for r in lines], rows)
    details = score.score_field([r['text'] for r in lines], rows, aligned, 'total', target)
    for k, v in details.items():
        assert frozen['details']['total'][k] == v
    j = details.get('output_row_index', aligned.get(i))
    printed = target['printed']
    pred = details.get('predicted', '')
    exact_rows = [k for k, line in enumerate(rows)
                  if any(m.group() == printed for m in score.slots(line, 'total'))]
    # Sensitivity candidates must have the same digit value and a unique total
    # context in the neighborhood, including a numeric-only line immediately below a label.
    value = normalize(printed)
    normalized = bool(pred and value is not None and normalize(pred) == value)
    left = max((k for t, k in aligned.items() if t < i), default=-1)
    right = min((k for t, k in aligned.items() if t > i), default=len(rows))
    candidate_rows = []
    for k in range(left+1, right):
        line = rows[k]
        slots = score.slots(line, 'total')
        if len(slots) == 1 and score.priority(line, rows[k-1] if k else '', 'total', slots[0].span()) >= 1:
            candidate_rows.append((k, slots[0].group()))
    supported = (value is not None and len(candidate_rows) == 1
                 and normalize(candidate_rows[0][1]) == value)
    reason = details['reason']
    flags = []
    if reason == 'value_mismatch':
        if ''.join(filter(str.isdigit, pred)) == ''.join(filter(str.isdigit, printed)):
            flags.append('E2')
        elif len(pred) == len(printed) and sum(a != b for a, b in zip(pred, printed)) == 1:
            flags.append('E1' if any(a != b and a.isdigit() and b.isdigit() for a, b in zip(pred, printed)) else 'E2')
    if reason == 'ambiguous_or_missing_output_slot' and j is not None and not score.slots(rows[j], 'total'):
        flags.append('E3')
    if not details['correct'] and supported:
        flags.append('E4')
    if frozen['repeat_31gram'] or frozen['truncated']:
        flags.append('E5')
    if not details['correct'] and (normalized or supported):
        flags.append('E6')
    if not details['correct'] and not flags:
        flags.append('E8')
    return dict(reason=reason, mapped_output_line=j, mapped_output_slot=target['slot_index'] if pred else None,
                mapped_output_text=rows[j] if j is not None else '',
                predicted=pred, exact_target_lines=exact_rows, candidates=candidate_rows,
                primary=flags[0] if flags else '', tags=flags,
                repeat=frozen['repeat_31gram'], overlong=frozen['overlong'], truncated=frozen['truncated'],
                rules=(details['correct'], details['correct'] or normalized,
                       details['correct'] or normalized or supported, bool(exact_rows)))


