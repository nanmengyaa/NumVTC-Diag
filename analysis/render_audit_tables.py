"""Render verified provenance and dense-table word counts for the TeX supplement."""
import csv
import json
from pathlib import Path


OUT = Path(__file__).resolve().parent
TABLES = OUT.parent / 'supplement/tables'


def write_table(name, caption, label, columns, header, rows):
    text = [r'\begin{table}[p]\centering\footnotesize',
            r'\caption{' + caption + r'}\label{' + label + '}',
            r'\begin{tabularx}{\linewidth}{@{}' + columns + r'@{}}\toprule',
            header + r' \\', r'\midrule']
    text.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    text += [r'\bottomrule\end{tabularx}', r'\end{table}']
    (TABLES / name).write_text('\n'.join(text) + '\n')


def main():
    audit = json.loads((OUT / 'historical_aggregates.json').read_text())
    dense = audit['dense']
    assert len({row['ref_words'] for row in dense}) == 1
    write_table(
        'tab_dense_wer_audit.tex',
        r'Raw nonnumeric WER across the 120 dense tables. We remove numeric spans, '
        r'normalise whitespace and count word edits against the remaining reference words. '
        r'Output words with markup contain at least one of '
        r'\texttt{<}, \texttt{>} or \texttt{|}. Inserted markup raises WER when the reference is short.',
        'tab:S5', 'Xrrrrr',
        r'Model & Ref. words & Output words & Markup words & Word edits & WER (\%)',
        [(r['model'], r['ref_words'], r['output_words'], r['markup_words'],
          r['word_edits'], f"{r['pct']:.2f}") for r in dense],
    )
    rows = []
    for model, facts in audit['models'].items():
        rows.append((model, f"{facts['weights']['total']:,}", r'\texttt{' + facts['revision'] + '}'))
        if facts['hf_revision']:
            rows.append((r'\quad Inference code', '--', r'\texttt{' + facts['hf_revision'] + '}'))
    write_table(
        'tab_checkpoint_provenance.tex',
        'Checkpoint provenance. All weight revisions refer to ModelScope. '
        'The separate DeepSeek-OCR 2 implementation comes from Hugging Face. '
        'Parameter counts sum the stored weight tensor elements.',
        'supp:checkpoint-provenance', 'Xrl',
        'Checkpoint & Stored elements & Revision', rows,
    )
    with (OUT / 'receipt_sensitivity.csv').open(newline='') as source:
        rules = list(csv.DictReader(source))
    rule_display = {
        'frozen_exact_slot': 'Frozen exact slot',
        'normalized_aligned_slot': 'Normalised aligned slot',
        'context_supported_total': 'Context-supported total',
    }
    rows = []
    for rule in rules:
        if rule['rule'] not in rule_display:
            continue
        assert int(rule['mapped']) == 317 and int(rule['records']) == 347
        delta, low, high = (float(rule[key]) for key in ('delta_pp', 'low_pp', 'high_pp'))
        rows.append((rule_display[rule['rule']], rule['M0'], rule['M1'],
                     f'${delta:+.2f}$', f'$[{low:+.2f}, {high:+.2f}]$'))
    write_table(
        'tab_receipt_sensitivity.tex',
        r'Mixed M1 versus M0 under the frozen scorer and two exploratory total-scoring rules. '
        r'Each rate retains all 347 records. The paired 95\% intervals resample 344 unique images '
        r'and retain all records in a sampled image cluster.',
        'supp:receipt-sensitivity', 'Xrrrc',
        'Rule & M0 correct & M1 correct & Change (pp) & 95\\% CI (pp)', rows,
    )


if __name__ == '__main__':
    main()
