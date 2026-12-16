"""Record or independently verify all stage 2 pages, source records and read-only code."""
import argparse
from pathlib import Path
from stage2_common import OUT, ROOT, jsonl, prereg, read, sha, training, validation, write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()
    prereg()
    if args.verify:
        recorded = read(OUT/'frozen_inputs.json')
        changed = [name for name, digest in recorded['sha256'].items() if sha(name) != digest]
        write('input_verification.json', dict(checked=len(recorded['sha256']), changed=changed))
        assert not changed, changed
        print('Frozen stage 2 and historical files verified', len(recorded['sha256']), flush=True)
        return
    paths = {ROOT/'paper/main.tex', ROOT/'paper/p4_main_task13.pdf',
             ROOT/'exp_revision/outputs/stage1_v3/05_table_errors.csv',
             ROOT/'ocr2/p4_results/p4_pages.jsonl',
             ROOT/'ocr2/p4_results/p4_outputs_deepseek.jsonl',
             ROOT/'ocr2/p4_results/p4_aligned_deepseek.jsonl',
             ROOT/'ocr4/p4_results/p4_pages_pairs.jsonl',
             ROOT/'ocr5/p4_results/p4_pages_permuted.jsonl',
             ROOT/'ocr5/p4_results/p4_outputs_deepseek_permuted.jsonl',
             ROOT/'ocr5/p4_results/p4_aligned07_deepseek.json',
             ROOT/'ocr5/p4_results/p4_aligned07_deepseek2.json',
             ROOT/'ocr3/p4_results/p4_pages_table.jsonl',
             ROOT/'release/data/model_provenance.json', OUT/'PREREGISTERED_RULES.md'}
    paths.update((ROOT/'exp_revision/scripts/stage1_v3').glob('*.py'))
    for stage in ('ocr2', 'ocr3', 'ocr4', 'ocr5'):
        paths.update((ROOT/stage).glob('p4_*.py'))
    for p in [*training(), *validation()]:
        paths.update(Path(p[k]) for k in ('image', 'truth'))
    for p in jsonl(ROOT/'ocr3/p4_results/p4_pages_table.jsonl'):
        paths.add(Path(p['truth']))
    counts = {}
    for dataset, expected in [('causal', 480), ('downsampled', 400), ('scan', 100), ('half', 400), ('prompt', 100)]:
        manifest = OUT / f'{dataset}_pages.jsonl'
        pages = list(jsonl(manifest))
        assert len(pages) == expected and len({p['id'] for p in pages}) == expected
        counts[dataset] = len(pages)
        paths.add(manifest)
        for p in pages:
            for field in ('image', 'truth'):
                path = Path(p[field])
                if f'{field}_sha256' in p:
                    assert p[f'{field}_sha256'] == sha(path)
                paths.add(path)
    provenance = {str(p): sha(p) for p in sorted(paths)}
    write('frozen_inputs.json', dict(pages=counts, sha256=provenance))
    print('Frozen data and source hashes', len(provenance), counts, flush=True)


if __name__ == '__main__':
    main()
