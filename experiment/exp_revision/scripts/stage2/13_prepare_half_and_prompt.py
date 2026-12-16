"""Freeze common row-prefix half pages and the prespecified validation sample."""
import random
from PIL import Image, ImageDraw
from stage2_common import SEED, lines, prereg, tokenizer, training, validation, write
from render_pages import save


def main():
    prereg()
    tok = tokenizer()
    pages = training()
    half = []
    for original, permuted in zip(pages[::2], pages[1::2]):
        versions = [original, permuted]
        assert original['index'] == permuted['index']
        rows = [open(p['truth'], encoding='utf-8').read().splitlines() for p in versions]
        assert len(rows[0]) == len(rows[1])
        lengths = [(k, [len(tok.encode('\n'.join(r[:k]), add_special_tokens=False)) for r in rows])
                   for k in range(1, len(rows[0]))]
        cutoff, nt = min(lengths, key=lambda t: (not all(400 <= n <= 450 for n in t[1]),
                                                  sum(abs(n-425) for n in t[1]), -t[0]))
        y = 64 + 27 * cutoff
        for version, content, size in zip(versions, rows, nt):
            with Image.open(version['image']) as src:
                img = src.convert('RGB')
            ImageDraw.Draw(img).rectangle((0, y, 1279, 1279), fill='white')
            kept = [n for n in version['numbers'] if n['row'] < cutoff]
            assert kept and any(n['permutable'] for n in kept)
            half.append(save('half', 'half_' + version['id'], version['index'], version['kind'],
                             content[:cutoff], img, kept, retained_rows=cutoff, text_tokens=size,
                             source_page=version['id']))
    lines('half_pages.jsonl', half)
    sample = sorted(random.Random(SEED).sample(range(200), 50))
    selected = [p for p in validation() if p['index'] in sample]
    assert len(selected) == 100
    lines('prompt_pages.jsonl', selected)
    write('prompt_sample.json', dict(seed=SEED, indices=sample))
    print('Prepared half pages', len(half), 'out-of-range', sum(not 400 <= p['text_tokens'] <= 450 for p in half), flush=True)
    print('Frozen prompt sample', sample, flush=True)


if __name__ == '__main__':
    main()
