"""Build a geometry-only control from the frozen M1 target manifest."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
PROBE = ROOT / 'exp_method_probe/outputs/probe_b'
FULL = PROBE.with_name('probe_b_full')
OUT = Path(os.getenv('PAA_V14_OUT', ROOT / 'exp_revision/outputs/stage16_paa_v14'))
os.environ['HF_MODULES_CACHE'] = str(OUT / 'hf_modules')
sys.path.insert(0, str(ROOT / 'exp_method_probe/scripts/probe_b_full'))
import common


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def raster(rows, font, seed=None, keep_rules=False):
    image = Image.new('RGB', (1280, 1280), 'white')
    draw = ImageDraw.Draw(image)
    row_height = 1152 / len(rows)
    col_width = 1152 / len(rows[0])
    rng = random.Random(seed)
    positions = []
    min_gaps = []
    number_boxes = []
    for row_index, row in enumerate(rows):
        y = 64 + (row_index + .5) * row_height
        boxes = []
        offset = rng.randint(-28, 28) if seed is not None else 0
        row_fraction = rng.random() if seed is not None and keep_rules else 0
        for col, value in enumerate(row):
            x = 64 + col * col_width + 8
            if seed is not None and keep_rules and row_index > 0:
                # Keep rule pixels and headers fixed. Vary left anchors inside the
                # original cells so glyphs cannot intersect the frozen ruling.
                room = col_width - font.getlength(value) - 12
                fraction = min(.98, max(.02, row_fraction + rng.uniform(-.35, .35)))
                x = 64 + col * col_width + 6 + int(room * fraction)
            elif seed is not None and not keep_rules:
                # Vary the left anchor and independent inter-item gaps.
                x = max(68, min(x + offset + rng.randint(-22, 22), 1208 - font.getlength(value)))
            box = draw.textbbox((x, y), value, font=font, anchor='lm')
            assert 64 <= box[0] < box[2] <= 1216
            assert 64 + row_index * row_height < box[1] < box[3] < 64 + (row_index + 1) * row_height
            draw.text((x, y), value, font=font, fill='black', anchor='lm')
            boxes.append(box)
            if row_index > 0:
                number_boxes.append(box)
        gaps = [right[0] - left[2] for left, right in zip(boxes, boxes[1:])]
        assert min(gaps) >= 8, (row_index, gaps)
        positions.append([box[0] for box in boxes])
        min_gaps.extend(gaps)
    glyph_pixels = int(np.count_nonzero(np.asarray(image)[:, :, 0] < 250))
    for row in range(len(rows) + 1):
        y = 64 + row * row_height
        draw.line((64, y, 1216, y), fill='black', width=1)
    if seed is None or keep_rules:
        for column in range(len(rows[0]) + 1):
            x = 64 + column * col_width
            draw.line((x, 64, x, 1216), fill='black', width=1)
    metrics = dict(rows=len(rows), columns=len(rows[0]), row_height=row_height,
                   mean_gap_px=float(np.mean(min_gaps)), min_gap_px=min(min_gaps),
                   mean_column_sd_px=float(np.std(positions, axis=0).mean()),
                   glyph_ink_px=glyph_pixels,
                   total_ink_px=int(np.count_nonzero(np.asarray(image)[:, :, 0] < 250)))
    return image, metrics, number_boxes


def render_control(rows, font, index, keep_rules=False):
    original, a, original_boxes = raster(rows, font)
    for attempt in range(100):
        seed = 20261209000 + 100 * index + attempt
        try:
            linear, b, linear_boxes = raster(rows, font, seed, keep_rules=keep_rules)
        except AssertionError:
            continue
        if b['mean_column_sd_px'] >= 8:
            assert a['glyph_ink_px'] == b['glyph_ink_px']
            if keep_rules:
                assert a['total_ink_px'] == b['total_ink_px']
                allowed = np.zeros((original.height, original.width), dtype=bool)
                for x0, y0, x1, y1 in original_boxes + linear_boxes:
                    allowed[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)] = True
                diff = np.asarray(original)[:, :, 0] != np.asarray(linear)[:, :, 0]
                assert np.any(diff) and not np.any(diff & ~allowed)
                b['changed_pixels_inside_numeric_boxes'] = int(np.count_nonzero(diff))
            return original, linear, a, b, seed
    raise ValueError(f'Could not validate the list layout for page {index}')


def digest(text):
    return hashlib.sha256(' '.join(text.split()).casefold().encode()).hexdigest()


def grams(text):
    words = text.casefold().split()
    return {' '.join(words[i:i+8]) for i in range(len(words)-7)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--development-only', action='store_true')
    parser.add_argument('--fixed-rules', action='store_true')
    args = parser.parse_args()
    if args.fixed_rules:
        global OUT
        OUT = OUT / ('fixed_ruling' if args.development_only else 'fixed_ruling_training')
    OUT.mkdir(exist_ok=True)
    font_path = Path(get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(font_path), 14)
    paragraph_font = ImageFont.truetype(str(font_path), 20)
    frozen = common.read(PROBE / 'dataset.json')
    para = common.read(FULL / 'para_dataset.json')
    tok = common.sc.tokenizer()
    eval_pages = [p for pages in common.cohort().values() for p in pages]
    eval_pages += list(common.jsonl(ROOT / 'exp_revision/outputs/stage2/causal_pages.jsonl'))
    eval_pages += list(common.jsonl(ROOT / 'ocr/p4_results/p4_pages.jsonl'))
    eval_sha = {common.sha(p['image']) for p in eval_pages}
    eval_text = [Path(p['truth']).read_text() for p in eval_pages]
    blocked_hash = {digest(t) for t in eval_text}
    blocked_grams = set().union(*(grams(t) for t in eval_text))
    training_text = {digest(Path(p['truth']).read_text()) for p in frozen['m0'] + frozen['cf'] + frozen['holdout'] + para}

    dev = OUT / 'layout_development'
    dev.mkdir(exist_ok=True)
    audit = []
    for i in range(20):
        rng = random.Random(2026121200 + i)
        nc = rng.randint(6, 8)
        rows = [rng.sample('harbor meadow copper autumn forest valley cedar orbit linen walnut silver planet amber willow ocean river'.split(), nc)]
        rows += [[rng.choice((str(n), f'{n:,}', f'-{n}', f'{n}.{rng.randrange(100):02d}'))
                  for n in (rng.randrange(1000, 10000000) for _ in range(nc))]
                 for _ in range(rng.randint(25, 30))]
        truth = '\n'.join(' '.join(row) for row in rows)
        assert digest(truth) not in training_text | blocked_hash and not grams(truth) & blocked_grams
        a, b, ma, mb, seed = render_control(rows, font, i, keep_rules=args.fixed_rules)
        checks = []
        for name, image in (('grid', a), ('linear', b)):
            image_path = dev / f'{i+1:02d}_{name}.png'
            image.save(image_path)
            assert common.sha(image_path) not in eval_sha
            (dev / f'{i+1:02d}_{name}.txt').write_text(truth)
            checks.append(common.targets(tok, (dev / f'{i+1:02d}_{name}.txt').read_text()))
        assert checks[0] == checks[1]
        pair = Image.new('RGB', (2592, 1280), 'white')
        pair.paste(a, (0, 0))
        pair.paste(b, (1312, 0))
        pair.save(dev / f'{i+1:02d}_pair.png')
        audit.append(dict(page=i+1, seed=seed, target_tokens=len(checks[0][0]), numeric_tokens=len(checks[0][1]), grid=ma, linear=mb))
    save(OUT / 'layout_development.json', audit)
    if args.development_only:
        return

    tables = OUT / 'linear_training'
    tables.mkdir(exist_ok=True)
    regenerated = OUT / 'para_restored'
    regenerated.mkdir(exist_ok=True)
    linear = []
    changed = []
    checked = {}
    for page in frozen['cf'] + frozen['m0'] + frozen['holdout'] + para:
        path = Path(page['truth'])
        if page['id'] not in checked:
            truth = path.read_text()
            assert common.sha(path) == page['text_sha256']
            assert digest(truth) not in blocked_hash and not grams(truth) & blocked_grams, page['id']
            assert common.targets(tok, truth) == (page['target_ids'], page['digit_token_indices'])
            source = Path(page['image'])
            if not source.exists():
                assert source.parent == FULL / 'para_training'
                source = regenerated / source.name
                image = Image.new('RGB', (1280, 1280), 'white')
                draw = ImageDraw.Draw(image)
                for j, line in enumerate(truth.splitlines()):
                    draw.text((64, 64 + (j + .5) * 27), line, font=paragraph_font, fill='black', anchor='lm')
                image.save(source)
            assert common.sha(source) == page['image_sha256'] and page['image_sha256'] not in eval_sha
            checked[page['id']] = (page['image_sha256'], page['text_sha256'], str(source))
        assert checked[page['id']][:2] == (page['image_sha256'], page['text_sha256'])
    for page in frozen['cf']:
        if page['kind'] != 'table':
            linear.append(page)
            continue
        truth = Path(page['truth']).read_text()
        rows = [row.split() for row in truth.splitlines()]
        assert all(len(row) == len(rows[0]) for row in rows)
        assert all(common.NUMBER.fullmatch(cell) for row in rows[1:] for cell in row)
        original, image, ma, mb, seed = render_control(rows, font, 100 + page['index'], keep_rules=args.fixed_rules)
        with Image.open(page['image']) as stored:
            assert original.tobytes() == stored.convert('RGB').tobytes(), page['id']
        target = tables / f'{page["id"]}.png'
        image.save(target)
        hashed = common.sha(target)
        assert hashed != page['image_sha256'] and hashed not in eval_sha
        linear.append(dict(page, image=str(target), image_sha256=hashed))
        changed.append(dict(page=page['id'], seed=seed, original_sha256=page['image_sha256'],
                            linear_sha256=hashed, grid=ma, linear=mb))
    assert len(changed) == len({p['linear_sha256'] for p in changed}) == 200
    differing = sum(a != b for a, b in zip(frozen['cf'], linear, strict=True))
    assert differing == 200
    plans = {'M0': frozen['m0'], 'M1-Para': [dict(p, image=checked[p['id']][2]) for p in para],
             'M1': frozen['cf'], 'M1-Linear': linear, 'monitor': frozen['holdout']}
    save(OUT / 'datasets.json', plans)
    save(OUT / 'layout_audit.json', dict(
        validated=len(checked), eval_image_hashes=len(eval_sha), font_sha256=common.sha(font_path),
        restored_para_images=len(list(regenerated.glob('*.png'))), identical_paragraphs=1400,
        fixed_ruling_and_headers=args.fixed_rules,
        training_seed_plan=[20261206, 20261207, 20261208],
        frozen_manifest_hashes={str(p.relative_to(ROOT)):common.sha(p) for p in
                                (PROBE / 'dataset.json', FULL / 'para_dataset.json')},
        supervision={k:dict(pages=len(v), tokens=sum(len(p['target_ids']) for p in v),
                            numeric_tokens=sum(len(p['digit_token_indices']) for p in v),
                            kinds=Counter(p['kind'] for p in v)) for k, v in plans.items()},
        tables=changed))
    print('Validated the original raster, target ids, leakage checks and all modified pages.', flush=True)


if __name__ == '__main__':
    main()
