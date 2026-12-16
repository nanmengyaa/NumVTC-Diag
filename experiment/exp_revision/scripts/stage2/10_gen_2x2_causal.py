"""Construct 120 fixed four-version groups with exactly matched target crops."""
import random
import numpy as np
from render_pages import render, save, wrap, FONT_PATH
from stage2_common import SEED, lines, prereg, tokenizer, write, sha

TOPICS = ('year_anniversary', 'amount_subtotal', 'year_sequence')
NAMES = ('Avenmar', 'Brindleholt', 'Cairnwick', 'Dovenmere', 'Evernock',
         'Fallowick', 'Glenwarren', 'Hatherlow', 'Iverlake', 'Jasperfen',
         'Kestrelby', 'Larkhaven', 'Mardenfell', 'Northmere', 'Orchenset',
         'Pevern', 'Quillford', 'Ravenholt', 'Sablewick', 'Tarnwell',
         'Umberford', 'Vesperleigh', 'Wrenstead', 'Yarrowgate', 'Zephyrdown')
TEAMS = ('Archive', 'Works', 'Guild', 'Trust', 'Studio', 'Office', 'Council',
         'Group', 'Network', 'Collective', 'Lab', 'Registry', 'Bureau', 'Cooperative')
FILLER = (
    'The clerk was preparing the public record for an internal review of the archive.',
    'The project team requested a plain text note that could be checked against the register.',
    'The editor opened the working file during a routine review of the office records.',
    'The review team prepared a brief entry for the records retained by the operations office.',
    'The staff copied a short record into the workbook used for monthly internal review.',
    'The department asked the records desk to prepare a clean copy of the relevant entry.',
    'The operations coordinator reviewed the handwritten draft before releasing the summary.',
    'The auditor opened the latest draft and marked the entry for an independent check.',
    'The administrative team was preparing the document for a meeting of the review panel.',
)
ENDING = (
    'The support team retained the entry with the working documents for later reference.',
    'The final entry was filed with the other records in the shared review folder.',
    'The working copy remained at the records desk for the next routine review.',
    'The staff retained the completed note as a separate record for the project team.',
    'The clerk set the finished copy aside for an independent check by another reviewer.',
    'The entry was kept with the rest of the material gathered for the internal audit.',
)


def slot(rng, topic, name, used):
    while True:
        if topic == 'amount_subtotal':
            fixed = rng.choice(range(1200, 3000, 50))
            a, b = rng.sample(range(4100, 8900, 50), 2)
            if abs(a-b) > 1200:
                continue
            cue = lambda n: (
                f'The ledger records ${fixed} for materials and ${n-fixed} for labor. '
                'These are the only two entries, and the clerk adds them for the subtotal.')
            target = lambda n: f'The two entries for {name} totaled ${n} before tax.'
        elif topic == 'year_anniversary':
            a, b = rng.sample(range(1980, 2019), 2)
            if abs(a-b) > 10:
                continue
            anniversary = rng.choice((10, 15, 20, 25, 30))
            cue = lambda n: (
                f'The office marked exactly {anniversary} years of operation in {n+anniversary}. '
                'The anniversary was measured from the year the organization first opened.')
            target = lambda n: f'The {name} opened in {n} and kept its original charter.'
        else:
            start = rng.choice((1975, 1985, 1995, 2005))
            a, b = rng.sample(range(start, start+12), 2)
            cue = lambda n: (
                f'The two entries directly before the review year dated from {n-2} and {n-1}. '
                'The review followed those entries in the next calendar year without a gap.')
            target = lambda n: f'The {name} held its scheduled review in {n} at the main office.'
        if not {a, b} & used and len(cue(a)) == len(cue(b)):
            used.update((a, b))
            return a, b, [cue(a), cue(b)], target


def main():
    prereg()
    rng = random.Random(SEED)
    tok = tokenizer()
    pages = []
    for group in range(120):
        topics = list(TOPICS) * 2
        rng.shuffle(topics)
        setups = []
        used = set()
        names = rng.sample(NAMES, len(topics))
        for label, topic in zip(names, topics):
            name = f'{label} {rng.choice(TEAMS)}'
            a, b, cues, target = slot(rng, topic, name, used)
            setups.append((topic, a, b, tuple(wrap(cue) for cue in cues), target,
                           wrap(rng.choice(FILLER)), wrap(rng.choice(ENDING))))
        variants = {}
        for ctx in (0, 1):
            for printed in (0, 1):
                rows, targets = [], {}
                for topic, a, b, cues, target, opening, ending in setups:
                    assert len(cues[0]) == len(cues[1]), cues
                    rows.extend(opening)
                    rows.extend(cues[ctx])
                    target_line = target((a, b)[printed])
                    assert wrap(target_line) == [target_line]
                    targets[len(rows)] = dict(topic=topic, a=str(a), b=str(b), slot=len(targets))
                    rows.append(target_line)
                    rows.extend(ending)
                img, numbers = render(rows)
                target_numbers = [dict(n, **targets[n['row']], number_index=i)
                                  for i, n in enumerate(numbers) if n['row'] in targets]
                assert len(target_numbers) == 6
                count = len(tok.encode('\n'.join(rows), add_special_tokens=False))
                assert 400 <= count <= 600, (group, ctx, printed, count)
                variants[ctx, printed] = img, rows, numbers, target_numbers, count
        for printed in (0, 1):
            left, _, _, first, _ = variants[0, printed]
            right, _, _, second, _ = variants[1, printed]
            for a, b in zip(first, second):
                assert a['bbox'] == b['bbox'] and a['crop'] == b['crop'] and a['text'] == b['text']
                pixels = np.asarray(left.crop(a['crop']))
                assert pixels.min() < 255 and np.array_equal(pixels, np.asarray(right.crop(b['crop'])))
        for (ctx, printed), (image, rows, numbers, targets, nt) in variants.items():
            kind = f'ctx{"AB"[ctx]}_print{"AB"[printed]}'
            pages.append(save('causal', f'causal_{group:03d}_{kind}', group, kind,
                              rows, image, numbers, targets=targets, ctx=ctx, printed=printed, text_tokens=nt))
        if group % 30 == 0:
            print('Verified four-version groups', group + 1, flush=True)
    assert len(pages) == 480
    lines('causal_pages.jsonl', pages)
    write('causal_geometry.json', dict(groups=120, pages=480, targets_per_page=6, pixel_checks=1440,
                                      token_min=min(p['text_tokens'] for p in pages),
                                      token_max=max(p['text_tokens'] for p in pages), font_sha256=sha(FONT_PATH)))
    print('Geometry PASS', len(pages), flush=True)


if __name__ == '__main__':
    main()
