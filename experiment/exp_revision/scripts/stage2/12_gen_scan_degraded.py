"""Create matched synthetic business briefs with reproducible scan perturbations."""
import random
import numpy as np
from PIL import Image, ImageFilter
from stage2_common import SEED, prereg, legacy, lines, write
from render_pages import render, save, wrap

SECTORS = ('cold storage', 'battery testing', 'freight booking', 'water monitoring',
           'warehouse software', 'network equipment', 'fleet maintenance',
           'food packaging', 'medical logistics', 'precision machining')
PLACES = ('Ashbrook', 'Briarwick', 'Cloudmere', 'Dalehurst', 'Elmwarden')
PRODUCTS = ('service hours', 'reported incidents', 'reconciled invoices', 'test runs',
            'warehouse receipts', 'processed orders', 'meter readings', 'trial units')
TEXT = (
    'The {place} office completed the quarterly review of its {sector} operations. '
    'The managers recorded {a} {product} before adjusting the work schedule for the next reporting cycle. '
    'A separate workbook listed {b} entries awaiting verification. The team agreed to retain those records until the next review.',
    'The service desk reported {a} requests and closed {b} of them during the reporting window. '
    'The {place} team reviewed the register line by line to identify where the process could be made easier to follow. '
    'The manager sent the revised description to the internal review committee.',
    'The {sector} team deferred {a} items after inspecting the queue. '
    'The supporting document listed {b} logged events and described the process used to resolve them. '
    'No changes to the classification scheme were approved for the next report.',
    'The purchasing team authorized a payment of ${a} for routine work and set aside ${b} for follow-up costs. '
    'The finance staff checked the supporting records and saved a copy with the rest of the budget documents.',
    'The warehouse processed {a} consignments during the review window. '
    'The records desk flagged {b} transactions for routine verification and circulated the notes to the operations team. '
    'The project manager asked that the next brief use the same format.',
    'The operations lead logged {a} units after an inventory review and reserved {b} spare components for a later shipment. '
    'The {place} office updated its running totals in the standard reporting workbook.',
    'The engineering team collected {a} readings during bench validation and set aside {b} observations for follow-up. '
    'Staff included a short discussion of the procedures and retained the recordings in a shared folder.',
    'The team forecast ${a} in service revenue and ${b} in travel costs for the next reporting period. '
    'The figures were copied into a draft brief that was scheduled for a routine review.',
    'The technology brief summarized {a} validation runs and {b} independent checks completed by the review team. '
    'The coordinator entered the working notes in the central register and requested a second check of the record.',
    'After the review, the office approved {a} new work orders and assigned {b} to the maintenance group. '
    'The {sector} briefing described the work estimates and identified who would record deviations during delivery.',
)


def degrade(img, seed, angle):
    noise = np.random.default_rng(seed).normal(0, 2, (1280, 1280, 1))
    pixels = np.asarray(img.filter(ImageFilter.GaussianBlur(.6)), dtype=np.float32)
    textured = Image.fromarray(np.uint8(np.clip(np.rint(pixels + noise), 0, 255)))
    return textured.rotate(angle, Image.Resampling.BICUBIC, fillcolor='white')


def main():
    prereg()
    historical = legacy('p4_prepare07')
    rng = random.Random(SEED + 12)
    pages = []
    for i in range(50):
        sector, place = SECTORS[i % 10], PLACES[i // 10]
        originals, shuffled, flags = [], [], []
        for pattern in rng.sample(TEXT, len(TEXT)):
            a, b = (str(rng.randrange(1300, 9800)) for _ in range(2))
            replacements = [historical.permute_number(n, rng) for n in (a, b)]
            opts = dict(place=place, sector=sector, product=rng.choice(PRODUCTS))
            originals += wrap(pattern.format(a=a, b=b, **opts))
            shuffled += wrap(pattern.format(a=replacements[0][0], b=replacements[1][0], **opts))
            flags += [v[1] for v in replacements]
        first, a = render(originals)
        second, b = render(shuffled)
        assert len(a) == len(b) == len(flags) == 20
        assert all(x['bbox'] == y['bbox'] and x['span'] == y['span'] for x, y in zip(a, b))
        angle, noise = rng.uniform(-1, 1), rng.getrandbits(63)
        for kind, img, rows, nums in [('original', first, originals, a), ('permuted', second, shuffled, b)]:
            for n, f in zip(nums, flags):
                n['permutable'] = f
            pages.append(save('scan', f'scan_{i:03d}_{kind}', i, kind, rows, degrade(img, noise, angle),
                              nums, angle_deg=angle, noise_seed=noise))
    lines('scan_pages.jsonl', pages)
    write('scan_geometry.json', dict(pairs=50, pages=100, matched_boxes=1000, gaussian_blur=.6, noise_sigma=2))
    print('Scan geometry and shared noise/rotation PASS', len(pages), flush=True)


if __name__ == '__main__':
    main()
