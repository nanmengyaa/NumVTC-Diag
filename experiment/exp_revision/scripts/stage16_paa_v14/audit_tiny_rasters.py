"""Check numeric alignment changes survive the official Tiny raster resize."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parents[2] / 'outputs/stage16_paa_v14'
LAYOUT = OUT / 'fixed_ruling_training'


def raster(path):
    with Image.open(path) as image:
        assert image.size == (1280, 1280)
        resized = ImageOps.exif_transpose(image).convert('RGB').resize((512, 512))
        gray = ImageOps.pad(resized, (512, 512), color=(127, 127, 127))
        return np.asarray(gray)[:, :, 0]


def comparison(identifier, path_a, path_b):
    a, b = raster(path_a), raster(path_b)
    diff = np.abs(a.astype(np.int16)-b.astype(np.int16))
    return dict(
        page_id=identifier,
        pixels_changed=int(np.count_nonzero(diff)),
        pixels_changed_over8=int(np.count_nonzero(diff>8)),
        mean_pixel_difference=float(diff.mean()),
        stride16_cells_changed=int(np.count_nonzero(
            (diff>8).reshape(32,16,32,16).any(axis=(1,3)))),
        stride64_cells_changed=int(np.count_nonzero(
            (diff>8).reshape(8,64,8,64).any(axis=(1,3)))),
    )


def main():
    pairs = json.loads((LAYOUT/'datasets.json').read_text())
    rows = []
    for a, b in zip(pairs['M1'],pairs['M1-Linear'],strict=True):
        assert a['id']==b['id'] and a['target_ids']==b['target_ids']
        if a['kind']=='table':
            rows.append(comparison(a['id'],a['image'],b['image']))
    assert len(rows)==200 and all(r['pixels_changed_over8']>0 for r in rows)
    with (OUT/'layout_tiny_pixel_differences.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in list(rows[0])[1:]:
        x=[r[key] for r in rows]
        print(key, min(x), float(np.median(x)), max(x))


if __name__ == '__main__':
    main()
