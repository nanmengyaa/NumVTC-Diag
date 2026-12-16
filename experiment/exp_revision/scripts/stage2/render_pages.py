"""Match the original 1280 px canvas, font, margin and line advance."""
import math
from pathlib import Path
import matplotlib
from PIL import Image, ImageDraw, ImageFont
from stage2_common import NUMBER, OUT, sha

FONT_PATH = Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'
FONT = ImageFont.truetype(str(FONT_PATH), 20)
assert len({FONT.getlength(str(d)) for d in range(10)}) == 1


def wrap(text):
    result = []
    current = ''
    for word in text.split():
        candidate = (current + ' ' + word).strip()
        if current and FONT.getlength(candidate) > 1152:
            result.append(current)
            current = word
        else:
            current = candidate
    return result + [current] if current else result


def render(rows):
    assert len(rows) * 27 <= 1152 and all(FONT.getlength(r) <= 1152 for r in rows)
    img = Image.new('RGB', (1280, 1280), 'white')
    draw = ImageDraw.Draw(img)
    numbers = []
    offset = 0
    for row, content in enumerate(rows):
        y = 64 + (row + .5) * 27
        draw.text((64, y), content, font=FONT, fill='black', anchor='lm')
        for m in NUMBER.finditer(content):
            x = 64 + FONT.getlength(content[:m.start()])
            right = x + FONT.getlength(m.group())
            numbers.append(dict(text=m.group(), row=row, y=y/1280,
                                bbox=[x, y-13.5, right, y+13.5],
                                crop=[math.floor(x), math.floor(y-13.5), math.ceil(right), math.ceil(y+13.5)],
                                span=[offset+m.start(), offset+m.end()]))
        offset += len(content) + 1
    return img, numbers


def save(dataset, page_id, index, kind, rows, img, numbers, **meta):
    directory = OUT / 'pages' / dataset
    directory.mkdir(exist_ok=True, parents=True)
    image = directory / (page_id + '.png')
    truth = directory / (page_id + '.txt')
    img.save(image)
    truth.write_text('\n'.join(rows), encoding='utf-8')
    return dict(id=page_id, index=index, kind=kind, image=str(image), truth=str(truth),
                image_sha256=sha(image), truth_sha256=sha(truth), numbers=numbers, **meta)
