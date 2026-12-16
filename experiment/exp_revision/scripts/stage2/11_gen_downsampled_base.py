"""Render a fixed bicubic 1280→512→1024 pixel intervention."""
from PIL import Image
from stage2_common import OUT, lines, prereg, sha, validation


def main():
    prereg()
    dest = OUT / 'pages/downsampled'
    dest.mkdir(exist_ok=True, parents=True)
    pages = []
    for page in validation():
        path = dest / (page['id'] + '.png')
        with Image.open(page['image']) as src:
            assert src.size == (1280, 1280)
            img = src.convert('RGB').resize((512, 512), Image.Resampling.BICUBIC)
            img.resize((1024, 1024), Image.Resampling.BICUBIC).save(path)
        pages.append(dict(page, source_image=page['image'], image=str(path), image_sha256=sha(path),
                          source_image_sha256=sha(page['image']), truth_sha256=sha(page['truth'])))
    lines('downsampled_pages.jsonl', pages)
    print('Verified bicubic inputs and output hashes', len(pages), flush=True)


if __name__ == '__main__':
    main()
