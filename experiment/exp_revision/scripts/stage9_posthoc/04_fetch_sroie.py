#!/usr/bin/env python3
"""Fetch only receipt data from the version-4 SROIE mirror, never bundled weights."""
import argparse
import concurrent.futures
import pathlib
import re
import urllib.request
import zipfile

URL = 'https://www.kaggle.com/api/v1/datasets/download/urbikn/sroie-datasetv2?datasetVersionNumber=4'
SIZE = 874643738
TAIL = 1024 * 1024


def fetch(low, high):
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL, headers={'Range': f'bytes={low}-{high}'})
            with urllib.request.urlopen(req, timeout=50) as stream:
                assert stream.headers['Content-Range'] == f'bytes {low}-{high}/{SIZE}'
                data = stream.read()
                assert len(data) == high - low + 1
                return low, data
        except (OSError, AssertionError):
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=pathlib.Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    # Sparse ZIP: central directory and receipt members occupy the written extents.
    archive = root / 'sroie_receipts_sparse.zip'
    with archive.open('wb') as stream:
        offset, data = fetch(SIZE - TAIL, SIZE - 1)
        stream.seek(offset)
        stream.write(data)
    with zipfile.ZipFile(archive) as bundle:
        members = [m for m in bundle.infolist()
                   if re.fullmatch(r'SROIE2019/(train|test)/(box|entities|img|key)/[^/]+', m.filename)]
        assert members
        ordered = sorted(bundle.infolist(), key=lambda m: m.header_offset)
        bound = {a.header_offset: b.header_offset - 1 for a, b in zip(ordered, ordered[1:])}
    blocks = []
    for member in sorted(members, key=lambda m: m.header_offset):
        low, high = member.header_offset, bound.get(member.header_offset, SIZE - 1)
        if blocks and low == blocks[-1][1] + 1 and high - blocks[-1][0] < 4 * 1024**2:
            blocks[-1] = (blocks[-1][0], high)
        else:
            blocks.append((low, high))
    print(f'{len(members)} members; {len(blocks)} range requests', flush=True)
    with archive.open('r+b') as stream, concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for number, (low, data) in enumerate(pool.map(lambda b: fetch(*b), blocks), 1):
            stream.seek(low)
            stream.write(data)
            if number % 20 == 0:
                print(f'{number}/{len(blocks)} ranges', flush=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in members:
            # Leave test annotation contents unread until test IDs and scoring are frozen.
            if '/test/' in member.filename and '/img/' not in member.filename:
                continue
            bundle.extract(member, root)
    print('Development and test images extracted. Test annotation payloads not extracted.', flush=True)


if __name__ == '__main__':
    main()
