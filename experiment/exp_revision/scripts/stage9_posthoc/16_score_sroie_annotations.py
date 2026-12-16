#!/usr/bin/env python3
"""Transcode legacy annotation bytes before invoking the frozen SROIE scorer."""
from collections import Counter
from importlib import import_module


def main():
    score = import_module('05_score_sroie')
    score.verify()
    load_page = score.load_page
    legacy_boxes = Counter()

    def load_annotation(box, fields):
        try:
            box.decode('utf-8-sig')
        except UnicodeDecodeError:
            legacy_boxes.update(f'{byte:02x}' for byte in box if byte >= 128)
            box = box.decode('cp1252').encode('utf-8')
        return load_page(box, fields)

    score.load_page = load_annotation
    score.compute()
    score.write(score.OUT / 'annotation_encoding_audit.json', {
        'default': 'UTF-8 with optional BOM',
        'fallback': 'strict Windows-1252 to UTF-8 for box annotation decoding failures',
        'legacy_box_count': int(bool(legacy_boxes)),
        'legacy_non_ascii_bytes': dict(legacy_boxes),
        'frozen_protocol_sha256': score.sha(score.PROTOCOL),
    })


if __name__ == '__main__':
    main()
