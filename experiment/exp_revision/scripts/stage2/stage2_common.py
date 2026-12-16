"""Read frozen inputs and write stage 2 artifacts under its dedicated directory."""
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_revision/outputs/stage2'
SCRIPT = Path(__file__).resolve().parent
SEED = 20261203
NUMBER = re.compile(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
DS = ROOT / 'ocr/p4_models/p4_deepseek_ocr'
DS2 = ROOT / 'ocr5/p4_models/p4_deepseek_ocr2'
QWEN = ROOT.parent / 'models/p1_task14_qwen2_5_vl_7b'
os.environ.setdefault('HF_MODULES_CACHE', str(OUT / 'hf_modules'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read(name):
    return json.loads(Path(name).read_text(encoding='utf-8'))


def write(name, value):
    atomic(name, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def atomic(name, content):
    path = OUT / name
    assert path.resolve().is_relative_to(OUT)
    path.parent.mkdir(exist_ok=True, parents=True)
    staging = path.with_suffix(path.suffix + '.tmp')
    staging.write_text(content, encoding='utf-8')
    staging.replace(path)


def lines(name, rows):
    atomic(name, ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prereg():
    rule = OUT / 'PREREGISTERED_RULES.md'
    assert sha(rule) == (OUT / 'PREREGISTERED_RULES.sha256').read_text().split()[0]
    return sha(rule)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(DS, trust_remote_code=True, local_files_only=True)


def legacy(file, stage='ocr5'):
    """Import a historical module without invoking its command-line entry point."""
    directory = ROOT / stage
    sys.path.insert(0, str(directory))
    previous = sys.modules.pop('p4_common', None)
    try:
        spec = importlib.util.spec_from_file_location(f'stage2_{stage}_{file}', directory / (file + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)
        sys.modules.pop('p4_common', None)
        if previous is not None:
            sys.modules['p4_common'] = previous


def validation():
    data = [p for p in jsonl(ROOT / 'ocr2/p4_results/p4_pages.jsonl') if p['kind'] in ('original', 'replaced')]
    assert len(data) == 400 and {p['split'] for p in data} == {'validation'}
    return sorted(data, key=lambda p: (p['index'], p['kind']))


def training():
    originals = {p['index']: p for p in jsonl(ROOT / 'ocr4/p4_results/p4_pages_pairs.jsonl') if p['kind'] == 'original'}
    shuffled = {p['index']: p for p in jsonl(ROOT / 'ocr5/p4_results/p4_pages_permuted.jsonl')}
    assert len(originals) == len(shuffled) == 200 and originals.keys() == shuffled.keys()
    assert all(p['geometry_ok'] for p in shuffled.values())
    pages = []
    for i in sorted(originals):
        original, changed = originals[i], shuffled[i]
        assert len(original['numbers']) == len(changed['numbers'])
        keep = [n['permutable'] for n in changed['numbers']]
        for page in (original, changed):
            pages.append(dict(page, numbers=[dict(n, permutable=k) for n, k in zip(page['numbers'], keep)]))
    return pages
