"""Read-only access to the frozen OCR artifacts and shared page bootstrap."""
import csv
import hashlib
import json
import re
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get('P4_REVISION_OUTPUT_DIR', ROOT / 'exp_revision/outputs/stage1_v3')).resolve()
OUT.relative_to((ROOT / 'exp_revision/outputs').resolve())
OUT.mkdir(parents=True, exist_ok=True)
TASK04 = ROOT / "ocr2/p4_results"
TASK05 = ROOT / "ocr3/p4_results"
TASK06 = ROOT / "ocr4/p4_results"
TASK07 = ROOT / "ocr5/p4_results"
MODELS = ("deepseek", "qwen", "deepseek2")
MODE = dict(deepseek="Tiny", qwen="Q576", deepseek2="D768")
NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
BOOT = 5000
SEED = 20261103


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(name, data):
    path = OUT / name
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(path)
    print(path, flush=True)


def write_csv(name, rows):
    if not rows:
        raise ValueError(f"No rows for {name}")
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)
    print(path, len(rows), flush=True)


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        assert k not in result, k
        result[k] = row
    return result


def failed(row):
    assert row["runaway"] == (row["repeat_31gram"] or row["length_over2x"])
    return row["runaway"] or row["truncated"]


def substitution(number):
    return number["status"] in ("format_substitution", "other_substitution")


def norm(text):
    return re.sub(r"[,\s]", "", text)


def triple(model):
    groups = {
        kind: index(rows, lambda row: row["page_index"])
        for kind, rows in load(TASK07 / f"p4_aligned07_{model}.json").items()
    }
    pages = sorted(groups["original"])
    assert all(sorted(group) == pages for group in groups.values())
    valid = {page for page in pages if not any(failed(group[page]) for group in groups.values())}
    return groups, pages, valid


def paragraph_truth():
    result = {}
    for path in (TASK06 / "p4_pages_pairs.jsonl", TASK07 / "p4_pages_permuted.jsonl"):
        for row in jsonl(path):
            kind = "random" if row["kind"] == "replaced" else row["kind"]
            result[kind, row["index"]] = Path(row["truth"]).read_text(encoding="utf-8")
    return result


@lru_cache(maxsize=None)
def cohort_pages(model, dataset, kind, mode, scope):
    """Include zero-error/zero-emission pages in page-cluster resampling."""
    if dataset == 'paragraph_task07':
        groups, _, valid = triple(model)
        rows = list(groups[kind].values())
        if scope in ('triple_valid', 'valid_triple'):
            rows = [r for r in rows if r['page_index'] in valid]
    else:
        path = (TASK04 / 'p4_aligned_deepseek.jsonl' if dataset == 'paragraph_task04'
                else TASK05 / 'p4_aligned_tables.jsonl')
        recorded_kind = 'replaced' if kind == 'random' else kind
        rows = [r for r in jsonl(path) if r['mode'] == mode and r['kind'] == recorded_kind]
    if scope == 'condition_valid':
        rows = [r for r in rows if not failed(r)]
    return tuple(sorted(r['page_id'] for r in rows))


def cluster_draws(n, seed=SEED):
    if not n:
        return np.zeros((BOOT + 1, 0), dtype=int)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n, size=(BOOT, n))
    return np.vstack([np.ones(n, dtype=int), [np.bincount(p, minlength=n) for p in picks]])


def ratio(num, den):
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)


def interval(values):
    values = np.asarray(values)
    finite = values[1:][np.isfinite(values[1:])]
    lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) else (None, None)
    return dict(value=float(values[0]) if np.isfinite(values[0]) else None,
                low=lo, high=hi, finite_bootstrap=len(finite))


def job_id(prefix, candidate):
    return hashlib.sha256((prefix + "\0" + candidate).encode()).hexdigest()
