"""Read frozen resources and isolate every new write under Probe B-Full."""
import importlib
import os
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_method_probe/outputs/probe_b_full'
HISTORY = OUT.with_name('probe_b')
SEED = 20261206
os.environ['HF_MODULES_CACHE'] = str(OUT/'hf_modules')
os.environ['MPLCONFIGDIR'] = str(OUT/'matplotlib')
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'exp_revision/scripts/stage2'))
import stage2_common as sc
from stage2_common import DS, NUMBER, jsonl, legacy, read, sha
sc.OUT = OUT
from gpu_guard import require_free
ocr = importlib.import_module('21_run_ocr')
sys.path.append(str(ROOT/'exp_method_probe/scripts/probe_b'))

METHODS = ('Tiny','Base','M0','M1-Para','M1','M2','M1-2ep','M1-Proj')
ADAPTED = METHODS[2:]
SLICES = ('validation','permuted','serif','tables','scan')

def write(name, obj):
    sc.write(name, obj)

class Runner(ocr.Runner):
    def infer_options(self, mode, anti=False):
        return dict(super().infer_options(mode, anti), output_path=str(OUT/'scratch'))

def cohort():
    groups = dict(validation=sc.validation(), permuted=sc.training(),
                  serif=list(jsonl(ROOT/'ocr3/p4_results/p4_pages_serif.jsonl')),
                  tables=list(jsonl(ROOT/'ocr3/p4_results/p4_pages_table.jsonl')),
                  scan=list(jsonl(ROOT/'exp_revision/outputs/stage2/scan_pages.jsonl')))
    assert [len(p) for p in groups.values()]==[400,400,400,120,100]
    return groups

def adapter(mode):
    return (HISTORY if mode in ('M0','M1','M2') else OUT)/mode/'adapter.pt'

from model import attach, batch, merge, training_mode, targets

def require_disk():
    free=shutil.disk_usage(OUT).free
    if free<4*2**30:
        print(f'Data storage below 4 GiB ({free} bytes). Pausing at a completed batch.',flush=True)
        raise SystemExit(75)
