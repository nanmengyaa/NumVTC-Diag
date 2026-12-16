"""Isolated paths and frozen OCR helper imports."""
import os
import sys
import json
from pathlib import Path
from importlib import import_module
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_method_probe/outputs/probe_b'
SEED = 20261206
os.environ['HF_MODULES_CACHE'] = str(OUT/'hf_modules')
os.environ['MPLCONFIGDIR'] = str(OUT/'matplotlib')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'exp_revision/scripts/stage2'))
import stage2_common as sc
sc.OUT = OUT
from stage2_common import DS, NUMBER, legacy, jsonl, read, sha
from gpu_guard import require_free
ocr = import_module('21_run_ocr')

def write(name, obj):
    sc.write(name, obj)

class Runner(ocr.Runner):
    def infer_options(self, mode, anti=False):
        return dict(super().infer_options(mode, anti), output_path=str(OUT/'scratch'))
