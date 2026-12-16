import os
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import json,hashlib,datetime,re
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'p4_results';OUT.mkdir(exist_ok=True)
LOG=ROOT/'p4_logs';LOG.mkdir(exist_ok=True)
MODEL=(Path(__file__).resolve().parents[1] / 'ocr/p4_models/p4_deepseek_ocr')
QMODEL=(Path(__file__).resolve().parents[1].parent / 'models/p1_task14_qwen2_5_vl_7b')
SEED=20261030
MODES=dict(Tiny=512,Small=640,Base=1024)
BUDGETS=dict(Tiny=64,Small=100,Base=256)
NUMBER=re.compile(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
def read(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def verify():
 x=json.loads((OUT/'p4_frozen.json').read_text())
 for p,h in x['files'].items():assert sha(ROOT/p)==h,p
def gpu_record():
 import subprocess
 x=dict(time=stamp(),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.free,utilization.gpu','--format=csv'],text=True))
 with (LOG/'p4_gpu_checks.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
 return x
def norm(s):return ' '.join(s.split())
def fmt_number(s):return re.sub(r'\d','D',s)
