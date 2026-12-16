"""Exact old batch replay and official decode preflight, before new inference."""
from p4_common import *
import subprocess
SRC=(ROOT.parent/'ocr4')
def check_gpu(tag):
 physical=os.environ['CUDA_VISIBLE_DEVICES'];assert physical.isdigit()
 snapshot=gpu_record()
 fields=subprocess.check_output(['nvidia-smi',f'--id={physical}','--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
 processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
 assert not any(line.startswith(fields[1]+',') for line in processes.splitlines()),('GPU has another process; wait or select an empty card',physical)
 assert int(fields[-1])>=(36000 if tag=='qwen' else 23000),fields
 record=dict(index=int(fields[0]),uuid=fields[1],name=fields[2],free_before_load_MiB=int(fields[-1]),time=stamp())
 write(OUT/f'p4_gpu07_{tag}.json',record);return record
def replay(engine,mode):
 tag=engine.name;pages={p['id']:p for p in read(SRC/'p4_results/p4_pages_pairs.jsonl')};reference=[]
 with (SRC/f'p4_results/p4_outputs_{tag}.jsonl').open() as f:
  for line in f:
   r=json.loads(line)
   if r['mode']==mode:reference.append(r)
   if len(reference)==8:break
 assert len(reference)==8 and all(r['batch_size']==4 for r in reference)
 batches=[[pages[r['page_id']] for r in reference[start:start+4]] for start in (0,4)]
 fresh=[]
 for batch in batches:fresh.extend(engine.run_batch(batch,mode))
 mismatches=[]
 for r,old in zip(fresh,reference):
  assert r['page_id']==old['page_id']
  if r['kind']!='original':continue
  for field in ['text','tokens','new_tokens','runaway','truncated','visual_tokens_including_separators']:
   if r[field]!=old[field]:mismatches.append(dict(page=r['page_id'],field=field))
 result=dict(model=tag,mode=mode,gpu=os.environ['CUDA_VISIBLE_DEVICES'],batches=[[p['id'] for p in b] for b in batches],original_pages_checked=4,passed=not mismatches,mismatches=mismatches,method='Replay actual first two four-page batches, including intervening random pages; compare original-page token IDs and full saved token statistics exactly.')
 write(OUT/f'p4_reuse_exact07_{tag}.json',result)
 with (OUT/f'p4_reuse_exact_outputs07_{tag}.jsonl').open('w',encoding='utf-8') as f:
  for r in fresh:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 return result
def official(engine,mode,pages):
 dest=OUT/f'p4_official_smoke07_{engine.name}.jsonl';rows=[]
 for page in pages[:5]:rows.append(engine.run(page,mode))
 with dest.open('w',encoding='utf-8') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 assert len(rows)==5 and all(r['token_text_exact'] for r in rows)
 result=dict(model=engine.name,mode=mode,passed=True,n_pages=5,pages=[r['page_id'] for r in rows],time=stamp(),method='Official infer captures raw greedy generation scores and independently decodes official response; exact text comparison (outer whitespace normalized for DeepSeek as task06).')
 write(OUT/f'p4_official_smoke07_{engine.name}.json',result);return result
