from p4_common import *
import argparse,json
from p4_runner import Runner
from p4_validation07 import check_gpu,replay,official,SRC
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--mode',required=True);args=ap.parse_args()
 gpu=check_gpu(args.model)
 pages=read(OUT/'p4_pages_permuted.jsonl')
 # Keep preliminary output separate: an earlier attempt did not run the
 # required official five-page preflight before its formal generation.
 dest=OUT/f'p4_outputs_{args.model}_permuted_validated_gpu{gpu["index"]}.jsonl'
 write(OUT/f'p4_execution07_{args.model}.json',dict(started=stamp(),gpu=gpu,model=args.model,mode=args.mode,source=str(dest),code={str(p):sha(p) for p in ROOT.glob('p4_*.py')}))
 done={r['key'] for r in read(dest)} if dest.exists() else set();engine=Runner(args.model)
 reuse=replay(engine,args.mode);official(engine,args.mode,pages)
 oldgpu=json.loads((SRC/f'p4_results/p4_gpu_{args.model}.json').read_text())
 use_original_rerun=(not reuse['passed']) or gpu['uuid']!=oldgpu['uuid']
 if use_original_rerun:
  sourcepages=[p for p in read(SRC/'p4_results/p4_pages_pairs.jsonl') if p['kind']=='original']
  original_dest=OUT/f'p4_outputs_{args.model}_original_validated07_gpu{gpu["index"]}.jsonl'
  olddone={r['key'] for r in read(original_dest)} if original_dest.exists() else set()
  with original_dest.open('a',buffering=1) as f:
   for start in range(0,len(sourcepages),4):
    batch=sourcepages[start:start+4]
    if all(f'{args.model}:{args.mode}:free:{p["id"]}' in olddone for p in batch):continue
    for r in engine.run_batch(batch,args.mode):f.write(json.dumps(r,ensure_ascii=False)+'\n');olddone.add(r['key'])
    print('ORIGINAL_RERUN',args.model,len(olddone),'/ 200',flush=True)
  assert len(olddone)==200
 else:original_dest=SRC/f'p4_results/p4_outputs_{args.model}.jsonl'
 write(OUT/f'p4_original_selection07_{args.model}.json',dict(reused=not use_original_rerun,source=str(original_dest),gpu=gpu,exact_batch_check_passed=reuse['passed'],reason='Replay mismatch or changed physical GPU' if use_original_rerun else 'Exact same-GPU batch replay passed'))
 with dest.open('a',buffering=1,encoding='utf-8') as f:
  for j in range(0,len(pages),4):
   batch=[p for p in pages[j:j+4] if f'{args.model}:{args.mode}:free:{p["id"]}' not in done]
   if not batch:continue
   rows=engine.run_batch(batch,args.mode)
   for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');done.add(r['key'])
   print('PERMUTED',args.model,args.mode,len(done),'/',len(pages),flush=True)
 write(OUT/f'p4_permuted_run_{args.model}.json',dict(model=args.model,mode=args.mode,rows=len(done),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),source=str(dest),passed=len(done)==len(pages)))
 assert len(done)==len(pages)
 from p4_analyze07 import load_rows,compute
 compute(args.model,load_rows(args.model))
 from p4_priors07 import score
 score(args.model,engine)
 print('MODEL07_COMPLETE',args.model,flush=True)
if __name__=='__main__':main()
