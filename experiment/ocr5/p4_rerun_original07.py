from p4_common import *
import argparse,json,time
from p4_runner import Runner
SRC=(ROOT.parent/'ocr4')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--mode',required=True);args=ap.parse_args()
 pages=[p for p in read(SRC/'p4_results/p4_pages_pairs.jsonl') if p['kind']=='original']
 dest=OUT/f'p4_outputs_{args.model}_original07.jsonl';done={r['key'] for r in read(dest)} if dest.exists() else set();engine=Runner(args.model)
 with dest.open('a',buffering=1,encoding='utf-8') as f:
  for j in range(0,len(pages),4):
   batch=[p for p in pages[j:j+4] if f'{args.model}:{args.mode}:free:{p["id"]}' not in done]
   if not batch:continue
   rows=engine.run_batch(batch,args.mode)
   for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');done.add(r['key'])
   print('RERUN',args.model,args.mode,len(done),'/',len(pages),flush=True)
 write(OUT/f'p4_rerun_original07_{args.model}.json',dict(model=args.model,mode=args.mode,rows=len(done),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),passed=len(done)==len(pages)))
 assert len(done)==len(pages)
if __name__=='__main__':main()
