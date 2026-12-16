"""Resumable task05 inference; fixed model/device; smoke before full outputs."""
from p4_common import *
import argparse,subprocess,time

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['qwen','deepseek','deepseek2'],required=True);ap.add_argument('--manifest',default=str(OUT/'p4_pages_reused.jsonl'));ap.add_argument('--modes',nargs='+',required=True);ap.add_argument('--tag',required=True);ap.add_argument('--probe',action='store_true');args=ap.parse_args()
 import fcntl
 lock=(OUT/f'p4_run_{args.tag}.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX)
 verify()
 progress=OUT/f'p4_progress_{args.tag}_formal.json'
 if progress.exists():
  completed=json.loads(progress.read_text(encoding='utf-8'))
  if completed['done']==completed['total'] and completed['total']>0:
   print('ALREADY_COMPLETE',args.tag,flush=True);return
 gpu_record();physical=os.environ['CUDA_VISIBLE_DEVICES'];assert physical.isdigit()
 assignment=OUT/f'p4_gpu_{args.model}.json'
 gpu=subprocess.check_output(['nvidia-smi',f'--id={physical}','--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
 assert int(gpu[-1])>=(36000 if args.model=='qwen' else 20000),('Free memory before load',gpu)
 if assignment.exists():assert json.loads(assignment.read_text(encoding='utf-8'))['uuid']==gpu[1],('model must keep same physical GPU',gpu)
 else:write(assignment,dict(index=int(gpu[0]),uuid=gpu[1],name=gpu[2],first_load=stamp()))
 from p4_runner import Runner
 engine=Runner(args.model);pages=read(args.manifest)
 smoke_pages=sorted([p for p in pages if p['kind']=='original'],key=lambda p:p['index'])[:5]
 if len(smoke_pages)<5:smoke_pages=pages[:5]
 def execute(pages,dest,modes,stage):
  done={r['key'] for r in read(dest)} if dest.exists() else set()
  expected=len(pages)*len(modes)
  if args.model=='qwen' or stage=='formal':
   with dest.open('a',buffering=1,encoding='utf-8') as f:
    for mode in modes:
     pending=[p for p in pages if f"{args.model}:{mode}:free:{p['id']}" not in done]
     batch_size=4
     for j in range(0,len(pending),batch_size):
      records=engine.run_batch(pending[j:j+batch_size],mode)
      for rec in records:
       f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n');done.add(rec['key'])
      write(OUT/f'p4_progress_{args.tag}_{stage}.json',dict(time=stamp(),done=len(done),total=expected,last_key=rec['key'],last_seconds=rec['seconds'],gpu=physical))
      print(stamp(),stage,rec['key'],'batch_seconds',round(rec['batch_seconds'],2),'done',len(done),'/',expected,flush=True)
   assert len(done)==expected
   return read(dest)
  with dest.open('a',buffering=1,encoding='utf-8') as f:
   for page in pages:
    for mode in modes:
     key=f"{args.model}:{mode}:free:{page['id']}"
     if key in done:continue
     try:rec=engine.run(page,mode)
     except Exception as e:
      if not args.probe or stage!='smoke':raise
      import traceback
      rec=dict(key=key,page_id=page['id'],mode=mode,probe_error=repr(e),visual_tokens_including_separators=engine.last_image_tokens,traceback=traceback.format_exc())
      print('PROBE_ERROR',key,repr(e),flush=True)
     f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n');done.add(key)
     write(OUT/f'p4_progress_{args.tag}_{stage}.json',dict(time=stamp(),done=len(done),total=expected,last_key=key,last_seconds=rec.get('seconds'),gpu=physical))
     print(stamp(),stage,key,'seconds',round(rec.get('seconds',0),2),'done',len(done),'/',expected,flush=True)
  assert len(done)==expected,(stage,len(done),expected)
  return read(dest)
 smoke=execute(smoke_pages,OUT/f'p4_outputs_{args.tag}_smoke.jsonl',args.modes,'smoke')
 assert len(smoke)==5*len(args.modes)
 if not args.probe:assert all(r['token_text_exact'] for r in smoke)
 if args.probe:
  from p4_align import analyze
  pd={p['id']:p for p in smoke_pages};analysis=[analyze(pd[r['page_id']],r) for r in smoke if 'probe_error' not in r]
  write(OUT/'p4_ds2_probe.json',analysis)
  usable=[m for m in args.modes if len([r for r in analysis if r['mode']==m])==5 and all(r['cer_edits']/r['n_truth_chars']<.5 and not r['runaway'] for r in analysis if r['mode']==m)]
  write(OUT/'p4_ds2_usable.json',dict(time=stamp(),modes=usable,rule='all five CER<0.5 and no runaway'))
  args.modes=usable
  if not usable:print('NO_USABLE_DS2_SETTINGS',flush=True);return
 execute(pages,OUT/f'p4_outputs_{args.tag}.jsonl',args.modes,'formal')
 print('COMPLETE',args.tag,flush=True)
if __name__=='__main__':main()
