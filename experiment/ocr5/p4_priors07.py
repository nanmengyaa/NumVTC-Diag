"""Task06 text-only scoring convention, three conditions plus emitted errors."""
from p4_common import *
import argparse,numpy as np
SRC=(ROOT.parent/'ocr4')
def collect(tag):
 pages=read(OUT/'p4_pages_permuted.jsonl');jobs={};links=[];texts={}
 bad=set(json.loads((OUT/'p4_geometry_audit07.json').read_text())['failed_pages'])
 def add(page,index,kind,label,text,match,candidate):
  prefix=text[:match.start()];key=hashlib.sha256((prefix+'\0'+candidate).encode()).hexdigest()
  jobs.setdefault(key,dict(id=key,prefix=prefix,candidate=candidate))
  links.append(dict(page=page,number_index=index,kind=kind,label=label,candidate=candidate,job=key))
 for p in pages:
  i=p['index']
  if i in bad:continue
  for kind,path in [('original',SRC/'p4_pages'/f'p4_original_{i:03d}.txt'),('permuted',Path(p['truth'])),('random',SRC/'p4_pages'/f'p4_replaced_{i:03d}.txt')]:
   text=path.read_text(encoding='utf-8');texts[i,kind]=text
   for j,m in enumerate(NUMBER.finditer(text)):
    if p['numbers'][j]['permutable']:add(i,j,kind,'truth',text,m,m.group())
 aligned=json.loads((OUT/f'p4_aligned07_{tag}.json').read_text())
 for r in aligned['permuted']:
  text=texts[r['index'],'permuted'];matches=list(NUMBER.finditer(text))
  for d in r['numbers']:
   if d['permutable'] and d['status'] in ('format_substitution','other_substitution'):
    add(r['index'],d['index'],'permuted','wrong',text,matches[d['index']],d['output'])
 write(OUT/f'p4_prior_links07_{tag}.json',links);return list(jobs.values())
def score(tag,engine=None):
 import torch
 jobs=collect(tag);dest=OUT/f'p4_prior_scores07_{tag}.jsonl';existing=read(dest) if dest.exists() else [];done={r['id'] for r in existing};pending=[j for j in jobs if j['id'] not in done]
 if engine is None:
  from p4_validation07 import check_gpu
  check_gpu(tag)
  from p4_runner import Runner
  engine=Runner(tag)
 model=engine.model;tok=engine.tokenizer
 if tag=='qwen':forward=model.model.language_model;vision_core=None
 else:vision_core=model.model;forward=super(type(vision_core),vision_core).forward
 head=model.lm_head;bos=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
 def tokenize(j):
  pre=[bos]+tok.encode(j['prefix'],add_special_tokens=False);can=tok.encode(j['candidate'],add_special_tokens=False);assert can
  return pre,can
 checks=[]
 with torch.inference_mode():
  for fixture in [dict(prefix='The year was ',candidate='1997'),dict(prefix='Amount: ',candidate='-1,234.50'),dict(prefix='',candidate='7')]:
   pre,can=tokenize(fixture);ids=torch.tensor([pre+can],device='cuda');mask=torch.ones_like(ids)
   hidden=forward(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state;direct=head(hidden).float()
   if vision_core is not None:
    vision=vision_core.sam_model
    try:vision_core.sam_model=None;reference=model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).logits.float()
    finally:vision_core.sam_model=vision
   else:reference=model(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).logits.float()
   difference=float((direct-reference).abs().max());assert difference<1e-5,difference;checks.append(dict(**fixture,max_abs_logit_difference=difference))
 write(OUT/f'p4_prior_validation07_{tag}.json',dict(passed=True,fixtures=checks,BOS=bos,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),convention='One BOS + independently tokenized exact complete truth prefix + independently tokenized candidate, no image or OCR prompt, right padding with mask; mean candidate-token log probability.'))
 tokenized=[(j,*tokenize(j)) for j in pending];tokenized.sort(key=lambda x:(len(x[1])+len(x[2]),x[0]['id']))
 with dest.open('a',encoding='utf-8',buffering=1) as out,torch.inference_mode():
  for start in range(0,len(tokenized),8):
   batch=tokenized[start:start+8];length=max(len(p)+len(c) for _,p,c in batch);pad=tok.pad_token_id if tok.pad_token_id is not None else bos;ids=torch.full((len(batch),length),pad,device='cuda',dtype=torch.long);mask=torch.zeros_like(ids)
   for b,(_,pre,can) in enumerate(batch):ids[b,:len(pre)+len(can)]=torch.tensor(pre+can,device='cuda');mask[b,:len(pre)+len(can)]=1
   hidden=forward(input_ids=ids,attention_mask=mask,use_cache=False,return_dict=True).last_hidden_state;vectors=[];targets=[]
   for b,(_,pre,can) in enumerate(batch):vectors.append(hidden[b,len(pre)-1:len(pre)+len(can)-1]);targets.extend(can)
   logits=head(torch.cat(vectors)).float();lp=logits.log_softmax(-1).gather(1,torch.tensor(targets,device='cuda')[:,None]).squeeze(1).cpu().tolist();offset=0
   for job,pre,can in batch:
    values=lp[offset:offset+len(can)];offset+=len(can);assert np.isfinite(values).all()
    record={k:v for k,v in job.items() if k!='prefix'};record.update(mean_log_probability=float(np.mean(values)),token_log_probabilities=values,token_ids=can,prefix_tokens=len(pre),candidate_tokens=len(can));out.write(json.dumps(record,ensure_ascii=False)+'\n');done.add(job['id'])
   if start%160==0:
    write(OUT/f'p4_prior_progress07_{tag}.json',dict(time=stamp(),done=len(done),total=len(jobs),complete=False));print('PRIOR07',tag,len(done),'/',len(jobs),flush=True)
   del hidden,logits,vectors
 write(OUT/f'p4_prior_progress07_{tag}.json',dict(time=stamp(),done=len(done),total=len(jobs),complete=True));assert len(done)==len(jobs)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);args=ap.parse_args();score(args.model)
if __name__=='__main__':main()
