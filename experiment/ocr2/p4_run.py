"""Official model input paths; compact token probabilities from generate scores."""
from p4_common import *
import argparse,time,importlib.metadata,contextlib,io
import torch
from transformers import AutoTokenizer,AutoModel,AutoProcessor

def summarize(tokenizer,generated,scores,keep_special=False):
 ids=generated.tolist();assert len(ids)==len(scores)
 tokens=[]
 for token_id,z in zip(ids,scores):
  lp=z[0].float().log_softmax(-1);vals,ii=lp.topk(5)
  assert int(lp.argmax())==token_id,('not raw greedy',token_id,int(lp.argmax()))
  tokens.append(dict(id=token_id,probability=float(lp[token_id].exp()),log_probability=float(lp[token_id]),top5_ids=ii.tolist(),top5_probabilities=vals.exp().tolist()))
 def decode(sequence):
  decoded=tokenizer.decode(sequence,skip_special_tokens=not keep_special,clean_up_tokenization_spaces=False)
  if keep_special:
   stop=tokenizer.decode([tokenizer.eos_token_id],skip_special_tokens=False)
   if decoded.endswith(stop):decoded=decoded[:-len(stop)]
  return decoded
 text=decode(ids)
 # Decode prefix lengths only for character offsets; numeric ASCII bytes have
 # stable prefixes even when another token completes a multibyte glyph.
 spans=[];previous=''
 for j in range(len(ids)):
  current=decode(ids[:j+1])
  start=len(previous)
  if not current.startswith(previous):
   start=0
   while start<min(len(previous),len(current)) and previous[start]==current[start]:start+=1
  spans.append([start,len(current)]);previous=current
 assert previous==text
 for tok,span in zip(tokens,spans):tok['char_span']=span
 return text,tokens

class Runner:
 def __init__(self,name):
  self.name=name;torch.set_num_threads(4);torch.manual_seed(SEED)
  # Leave headroom for the resident service and CUDA allocations outside torch.
  torch.cuda.set_per_process_memory_fraction(22000/(torch.cuda.get_device_properties(0).total_memory/1024**2))
  if name=='deepseek':
   self.tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
   self.model=AutoModel.from_pretrained(MODEL,trust_remote_code=True,use_safetensors=True,local_files_only=True,torch_dtype=torch.bfloat16,_attn_implementation='eager').eval().cuda()
   self.original_generate=self.model.generate
  else:
   from transformers import Qwen2_5_VLForConditionalGeneration
   self.processor=AutoProcessor.from_pretrained(QMODEL,local_files_only=True)
   self.tokenizer=self.processor.tokenizer
   self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(QMODEL,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0}).eval()
  write(OUT/f'p4_environment_{name}.json',dict(time=stamp(),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(),python=os.sys.version,executable=os.sys.executable,versions={p:importlib.metadata.version(p) for p in ['torch','torchvision','transformers','tokenizers','Pillow']},attention='eager' if name=='deepseek' else 'sdpa',flash_attn_available=importlib.util.find_spec('flash_attn') is not None))
 @torch.inference_mode()
 def run(self,page,mode,prompt_kind='free'):
  self.capture=None;t=time.monotonic();image_tokens=None
  kw=dict(do_sample=False,num_beams=1,max_new_tokens=2048,output_scores=True,return_dict_in_generate=True,no_repeat_ngram_size=0,repetition_penalty=1.0)
  if self.name=='deepseek':
   def capture(*args,**kwargs):
    kwargs.update(kw);kwargs.pop('streamer',None);kwargs.pop('temperature',None)
    size=args[0].shape[1] if args else kwargs['input_ids'].shape[1]
    result=self.original_generate(*args,**kwargs)
    self.capture=(result,size,int(kwargs['images_seq_mask'].sum()))
    return result.sequences
   self.model.generate=capture
   prompt='<image>\nFree OCR.' if prompt_kind=='free' else '<image>\n<|grounding|>Convert the document to markdown.'
   with contextlib.redirect_stdout(io.StringIO()):
    official=self.model.infer(self.tokenizer,prompt=prompt,image_file=page['image'],output_path=str(ROOT/'p4_infer_scratch'),base_size=MODES[mode],image_size=MODES[mode],crop_mode=False,save_results=False,eval_mode=True)
   result,size,image_tokens=self.capture
  else:
   from PIL import Image
   pixels=BUDGETS[mode]*28*28
   message=[dict(role='user',content=[dict(type='image'),dict(type='text',text='Transcribe all text in this image exactly. Output only the text.')])]
   prompt=self.processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True)
   x=self.processor(text=[prompt],images=[Image.open(page['image']).convert('RGB')],min_pixels=pixels,max_pixels=pixels,return_tensors='pt').to(self.model.device)
   size=x['input_ids'].shape[1];image_tokens=int(x['image_grid_thw'].prod()/4)
   assert image_tokens==BUDGETS[mode],(mode,image_tokens)
   result=self.model.generate(**x,**kw)
   official=self.processor.batch_decode(result.sequences[:,size:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
  generated=result.sequences[0,size:];text,tokens=summarize(self.tokenizer,generated,result.scores,keep_special=self.name=='deepseek')
  equal=text.strip()==official.strip() if self.name=='deepseek' else text==official
  if not equal:
   write(OUT/f'p4_token_mismatch_{self.name}.json',dict(mode=mode,prompt_kind=prompt_kind,decoded=text,official=official,with_special_tokens=self.tokenizer.decode(generated.tolist(),skip_special_tokens=False)))
  assert equal,(self.name,mode,'token/text mismatch')
  ids=generated.tolist();ngrams=[tuple(ids[j:j+31]) for j in range(max(0,len(ids)-30))]
  repeat=len(ngrams)!=len(set(ngrams))
  truth=Path(page['truth']).read_text();truth_tokens=len(self.tokenizer.encode(truth,add_special_tokens=False))
  record=dict(key=f"{self.name}:{mode}:{prompt_kind}:{page['id']}",model=self.name,mode=mode,prompt_kind=prompt_kind,page_id=page['id'],kind=page['kind'],index=page['index'],text=text,tokens=tokens,official_text=official,token_text_exact=equal,visual_tokens_including_separators=image_tokens,nominal_budget=BUDGETS[mode],new_tokens=len(ids),truth_tokens=truth_tokens,length_over2x=len(ids)>2*truth_tokens,repeat_31gram=repeat,runaway=repeat or len(ids)>2*truth_tokens,truncated=len(ids)==2048 and ids[-1]!=self.tokenizer.eos_token_id,seconds=time.monotonic()-t,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
  del result;self.capture=None;return record

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 verify();snapshot=gpu_record()
 import subprocess
 physical=os.environ['CUDA_VISIBLE_DEVICES'];assert physical.isdigit()
 free=int(subprocess.check_output(['nvidia-smi',f'--id={physical}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 assert free>=20000,('Insufficient free MiB before load',free)
 pages=read(OUT/'p4_pages.jsonl')
 if args.smoke:
  selection=[('original',0),('replaced',0),('original',1),('replaced',1),('table',0)]
  pages=[next(p for p in pages if (p['kind'],p['index'])==key) for key in selection]
 dest=OUT/f'p4_outputs_deepseek{"_smoke" if args.smoke else ""}.jsonl'
 done=set()
 if dest.exists():
  for line in dest.open():
   r=json.loads(line);assert r['key'] not in done and r['token_text_exact'];done.add(r['key'])
 if not args.smoke:
  smoke=read(OUT/'p4_outputs_deepseek_smoke.jsonl');assert len(smoke)==15 and all(r['token_text_exact'] for r in smoke)
 engine=Runner('deepseek')
 with dest.open('a',buffering=1,encoding='utf-8') as f:
  for page in pages:
   for mode in MODES:
    key=f"deepseek:{mode}:free:{page['id']}"
    if key in done:continue
    rec=engine.run(page,mode,'free')
    assert rec['visual_tokens_including_separators']==dict(Tiny=73,Small=111,Base=273)[mode]
    f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n');done.add(key)
    write(OUT/f'p4_progress{"_smoke" if args.smoke else ""}.json',dict(time=stamp(),done=len(done),total=15 if args.smoke else 1560,last_key=key,last_seconds=rec['seconds'],gpu=physical))
    print(stamp(),key,'tokens',rec['new_tokens'],'seconds',round(rec['seconds'],2),'done',len(done),flush=True)
 print('COMPLETE','smoke' if args.smoke else 'formal',len(done),flush=True)

if __name__=='__main__':main()
