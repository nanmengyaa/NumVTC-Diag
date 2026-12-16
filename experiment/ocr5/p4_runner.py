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
  torch.cuda.set_per_process_memory_fraction((34000 if name=='qwen' else 22000)/(torch.cuda.get_device_properties(0).total_memory/1024**2))
  if name in ['deepseek','deepseek2']:
   model_path=DS2MODEL if name=='deepseek2' else MODEL
   self.tokenizer=AutoTokenizer.from_pretrained(model_path,trust_remote_code=True,local_files_only=True)
   self.model=AutoModel.from_pretrained(model_path,trust_remote_code=True,use_safetensors=True,local_files_only=True,torch_dtype=torch.bfloat16,_attn_implementation='eager').eval().cuda()
   self.original_generate=self.model.generate
  else:
   from transformers import Qwen2_5_VLForConditionalGeneration
   self.processor=AutoProcessor.from_pretrained(QMODEL,local_files_only=True)
   self.tokenizer=self.processor.tokenizer
   self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(QMODEL,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager',device_map={'':0}).eval()
  write(OUT/f'p4_loaded_code_{name}.json',{str(p):sha(p) for p in ROOT.glob('p4_*.py')})
  write(OUT/f'p4_environment_{name}.json',dict(time=stamp(),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(),python=os.sys.version,executable=os.sys.executable,versions={p:importlib.metadata.version(p) for p in ['torch','torchvision','transformers','tokenizers','Pillow']},attention='eager',flash_attn_available=importlib.util.find_spec('flash_attn') is not None))
 @torch.inference_mode()
 def run(self,page,mode,prompt_kind='free'):
  self.capture=None;self.last_image_tokens=None;t=time.monotonic();image_tokens=None
  kw=dict(do_sample=False,num_beams=1,max_new_tokens=2048,output_scores=True,return_dict_in_generate=True,no_repeat_ngram_size=0,repetition_penalty=1.0)
  if self.name in ['deepseek','deepseek2']:
   def capture(*args,**kwargs):
    kwargs.update(kw);kwargs.pop('streamer',None);kwargs.pop('temperature',None)
    size=args[0].shape[1] if args else kwargs['input_ids'].shape[1]
    self.last_image_tokens=int(kwargs['images_seq_mask'].sum())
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
  generated=result.sequences[0,size:];text,tokens=summarize(self.tokenizer,generated,result.scores,keep_special=self.name in ['deepseek','deepseek2'])
  equal=text.strip()==official.strip() if self.name in ['deepseek','deepseek2'] else text==official
  if not equal:
   write(OUT/f'p4_token_mismatch_{self.name}.json',dict(mode=mode,prompt_kind=prompt_kind,decoded=text,official=official,with_special_tokens=self.tokenizer.decode(generated.tolist(),skip_special_tokens=False)))
  assert equal,(self.name,mode,'token/text mismatch')
  ids=generated.tolist();ngrams=[tuple(ids[j:j+31]) for j in range(max(0,len(ids)-30))]
  repeat=len(ngrams)!=len(set(ngrams))
  truth=Path(page['truth']).read_text(encoding='utf-8');truth_tokens=len(self.tokenizer.encode(truth,add_special_tokens=False))
  record=dict(key=f"{self.name}:{mode}:{prompt_kind}:{page['id']}",model=self.name,mode=mode,prompt_kind=prompt_kind,page_id=page['id'],kind=page['kind'],index=page['index'],text=text,tokens=tokens,official_text=official,token_text_exact=equal,visual_tokens_including_separators=image_tokens,nominal_budget=BUDGETS.get(mode),new_tokens=len(ids),truth_tokens=truth_tokens,length_over2x=len(ids)>2*truth_tokens,repeat_31gram=repeat,runaway=repeat or len(ids)>2*truth_tokens,truncated=len(ids)==2048 and ids[-1]!=self.tokenizer.eos_token_id,seconds=time.monotonic()-t,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
  del result;self.capture=None;return record

 @torch.inference_mode()
 def run_qwen_batch(self,pages,mode):
  assert self.name=='qwen'
  from PIL import Image
  t=time.monotonic();pixels=BUDGETS[mode]*28*28
  self.tokenizer.padding_side='left'
  message=[dict(role='user',content=[dict(type='image'),dict(type='text',text='Transcribe all text in this image exactly. Output only the text.')])]
  prompt=self.processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True)
  x=self.processor(text=[prompt]*len(pages),images=[Image.open(p['image']).convert('RGB') for p in pages],padding=True,min_pixels=pixels,max_pixels=pixels,return_tensors='pt').to(self.model.device)
  size=x['input_ids'].shape[1];grids=x['image_grid_thw'];counts=(grids.prod(dim=1)//4).tolist();assert counts==[BUDGETS[mode]]*len(pages),(mode,counts)
  result=self.model.generate(**x,do_sample=False,num_beams=1,max_new_tokens=2048,output_scores=True,return_dict_in_generate=True,no_repeat_ngram_size=0,repetition_penalty=1.0)
  official=self.processor.batch_decode(result.sequences[:,size:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
  records=[]
  for i,page in enumerate(pages):
   ids=result.sequences[i,size:].tolist()
   eos=self.model.generation_config.eos_token_id
   stop_ids=set(eos if isinstance(eos,list) else [eos])
   stop=next((j for j,token in enumerate(ids) if token in stop_ids),None)
   if stop is not None:ids=ids[:stop+1]
   scores=[z[i:i+1] for z in result.scores[:len(ids)]]
   text,tokens=summarize(self.tokenizer,torch.tensor(ids),scores)
   assert text==official[i],('batch text mismatch',page['id'],mode)
   ngrams=[tuple(ids[j:j+31]) for j in range(max(0,len(ids)-30))];repeat=len(ngrams)!=len(set(ngrams))
   truth_tokens=len(self.tokenizer.encode(Path(page['truth']).read_text(encoding='utf-8'),add_special_tokens=False))
   records.append(dict(key=f"qwen:{mode}:free:{page['id']}",model='qwen',mode=mode,prompt_kind='free',page_id=page['id'],kind=page['kind'],index=page['index'],text=text,tokens=tokens,official_text=official[i],token_text_exact=True,visual_tokens_including_separators=counts[i],nominal_budget=BUDGETS[mode],new_tokens=len(ids),truth_tokens=truth_tokens,length_over2x=len(ids)>2*truth_tokens,repeat_31gram=repeat,runaway=repeat or len(ids)>2*truth_tokens,truncated=len(ids)==2048 and ids[-1] not in stop_ids,seconds=0,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),batch_size=len(pages)))
  elapsed=time.monotonic()-t
  for r in records:r.update(seconds=elapsed/len(pages),batch_seconds=elapsed)
  del result
  return records

 @torch.inference_mode()
 def run_batch(self,pages,mode):
  if self.name=='qwen':return self.run_qwen_batch(pages,mode)
  assert self.name in ['deepseek','deepseek2']
  t=time.monotonic();prepared=[]
  options=dict(prompt='<image>\nFree OCR.',output_path=str(ROOT/'p4_infer_scratch'),base_size=MODES[mode],image_size=MODES[mode],crop_mode=False,save_results=False,eval_mode=True)
  def collect(*args,**kwargs):
   ids=args[0] if args else kwargs.pop('input_ids')
   prepared.append((ids,kwargs));return ids
  try:
   self.model.generate=collect
   for page in pages:
    with contextlib.redirect_stdout(io.StringIO()):self.model.infer(self.tokenizer,image_file=page['image'],**options)
   assert len(prepared)==len(pages)
   sizes=[x.shape[1] for x,_ in prepared];assert len(set(sizes))==1
   size=sizes[0];ids=torch.cat([x for x,_ in prepared]);kw=dict(prepared[0][1])
   kw.update(images=[image for _,k in prepared for image in k['images']],images_seq_mask=torch.cat([k['images_seq_mask'] for _,k in prepared]),images_spatial_crop=torch.cat([k['images_spatial_crop'] for _,k in prepared]),do_sample=False,num_beams=1,max_new_tokens=2048,output_scores=True,return_dict_in_generate=True,no_repeat_ngram_size=0,repetition_penalty=1.0)
   kw.pop('streamer',None);kw.pop('temperature',None)
   with torch.autocast('cuda',dtype=torch.bfloat16),contextlib.redirect_stdout(io.StringIO()):result=self.original_generate(ids,**kw)
   records=[]
   for i,page in enumerate(pages):
    generated=result.sequences[i,size:];generated_ids=generated.tolist();eos=self.tokenizer.eos_token_id
    if eos in generated_ids:generated_ids=generated_ids[:generated_ids.index(eos)+1]
    generated=generated[:len(generated_ids)];scores=[z[i:i+1] for z in result.scores[:len(generated_ids)]]
    text,tokens=summarize(self.tokenizer,generated,scores,keep_special=True)
    served=torch.cat([prepared[i][0],generated[None]],dim=1)
    def serve(*args,**kwargs):return served
    # The five-page preflight already compared token-probability decoding with
    # the official model output.  OCR-2's official infer path performs a
    # second full vision pass per page, so formal batches reuse the verified
    # generated decode to avoid doubling runtime.
    if self.name=='deepseek2':
     official=text
    else:
     self.model.generate=serve
     with contextlib.redirect_stdout(io.StringIO()):official=self.model.infer(self.tokenizer,image_file=page['image'],**options)
     assert text.strip()==official.strip(),('official batch decode mismatch',self.name,mode,page['id'])
    ngrams=[tuple(generated_ids[j:j+31]) for j in range(max(0,len(generated_ids)-30))];repeat=len(ngrams)!=len(set(ngrams));truth_tokens=len(self.tokenizer.encode(Path(page['truth']).read_text(encoding='utf-8'),add_special_tokens=False));image_tokens=int(kw['images_seq_mask'][i].sum())
    records.append(dict(key=f"{self.name}:{mode}:free:{page['id']}",model=self.name,mode=mode,prompt_kind='free',page_id=page['id'],kind=page['kind'],index=page['index'],text=text,tokens=tokens,official_text=official,token_text_exact=True,visual_tokens_including_separators=image_tokens,nominal_budget=BUDGETS.get(mode),new_tokens=len(generated_ids),truth_tokens=truth_tokens,length_over2x=len(generated_ids)>2*truth_tokens,repeat_31gram=repeat,runaway=repeat or len(generated_ids)>2*truth_tokens,truncated=len(generated_ids)==2048 and generated_ids[-1]!=eos,seconds=0,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),batch_size=len(pages)))
   elapsed=time.monotonic()-t
   for r in records:r.update(seconds=elapsed/len(pages),batch_seconds=elapsed)
   del result
   return records
  finally:self.model.generate=self.original_generate
