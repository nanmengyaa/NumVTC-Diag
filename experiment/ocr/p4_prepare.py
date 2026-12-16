"""Generate known-ground-truth pages; freeze typography before any OCR."""
from p4_common import *
import random,ast,keyword
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
from transformers import AutoTokenizer

def main():
 if (OUT/'p4_frozen.json').exists():verify();print('ALREADY_FROZEN');return
 rng=random.Random(SEED);np.random.seed(SEED)
 tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
 fontroot=Path(matplotlib.get_data_path())/'fonts/ttf'
 # Select typography using geometric fit of ten natural pages, never OCR accuracy.
 source=ROOT/'p4_literature/p4_wiki_test.parquet'
 import pyarrow.parquet as pq
 lines=pq.read_table(source,columns=['text']).column('text').to_pylist()
 clean=[]
 for line in lines:
  if re.match(r'^\s*=.*=\s*$',line) or not line.strip():continue
  line=line.replace(' @-@ ','-').replace(' @,@ ', ',').replace(' @.@ ','.')
  line=re.sub(r'\s+([,.;:!?%\)\]])',r'\1',line)
  line=re.sub(r'([\(\[])\s+',r'\1',line)
  clean.append(norm(line))
 words=' '.join(clean).split();cursor=0;natural=[]
 for i in range(120):
  ww=[]
  while True:
   if cursor>=len(words):raise RuntimeError('Insufficient distinct test prose')
   candidate=' '.join(ww+[words[cursor]])
   if len(tokenizer.encode(candidate,add_special_tokens=False))>850 and ww:break
   ww.append(words[cursor]);cursor+=1
  natural.append(' '.join(ww))
 def wrap(text,font,width=1152):
  d=ImageDraw.Draw(Image.new('RGB',(1280,1280)));out=[];s=''
  for w in text.split():
   t=(s+' '+w).strip()
   if d.textlength(t,font=font)>width and s:out.append(s);s=w
   else:s=t
  if s:out.append(s)
  return out
 chosen=None
 for size in [22,21,20,19,18]:
  f=ImageFont.truetype(str(fontroot/'DejaVuSans.ttf'),size)
  # Reserve vertical headroom for later prose and the inserted-number control.
  if all(len(wrap(t,f))*(size+7)<=1000 for t in natural[:10]):chosen=size;break
 assert chosen
 sans=ImageFont.truetype(str(fontroot/'DejaVuSans.ttf'),chosen)
 mono=ImageFont.truetype(str(fontroot/'DejaVuSansMono.ttf'),chosen)
 dest=ROOT/'p4_pages';dest.mkdir(exist_ok=True);manifest=[]
 def save(kind,i,text,rendered,positions,extra=None):
  ident=f'{kind}_{i:03d}';image=Image.new('RGB',(1280,1280),'white');draw=ImageDraw.Draw(image)
  if kind=='table':
   rows=rendered;nr=len(rows);nc=len(rows[0]);rh=1152/nr;cw=1152/nc
   for rr,row in enumerate(rows):
    for cc,val in enumerate(row):
     assert draw.textlength(val,font=sans)<cw-12
     draw.text((64+cc*cw+8,64+rr*rh+rh/2),val,font=sans,fill='black',anchor='lm')
   for rr in range(nr+1):draw.line((64,64+rr*rh,1216,64+rr*rh),fill='black',width=1)
   for cc in range(nc+1):draw.line((64+cc*cw,64,64+cc*cw,1216),fill='black',width=1)
  else:
   ff=mono if kind=='code' else sans
   for j,line in enumerate(rendered):
    assert draw.textlength(line,font=ff)<=1152,(kind,i,line)
    assert 64+(j+.5)*(chosen+7)<1216
    draw.text((64,64+(j+.5)*(chosen+7)),line,font=ff,fill='black',anchor='lm')
  path=dest/f'p4_{ident}.png';image.save(path)
  truth=dest/f'p4_{ident}.txt';truth.write_text(text)
  digits=[]
  for row,line,y in positions:
   for m in NUMBER.finditer(line):digits.append(dict(text=m.group(),row=row,y=y))
  assert [x['text'] for x in digits]==NUMBER.findall(text)
  item=dict(id=ident,kind=kind,index=i,image=str(path),truth=str(truth),numbers=digits,text_tokens=len(tokenizer.encode(text,add_special_tokens=False)),words=len(text.split()),**(extra or {}))
  meta=dest/f'p4_{ident}.json';write(meta,item);manifest.append(item)
 for i,text in enumerate(natural):
  rendered=wrap(text,sans);positions=[(j,line,(64+(j+.5)*(chosen+7))/1280) for j,line in enumerate(rendered)]
  save('natural',i,'\n'.join(rendered),rendered,positions,dict(pair=i))
  had=bool(NUMBER.search(text))
  def replace(m):
   old=m.group();new=old
   while new==old:new=''.join(str(rng.randrange(1,10) if j==0 and c!='0' else rng.randrange(10)) if c.isdigit() else c for j,c in enumerate(old))
   return new
  randomtext=NUMBER.sub(replace,text)
  if not had:
   ww=randomtext.split()
   for _ in range(rng.randint(5,10)):ww.insert(rng.randrange(len(ww)+1),str(rng.randrange(100,10000000)))
   randomtext=' '.join(ww)
  rendered=wrap(randomtext,sans);positions=[(j,line,(64+(j+.5)*(chosen+7))/1280) for j,line in enumerate(rendered)]
  save('random_digits',i,'\n'.join(rendered),rendered,positions,dict(pair=i,original_had_numbers=had,paired_original_numbers=NUMBER.findall(text)))
 vocab='harbor meadow copper autumn forest valley cedar orbit linen walnut silver planet amber willow ocean river'.split()
 def number():
  k=rng.randrange(4);ndigits=rng.randrange(3,8);val=rng.randrange(10**(ndigits-1),10**ndigits)
  if k==0:return str(val)
  if k==1:return str(val)+'.'+''.join(str(rng.randrange(10)) for _ in range(rng.randint(1,3)))
  if k==2:return '-'+str(val)+('' if rng.random()<.5 else '.'+str(rng.randrange(10)))
  return f'{val:,}'
 for i in range(120):
  nr=rng.randint(12,20);nc=rng.randint(4,6);rows=[rng.sample(vocab,nc)]
  for _ in range(nr):rows.append([number() for _ in range(nc)])
  text='\n'.join(' '.join(row) for row in rows);positions=[(j,' '.join(row),(64+(j+.5)*1152/len(rows))/1280) for j,row in enumerate(rows)]
  save('table',i,text,rows,positions,dict(nrows=nr,ncols=nc))
 def ident():
  while True:
   name=''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(rng.randint(4,10)))
   if not keyword.iskeyword(name):return name
 for i in range(120):
  fn,arg,acc=ident(),ident(),ident();code=[f'def {fn}({arg}):',f'    {acc} = {rng.randrange(100,1000000)}']
  target=rng.randint(25,40)
  while len(code)<target-1:
   name=ident();k=rng.randrange(4)
   if k==0:code.append(f'    {name} = {acc} {rng.choice(["+","-","*","//","%"])} {rng.randrange(1,10000)}')
   elif k==1:code.append(f'    {name} = "{ident()}:{rng.randrange(100,100000)}"')
   elif k==2:code.append(f'    {name} = [{rng.randrange(1000)}, {rng.randrange(10000)}, {rng.randrange(100)}]')
   else:code.append(f'    {name} = ({arg} + {rng.randrange(10000)}) / {rng.randrange(1,1000)}')
  code.append(f'    return {acc}');text='\n'.join(code);ast.parse(text)
  positions=[(j,line,(64+(j+.5)*(chosen+7))/1280) for j,line in enumerate(code)]
  save('code',i,text,code,positions)
 p=OUT/'p4_pages.jsonl';p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest))
 assert all(600<=x['text_tokens']<=1000 for x in manifest if x['kind']=='natural')
 protocol=dict(seed=SEED,created=stamp(),font_size=chosen,font_sans=str(fontroot/'DejaVuSans.ttf'),font_mono=str(fontroot/'DejaVuSansMono.ttf'),font_sha256=[sha(fontroot/f) for f in ['DejaVuSans.ttf','DejaVuSansMono.ttf']],page_size=[1280,1280],n_per_kind=120,natural_source='Salesforce/wikitext wikitext-103-raw-v1 test, HF mirror after ModelScope attempt',source_sha256=sha(source),decode=dict(do_sample=False,max_new_tokens=2048,no_repeat_ngram_size=0,repetition_penalty=1.0),modes=MODES,qwen_budgets=BUDGETS,
  confidence='raw first-pass greedy selected token softmax; min probability and mean log probability over all overlapping tokens; numbers absent from output excluded from AUROC, counted as deletions',alignment='whitespace word Levenshtein; characters inside word replacements; table digit sequence Levenshtein; surplus output numbers counted separately',bootstrap=dict(n=5000,seed=SEED,unit='page',paired_modes=True,paired_natural_random=True),
  H1='DeepSeek table Base vs Tiny; Base total truth-number errors (substitution+deletion) <30 -> Small vs Tiny; Small <30 => AUROC not estimable. Tiny truth-number error rate >=2x comparison and paired difference CI lower>0; comparison AUROC minus Tiny >=.05 and paired CI lower>0. Both required. Report aligned-output errors separately; AUROC additionally needs both labels.',H2='Tiny table format-preserving substitutions / all substitutions; full-row deletions / all truth-number deletions; empty whole-cell omissions counted as number deletions',H3='truth-number error rates at y<1/3, 1/3<=y<2/3, y>=2/3, exploratory',stop='Stop after report; no follow-up experiments',gpu='keep all modes for one model on the same physical GPU; shared processes untouched; >=20000MiB free before load; max2 task GPUs',limitations=['resolution and visual token count coupled, not causal isolation of token count','min probability affected by numeric length and token segmentation','AUROC excludes missing digits and inserted unmatched digits; report coverage','synthetic single font, single prompt, no downstream execution/financial validity claim','natural and changed numbers rewrapped, may move line positions'])
 write(ROOT/'p4_protocol.json',protocol)
 files=[ROOT/'p4_protocol.json',p,*dest.glob('*.png'),*dest.glob('*.txt'),*dest.glob('*.json')]
 write(OUT/'p4_frozen.json',dict(time=stamp(),files={str(f.relative_to(ROOT)):sha(f) for f in files}))
 write(OUT/'p4_page_summary.json',{kind:dict(pages=120,tokens=[x['text_tokens'] for x in manifest if x['kind']==kind]) for kind in ['table','code','natural','random_digits']})
 print('FROZEN',chosen,len(manifest),flush=True)
if __name__=='__main__':main()
