"""Freeze new paired pages and geometry without looking at OCR outputs."""
from p4_common import *
import random,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
import pyarrow.parquet as pq
from transformers import AutoTokenizer

def clean(s):
 if re.match(r'^\s*=.*=\s*$',s) or not s.strip():return None
 s=s.replace(' @-@ ','-').replace(' @,@ ', ',').replace(' @.@ ','.')
 s=re.sub(r'\s+([,.;:!?%\)\]])',r'\1',s)
 s=re.sub(r'([\(\[])\s+',r'\1',s)
 return norm(s)

def number_type(s):
 if re.fullmatch(r'\d{4}',s) and 1000<=int(s)<=2099:return 'year_style'
 n=sum(c.isdigit() for c in s)
 return '1-3_digits' if n<=3 else '4_digits_other' if n==4 else '5+_digits'

def substitute(s,rng):
 # First digit, rather than first character: minus signs do not remove the rule.
 first=next(i for i,c in enumerate(s) if c.isdigit())
 while True:
  new=''.join(str(rng.randrange(1,10) if i==first and c!='0' else rng.randrange(10)) if c.isdigit() else c for i,c in enumerate(s))
  if new!=s:return new

def wrap(text,font):
 words=text.split();lines=[];bounds=[];start=0;line=''
 for i,word in enumerate(words):
  trial=(line+' '+word).strip()
  if font.getlength(trial)>1152 and line:
   lines.append(line);bounds.append([start,i]);start=i;line=word
  else:line=trial
 if line:lines.append(line);bounds.append([start,len(words)])
 return lines,bounds

def layout(text,font,size):
 lines,bounds=wrap(text,font);draw=ImageDraw.Draw(Image.new('RGB',(1280,1280)))
 digits=[]
 for j,line in enumerate(lines):
  yc=64+(j+.5)*(size+7)
  for m in NUMBER.finditer(line):
   x=64+font.getlength(line[:m.start()]);y=yc/1280
   # Layout rectangle uses advances; ink extents vary across digit shapes.
   advance=font.getlength(m.group());line_box=[x,yc-(size+7)/2,x+advance,yc+(size+7)/2]
   ink=list(draw.textbbox((x,yc),m.group(),font=font,anchor='lm'))
   digits.append(dict(text=m.group(),row=j,y=y,bbox=line_box,ink_bbox=ink,local_span=list(m.span())))
 return lines,bounds,digits

def dist(values):
 return dict(n=len(values),min=int(min(values)),q25=float(np.percentile(values,25)),median=float(np.median(values)),q75=float(np.percentile(values,75)),max=int(max(values)),mean=float(np.mean(values)))

def main():
 if (OUT/'p4_frozen.json').exists():verify();print('ALREADY_FROZEN');return
 rng=random.Random(SEED);tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
 fonts=Path(matplotlib.get_data_path())/'fonts/ttf';font=ImageFont.truetype(str(fonts/'DejaVuSans.ttf'),20)
 dense_font=ImageFont.truetype(str(fonts/'DejaVuSans.ttf'),14)
 assert len({font.getlength(str(n)) for n in range(10)})==1
 dest=ROOT/'p4_pages';manifest=[];pairs=[];source_records=[];counters=collections.Counter();source_counts=collections.Counter();seen_text=set()
 old_manifest=read((Path(__file__).resolve().parents[1] / 'ocr/p4_results/p4_pages.jsonl'))
 old_pages={norm(Path(p['truth']).read_text()) for p in old_manifest if p['kind']=='natural'}
 def save(kind,index,lines,digits,extra,table=None):
  ident=f'{kind}_{index:03d}';text='\n'.join(lines);image=Image.new('RGB',(1280,1280),'white');draw=ImageDraw.Draw(image)
  if table is None:
   for j,line in enumerate(lines):draw.text((64,64+(j+.5)*27),line,font=font,fill='black',anchor='lm')
  else:
   rows=table;rh=1152/len(rows);cw=1152/len(rows[0])
   for rr,row in enumerate(rows):
    for cc,val in enumerate(row):
     assert dense_font.getlength(val)<cw-12
     draw.text((64+cc*cw+8,64+(rr+.5)*rh),val,font=dense_font,fill='black',anchor='lm')
   for rr in range(len(rows)+1):draw.line((64,64+rr*rh,1216,64+rr*rh),fill='black',width=1)
   for cc in range(len(rows[0])+1):draw.line((64+cc*cw,64,64+cc*cw,1216),fill='black',width=1)
  img=dest/f'p4_{ident}.png';txt=dest/f'p4_{ident}.txt';image.save(img);txt.write_text(text,encoding='utf-8')
  assert [d['text'] for d in digits]==NUMBER.findall(text)
  item=dict(id=ident,kind=kind,index=index,image=str(img),truth=str(txt),numbers=digits,text_tokens=len(tokenizer.encode(text,add_special_tokens=False)),words=len(text.split()),**extra)
  write(dest/f'p4_{ident}.json',item);manifest.append(item);return item
 for split in ['validation','train']:
  if len(pairs)>=200:break
  src=ROOT/f'p4_data/p4_wiki_{split}.parquet'
  if not src.exists():
   write(OUT/'p4_prepare_status.json',dict(need_split=split,pairs=len(pairs),counters=dict(counters)))
   print('NEED_SPLIT',split,'pairs',len(pairs),flush=True);raise SystemExit(42)
  source_records.append(dict(split=split,file=str(src),sha256=sha(src)))
  texts=pq.read_table(src,columns=['text']).column('text').to_pylist();eligible=[]
  for row,s in enumerate(texts):
   t=clean(s)
   if t and NUMBER.search(t):eligible.append((row,t))
  rng.shuffle(eligible);words=[];origins=[]
  for row,t in eligible:
   ww=t.split();words.extend(ww);origins.extend((row,j) for j in range(len(ww)))
  cursor=0
  while cursor<len(words) and len(pairs)<200:
   lo=cursor+1;hi=min(len(words),cursor+1100)
   # Largest non-overlapping word span at <=850 unwrapped text tokens.
   while lo<=hi:
    mid=(lo+hi)//2
    if len(tokenizer.encode(' '.join(words[cursor:mid]),add_special_tokens=False))<=850:lo=mid+1
    else:hi=mid-1
   stop=hi
   if stop<=cursor:cursor+=1;continue
   original=' '.join(words[cursor:stop]);span_origins=origins[cursor:stop];cursor=stop
   nt=len(tokenizer.encode(original,add_special_tokens=False))
   if nt<800:counters['short_tail']+=1;break
   if len(NUMBER.findall(original))<8:counters['fewer_than_8_numbers']+=1;continue
   if original in seen_text or original in old_pages:counters['duplicate_text']+=1;continue
   lines,bounds,digits=layout(original,font,20)
   if len(lines)*27>1152 or any(font.getlength(line)>1152 for line in lines):counters['page_fit']+=1;continue
   replaced=NUMBER.sub(lambda m:substitute(m.group(),rng),original)
   rlines,rbounds,rdigits=layout(replaced,font,20)
   counters['pair_candidates']+=1
   if bounds!=rbounds or len(digits)!=len(rdigits) or any(a['bbox']!=b['bbox'] or a['ink_bbox']!=b['ink_bbox'] for a,b in zip(digits,rdigits)):
    counters['geometry_discard']+=1;continue
   assert [[m.span() for m in NUMBER.finditer(line)] for line in lines]==[[m.span() for m in NUMBER.finditer(line)] for line in rlines]
   i=len(pairs);provenance=[]
   for row in dict.fromkeys(row for row,_ in span_origins):
    offsets=[w for rr,w in span_origins if rr==row];provenance.append(dict(dataset_row=row,word_start=min(offsets),word_end=max(offsets)+1))
   numbers=[]
   for j,(a,b) in enumerate(zip(digits,rdigits)):
    assert a['text']!=b['text'] and fmt_number(a['text'])==fmt_number(b['text'])
    shared=dict(number_index=j,original=a['text'],replacement=b['text'],type=number_type(a['text']))
    a.update(shared);b.update(shared);numbers.append(dict(shared,row=a['row'],y=a['y'],bbox=a['bbox']))
   extra=dict(pair=i,split=split,source_paragraphs=provenance)
   save('original',i,lines,digits,extra);save('replaced',i,rlines,rdigits,extra)
   pairs.append(dict(index=i,split=split,source_paragraphs=provenance,numbers=numbers,layout_identical=True,word_wrap_boundaries=bounds));source_counts[split]+=1;seen_text.add(original)
   if i%25==0:print('PAIR',i,split,len(digits),flush=True)
 assert len(pairs)==200
 vocab='harbor meadow copper autumn forest valley cedar orbit linen walnut silver planet amber willow ocean river'.split()
 def number():
  k=rng.randrange(4);nd=rng.randrange(3,8);value=rng.randrange(10**(nd-1),10**nd)
  if k==0:return str(value)
  if k==1:return str(value)+'.'+''.join(str(rng.randrange(10)) for _ in range(rng.randint(1,3)))
  if k==2:return '-'+str(value)+('' if rng.random()<.5 else '.'+str(rng.randrange(10)))
  return f'{value:,}'
 for i in range(120):
  nr=rng.randint(25,30);nc=rng.randint(6,8);rows=[rng.sample(vocab,nc)]+[[number() for _ in range(nc)] for _ in range(nr)]
  lines=[' '.join(row) for row in rows];digits=[]
  for j,line in enumerate(lines):
   for m in NUMBER.finditer(line):digits.append(dict(text=m.group(),row=j,y=(64+(j+.5)*1152/len(rows))/1280))
  save('table',i,lines,digits,dict(nrows=nr,ncols=nc,exploratory=True,font_size=14),table=rows)
 (OUT/'p4_pages.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest),encoding='utf-8')
 write(OUT/'p4_pairs.json',pairs)
 summary=dict(pairs=200,pages=520,source_counts=dict(source_counts),sources=source_records,discard_counters=dict(counters),geometry='Exact word-wrap word-index boundaries, numeric character spans, typographic advance rectangles AND Pillow textbbox rectangles checked pairwise; all must match.',distributions={k:dict(text_tokens=dist([p['text_tokens'] for p in manifest if p['kind']==k]),numbers=dist([len(p['numbers']) for p in manifest if p['kind']==k])) for k in ['original','replaced','table']})
 write(OUT/'p4_page_summary.json',summary)
 protocol=dict(task='P4-04',created=stamp(),seed=SEED,page_size=[1280,1280],font_size=20,dense_font_size=14,font=str(fonts/'DejaVuSans.ttf'),font_sha256=sha(fonts/'DejaVuSans.ttf'),modes=MODES,nominal_budgets=BUDGETS,model=str(MODEL),revision='85e6bd6bd82f5afbcf9ed8513041b30932bb7fcd',weight_sha256='1169e7cdc28ff2fb6186556acb2175db148ad26a62097df4c45a17e523180d3f',decode=dict(do_sample=False,max_new_tokens=2048,no_repeat_ngram_size=0,repetition_penalty=1.0,attention='eager',prompt='<image>\nFree OCR.',crop_mode=False),page_selection='Only source paragraphs containing digits. Seeded paragraph permutation within split; nonoverlapping consecutive spans <=850 unwrapped tokens; discard <800 tokens, <8 numbers or non-fitting pages. Validation first, then training shard0 if needed. No inserted digits.',numeric_regex=NUMBER.pattern,number_types='Type determined once from original: unsigned integer 4-digit 1000..2099 -> year_style; else total digit count 1-3 / 4_other / 5+. Four-digit nonyears retained separately.',replacement='Every digit sampled independently; first digit nonzero if originally nonzero, including after minus; unchanged draws rejected; punctuation preserved. Percent sign outside unchanged task03 number regex remains in context.',geometry=summary['geometry'],bootstrap=dict(n=5000,seed=SEED,unit='page pair',paired_modes=True,paired_conditions=True,micro_number_rates=True),C1='Tiny replaced minus original truth-number error rate >=.05 and paired 95%CI excludes0 on positive side.',C2='Replaced only; Small AUROC_min minus Tiny >=.05 and paired 95%CI lower>0; each mode >=30 aligned emitted erroneous numbers; both classes needed.',decision='C1 AND C2; no other metric or exploratory outcome changes verdict.',E1='Among emitted aligned replaced-page errors, exact output-string original reversion; numeric closeness uses Decimal after stripping commas, strict |out-orig|<|out-replacement|; unavailable parses excluded and denominators reported.',E2='Original pages Small minus Tiny AUROC_min, descriptive.',E3='Emitted aligned errors with pmin>.9 divided by all emitted aligned errors; deletion excluded.',E4='C1 within types defined by original; four-digit nonyears reported separately, never dropped.',E5='Dense tables: truth-number error rate, AUROC, deletion coverage and full-row share among number deletions; exploratory only.',confidence='Unchanged task03 min probability and mean log probability over all overlapping first-pass generated token spans; error score 1-pmin or -meanlog.',alignment='Unchanged task03 word/character alignment for prose; row-major numeric-sequence alignment for tables.',runaway='31-token segment repeats OR generated tokens >2x same tokenizer truth tokens; max2048 nonEOS truncated; retain all.',gpu='One selected physical GPU for all modes, >=20000MiB free before each model load, never stop another process.',stop='Write REPORT_P4_04.md then stop; no further experiments.',limits=['Digit glyph shapes change by design; line wrapping, advance rectangles and Pillow textbbox rectangles must all remain identical.','E1 exact reversion is evidence of attraction to original text, not proof that any page was in training data.','Wikitext web text may overlap model training; verification split is new experimental material, not guaranteed unseen pretraining data.','AUROC excludes deletions and unmatched insertions; coverage and insertion counts reported.','Numeric regex inherited unchanged; signs other than minus and percent symbols remain context.','Raw text CER includes model-generated table markup.'])
 write(ROOT/'p4_protocol.json',protocol)
 files=[ROOT/'p4_protocol.json',OUT/'p4_pages.jsonl',OUT/'p4_pairs.json',OUT/'p4_page_summary.json',*dest.glob('p4_*')]
 write(OUT/'p4_frozen.json',dict(time=stamp(),files={str(p.relative_to(ROOT)):sha(p) for p in files}))
 print('FROZEN',json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
