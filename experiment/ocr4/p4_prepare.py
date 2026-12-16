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
 dest=ROOT/'p4_pages';dest.mkdir(exist_ok=True);manifest=[];pairs=[];source_records=[];counters=collections.Counter();source_counts=collections.Counter();seen_text=set()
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
 for split in ['train']:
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

 (OUT/'p4_pages_pairs.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest),encoding='utf-8')
 write(OUT/'p4_pairs.json',pairs)
 summary=dict(pairs=len(pairs),pages=len(manifest),source_counts=dict(source_counts),sources=source_records,discard_counters=dict(counters),geometry='Exact word-wrap word-index boundaries, numeric character spans, typographic advance rectangles AND Pillow textbbox rectangles checked pairwise; all must match pairwise.')
 summary['distributions']={k:dict(text_tokens=dist([p['text_tokens'] for p in manifest if p['kind']==k]),numbers=dist([len(p['numbers']) for p in manifest if p['kind']==k])) for k in ['original','replaced']}
 write(OUT/'p4_page_summary.json',summary)
 files=[OUT/'p4_pages_pairs.jsonl',OUT/'p4_pairs.json',OUT/'p4_page_summary.json',*dest.glob('p4_*')]
 write(OUT/'p4_frozen.json',dict(time=stamp(),files={str(p.relative_to(ROOT)):sha(p) for p in files}))
 print('FROZEN',json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
