"""New font rendering and independent dense tables, preserving frozen text."""
from p4_layout import *

def main():
 dest=ROOT/'p4_pages';dest.mkdir(exist_ok=True)
 tokenizer=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
 fonts=Path(matplotlib.get_data_path())/'fonts/ttf';font=ImageFont.truetype(str(fonts/'DejaVuSerif.ttf'),20);dense=ImageFont.truetype(str(fonts/'DejaVuSans.ttf'),14)
 old=read(OUT/'p4_pages_reused.jsonl');lookup={(p['kind'],p['index']):p for p in old};manifest=[];discard=[]
 def save(kind,index,lines,digits,extra,table=None):
  ident=f'{kind}_{index:03d}';im=Image.new('RGB',(1280,1280),'white');draw=ImageDraw.Draw(im)
  if table is None:
   for j,line in enumerate(lines):draw.text((64,64+(j+.5)*27),line,font=font,fill='black',anchor='lm')
  else:
   rh=1152/len(table);cw=1152/len(table[0])
   for rr,row in enumerate(table):
    for cc,val in enumerate(row):
     assert dense.getlength(val)<cw-12
     draw.text((64+cc*cw+8,64+(rr+.5)*rh),val,font=dense,fill='black',anchor='lm')
   for rr in range(len(table)+1):draw.line((64,64+rr*rh,1216,64+rr*rh),fill='black',width=1)
   for cc in range(len(table[0])+1):draw.line((64+cc*cw,64,64+cc*cw,1216),fill='black',width=1)
  img=dest/f'p4_{ident}.png';txt=dest/f'p4_{ident}.txt';text='\n'.join(lines);im.save(img);txt.write_text(text,encoding='utf-8')
  assert [d['text'] for d in digits]==NUMBER.findall(text)
  item=dict(id=ident,kind='table' if table is not None else kind,index=index,image=str(img),truth=str(txt),numbers=digits,text_tokens=len(tokenizer.encode(text,add_special_tokens=False)),words=len(text.split()),**extra)
  write(dest/f'p4_{ident}.json',item);manifest.append(item)
 for i in range(200):
  a=lookup['original',i];b=lookup['replaced',i]
  text=norm(Path(a['truth']).read_text(encoding='utf-8'));rt=norm(Path(b['truth']).read_text(encoding='utf-8'))
  lines,bounds,digits=layout(text,font,20);rlines,rbounds,rdigits=layout(rt,font,20)
  reasons=[]
  if bounds!=rbounds:reasons.append('wrap')
  if len(digits)!=len(rdigits):reasons.append('number_count')
  if any(x['bbox']!=y['bbox'] or x['ink_bbox']!=y['ink_bbox'] or x['local_span']!=y['local_span'] for x,y in zip(digits,rdigits)):reasons.append('geometry')
  if len(lines)*27>1152 or any(font.getlength(line)>1152 for line in lines):reasons.append('page_fit')
  if reasons:discard.append(dict(index=i,reasons=reasons));continue
  for j,(x,y) in enumerate(zip(digits,rdigits)):
   for k in ['number_index','original','replacement','type']:x[k]=a['numbers'][j][k];y[k]=b['numbers'][j][k]
  extra=dict(pair=i,split=a['split'],source_paragraphs=a['source_paragraphs'],font='DejaVuSerif',font_size=20)
  save('serif_original',i,lines,digits,extra);save('serif_replaced',i,rlines,rdigits,extra)
 rng=random.Random(SEED);vocab='harbor meadow copper autumn forest valley cedar orbit linen walnut silver planet amber willow ocean river'.split()
 def number():
  k=rng.randrange(4);nd=rng.randrange(3,8);value=rng.randrange(10**(nd-1),10**nd)
  if k==0:return str(value)
  if k==1:return str(value)+'.'+''.join(str(rng.randrange(10)) for _ in range(rng.randint(1,3)))
  if k==2:return '-'+str(value)+('' if rng.random()<.5 else '.'+str(rng.randrange(10)))
  return f'{value:,}'
 for i in range(120):
  nr=rng.randint(25,30);nc=rng.randint(6,8);rows=[rng.sample(vocab,nc)]+[[number() for _ in range(nc)] for _ in range(nr)];lines=[' '.join(row) for row in rows];digits=[]
  for j,line in enumerate(lines):
   for m in NUMBER.finditer(line):digits.append(dict(text=m.group(),row=j,y=(64+(j+.5)*1152/len(rows))/1280))
  save('table',i,lines,digits,dict(nrows=nr,ncols=nc,exploratory=True,font_size=14),table=rows)
 (OUT/'p4_pages_new.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in manifest))
 for kind in ['serif','table']:
  pp=[p for p in manifest if (p['kind']=='table')==(kind=='table')]
  (OUT/f'p4_pages_{kind}.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pp))
 summary=dict(time=stamp(),seed=SEED,serif_pairs=(len(manifest)-120)//2,discarded=discard,font_files={f:dict(path=str(fonts/f),sha256=sha(fonts/f)) for f in ['DejaVuSerif.ttf','DejaVuSans.ttf']},distributions={k:dict(text_tokens=dist([p['text_tokens'] for p in manifest if p['kind']==k]),numbers=dist([len(p['numbers']) for p in manifest if p['kind']==k])) for k in sorted({p['kind'] for p in manifest})})
 write(OUT/'p4_new_page_summary.json',summary)
 files=[*dest.glob('p4_*'),*OUT.glob('p4_pages_*.jsonl'),OUT/'p4_new_page_summary.json']
 write(OUT/'p4_new_frozen.json',dict(time=stamp(),files={str(p):sha(p) for p in files}))
 print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
