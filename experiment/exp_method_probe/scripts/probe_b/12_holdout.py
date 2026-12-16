"""Generate 40 independent article-level loss-monitor pages before training."""
import random
import re
from pathlib import Path
import hashlib
import pyarrow.parquet as pq
from PIL import Image,ImageDraw,ImageFont
import matplotlib
from transformers import AutoTokenizer
from common import ROOT,OUT,SEED,DS,NUMBER,read,write,sha,legacy,jsonl
from model import targets
prep=legacy('p4_prepare','ocr2')
dataset=read(OUT/'dataset.json')
audit=read(OUT/'data_audit.json')
raw=pq.read_table(audit['source'],columns=['text']).column('text').to_pylist()
row_doc=[]
doc=-1
for text in raw:
    if re.match(r'^\s*=\s+[^=].*?\s+=\s*$',text) or doc<0:
        doc+=1
    row_doc.append(doc)
used_docs={d for key in ('cf','m0') for p in dataset[key] for d in p['source_docs']}
used_docs.update(row_doc[r['dataset_row']] for p in read(ROOT/'ocr4/p4_results/p4_pairs.json') for r in p['source_paragraphs'])
def grams(text):
    words=text.casefold().split()
    return (' '.join(words[i:i+8]) for i in range(len(words)-7))
blocked=set()
for name in audit['historical_manifests']:
    for p in jsonl(name):
        blocked.update(grams(Path(p['truth']).read_text(encoding='utf-8')))
# Entire heldout articles are disjoint from any eval passage or training article.
cleaned={}
for i,text in enumerate(raw):
    if row_doc[i] in used_docs:
        continue
    s=prep.clean(text)
    if not s:
        continue
    if any(g in blocked for g in grams(s)):
        used_docs.add(row_doc[i])
    elif NUMBER.search(s):
        cleaned[i]=s
eligible=[i for i in cleaned if row_doc[i] not in used_docs]
rng=random.Random(SEED+1)
rng.shuffle(eligible)
tok=AutoTokenizer.from_pretrained(DS,trust_remote_code=True,local_files_only=True)
font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),20)
dest=OUT/'training_pages'
pages=[]
cursor=0
while len(pages)<40:
    rows=[];words=[]
    while len(words)<650:
        i=eligible[cursor];cursor+=1
        rows.append(i);words.extend(cleaned[i].split())
    lo,hi=0,len(words)
    while lo<hi:
        mid=(lo+hi+1)//2
        if len(tok.encode(' '.join(words[:mid]),add_special_tokens=False))<=850:
            lo=mid
        else:
            hi=mid-1
    text=' '.join(words[:lo])
    lines=prep.wrap(text,font)[0]
    if len(lines)*27>1152 or len(NUMBER.findall(text))<8 or len(tok.encode(text,add_special_tokens=False))<800:
        continue
    truth='\n'.join(lines)
    img=Image.new('RGB',(1280,1280),'white')
    draw=ImageDraw.Draw(img)
    for j,line in enumerate(lines):
        draw.text((64,64+(j+.5)*27),line,font=font,fill='black',anchor='lm')
    name=f'loss_monitor_{len(pages):03d}'
    ip,tp=dest/f'{name}.png',dest/f'{name}.txt'
    image_path=ip.with_suffix('.png.tmp')
    img.save(image_path,format='PNG')
    image_path.replace(ip)
    tp.write_text(truth,encoding='utf-8')
    ids,mask=targets(tok,truth)
    pages.append(dict(id=name,kind='holdout',index=len(pages),image=str(ip),truth=str(tp),source_rows=rows,source_docs=sorted({row_doc[i] for i in rows}),text_sha256=sha(tp),image_sha256=sha(ip),target_ids=ids,digit_token_indices=mask,seed=SEED+1))
dataset['holdout']=pages
write('dataset.json',dataset)
print('New document-disjoint heldout pages',len(pages),flush=True)
