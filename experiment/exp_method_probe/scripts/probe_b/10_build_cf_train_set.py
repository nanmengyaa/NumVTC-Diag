"""Build document-disjoint training pages with historical text and seed audit."""
import collections
import hashlib
import random
import re
from pathlib import Path
import matplotlib
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common import ROOT, OUT, DS, NUMBER, SEED, legacy, read, jsonl, write, sha
from model import targets
prep = legacy('p4_prepare', 'ocr2')
perm = legacy('p4_prepare07', 'ocr5')
rng = random.Random(SEED)
tokenizer = AutoTokenizer.from_pretrained(DS, trust_remote_code=True, local_files_only=True)
font_path = Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'
font = ImageFont.truetype(str(font_path),20)
table_font = ImageFont.truetype(str(font_path),14)
dest = OUT/'training_pages'
dest.mkdir(exist_ok=True)
def normal(text):
    return ' '.join(text.split())
def digest(text):
    return hashlib.sha256(normal(text).encode()).hexdigest()
def grams(text, n=8):
    words = normal(text).casefold().split()
    return (' '.join(words[i:i+n]) for i in range(len(words)-n+1))
# Include every historical manifest including pilot and synthetic sets.
manifests = [ROOT/'ocr/p4_results/p4_pages.jsonl', ROOT/'ocr2/p4_results/p4_pages.jsonl',
             ROOT/'ocr4/p4_results/p4_pages_pairs.jsonl']
manifests += sorted((ROOT/'ocr3/p4_results').glob('p4_pages*.jsonl'))
manifests += sorted((ROOT/'ocr5/p4_results').glob('p4_pages*.jsonl'))
manifests += sorted((ROOT/'exp_revision/outputs/stage2').glob('*_pages.jsonl'))
hard = set()
hashes = set()
excluded_rows = set()
for path in manifests:
    for page in jsonl(path):
        if 'truth' not in page:
            continue
        text = Path(page['truth']).read_text(encoding='utf-8')
        hashes.add(digest(text))
        hard.update(grams(text))
        if page.get('split') == 'train':
            excluded_rows.update(p['dataset_row'] for p in page.get('source_paragraphs',[]))
pairs = ROOT/'ocr4/p4_results/p4_pairs.json'
for pair in read(pairs):
    excluded_rows.update(p['dataset_row'] for p in pair['source_paragraphs'])
for pair in read(ROOT/'ocr2/p4_results/p4_pairs.json'):
    if pair['split']=='train':
        excluded_rows.update(p['dataset_row'] for p in pair['source_paragraphs'])
source=ROOT/'ocr4/p4_data/p4_wiki_train.parquet'
raw=pq.read_table(source,columns=['text']).column('text').to_pylist()
# Wikitext top-level headings delimit articles. Exclude entire articles containing
# any recorded evaluation row or any shared 8-word sequence with frozen prose.
row_doc=[]
doc=-1
for text in raw:
    if re.match(r'^\s*=\s+[^=].*?\s+=\s*$',text) or doc<0:
        doc+=1
    row_doc.append(doc)
blocked={row_doc[i] for i in excluded_rows}
cleaned={}
for i,text in enumerate(raw):
    if row_doc[i] in blocked:
        continue
    s=prep.clean(text)
    if not s:
        continue
    if digest(s) in hashes or any(g in hard for g in grams(s)):
        blocked.add(row_doc[i])
        continue
    if NUMBER.search(s):
        cleaned[i]=s
eligible=[i for i in cleaned if row_doc[i] not in blocked]
rng.shuffle(eligible)
print('Excluded docs',len(blocked),'source rows',len(excluded_rows),'eligible paragraphs',len(eligible),flush=True)
# All pages unique including M0 and 40 independent training-only heldout pages.
counts={'original':500,'random':500,'permuted':400,'table':200,'m0':1100,'holdout':40}
# M0 uses the exact natural versions of the 1400 CF paragraph pages plus
# 200 additional natural pages, for matched 1600 updates.
counts['m0']=200
pages=[]
natural=[]
used_rows=set()
used_hash=set()
cursor=0
def render(kind,index,text,source_rows,table=None):
    lines=prep.wrap(text,font)[0] if table is None else [' '.join(row) for row in table]
    truth='\n'.join(lines)
    assert digest(truth) not in hashes and digest(truth) not in used_hash
    assert not any(g in hard for g in grams(truth))
    used_hash.add(digest(truth))
    name=f'{kind}_{index:04d}'
    image=Image.new('RGB',(1280,1280),'white')
    draw=ImageDraw.Draw(image)
    if table is None:
        assert len(lines)*27<=1152
        for j,line in enumerate(lines):
            draw.text((64,64+(j+.5)*27),line,font=font,fill='black',anchor='lm')
    else:
        rh,cw=1152/len(table),1152/len(table[0])
        for r,row in enumerate(table):
            for c,value in enumerate(row):
                assert table_font.getlength(value)<cw-12
                draw.text((64+c*cw+8,64+(r+.5)*rh),value,font=table_font,fill='black',anchor='lm')
        for r in range(len(table)+1):
            draw.line((64,64+r*rh,1216,64+r*rh),fill='black',width=1)
        for c in range(len(table[0])+1):
            draw.line((64+c*cw,64,64+c*cw,1216),fill='black',width=1)
    ip, tp=dest/f'{name}.png',dest/f'{name}.txt'
    image_path=ip.with_suffix('.png.tmp')
    image.save(image_path,format='PNG')
    image_path.replace(ip)
    tp.write_text(truth,encoding='utf-8')
    ids,mask=targets(tokenizer,truth)
    return dict(id=name,kind=kind,index=index,image=str(ip),truth=str(tp),source_rows=source_rows,
                source_docs=sorted({row_doc[i] for i in source_rows}),text_sha256=sha(tp),
                image_sha256=sha(ip),target_ids=ids,digit_token_indices=mask,seed=SEED)
def next_text():
    global cursor
    while cursor<len(eligible):
        rows=[]; words=[]
        while cursor<len(eligible) and len(words)<620:
            i=eligible[cursor];cursor+=1
            rows.append(i);words.extend(cleaned[i].split())
        if not words:
            break
        lo,hi=0,len(words)
        while lo<hi:
            mid=(lo+hi+1)//2
            if len(tokenizer.encode(' '.join(words[:mid]),add_special_tokens=False))<=850:
                lo=mid
            else:
                hi=mid-1
        text=' '.join(words[:lo])
        lines=prep.wrap(text,font)[0]
        if len(lines)*27<=1152 and len(NUMBER.findall(text))>=8 and len(tokenizer.encode(text,add_special_tokens=False))>=800:
            used_rows.update(rows)
            return text,rows
    raise RuntimeError('Insufficient clean paragraphs')
geometry_rejections=0
for kind,n in counts.items():
    for i in range(n):
        if kind=='table':
            def num():
                d=rng.randint(3,7);v=rng.randrange(10**(d-1),10**d)
                return rng.choice([str(v),f'{v:,}',f'-{v}',f'{v}.{rng.randrange(100)}'])
            nr,nc=rng.randint(25,30),rng.randint(6,8)
            table=[rng.sample('harbor meadow copper autumn forest valley cedar orbit linen walnut silver planet amber willow ocean river'.split(),nc)]+[[num() for _ in range(nc)] for _ in range(nr)]
            pages.append(render(kind,i,'',[],table))
        else:
            while True:
                text,rows=next_text()
                if kind not in ('random','permuted'):
                    break
                altered=NUMBER.sub(lambda m: prep.substitute(m.group(),rng) if kind=='random' else perm.permute_number(m.group(),rng)[0],text)
                a,b=prep.layout(text,font,20),prep.layout(altered,font,20)
                if altered!=text and a[1]==b[1] and [n['bbox'] for n in a[2]]==[n['bbox'] for n in b[2]] and [n['ink_bbox'] for n in a[2]]==[n['ink_bbox'] for n in b[2]]:
                    break
                geometry_rejections+=1
            if kind in ('random','permuted'):
                pages.append(render(kind,i,altered,rows))
                natural.append(render('m0_'+kind,i,text,rows))
            else:
                record=render(kind,i,text,rows)
                pages.append(record)
                if kind in ('original','m0'):
                    natural.append(record)
        if (i+1)%100==0:
            print(kind,i+1,flush=True)
assert len(natural)==1600
cf=[p for p in pages if p['kind'] in ('original','random','permuted','table')]
assert len(cf)==1600
holdout=[p for p in pages if p['kind']=='holdout']
assert len(holdout)==40
assert not (used_rows&excluded_rows)
assert all(not (set(p['source_docs'])&blocked) for p in pages+natural)
write('dataset.json',dict(cf=cf,m0=natural,holdout=holdout))
write('data_audit.json',dict(seed=SEED,historical_seeds=[20261028,20261030,20261031,20261101,20261102,20261203],source=str(source),source_sha256=sha(source),historical_manifests=[str(p) for p in manifests],historical_unique_text_hashes=len(hashes),excluded_rows=len(excluded_rows),blocked_documents=len(blocked),unique_rendered_pages=len(used_hash),zero_document_row_overlap=True,zero_exact_text_hash_overlap=True,zero_shared_8word_sequences=True,geometry_rejections=geometry_rejections,cf_counts=dict(collections.Counter(p['kind'] for p in cf)),m0_count=len(natural),holdout_count=len(holdout)))
print('Dataset complete',len(cf),len(natural),len(holdout),flush=True)
