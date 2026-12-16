"""Independent split, article-title, paragraph and rendered file audit."""
from collections import Counter
from pathlib import Path
import re
import hashlib
import pyarrow.parquet as pq
from common import ROOT, OUT, SEED, read, write, sha, legacy
prep=legacy('p4_prepare','ocr2')
dataset=read(OUT/'dataset.json')
sources={
    'train':ROOT/'ocr4/p4_data/p4_wiki_train.parquet',
    'validation':ROOT/'ocr2/p4_data/p4_wiki_validation.parquet',
    'test':ROOT/'ocr/p4_literature/p4_wiki_test.parquet'
}
def title(text):
    m=re.fullmatch(r'\s*=\s+([^=]+?)\s+=\s*',text)
    return ' '.join(m[1].casefold().split()) if m else None
def norm(text):
    return ' '.join(text.split()).casefold()
def hash_text(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()
eval_titles=set()
eval_paragraphs=set()
for split in ('test','validation'):
    for text in pq.read_table(sources[split],columns=['text']).column('text').to_pylist():
        heading=title(text)
        if heading:
            eval_titles.add(heading)
        cleaned=prep.clean(text)
        if cleaned:
            eval_paragraphs.add(hash_text(cleaned))
train=pq.read_table(sources['train'],columns=['text']).column('text').to_pylist()
train_titles=[]
current=None
for text in train:
    current=title(text) or current
    train_titles.append(current)
# All documents that contributed to historical training-split evaluation.
eval_rows={r['dataset_row'] for pair in read(ROOT/'ocr4/p4_results/p4_pairs.json') for r in pair['source_paragraphs']}
eval_titles.update(train_titles[i] for i in eval_rows)
eval_paragraphs.update(hash_text(prep.clean(train[i])) for i in eval_rows)
unique={p['id']:p for pages in dataset.values() for p in pages}
hits=[]
for page in unique.values():
    for i in page['source_rows']:
        if train_titles[i] in eval_titles or hash_text(prep.clean(train[i])) in eval_paragraphs:
            hits.append(dict(page=page['id'],row=i,title=train_titles[i]))
    assert sha(page['image'])==page['image_sha256']
    assert sha(page['truth'])==page['text_sha256']
    assert page['seed']==(SEED+1 if page['kind']=='holdout' else SEED)
assert len(dataset['cf'])==len(dataset['m0'])==1600
assert Counter(p['kind'] for p in dataset['cf'])=={'original':500,'random':500,'permuted':400,'table':200}
assert all(p['kind']!='table' and not p['kind'] in ('random','permuted') for p in dataset['m0'])
train_docs={d for key in ('cf','m0') for p in dataset[key] for d in p['source_docs']}
heldout=[p for p in dataset['holdout'] if not set(p['source_docs'])&train_docs]
assert len(heldout)>0
write('heldout.json',heldout)
write('independent_audit.json',dict(unique_pages=len(unique),source_title_count=len(eval_titles),
     source_paragraph_hash_count=len(eval_paragraphs),hits=hits,heldout_disjoint_pages=len(heldout),
     source_rows_overlap=len({i for p in unique.values() for i in p['source_rows']}&eval_rows),
     dataset_sha256=sha(OUT/'dataset.json'),seeds_disjoint=SEED not in read(OUT/'data_audit.json')['historical_seeds']+[20261215,20261205]))
assert not hits,hits[:10]
print('Independent audit passed',len(unique),'unique renders;',len(heldout),'disjoint loss-monitor pages',flush=True)
