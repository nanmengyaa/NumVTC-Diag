"""Verify frozen adapters, audit all cohorts, and form the matched paragraph pool."""
from collections import Counter
import hashlib
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path
from common import ROOT, OUT, HISTORY, DS, NUMBER, SEED, adapter, cohort, legacy, read, sha, targets, jsonl, write

def digest(text):
    return hashlib.sha256(' '.join(text.split()).casefold().encode()).hexdigest()

def grams(text):
    words=text.casefold().split()
    return (' '.join(words[i:i+8]) for i in range(len(words)-7))

def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    audit=read(HISTORY/'independent_audit.json')
    audit_sources=read(HISTORY/'data_audit.json')
    assert audit['seeds_disjoint'] and audit['hits']==[] and audit['source_rows_overlap']==0
    dataset_file=HISTORY/'dataset.json'
    assert audit['dataset_sha256']==sha(dataset_file)
    assert audit_sources['seed']==SEED
    hashes={}
    for mode in ('M0','M1','M2'):
        hashes[mode]=sha(adapter(mode))
        assert hashes[mode]==read(HISTORY/mode/'complete.json')['adapter_sha256']
        assert hashes[mode]==read(HISTORY/mode/'preflight.json')['adapter_sha256']
    ds=read(dataset_file)
    unique={p['id']:p for rows in ds.values() for p in rows}
    assert len(unique)==2740
    # Coverage uses the complete historical manifests, prior source-title and
    # paragraph audit, and a direct comparison to all evaluation GT text.
    evaluation=[p for rows in cohort().values() for p in rows]
    evaluation.extend(jsonl(ROOT/'exp_revision/outputs/stage2/causal_pages.jsonl'))
    evaluation.extend(jsonl(ROOT/'ocr/p4_results/p4_pages.jsonl'))
    text=[Path(p['truth']).read_text(encoding='utf-8') for p in evaluation]
    blocked_hashes={digest(t) for t in text}
    blocked_grams={g for t in text for g in grams(t)}
    for page in unique.values():
        truth=Path(page['truth']).read_text(encoding='utf-8')
        assert digest(truth) not in blocked_hashes and not any(g in blocked_grams for g in grams(truth)), page['id']
        assert sha(page['truth'])==page['text_sha256']
        assert sha(page['image'])==page['image_sha256']
        assert page['seed']==SEED+(page['kind']=='holdout')
    assert not ({r for p in unique.values() for r in p['source_rows']} &
                {x['dataset_row'] for pair in read(ROOT/'ocr4/p4_results/p4_pairs.json') for x in pair['source_paragraphs']})
    raw=pq.read_table(audit_sources['source'],columns=['text']).column('text').to_pylist()
    pages={p['kind']+str(p['index']):p for p in ds['cf']}
    original=[p for p in ds['m0'] if p['kind']=='m0']
    assert len(original)==200
    random.Random(SEED).shuffle(original)
    chosen={p['id'] for p in original[:100]}
    rng=random.Random(SEED)
    tok=AutoTokenizer.from_pretrained(DS,trust_remote_code=True,local_files_only=True)
    prep=legacy('p4_prepare','ocr2')
    perm=legacy('p4_prepare07','ocr5')
    font=ImageFont.truetype(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'),20)
    generated=OUT/'para_training'
    generated.mkdir(exist_ok=True)
    para=[]
    for natural in ds['m0']:
        kind=natural['kind']
        stems={'m0_random':'random','m0_permuted':'permuted'}
        if kind in stems:
            row=dict(pages[stems[kind]+str(natural['index'])])
        elif natural['id'] in chosen:
            original_text=' '.join(Path(natural['truth']).read_text(encoding='utf-8').splitlines())
            a=prep.layout(original_text,font,20)
            assert '\n'.join(a[0])==Path(natural['truth']).read_text(encoding='utf-8')
            for attempt in range(100):
                candidate=NUMBER.sub(lambda m:perm.permute_number(m.group(),rng)[0],original_text)
                b=prep.layout(candidate,font,20)
                if candidate!=original_text and a[1]==b[1] and [(n['bbox'],n['ink_bbox']) for n in a[2]]==[(n['bbox'],n['ink_bbox']) for n in b[2]]:
                    break
            else:
                raise RuntimeError(f'Cannot form an exact matched permutation for {natural["id"]}')
            assert raw[natural['source_rows'][0]].strip()
            truth='\n'.join(b[0])
            assert digest(truth) not in blocked_hashes and not any(g in blocked_grams for g in grams(truth))
            name='permuted_'+natural['id']
            tp,ip=generated/f'{name}.txt',generated/f'{name}.png'
            img=Image.new('RGB',(1280,1280),'white')
            draw=ImageDraw.Draw(img)
            for j,line in enumerate(b[0]):
                draw.text((64,64+(j+.5)*27),line,font=font,fill='black',anchor='lm')
            img.save(ip)
            tp.write_text(truth,encoding='utf-8')
            ids, mask=targets(tok,truth)
            row=dict(natural,id=name,kind='permuted',image=str(ip),truth=str(tp),
                     text_sha256=sha(tp),image_sha256=sha(ip),target_ids=ids,digit_token_indices=mask)
        else:
            row=dict(natural,kind='original')
        assert row['source_rows']==natural['source_rows'] and row['source_docs']==natural['source_docs']
        para.append(dict(row,natural_id=natural['id']))
    counts=Counter(p['kind'] for p in para)
    assert counts=={'original':600,'random':500,'permuted':500}
    assert len({p["id"] for p in para} & {p["id"] for p in ds["cf"]})==1400
    write('para_dataset.json',para)
    write('reuse_audit.json',dict(frozen_dataset_sha256=sha(dataset_file),frozen_adapter_hashes=hashes,
                                  train_and_monitor_images_verified=len(unique),frozen_eval_pages=len(evaluation),
                                  frozen_benchmarks={k:len(v) for k,v in cohort().items()},
                                  eval_exact_and_8word_matches=0,matched_m0_pages=len(para),
                                  para_counts=counts,new_reshuffles=len(chosen),seed=SEED))
    print('Verified 2740 cached images and identical M0 source exposure',dict(counts),flush=True)

if __name__=='__main__':
    main()
