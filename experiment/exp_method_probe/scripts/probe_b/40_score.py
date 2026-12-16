"""Paired page-level percentile bootstrap across frozen and adapted OCR outputs."""
import argparse
import importlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from common import OUT, SEED, NUMBER, legacy, jsonl, read, write
ev=importlib.import_module('30_evaluate')
align=legacy('p4_align')
METHODS=('Tiny','Base','M0','M1','M2')
FIELDS=('numbers','substitution','deletion','total','failure','cer','chars','wer','words','format_substitution','other_substitution')
def interval(array):
    finite=array[1:][np.isfinite(array[1:])]
    return dict(value=float(array[0]) if np.isfinite(array[0]) else None,
                low=float(np.percentile(finite,2.5)) if len(finite) else None,
                high=float(np.percentile(finite,97.5)) if len(finite) else None,
                finite_bootstrap=len(finite))
def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=np.asarray(b)!=0)
def page_score(group,page,raw):
    a=align.analyze(page,raw)
    nums=[n for n in a['numbers'] if group!='permuted' and group!='scan' or page['numbers'][n['index']].get('permutable',True)]
    errors={k:sum(n['status']==k for n in nums) for k in ('format_substitution','other_substitution','deletion')}
    sub=errors['format_substitution']+errors['other_substitution']
    truth=align.norm(NUMBER.sub('',Path(page['truth']).read_text(encoding='utf-8')))
    pred=align.norm(NUMBER.sub('',raw['text']))
    scores=[(float(1-n['min_probability']),int(n['status']!='correct')) for n in nums if n['status']!='deletion']
    return dict(numbers=len(nums),substitution=sub,deletion=errors['deletion'],total=sub+errors['deletion'],
                failure=int(raw['repeat_31gram'] or raw['length_over2x'] or raw['truncated']),
                cer=Levenshtein.distance(truth,pred),chars=len(truth),wer=Levenshtein.distance(truth.split(),pred.split()),
                words=len(truth.split()),format_substitution=errors['format_substitution'],
                other_substitution=errors['other_substitution'],scores=scores,
                positions=raw['visual_tokens_including_separators'], generated_tokens=raw['new_tokens'])

def boot_weights(indices):
    n=len(indices)
    rng=np.random.default_rng(SEED)
    draws=rng.integers(n,size=(5000,n))
    return np.vstack([np.ones(n,dtype=int),np.array([np.bincount(d,minlength=n) for d in draws])])

def auc_samples(rows,method,indices,w):
    # Rank positives against negative scores, explicitly half-credit ties.
    index={i:j for j,i in enumerate(indices)}
    triples=sorted((score,error,index[r['index']]) for r in rows for score,error in r['methods'][method]['scores'])
    groups=defaultdict(lambda: np.zeros((2,len(indices)),dtype=int))
    for score,error,i in triples:
        groups[score][error,i]+=1
    if not triples:
        return np.full(len(w),np.nan)
    neg=np.stack([v[0] for v in groups.values()])
    pos=np.stack([v[1] for v in groups.values()])
    out=[]
    for start in range(0,len(w),128):
        wt=w[start:start+128]
        n=wt@neg.T
        p=wt@pos.T
        num=(p*(np.cumsum(n,axis=1)-0.5*n)).sum(axis=1)
        out.extend(divide(num,n.sum(axis=1)*p.sum(axis=1)))
    return np.array(out)

def rates(rows,methods,auc=False):
    indices=sorted({r['index'] for r in rows})
    w=boot_weights(indices)
    vectors={}
    for method in methods:
        by={i:np.zeros(len(FIELDS),dtype=int) for i in indices}
        for row in rows:
            by[row['index']]+=np.array([row['methods'][method][f] for f in FIELDS])
        sums=dict(zip(FIELDS,(w@np.stack(list(by.values()))).T))
        arrays={key:divide(sums[key],sums[denom]) for key,denom in
                [('substitution','numbers'),('deletion','numbers'),('total','numbers'),('cer','chars'),
                 ('wer','words'),('format_substitution','numbers'),('other_substitution','numbers')]}
        arrays['failure']=sums['failure']/len(rows)
        if auc:
            arrays['auroc']=auc_samples(rows,method,indices,w)
        vectors[method]=arrays
    result={}
    for method,arrays in vectors.items():
        result[method]=dict(pages=len(rows),clusters=len(indices),numbers=sum(r['methods'][method]['numbers'] for r in rows),
                            emitted_errors=sum(sum(e for _,e in r['methods'][method]['scores']) for r in rows),
                            intervals={k:interval(a) for k,a in arrays.items()},
                            deltas={ref:{k:interval(a-vectors[ref][k]) for k,a in arrays.items()}
                                    for ref in ('Tiny','M0','M1') if ref in vectors},
                            positions=sorted({r['methods'][method]['positions'] for r in rows}),
                            mean_generated_tokens=float(np.mean([r['methods'][method]['generated_tokens'] for r in rows])))
    return result,vectors

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--methods',nargs='+',default=list(METHODS),choices=METHODS)
    ap.add_argument('--prefix',default='')
    args=ap.parse_args()
    frozen=ev.frozen()
    raw=dict(frozen)
    methods=args.methods
    pages=ev.cohort()
    wanted={(g,p['id']) for g,p in pages}
    for method in methods:
        if method in ('Tiny','Base'):
            continue
        records=list(jsonl(OUT/method/'eval.jsonl'))
        assert {(r['group'],r['page_id']) for r in records}==wanted and len(records)==430
        assert read(OUT/method/'preflight.json')['serial']==read(OUT/method/'preflight.json')['batch']==5
        for record in records:
            assert record['visual_tokens_including_separators']==73 and record['new_tokens']==len(record['tokens'])
            raw[record['group'],record['page_id'],method]=record
    rows=[]
    for group,page in pages:
        rows.append(dict(group=group,kind=page['kind'],index=page['index'],id=page['id'],
                         methods={method:page_score(group,page,raw[group,page['id'],method]) for method in methods}))
    write(args.prefix+'page_metrics.json',rows)
    results={}
    gaps={}
    valid_only={}
    for group in ('validation','permuted','serif','tables','scan'):
        data=[r for r in rows if r['group']==group]
        kinds=sorted({r['kind'] for r in data})
        failed_indices={r['index'] for r in data
                        if any(r['methods'][m]['failure'] for m in methods)}
        for kind in ['pooled',*kinds]:
            selected=[r for r in data if kind=='pooled' or r['kind']==kind]
            value,_=rates(selected,methods,auc=group=='validation')
            results[f'{group}/{kind}']=value
            common_valid=[r for r in selected if r['index'] not in failed_indices]
            valid_only[f'{group}/{kind}']=rates(common_valid,methods)[0] if common_valid else {}
        if group!='tables':
            a=[r for r in data if 'original' in r['kind']]
            b=[r for r in data if 'original' not in r['kind']]
            assert {r['index'] for r in a}=={r['index'] for r in b}
            _,av=rates(a,methods,auc=False)
            _,bv=rates(b,methods,auc=False)
            gaps[group]={method:{metric:dict(gap=interval(bv[method][metric]-av[method][metric]),
                                           change_vs_Tiny=interval(bv[method][metric]-av[method][metric]-bv['Tiny'][metric]+av['Tiny'][metric]))
                                 for metric in ('substitution','deletion','total')} for method in methods}
    write(args.prefix+'metrics.json',dict(results=results,gaps=gaps,common_valid=valid_only,
                                         bootstrap=5000,seed=SEED,methods=methods))
    print('Scored',len(rows),'pages, methods',methods,flush=True)
if __name__=='__main__':
    main()
