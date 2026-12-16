"""Measure full-page OCR outcomes with the historical alignment and page bootstrap."""
import argparse
from collections import Counter
import importlib
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import roc_auc_score
from common import ADAPTED, METHODS, NUMBER, OUT, SEED, SLICES, cohort, jsonl, legacy, read, write

ev=importlib.import_module('30_evaluate')
align=legacy('p4_align')
FIELDS=('truth','correct','format_substitution','other_substitution','deletion','failure',
        'chars','char_edits','words','word_edits','emitted_errors','high_conf_errors','generated')
METRICS={'substitution':('substitution','truth'),'deletion':('deletion','truth'),
         'error':('error','truth'),'failure':('failure','pages'),'cer':('char_edits','chars'),
         'wer':('word_edits','words'),'high_confidence_error_share':('high_conf_errors','emitted_errors'),
         'format_substitution':('format_substitution','truth'),'other_substitution':('other_substitution','truth')}
REFS=('Tiny','Base','M0','M1','M1-Para')

def interval(array):
    array=np.asarray(array)
    finite=array[1:][np.isfinite(array[1:])]
    low,high=np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else (None,None)
    return dict(value=float(array[0]) if np.isfinite(array[0]) else None,
                low=low,high=high,finite_bootstrap=len(finite))

def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=np.asarray(b)!=0)

def weights(n,seed=SEED):
    picks=np.random.default_rng(seed).integers(n,size=(5000,n))
    return np.vstack([np.ones(n,dtype=int),[np.bincount(d,minlength=n) for d in picks]])

def aligned(group,method,pages):
    path=OUT/'aligned'/f'{method}_{group}.json'
    if path.exists():
        data=read(path)
        assert {r['page_id'] for r in data}=={p['id'] for p in pages}
        return data
    inputs=ev.frozen_rows(group,method) if method in ('Tiny','Base') else ev.evaluation_rows(method,group)
    rows={}
    by_id={p['id']:p for p in pages}
    for raw in inputs:
        page=by_id[raw['page_id']]
        assert raw['page_id'] not in rows
        expected=273 if method=='Base' else 73
        assert raw['visual_tokens_including_separators']==expected
        ev.ocr.assert_saved(raw,'Base' if method=='Base' else 'Tiny')
        a=align.analyze(page,raw)
        nums=[n for n in a['numbers'] if group not in ('permuted','scan') or page['numbers'][n['index']]['permutable']]
        counters=Counter(d['status'] for d in nums)
        truth=align.norm(NUMBER.sub('',Path(page['truth']).read_text(encoding='utf-8')))
        pred=align.norm(NUMBER.sub('',raw['text']))
        assert raw['runaway']==(raw['repeat_31gram'] or raw['length_over2x'])
        assert sum(counters.values())==len(nums)
        errors=[d for d in nums if d['status'] not in ('correct','deletion')]
        counts=dict(counters,truth=len(nums),failure=int(raw['runaway'] or raw['truncated']),
                    chars=len(truth),char_edits=Levenshtein.distance(truth,pred),words=len(truth.split()),
                    word_edits=Levenshtein.distance(truth.split(),pred.split()),
                    emitted_errors=len(errors),high_conf_errors=sum(d['min_probability']>.9 for d in errors),
                    generated=raw['new_tokens'])
        numbers=[]
        for n in nums:
            numbers.append({k:n[k] for k in ('index','truth','status','output','min_probability') if k in n})
        rows[page['id']]=dict(page_id=page['id'],index=page['index'],kind=page['kind'],counts=counts,numbers=numbers)
    assert set(rows)==set(by_id), (group,method,len(rows),len(by_id))
    result=[rows[p['id']] for p in pages]
    write(str(path.relative_to(OUT)),result)
    print('Aligned',group,method,len(result),flush=True)
    return result

def auc_boot(rows, idx, w):
    triples=sorted((1-d['min_probability'],int(d['status']!='correct'),idx[r['index']])
                   for r in rows for d in r['numbers'] if d['output'] is not None)
    if not triples:
        return np.full(len(w),np.nan)
    keys, labels, ids=map(np.asarray,zip(*triples))
    _,code=np.unique(keys,return_inverse=True)
    scores=np.zeros((2,max(code)+1,len(idx)),dtype=np.float32)
    np.add.at(scores,(labels,code,ids),1)
    if len(np.unique(labels))==2:
        expected=roc_auc_score(labels,keys)
    else:
        return np.full(len(w),np.nan)
    out=[]
    wf=w.astype(np.float32)
    for t in range(0,len(wf),100):
        a=wf[t:t+100]
        neg=(a @ scores[0].T).astype(np.float64)
        pos=(a @ scores[1].T).astype(np.float64)
        out.extend(divide((pos*(np.cumsum(neg,axis=1)-neg*.5)).sum(axis=1),neg.sum(axis=1)*pos.sum(axis=1)))
    assert abs(out[0]-expected)<1e-12
    return np.array(out)

def vectors(rows,indices,with_auc):
    idx={i:j for j,i in enumerate(indices)}
    w=weights(len(indices))
    matrix=np.zeros((len(indices),len(FIELDS)),dtype=np.int64)
    for row in rows:
        matrix[idx[row['index']]] += [row['counts'].get(field,0) for field in FIELDS]
    totals=dict(zip(FIELDS,(w@matrix).T),pages=len(rows))
    totals['substitution']=totals['format_substitution']+totals['other_substitution']
    totals['error']=totals['substitution']+totals['deletion']
    fractions={key:divide(totals[a]+np.zeros(len(w)),totals[b]) for key,(a,b) in METRICS.items()}
    if with_auc:
        fractions['auroc']=auc_boot(rows,idx,w)
    counts={k:int(v[0]) for k,v in totals.items() if k!='pages'}
    counts['pages']=len(rows)
    return fractions,counts

def scope(by_method,has_auc=False):
    methods=list(by_method)
    if not by_method[methods[0]]:
        return {},{}
    indices=sorted({r['index'] for r in by_method[methods[0]]})
    assert all({r['index'] for r in rows}==set(indices) for rows in by_method.values())
    runs={name:vectors(rows,indices,has_auc) for name,rows in by_method.items()}
    region={name:dict(estimates={k:interval(v) for k,v in rates.items()},counts=counts,
                      contrasts={ref:{k:interval(v-runs[ref][0][k]) for k,v in rates.items()}
                                 for ref in REFS if ref in runs})
            for name,(rates,counts) in runs.items()}
    return region,{name:x[0] for name,x in runs.items()}

def summarize(group,by_method):
    samples=by_method['Tiny']
    kinds=sorted({r['kind'] for r in samples})
    region={}
    kind_rates={}
    for kind in ('pooled',*kinds):
        region[kind],kind_rates[kind]=scope({name:[p for p in rows if kind in ('pooled',p['kind'])]
                                           for name,rows in by_method.items()},has_auc=True)
    paired={}
    if len(kinds)==2:
        orig=next(k for k in kinds if 'original' in k)
        changed=next(k for k in kinds if k!=orig)
        gaps={m:{k:kind_rates[changed][m][k]-kind_rates[orig][m][k] for k in ('substitution','deletion','error')}
              for m in by_method}
        valid_by={name:{p['index'] for p in ps}-{p['index'] for p in ps if p['counts']['failure']}
                  for name,ps in by_method.items()}
        common_valid=set.intersection(*valid_by.values())
        subsets={}
        for name,ps in by_method.items():
            region_by,draws={},{}
            for kind in (orig,changed):
                region_by[kind],draws[kind]=scope({name:[p for p in ps if p['kind']==kind and p['index'] in valid_by[name]]})
            subsets[name]=dict(n=len(valid_by[name]),original=region_by[orig].get(name),
                               changed=region_by[changed].get(name),
                               gap={k:interval(draws[changed][name][k]-draws[orig][name][k])
                                    for k in ('substitution','deletion','error')} if all(draws.values()) else None)
        shared={kind:scope({name:[p for p in ps if p['kind']==kind and p['index'] in common_valid]
                            for name,ps in by_method.items()})[0] for kind in (orig,changed)}
        paired=dict(original=orig,changed=changed,
                    gaps={name:{k:interval(v) for k,v in x.items()} for name,x in gaps.items()},
                    gap_change={name:{ref:{k:interval(v-gaps[ref][k]) for k,v in x.items()}
                                      for ref in REFS if ref in gaps} for name,x in gaps.items()},
                    valid_pairs=subsets,common_valid_pairs=len(common_valid),common_valid_results=shared)
    return dict(methods=list(by_method),all_pages=region,paired=paired)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--frozen-only',action='store_true')
    ap.add_argument('--group',choices=SLICES)
    args=ap.parse_args()
    groups=cohort()
    methods=['Tiny','Base'] if args.frozen_only else [
        m for m in METHODS if m!='M1-Proj' or read(OUT/'projector_audit.json')['status']=='passed']
    dest='frozen_metrics.json' if args.frozen_only else 'metrics.json'
    results={}
    for group,pages in groups.items():
        if args.group and group!=args.group:
            continue
        relevant=[m for m in methods if not (args.frozen_only and m=='Base' and group=='serif'
                                             and not (OUT/'Base_serif/serif/complete.json').exists())]
        all_rows={m:aligned(group,m,pages) for m in relevant}
        results[group]=summarize(group,all_rows)
        print('Scored',group,len(pages),relevant,flush=True)
    write(dest if not args.group else f'{args.group}_{dest}',dict(groups=results,bootstrap=5000,seed=SEED))

if __name__=='__main__':
    main()
