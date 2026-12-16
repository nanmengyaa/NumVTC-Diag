"""Compute FP32 prior, restorations, and frozen-tertile curves."""
from collections import defaultdict
from functools import lru_cache
import importlib
from math import fsum
import numpy as np
from common import OUT, ROOT, cohort, jsonl, read, write

jobs=importlib.import_module('41_mechanism_jobs')
metric=importlib.import_module('40_metrics')
MECHANISMS=jobs.METHODS
TERTILE_MODELS=('Tiny','M0','M1-Para','M1')
REDUCERS=('sequence_sum','mean_token')
SCOPES=('full_only',*jobs.NEUTRAL)

def prior_statistics(cache, methods=MECHANISMS):
    by=defaultdict(list)
    for row in jsonl(OUT/'prior_observations.jsonl'):
        by[row['group'],row['kind'],row['method']].append(row)
    prior=[]
    for group,pages in cohort().items():
        if group not in jobs.GROUPS:
            continue
        by_method={method:metric.aligned(group,method,pages) for method in methods}
        frozen_triples=set(read(OUT/'lm_preparation.json')['historical_valid_triples'])
        for kind in sorted({p['kind'] for p in pages}):
            page_rows=sorted((p for p in pages if p['kind']==kind),key=lambda p:p['id'])
            indices=[p['index'] for p in page_rows]
            assert set(indices)==set(range(200))
            positions={p:i for i,p in enumerate(indices)}
            valid={method:{r['index'] for r in rows if r['kind']==kind and not r['counts']['failure']}
                   for method,rows in by_method.items()}
            regions=('all','condition_valid','triple_valid') if group=='permuted' else ('all','condition_valid')
            for reducer in REDUCERS:
                for prefix in SCOPES:
                    for region in regions:
                        shared=[p for p in indices if region!='triple_valid' or p in frozen_triples]
                        shared_w=jobs.base.cluster_draws(len(shared))
                        vectors={}
                        for method in methods:
                            counts=np.zeros((len(indices),3),dtype=int)
                            for row in by[group,kind,method]:
                                if region=='condition_valid' and not row['valid']:
                                    continue
                                out=jobs.contrasts.contrast(row,cache,reducer,prefix)
                                assert out is not None,(method,row['page'])
                                i=positions[row['page_index']]
                                counts[i]+=(int(out['win']),1,int(out['tie']))
                            kept=[positions[p] for p in shared if region!='condition_valid' or p in valid[method]]
                            wins,total,ties=(jobs.base.cluster_draws(len(kept))@counts[kept]).T
                            rates=metric.divide(wins,total)
                            shared_counts=counts[[positions[p] for p in shared]]
                            active=np.array([region!='condition_valid' or p in valid[method] for p in shared])
                            shared_wins,shared_total,_=(shared_w@(shared_counts*active[:,None])).T
                            vectors[method]=metric.divide(shared_wins,shared_total)
                            prior.append(dict(group=group,kind=kind,method=method,reducer=reducer,prefix=prefix,scope=region,
                                              scored=int(total[0]),wins=int(wins[0]),ties=int(ties[0]),pages=len(kept),
                                              rate=metric.interval(rates),
                                              versus_tiny=metric.interval(vectors[method]-vectors['Tiny'])))
    return prior

def frozen_prior_replay(prior):
    historical=read(ROOT/'exp_revision/outputs/stage1_v3/01_prior_decomposition.json')
    rows={(r['dataset'],r['kind'],r['scope'],r['reducer'],r['prefix']):r for r in historical
          if r['model']=='deepseek' and r['mode']=='Tiny'}
    replay=[]
    for row in prior:
        if row['method']!='Tiny':
            continue
        dataset='paragraph_task04' if row['group']=='validation' else 'paragraph_task07'
        kind='random' if row['kind']=='replaced' else row['kind']
        frozen=rows[dataset,kind,row['scope'],row['reducer'],row['prefix']]
        new=dict(scored=row['scored'],wins=row['wins'],ties=row['ties'],pages=row['pages'],rate=row['rate'])
        old=dict(scored=frozen['scored'],wins=frozen['wins'],ties=frozen['ties'],
                 pages=frozen['bootstrap_pages'],rate=frozen['rate'])
        replay.append(dict(group=row['group'],kind=kind,scope=row['scope'],reducer=row['reducer'],
                           prefix=row['prefix'],current=new,frozen=old,exact=new==old))
    assert len(replay)==60
    return replay

def restoration_statistics(cache, scopes=('all_200','frozen_stage1_triples'), methods=MECHANISMS):
    by=defaultdict(list)
    for row in jsonl(OUT/'restoration_cases.jsonl'):
        by[row['method']].append(row)
    bags={tuple(r['bag']):r['values'] for r in jsonl(OUT/'restoration_bags.jsonl')}
    @lru_cache(maxsize=None)
    def weight(bag,true,original,prefix):
        values=[r for r in bags[bag] if r['value']!=true]
        idx=next(i for i,r in enumerate(values) if r['value']==original)
        logp=np.array([fsum(cache[r['ids'][prefix]]['token_log_probabilities']) for r in values])
        probabilities=np.exp(logp-logp.max())
        return float(probabilities[idx]/probabilities.sum())
    indices={scope:sorted(xs) for scope,xs in {
        'all_200':set(range(200)),
        'frozen_stage1_triples':set(read(OUT/'lm_preparation.json')['historical_valid_triples']),
    }.items()}
    restoration=[]
    for scope,ix in indices.items():
        if scope not in scopes:
            continue
        w=metric.weights(len(ix),seed=jobs.base.SEED)
        where={p:i for i,p in enumerate(ix)}
        for baseline in ('uniform',*jobs.NEUTRAL):
            vectors={}
            results={}
            for method in methods:
                counts=np.zeros((len(ix),5),dtype=float)
                for row in by[method]:
                    p=row['page_index']
                    if p not in where:
                        continue
                    n=row['legal']
                    value=0. if not n else (1/n if baseline=='uniform' else
                                             weight(tuple(row['bag']),row['truth'],row['original'],baseline))
                    counts[where[p]]+=(row['observed'],row['observed_literal'],value,1,n>0)
                obs,literal,exp,errors,eligible=(w@counts).T
                ratio=metric.divide(obs,exp)
                vectors[method]=ratio
                results[method]=(counts,dict(scope=scope,method=method,baseline=baseline,pages=len(ix),errors=int(errors[0]),
                            eligible=int(eligible[0]),observed=metric.interval(obs),observed_literal=metric.interval(literal),
                            expected=metric.interval(exp),ratio=metric.interval(ratio),
                            observed_rate=metric.interval(metric.divide(obs,errors))))
            for method in methods:
                counts,result=results[method]
                result['ratio_change_vs_tiny']=metric.interval(vectors[method]-vectors['Tiny'])
                if scope=='frozen_stage1_triples' and method=='Tiny':
                    # Replay Stage 1's original Table 4 CI, whose sampled
                    # population omitted pages without substitution errors.
                    data=counts[counts[:,3]>0]
                    native=jobs.base.cluster_draws(len(data)) @ data
                    result['stage1_error_page_bootstrap_ratio']=metric.interval(metric.divide(native[:,0],native[:,2]))
                    obs_tiny,literal_tiny,exp_tiny,errors_tiny,eligible_tiny=(w@counts).T
                    frozen=next(r for r in read(ROOT/'exp_revision/outputs/stage1_v3/02_table4_weighted.json')
                                if r['model']=='deepseek' and r['kind']=='permuted' and r['baseline']==baseline)
                    assert int(obs_tiny[0])==round(frozen['observed']['value'])
                    assert np.isclose(exp_tiny[0],frozen['expected']['value'],rtol=1e-10)
                    assert np.allclose([result['stage1_error_page_bootstrap_ratio'][k] for k in ('value','low','high')],
                                       [frozen['ratio'][k] for k in ('value','low','high')],atol=1e-12,rtol=0)
                restoration.append(result)
    return restoration

def tertile_statistics(cache=None, models=TERTILE_MODELS):
    inputs=ROOT/'ocr3/p4_results'
    cache=cache or {r['id']:r for r in jsonl(inputs/'p4_prior_scores.jsonl')}
    links=read(inputs/'p4_prior_links.json')
    items=sorted((cache[r['job']]['mean_log_probability'],r['page'],r['number_index'])
                 for r in links if r['label']=='truth' and r['kind']=='original')
    assert len(items)==5609
    bins={}
    bounds=[]
    for i,group in enumerate(np.array_split(np.arange(len(items)),3)):
        values=[items[n] for n in group]
        for score,page,index in values:
            bins[page,index]=i
        bounds.append(dict(tertile=i,n=len(values),min_prior=values[0][0],max_prior=values[-1][0]))
    frozen=read(inputs/'p4_prior_statistics.json')
    assert bounds==frozen['tertile_boundaries']
    pages=cohort()['validation']
    w=metric.weights(200)
    result={}
    curves={}
    for method in models:
        rows=metric.aligned('validation',method,pages)
        counts=np.zeros((2,3,200,2),dtype=int)
        for row in rows:
            kind=int(row['kind']=='replaced')
            for d in row['numbers']:
                p=row['index']
                t=bins[p,d['index']]
                counts[kind,t,p]+=(d['status']!='correct',1)
        total=w@counts
        curves[method]=metric.divide(total[...,0],total[...,1])
        c=curves[method]
        slopes=c[:,2]-c[:,0]
        ref=curves.get('Tiny',curves[method])[:,2]-curves.get('Tiny',curves[method])[:,0]
        result[method]=dict(tertiles={kind:[metric.interval(c[k,i]) for i in range(3)] for k,kind in enumerate(('original','random'))},
                            high_minus_low={kind:metric.interval(slopes[k]) for k,kind in enumerate(('original','random'))},
                            random_slope_change_vs_tiny=metric.interval(slopes[1]-ref[1]),
                            gap_slope=metric.interval(slopes[1]-slopes[0]),
                            gap_slope_change_vs_tiny=metric.interval(slopes[1]-slopes[0]-ref[1]+ref[0]))
    if 'Tiny' in result:
        ft=next(r for r in frozen['results'] if r['model']=='deepseek' and r['mode']=='Tiny')
        for i,t in enumerate(ft['P1']['tertiles']):
            for old,new in [('original','original'),('replaced','random')]:
                assert np.isclose(result['Tiny']['tertiles'][new][i]['value'],t[old]['value'])
    return dict(boundaries=bounds,results=result)

def main():
    cache=jobs.cache()
    for row in jsonl(OUT/'lm_jobs.jsonl'):
        assert row['id'] in cache, row
    prior=prior_statistics(cache)
    replay=frozen_prior_replay(prior)
    restorations=restoration_statistics(cache)
    write('mechanisms.json',dict(bootstrap=5000,precision='float32',prior=prior,frozen_prior_replay=replay,
                                 restoration=restorations,tertiles=tertile_statistics()))
    print('Exact frozen Tiny prior rows',sum(row['exact'] for row in replay),'/',len(replay),flush=True)
    print('Verified Stage 1 Table 4 replay, FP32 candidate coverage, and original tertile membership.',flush=True)

if __name__=='__main__':
    main()
