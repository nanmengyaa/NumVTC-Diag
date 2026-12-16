"""Build exact FP32 scoring jobs and Table 4 rearrangement sets."""
from collections import Counter
import importlib
import json
from pathlib import Path
from common import NUMBER, OUT, ROOT, cohort, jsonl, write
import stage1_bridge

METHODS=('Tiny','M0','M1-Para','M1','M2')
GROUPS=('validation','permuted')
base,s1,scorer,contrasts=stage1_bridge.load()
NEUTRAL=s1.NEUTRAL

def dump(name,rows):
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def cache():
    old=ROOT/'exp_revision/outputs/stage1_v3/lm_scores_deepseek.jsonl'
    paths=[old,OUT/'lm_scores_fp32.jsonl']
    scores={}
    for path in paths:
        if path.exists():
            for row in jsonl(path):
                if row.get('dtype')=='float32':
                    scores.setdefault(row['id'],row)
    return scores

def main():
    scores=cache()
    metric=importlib.import_module('40_metrics')
    groups=cohort()
    _,_,valid=base.triple('deepseek')
    requests={}
    candidates={}
    observations=[]
    restorative=[]
    shape=lambda text:''.join('#' if c.isdigit() else c for c in text)
    def request(prefix,value,group):
        key=base.job_id(prefix,value)
        if key not in scores:
            requests.setdefault(key,dict(id=key,prefix=prefix,candidate=value,group=group))
        return key
    for group in GROUPS:
        pages=groups[group]
        by_id={p['id']:p for p in pages}
        original={p['index']:p for p in pages if p['kind']=='original'}
        for method in METHODS:
            raws=metric.aligned(group,method,pages)
            for row in raws:
                page=by_id[row['page_id']]
                text=Path(page['truth']).read_text(encoding='utf-8')
                target=list(NUMBER.finditer(text))
                for d in row['numbers']:
                    if not base.substitution(d):
                        continue
                    index=d['index']
                    match=target[index]
                    true,pred=d['truth'],d['output']
                    assert match.group()==true
                    prefix=text[:match.start()]
                    tag=f'{group}:{page["id"]}'
                    common=dict(method=method,group=group,kind=row['kind'],page=row['page_id'],page_index=row['index'],
                                number_index=index,truth=true,prediction=pred,
                                valid=not row['counts']['failure'],frozen_triple_valid=row['index'] in valid)
                    observations.append(dict(common,full_pred=request(prefix,pred,tag),
                                             full_truth=request(prefix,true,tag),
                                             neutral_pred={n:request(p,pred,n) for n,p in NEUTRAL.items()},
                                             neutral_truth={n:request(p,true,n) for n,p in NEUTRAL.items()}))
                    if group!='permuted' or row['kind']!='permuted':
                        continue
                    orig=original[row['index']]['numbers'][index]['original']
                    vals=s1.digits(true),s1.digits(orig),s1.digits(pred)
                    dt,do,dp=vals
                    bag_equal=Counter(dt)==Counter(dp) and dt!=dp
                    compatible=Counter(dt)==Counter(do) and do!=dt and (dt[0]=='0' or do[0]!='0')
                    assert not compatible or shape(true)==shape(orig)
                    n=s1.legal_count(dt)-1 if bag_equal and compatible else 0
                    entry=dict(common,original=orig,observed=base.norm(pred)==base.norm(orig),
                               observed_literal=pred==orig,legal=n)
                    if n:
                        bag=(shape(true),''.join(sorted(dt)),dt[0]!='0')
                        if bag not in candidates:
                            legal=list(s1.rearrangements(true))+[true]
                            assert len(legal)==len(set(legal))==n+1
                            candidates[bag]=[dict(value=value,ids={label:request(p,value,label)
                                                                  for label,p in NEUTRAL.items()}) for value in legal]
                        entry['bag']=list(bag)
                    restorative.append(entry)
    dump('lm_jobs.jsonl',requests.values())
    dump('prior_observations.jsonl',observations)
    dump('restoration_cases.jsonl',restorative)
    dump('restoration_bags.jsonl',(dict(bag=list(k),values=v) for k,v in candidates.items()))
    data=dict(new_jobs=len(requests),reused_fp32_cache_rows=len(scores),error_observations=len(observations),
              restoration_cases=len(restorative),historical_valid_triples=sorted(valid),
              largest_rearrangement_bag=max((x['legal'] for x in restorative),default=0),scopes=GROUPS)
    write('lm_preparation.json',data)
    print(data,flush=True)

if __name__=='__main__':
    main()
