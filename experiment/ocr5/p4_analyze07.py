"""Fixed task07 endpoints, page-cluster bootstrap, frozen eligible positions."""
from p4_common import *
from p4_align import analyze
from p4_metrics_core import ranking
import argparse,numpy as np
SRC=(ROOT.parent/'ocr4')
MODES07={'deepseek':'Tiny','qwen':'Q576','deepseek2':'D768'}
TYPES07=['year_style','1-3_digits','4_digits_other','5+_digits']
def weights(n):
 if n==0:return np.zeros((5001,0))
 draw=np.random.default_rng(20261102+n).integers(0,n,size=(5000,n))
 return np.vstack([np.ones((1,n)),np.stack([(draw==i).sum(1) for i in range(n)],axis=1)])
def record(a):
 a=np.asarray(a);z=a[1:];v=z[np.isfinite(z)]
 return dict(value=float(a[0]) if np.isfinite(a[0]) else None,ci=dict(low=float(np.percentile(v,2.5)) if len(v) else None,high=float(np.percentile(v,97.5)) if len(v) else None,finite_fraction=float(len(v)/len(z))))
def divide(a,b):return np.divide(a,b,out=np.full(np.asarray(a).shape,np.nan),where=np.asarray(b)!=0)
def rr(num,den,w):return record(divide(w@np.asarray(num),w@np.asarray(den)))
def sub(d):return d['status'] in ('format_substitution','other_substitution')
def load_rows(tag):
 mode=MODES07[tag];selection=json.loads((OUT/f'p4_original_selection07_{tag}.json').read_text());run=json.loads((OUT/f'p4_permuted_run_{tag}.json').read_text())
 assert run['passed'] and run['rows']==200
 pages0={p['id']:p for p in read(SRC/'p4_results/p4_pages_pairs.jsonl')};pagesp={p['id']:p for p in read(OUT/'p4_pages_permuted.jsonl')};meta={p['index']:p for p in pagesp.values()}
 failed_geometry=set(json.loads((OUT/'p4_geometry_audit07.json').read_text())['failed_pages'])
 paths={'original':Path(selection['source']),'random':SRC/f'p4_results/p4_outputs_{tag}.jsonl','permuted':Path(run['source'])};output={}
 for kind,path in paths.items():
  source={}
  with path.open(encoding='utf-8') as f:
   for line in f:
    r=json.loads(line)
    if r['mode']==mode and r['kind']==('replaced' if kind=='random' else kind):
     assert r['index'] not in source,(tag,kind,'duplicate');source[r['index']]=r
  assert len(source)==200,(tag,kind,len(source));rows=[]
  for i in sorted(source):
   if i in failed_geometry:continue
   page=(pagesp if kind=='permuted' else pages0)[f'{"replaced" if kind=="random" else kind}_{i:03d}'];row=analyze(page,source[i]);assert len(row['numbers'])==len(meta[i]['numbers'])
   for d,m in zip(row['numbers'],meta[i]['numbers']):
    for key in ['permutable','type','original','permuted','random_replacement']:d[key]=m[key]
   row.update(kind07=kind,page_index=i);rows.append(row)
  output[kind]=rows
 write(OUT/f'p4_aligned07_{tag}.json',output);return output
def summarize(rows,indices=None,number_type=None,rank=False):
 if indices is not None:
  chosen=set(indices);rows=[r for r in rows if r['page_index'] in chosen]
 filtered=[dict(r,numbers=[d for d in r['numbers'] if d['permutable'] and (number_type is None or d['type']==number_type)]) for r in rows]
 w=weights(len(rows));den=np.array([len(r['numbers']) for r in filtered]);status={key:np.array([sum(d['status']==key for d in r['numbers']) for r in filtered]) for key in ('correct','format_substitution','other_substitution','deletion')}
 subs=status['format_substitution']+status['other_substitution'];data={k:rr(v,den,w) for k,v in status.items()}
 data.update(substitution_rate=rr(subs,den,w),numeric_error_rate=rr(den-status['correct'],den,w),deletion_rate=data['deletion'],failure_rate=rr([int(r['runaway'] or r['truncated']) for r in rows],[1]*len(rows),w))
 data['confident_wrong']=rr([sum(sub(d) and d['min_probability']>.9 for d in r['numbers']) for r in filtered],subs,w)
 if rank:
  auroc,ap=ranking(filtered,w,'min');data['AUROC_min']=record(auroc);data['AUPRC_min']=record(ap)
 counts=dict(pages=len(rows),pages_with_eligible_numbers=int((den>0).sum()),n_truth_numbers=int(den.sum()),n_substitution_errors=int(subs.sum()),n_deleted=int(status['deletion'].sum()),n_emitted_numbers=int((den-status['deletion']).sum()),failed_pages=sum(r['runaway'] or r['truncated'] for r in rows))
 return dict(metrics=data,counts=counts)
def contrasts(rows,indices,number_type=None):
 by={k:{r['page_index']:r for r in v} for k,v in rows.items()};w=weights(len(indices));num={};den=[]
 for kind in ('original','permuted','random'):
  counts=[]
  for i in indices:
   ds=[d for d in by[kind][i]['numbers'] if d['permutable'] and (number_type is None or d['type']==number_type)];counts.append(sum(sub(d) for d in ds))
   if kind=='original':den.append(len(ds))
  num[kind]=np.array(counts)
 rates={k:divide(w@v,w@np.asarray(den)) for k,v in num.items()};dp=rates['permuted']-rates['original'];dr=rates['random']-rates['original']
 return dict(pairs=len(indices),page_indices=indices,n_numbers=int(sum(den)),rates={k:record(v) for k,v in rates.items()},permuted_minus_original=record(dp),random_minus_original=record(dr),permuted_original_ratio=record(divide(w@num['permuted'],w@num['original'])),permuted_share_of_random=record(divide(dp,dr)))
def compute(tag,rows):
 by={k:{r['page_index']:r for r in v} for k,v in rows.items()};idx=sorted(by['original']);pair=[i for i in idx if not any(by[k][i]['runaway'] or by[k][i]['truncated'] for k in ('original','permuted'))];triple=[i for i in idx if not any(by[k][i]['runaway'] or by[k][i]['truncated'] for k in by)]
 cp=contrasts(rows,pair);ct=contrasts(rows,triple)
 def ge(v,t):return v is not None and v>=t
 gates=dict(difference_ge_2pp=ge(cp['permuted_minus_original']['value'],.02),difference_ci_excludes_zero_positive=cp['permuted_minus_original']['ci']['low'] is not None and cp['permuted_minus_original']['ci']['low']>0,ratio_ge_1_5=ge(cp['permuted_original_ratio']['value'],1.5),valid_pairs_ge_100=len(pair)>=100,permuted_share_ge_half=ge(ct['permuted_share_of_random']['value'],.5))
 stats=dict(model=tag,mode=MODES07[tag],seed=20261102,bootstrap=5000,all_pages={k:summarize(v,rank=True) for k,v in rows.items()},valid_pair=dict(contrast=cp,conditions={k:summarize(v,pair) for k,v in rows.items() if k in ('original','permuted')}),valid_triple=dict(contrast=ct,conditions={k:summarize(v,triple) for k,v in rows.items()}),by_number_type={t:contrasts(rows,triple,t) for t in TYPES07},gates=gates,decision=all(gates.values()) if tag!='deepseek2' else None,descriptive_only=tag=='deepseek2')
 write(OUT/f'p4_statistics07_{tag}.json',stats);return stats
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--tags',nargs='+',default=list(MODES07));args=ap.parse_args()
 for tag in args.tags:
  s=compute(tag,load_rows(tag));print(tag,s['decision'],s['valid_pair']['contrast'],flush=True)
 decisions={}
 for tag in MODES07:
  path=OUT/f'p4_statistics07_{tag}.json'
  if path.exists():decisions[tag]=json.loads(path.read_text())
 write(OUT/'p4_decisions07.json',decisions)
if __name__=='__main__':main()
