"""Reconstruct paired statistics from the frozen per-page count and target records."""
from pathlib import Path
import sys,json,csv
from collections import defaultdict,Counter
import numpy as np
from functools import lru_cache
V=Path(sys.argv[1]);D=Path(sys.argv[2]);D.mkdir(parents=True,exist_ok=False)
def read(f):return json.loads(f.read_text())
def csvrows(f):return list(csv.DictReader(f.open()))
def save(f,data):
 with f.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
metrics=dict(substitution=('substitution','truth'),deletion=('deletion','truth'),error=('error','truth'),failure=('failure','pages'),cer=('char_edits','chars'),wer=('word_edits','words'),sequence_substitution=('sequence_substitution','reference_numbers'),sequence_deletion=('sequence_deletion','reference_numbers'),sequence_insertion=('sequence_insertion','reference_numbers'),numeric_edit=('sequence_edits','reference_numbers'))
fields=sorted({f for pair in metrics.values() for f in pair}|{'correct','repetitions','truncations','unmatched'})
combos=[('M0','M1-Para'),('M1','M1-Linear'),('M1-Para','M1-Linear'),('M0','M1-Linear')]
models=['M0','M1-Para','M1','M1-Linear']
rates={(r['seed'],r['model'],r['cohort'],r['condition'],r['metric']):r for r in csvrows(V/'seed_rates.csv')}
other={(r['seed'],r['baseline'],r['candidate'],r['cohort'],r['scope'],r['condition'],r['metric']):r for r in csvrows(V/'seed_contrasts.csv')}
@lru_cache(None)
def resampler(n):
 x=np.random.default_rng(20261210).integers(n,size=(5000,n))
 w=np.zeros((5001,n),dtype=np.float64); w[0]=1
 np.add.at(w,(np.arange(1,5001)[:,None],x),1)
 return w
def check(a,obj):
 finite=a[1:][np.isfinite(a[1:])]
 assert len(finite)==int(obj['finite_bootstrap'])
 np.testing.assert_allclose([a[0],*np.percentile(finite,[2.5,97.5])],[float(obj[k]) for k in ('value','low','high')],atol=1.e-12,rtol=0)
def idx(r):return (r['source'],r['kind'])
def from_raw(group,seed):
 data={}
 for m in models:
  raw=read(V/'scored'/seed/m/(group+'.json'))
  rows=raw['records'];d={idx(r):r for r in rows}
  assert len(d)==len(rows)==raw['evaluation']['pages']
  for r in rows:
   c=Counter(t[2] for t in r['numbers'])
   assert r['truth']==len(r['numbers'])==r['correct']+r['substitution']+r['deletion']
   assert c['correct']==r['correct'] and c['deletion']==r['deletion'] and r['substitution']==c['format_substitution']+c['other_substitution']
   assert r['sequence_edits']==r['sequence_substitution']+r['sequence_deletion']+r['sequence_insertion']
   assert r['error']==r['substitution']+r['deletion'] and r['pages']==1
  data[m]=d
 for m in models[1:]:
  assert data[m].keys()==data['M0'].keys()
  for k,r in data[m].items():
   z=data['M0'][k]
   assert all(z[t]==r[t] for t in ('page_id','truth','reference_numbers','chars','words'))
   assert [a[:2] for a in z['numbers']]==[a[:2] for a in r['numbers']]
 return data
def array(d,kinds,selected):
 bykind={}
 for k in kinds:
  bykind[k]=np.array([[d[x,k][col] for col in fields] for x in selected])
 if len(kinds)==2:
  pair=[]
  for x in selected:
   a,b=[d[x,k]['numbers'] for k in kinds]
   assert [v[0] for v in a]==[v[0] for v in b]
   changed=[(u,v) for u,v in zip(a,b) if u[1]!=v[1]]
   pair.append([sum(u[2]==v[2]=='correct' for u,v in changed),len(changed)])
  bykind['both_versions']=np.array(pair)
 return bykind
def evaluate(block,kinds,n):
 w=resampler(n)
 result={};cnt={}
 for k,a in block.items():
  mat=w@a
  if k=='both_versions':
   result[k,'both_correct']=mat[:,0]/mat[:,1];cnt[k,'both_correct']=list(map(int,mat[0]));continue
  for label,(num,den) in metrics.items():
   u,v=mat[:,fields.index(num)],mat[:,fields.index(den)]
   result[k,label]=u/v;cnt[k,label]=[int(u[0]),int(v[0])]
 if len(kinds)==2:
  for label in metrics:result['gap',label]=result[kinds[1],label]-result[kinds[0],label]
 return result,cnt
dist=[];stage12=[];allrows=[];checks=[];verified=set();verified_rates=set()
archive=read(V/'seed_results.json')
assert archive['bootstrap']==5000 and archive['seed']==20261210
for seed in ['20261206','20261207','20261208']:
 for group in ['validation','permuted','tables','serif','scan']:
  data=from_raw(group,seed)
  kinds=sorted({k for _,k in data['M0']},key=lambda x:('original' not in x,x))
  sources=sorted(set(i for i,k in data['M0']))
  failed={m:{i for (i,k),r in d.items() if r['failure']} for m,d in data.items()}
  for left,right in combos:
   bad=failed[left]|failed[right]
   if left=='M0' and right=='M1-Para' and group in ('validation','permuted'):
    for k in kinds:
     sel=[i for i in sources if all(not data[m][i,k]['failure'] for m in [left,right])]
     out=dict(seed=seed,cohort=group,condition=k,source_count=len(sources),pass_this_version=len(sel),pass_both_versions=len(sources)-len(bad))
     for m,tag in [(left,'a'),(right,'b')]:
      for col in ['truth','error','reference_numbers','sequence_edits','sequence_insertion']:
       out[tag+'_'+col]=sum(data[m][i,k][col] for i in sel)
     stage12.append(out)
   for scope in ['all_pages','common_success']:
    selected=[i for i in sources if scope=='all_pages' or i not in bad]
    if not selected:continue
    x,y=[array(data[m],kinds,selected) for m in [left,right]]
    n=len(selected)
    (va,ta),(vb,tb)=[evaluate(mat,kinds,n) for mat in [x,y]]
    main=dict(seed=seed,cohort=group,baseline=left,candidate=right,scope=scope,sources=len(sources),retained=n,inputs_per_model=n*len(kinds),failed_A=len(failed[left]),failed_B=len(failed[right]),failed_both=len(failed[left]&failed[right]),failed_union=len(bad))
    for key in va:
     if scope=='all_pages':
      for m,arr,cnt in [(left,va,ta),(right,vb,tb)]:
       ratekey=(seed,m,group,*key);ref=rates[ratekey]
       check(arr[key],ref);verified_rates.add(ratekey)
       if key in cnt:assert cnt[key]==[int(ref['numerator']),int(ref['denominator'])]
     delta=vb[key]-va[key]
     lookup=(seed,left,right,group,scope,*key)
     ref=other[lookup];assert int(ref['source_pages'])==n
     check(delta,ref);verified.add(lookup)
     ci=np.percentile(delta[1:],[2.5,97.5])
     if ((left,right)==combos[0] and group in ['validation','permuted'] and key in [('permuted','numeric_edit'),('replaced','numeric_edit'),('both_versions','both_correct')]) or (scope=='all_pages' and (left,right) in combos[:2] and ((group in ['validation','permuted'] and key==('both_versions','both_correct')) or (group=='tables' and key==('table','substitution')))):
      den=x[key[0]][:,1 if key[0]=='both_versions' else fields.index(metrics[key[1]][1])]
      den=resampler(n)[1:]@den
      diff=np.rint(delta[1:]*den)
      np.testing.assert_allclose(diff/den,delta[1:],rtol=0,atol=1e-12)
      dist.append((*lookup,' '.join(str(int(a))+'/'+str(int(b)) for a,b in sorted(zip(diff,den)))))
     checks.append(dict(**main,condition=key[0],metric=key[1],a_num=ta.get(key,['',''])[0],a_den=ta.get(key,['',''])[1],b_num=tb.get(key,['',''])[0],b_den=tb.get(key,['',''])[1],delta_pp=100*delta[0],low_pp=ci[0]*100,high_pp=ci[1]*100))
    for k in kinds:
     counts=dict(main,condition=k)
     for tag,block in [('a',x),('b',y)]:
      vals=dict(zip(fields,map(int,block[k].sum(0))))
      counts.update({tag+'_'+z:t for z,t in vals.items()})
      if len(kinds)==2:
       counts[tag+'_both_correct'],counts[tag+'_changed_positions']=map(int,block['both_versions'].sum(0))
      else:counts[tag+'_both_correct']=counts[tag+'_changed_positions']=''
     allrows.append(counts)
  print('confirmed',seed,group,len(sources),flush=True)
assert verified==set(other) and verified_rates==set(rates)
print('all matched',len(verified_rates),len(verified))
save(D/'seed_counts.csv',allrows);save(D/'seed_contrasts.csv',checks)
core=[x for x in checks if x['cohort'] in ['validation','permuted'] and (x['baseline'],x['candidate'])==combos[0] and x['metric'] in ('numeric_edit','both_correct') and x['condition'] in ['permuted','replaced','both_versions']]
save(D/'S29_reconstruction.csv',core)
for x in core:
 if x['metric']=='numeric_edit':print(*(x[k] for k in ('seed','cohort','scope','retained','failed_A','failed_B','failed_both','a_num','a_den','b_num','b_den')),*(round(x[k],3) for k in ('delta_pp','low_pp','high_pp')))

assert len(dist)==36
with open(D/'bootstrap.csv','w',newline='') as h:
 wr=csv.writer(h);wr.writerow(('seed','baseline','candidate','cohort','scope','condition','metric','draws'));wr.writerows(dist)
save(D/'S12_filter_diagnostic.csv',stage12)
