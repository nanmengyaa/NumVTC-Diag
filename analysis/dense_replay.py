"""Recompute dense-table limits separately from the paragraph audit."""
import csv
from statistics import quantiles,mean
from pathlib import Path
base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
summary=read('dense_streams.csv')
draws=read('dense_ratios.csv')
assert len(summary)==2 and len(draws)==10000
assert len({r['indices_sha256_i64le_C'] for r in summary})==2
for s in summary:
    stream=s['bootstrap_seed']
    assert (s['training_seed'],s['n_pages'],s['targets'])==('20261206','120','22769')
    d=[100*int(x['delta_sub'])/int(x['targets']) for x in draws if x['bootstrap_seed']==stream]
    assert len(d)==5000==int(s['draws'])
    q=quantiles(d,n=40,method='inclusive')
    direct=100*(int(s['M1_Para_sub'])-int(s['M0_sub']))/int(s['targets'])
    vals=[direct,q[0],q[-1]]
    assert all(abs(v-float(s[k]))<1e-10 for v,k in zip(vals,['estimate_pp','low_pp','high_pp']))
    assert [round(v,2) for v in vals]=={'20261206':[-.5,-1.92,.51],'20261210':[-.5,-1.87,.49]}[stream]
    print('PASS dense table bootstrap stream',stream,'pp',vals)
v=[100*float(x['value']) for x in read('seed_contrasts.csv') if (x['cohort'],x['condition'],x['scope'],x['metric'],x['baseline'],x['candidate'])==
   ('tables','table','all_pages','substitution','M0','M1-Para')]
assert len(v)==3 and round(mean(v),2)==.01
print('PASS 3 fitted seeds, unweighted mean pp',mean(v))
