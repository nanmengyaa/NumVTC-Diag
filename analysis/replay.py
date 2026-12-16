"""Replay paired intervals from aggregate draw distributions or an authorized ordered count table."""
import argparse
import csv
import hashlib
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Assertions must be enabled')

def rows(name):
    with (BASE / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def close(x, y, tol=1e-8):
    assert abs(float(x)-float(y)) < tol, (x, y)

def quantile(sorted_numbers, p):
    h=(len(sorted_numbers)-1)*p
    i=int(h)
    return sorted_numbers[i]+(h-i)*(sorted_numbers[i+1]-sorted_numbers[i])

def recompute(counts, specs, distributions):
    """Rebuild draws with two independent aggregation methods on the same indices."""
    import numpy as np
    data=rows(counts.resolve())
    assert len(data)==800
    blocks={}
    columns=['targets','words','a_substitution','a_deletion','a_word_edits',
             'b_substitution','b_deletion','b_word_edits']
    for g,t in [('validation','replaced'),('permuted','permuted')]:
        for condition in ('original',t):
            group=sorted((r for r in data if (r['cohort'],r['condition'])==(g,condition)),
                         key=lambda r:int(r['order']))
            assert [int(r['order']) for r in group]==list(range(200))
            blocks[g,condition]=np.array([[int(r[k]) for k in columns] for r in group])
            assert all(int(r[p+'_failure']) in [0,1] for p in 'ab' for r in group)
    for rec in rows('index_hashes.csv'):
        seed=int(rec['seed'])
        p=np.random.default_rng(seed).integers(0,200,(5000,200))
        assert hashlib.sha256(p.astype('<i8').tobytes()).hexdigest()==rec['matrix_sha256']
        w=np.array([np.bincount(t,minlength=200) for t in p])
        totals={}
        for key,block in blocks.items():
            direct=block[p].sum(axis=1)
            compressed=w@block
            np.testing.assert_array_equal(direct,compressed)
            totals[key]=np.vstack([block.sum(0),compressed]).T
        def metric(group,kind,m):
            n,words,sa,da,wa,sb,db,wb=totals[group,kind]
            if m=='substitution':return sb/n-sa/n
            if m=='deletion':return db/n-da/n
            if m=='wer':return wb/words-wa/words
            if m=='error':return (sb+db)/n-(sa+da)/n
            raise ValueError(m)
        for item,d in specs.items():
            g,k,m=d['cohort'],d['condition'],d['metric']
            if k=='gap':
                alt='replaced' if g=='validation' else 'permuted'
                delta=metric(g,alt,m)-metric(g,'original',m)
            else:
                delta=metric(g,k,m)
            close(100*delta[0],d['point_pp'])
            np.testing.assert_allclose(np.sort(100*delta[1:]),distributions[item,seed],atol=1e-8,rtol=0)
    print('PASS ordered counts, regenerated index hashes and both aggregation methods')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--counts',type=Path,help='Authorized private count matrix in the documented order')
    args=parser.parse_args()
    specs={int(d['item']):d for d in rows('interval_reference.csv')}
    assert len(specs)==14
    csv.field_size_limit(2**20)
    distributions={}
    for row in rows('interval_draws.csv'):
        item,seed=int(row['item']),int(row['bootstrap_seed'])
        d=specs[item]
        sample=list(map(float,row['draws_pp'].split()))
        assert len(sample)==5000 and sorted(sample)==sample
        distributions[item,seed]=sample
        lower,upper=[quantile(sample,p) for p in (.025,.975)]
        close(lower,row['low_pp'])
        close(upper,row['high_pp'])
        if 'point_pp' in d:
            close(d['point_pp'],row['point_pp'])
        d['point_pp']=row['point_pp']
        close(round(float(row['point_pp']),2),d['paper_pp'])
        if seed in [20261209,20261210]:
            side='paper' if seed==20261209 else 'csv'
            for x,label in [(lower,'low'),(upper,'high')]:
                close(round(x,2),d[side+'_'+label])
            assert d['zero_inclusion_changed']=='False'
        elif d['macro_06_low']:
            close(lower,d['macro_06_low'])
            close(upper,d['macro_06_high'])
    assert len(distributions)==42
    changed=0
    for d in specs.values():
        pairs=[(float(d[k+'_low']),float(d[k+'_high'])) for k in ('paper','csv')]
        assert len({lo<=0<=hi for lo,hi in pairs})==1
        changed+=pairs[0]!=pairs[1]
    assert changed==12
    print('PASS 14 contrasts, 42 distributions, 12 displayed intervals changed, 0 changes in inclusion of zero')
    if args.counts:
        recompute(args.counts,specs,distributions)
if __name__=='__main__':
    main()
