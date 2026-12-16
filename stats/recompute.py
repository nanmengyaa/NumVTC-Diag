"""Offline aggregate replay for the PAA audit. Use Python 3.10+ without -O."""
import csv, hashlib, json, statistics as st, math
from pathlib import Path
from collections import defaultdict

if not __debug__:
    raise RuntimeError("Enable assertions by omitting -O")
D = Path(__file__).resolve().parent

def rows(name):
    with (D/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-9), (a,b)

def ci(sample, expected):
    assert len(sample)==5000
    data=sorted(sample)
    for p,r in zip([.025,.975],expected):
        x=p*(len(data)-1)
        i=int(x)
        close(data[i]+(data[i+1]-data[i])*(x-i),r)

def receipts():
    j=json.loads((D/'receipt_counts.json').read_text(encoding='utf8'))
    g=j['three_way_correct']
    n=sum(g.values())
    assert n==j['records']==sum(j['mapping'].values())
    assert sum(j['cluster_size_hist'].values())==j['unique_images']
    assert sum(int(k)*v for k,v in j['cluster_size_hist'].items())==n
    counts=lambda i: sum(v for k,v in g.items() if k[i]=='1')
    disagree=lambda k,i: k[0]!=k[i]
    hist=rows('receipt_draws.csv')
    for i,(group,col) in enumerate([('planned','para'),('exploratory','mixed')],1):
        p=j[group]
        cells=[sum(v for k,v in g.items() if k[0]+k[i]==key) for key in ('11','10','01','00')]
        assert [n]+cells==[sum(c) for c in zip(*p['failure_strata'].values())]
        assert cells[1]+cells[2]==p['disagreements']
        for m,r in zip(['M0',p['candidate']],cells[2:0:-1]):
            assert sum(p['misses'][m]['frozen_reason'].values())==r
        for unit in ['record','cluster']:
            dist=[]
            for row in hist:
                if row['unit']==unit:
                    v=100*(int(row[col])-int(row['M0']))/int(row['n'])
                    dist.extend([v]*int(row['frequency']))
            ci(dist,p[unit+'_ci_pp'])
        print(group, 'A,B correct', counts(0),counts(i),'of',n,'A-only,B-only',*cells[1:3],
              'delta pp %.3f'%(100*(counts(i)-counts(0))/n))
    for i,tag in enumerate(['intersection','union','planned_only','exploratory_only']):
        s=0
        for k,v in g.items():
            a,b=disagree(k,1),disagree(k,2)
            if (a and b,a or b,a and not b,b and not a)[i]:
                s+=v
        assert j['sets'][tag][0]==s
        print(tag,s)

def preflight():
    summary=rows('preflight.csv')
    hist=rows('preflight_hist.csv')
    for t in summary:
        if t['model']!='ALL':
            continue
        s=t['scope']
        block=[r for r in summary if r['scope']==s and r['model']!='ALL']
        for key in t:
            if key in ['scope','model','seed','batch','unique_pages'] or key.endswith(('_min','_median','_max')):
                continue
            assert int(t[key])==sum(int(r[key]) for r in block)
        for key in ['first_diff','first_num_diff','one_n','batch_n','length_delta']:
            z=[]
            for v in hist:
                if v['scope']==s and v['metric']==key and v['value']:
                    z.extend([int(v['value'])]*int(v['count']))
            omit={'first_diff':'same_tokens','first_num_diff':'same_seq'}.get(key)
            assert len(z)==int(t['pairs'])-(int(t[omit]) if omit else 0)
            for f in [min,st.median,max]:
                close(f(z),t[key+'_'+f.__name__])
        for side in ['one_','batch_']:
            assert int(t[side+'n'])==int(t[side+'content'])+int(t[side+'eos'])
        for event in rows('preflight_events.csv'):
            if event['scope']!=s:
                continue
            m=event['metric']
            a,b,c,d=[int(event[z]) for z in ('n00','n01','n10','n11')]
            assert a+b+c+d==int(t['pairs'])
            assert c+d==int(t['one_'+m]) and b+d==int(t['batch_'+m])
            if m!='eos':
                assert b+c==int(t['total_flips' if m=='total' else 'failure_changed'])
        print(s,t['pairs'],'pairs, target hits %',
              *('%.3f'%(100*int(t[p+'hits'])/int(t[p+'targets'])) for p in ['one_','batch_']),
              'failure flips',t['failure_changed'])

metrics=dict(substitution=('substitution','truth'),deletion=('deletion','truth'),
             error=('error','truth'),failure=('failure','pages'),cer=('char_edits','chars'),
             wer=('word_edits','words'),sequence_substitution=('sequence_substitution','reference_numbers'),
             sequence_deletion=('sequence_deletion','reference_numbers'),
             sequence_insertion=('sequence_insertion','reference_numbers'),
             numeric_edit=('sequence_edits','reference_numbers'),
             both_correct=('both_correct','changed_positions'))

def key(r):
    return tuple(r[k] for k in ('seed','baseline','candidate','cohort','scope'))

def full(r):
    return key(r)+(r['condition'],r['metric'])

def synthetic():
    counts=defaultdict(dict)
    for r in rows('seed_counts.csv'):
        assert int(r['failed_union'])==int(r['failed_A'])+int(r['failed_B'])-int(r['failed_both'])
        assert int(r['retained'])==int(r['sources'])-(int(r['failed_union']) if r['scope']=='common_success' else 0)
        assert r['condition'] not in counts[key(r)]
        counts[key(r)][r['condition']]=r
        for p in ['a_','b_']:
            assert int(r[p+'pages'])==int(r['retained'])
            assert int(r[p+'sequence_edits'])==sum(int(r[p+'sequence_'+m]) for m in ('substitution','deletion','insertion'))
            assert int(r[p+'truth'])==int(r[p+'correct'])+int(r[p+'error'])
            assert int(r[p+'error'])==int(r[p+'deletion'])+int(r[p+'substitution'])
            if r['scope']=='common_success':
                assert int(r[p+'failure'])==0
    estimates={}
    for r in rows('seed_contrasts.csv'):
        block=counts[key(r)]
        assert full(r) not in estimates
        estimates[full(r)]=r
        num,den=metrics[r['metric']]
        k=r['condition']
        vals=[]
        for p in ['a_','b_']:
            def frac(row):
                return int(row[p+num])/int(row[p+den])
            if k=='gap':
                base,changed=sorted(block,key=lambda x:'original' not in x)
                v=frac(block[changed])-frac(block[base])
            else:
                u=next(iter(block.values())) if k=='both_versions' else block[k]
                assert (r[p+'num'],r[p+'den'])==(u[p+num],u[p+den])
                v=frac(u)
            vals.append(v)
        close(100*(vals[1]-vals[0]),r['delta_pp'])
    assert len(estimates)==3216
    core=rows('S29_reconstruction.csv')
    assert len(core)==24 and all(estimates[full(r)]==r for r in core)
    sampled=set()
    with open(D/'bootstrap.csv','r',encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            ref=estimates[full(row)]
            sampled.add(full(row))
            ci([100*int(x)/int(y) for x,y in (t.split('/') for t in row['draws'].split())],
               [ref['low_pp'],ref['high_pp']])
    assert len(sampled)==36 and all(full(r) in sampled for r in core)
    for k in ['validation','permuted']:
        for m in ['numeric_edit','both_correct']:
            for scope in ['all_pages','common_success']:
                sub=[r for r in core if r['cohort']==k and r['scope']==scope and r['metric']==m]
                ds=[float(r['delta_pp']) for r in sub]
                print(k,m,scope,'pp',*(f'{d:+.3f}' for d in ds),'mean %.3f SD %.3f'%(st.mean(ds),st.stdev(ds)))
    for z in rows('S29_counts.csv'):
        base=(z['seed'],'M0','M1-Para',z['cohort'],z['scope'])
        row=counts[base][z['condition']]
        for k in z.keys() & row.keys():
            assert z[k]==row[k]
        for name,num,den in [('edit','sequence_edits','reference_numbers'),('both','both_correct','changed_positions')]:
            for p in ['a_','b_']:
                close(z[p+name+'_pct'],100*int(z[p+num])/int(z[p+den]))
            close(z[name+'_delta_pp'],float(z['b_'+name+'_pct'])-float(z['a_'+name+'_pct']))
    for z in rows('S12_filter_diagnostic.csv'):
        base=(z['seed'],'M0','M1-Para',z['cohort'])
        q=counts[base+('common_success',)][z['condition']]
        assert int(q['retained'])==int(z['pass_both_versions'])<=int(z['pass_this_version'])<=int(z['source_count'])
    print('PASS 3216 contrasts, 36 paired intervals and 24 reconstructed rows')

if __name__=='__main__':
    if (D/'SHA256SUMS').is_file():
        for line in (D/'SHA256SUMS').read_text(encoding='utf8').splitlines():
            digest,name=line.split('  ',1)
            assert digest==hashlib.sha256((D/name).read_bytes()).hexdigest(),name
    receipts()
    preflight()
    synthetic()
