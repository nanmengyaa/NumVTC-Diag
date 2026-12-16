"""Cross-check the two independent aggregate encodings of aligned transitions."""
from pathlib import Path
from statistics import mean
import csv, sys
base=Path(__file__).resolve().parent
def rows(name):
    with (base/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def summarize():
    digest=[]
    for seed in ('20261206','20261207','20261208'):
        for group in ('validation','permuted'):
            def block(name):return [x for x in rows(name) if (x['seed'],x['cohort'])==(seed,group)]
            cells=block('joint_cells.csv')
            flows=block('transition_cells.csv')
            t={r['M0']+r['M1_Para']:int(r['positions']) for r in flows}
            assert len(t)==len(flows)==len(cells)==16
            bits={tuple(int(r[x]) for x in ('A_original','A_changed','B_original','B_changed')):int(r['positions']) for r in cells}
            assert len(bits)==16 and all(v>=0 for v in [*bits.values(),*t.values()])
            for i in ('A','BC','D'):
                for j in ('A','BC','D'):
                    def state(o,c):return 'A' if not o else 'D' if c else 'BC'
                    assert sum(t[x+y] for x in i for y in j)==sum(v for (a,b,c,d),v in bits.items() if state(a,b)==i and state(c,d)==j)
            ref={x['model']:x for x in block('seed_rates.csv') if x['condition']=='both_versions' and x['metric']=='both_correct'}
            contrast,=[r for r in block('seed_contrasts.csv') if (r['scope'],r['baseline'],r['candidate'],r['metric'])==('all_pages','M0','M1-Para','both_correct')]
            for conditional in (False, True):
                def count(f):
                    return sum(v for (a,b,c,d),v in bits.items() if (not conditional or (a and c)) and f(a*b,c*d))
                n=count(lambda x,y:True)
                gains=count(lambda x,y:y and not x); losses=count(lambda x,y:x and not y)
                both=count(lambda x,y:x and y); neither=count(lambda x,y:not (x or y))
                a,b=both+losses,both+gains
                net=gains-losses
                assert n==both+neither+gains+losses and net==b-a
                if not conditional:
                    for model,correct in [('M0',a),('M1-Para',b)]:
                        assert (n,correct)==tuple(int(ref[model][k]) for k in ('denominator','numerator'))
                    assert int(contrast['source_pages'])==200 and abs(float(contrast['value'])-net/n)<1e-12
                else:
                    assert (gains,losses)==(t['BD']+t['CD'],t['DB']+t['DC'])
                row=dict(seed=seed,cohort=group,scope='common_original' if conditional else 'all',sources=200,
                         positions=n,M0_correct=a,M1_Para_correct=b,both=both,neither=neither,gains=gains,losses=losses,
                         net=net,delta_pp=f'{100*net/n:+.8f}')
                digest.append(row)
            assert digest[-2]['net']==net+t['AD']-t['DA']
    return digest
if __name__=='__main__':
    data=summarize()
    if sys.argv[1:]==['--write']:
        with (base/'joint_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
            w.writeheader();w.writerows(data)
    assert rows('joint_summary.csv')==[{k:str(v) for k,v in r.items()} for r in data]
    for group in ('validation','permuted'):
        for scope in ('all','common_original'):
            values=[float(r['delta_pp']) for r in data if (r['cohort'],r['scope'])==(group,scope)]
            print('PASS',group,scope,'equal-seed mean pp',round(mean(values),4),'range',min(values),max(values))
