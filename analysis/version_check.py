"""Report the three fitted seeds separately. Requires only frozen aggregate CSVs.
No position-level significance tests. Source-page intervals come from the matched
export. Gap limits come from that export directly, never from subtracting limits.
"""
import csv
import math
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent
def read(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def near(a,b):
    assert math.isclose(a,b,rel_tol=0,abs_tol=1e-8),(a,b)

cells=read('joint_cells.csv')
flows=read('transition_cells.csv')
paired=read('joint_summary.csv')
exports=read('position_exports.csv')
contrasts=read('seed_contrasts.csv')
def index(rows):
    rows=[r for r in rows if r['metric']=='error' and r['baseline']=='M0' and
          r['candidate']=='M1-Para' and r['cohort'] in ('validation','permuted')]
    d={(r['seed'],r['cohort'],r['condition'],r['scope']):r for r in rows}
    assert len(rows)==len(d)==36
    return d
counts=index(exports)
estimates=index(contrasts)
assert counts.keys()==estimates.keys()
for key,r in counts.items():
    alt=estimates[key]
    assert int(r['sources'])==200 and int(alt['finite_bootstrap'])==5000
    assert int(alt['source_pages']) in (int(r['retained']),int(r['sources']))
    for field,second in [('delta_pp','value'),('low_pp','low'),('high_pp','high')]:
        near(float(r[field]),100*float(alt[second]))
    if r['condition']!='gap':
        assert int(r['a_den'])==int(r['b_den'])
        near(100*(int(r['b_num'])-int(r['a_num']))/int(r['a_den']),float(r['delta_pp']))
def net(r):
    return int(r['b_num'])-int(r['a_num'])
def fmt(r):
    a,b,c=(float(r[k]) for k in ('delta_pp','low_pp','high_pp'))
    return f'${a:+.2f}\\;[{b:+.2f},{c:+.2f}]$'
if not __debug__:raise ValueError('Enable assertions')
table=[r'\par\medskip\noindent\textbf{B. Position error by version and training seed (post hoc).}\par\smallskip',
       r'\renewcommand{\arraystretch}{1.1}\setlength{\tabcolsep}{1pt}',
       r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule',
       r'Cohort & Seed & Original (pp) & Changed (pp) & Difference (pp) \\\midrule']
results=[]
for cohort,change,name,N in [('validation','replaced','Random',5609),('permuted','permuted','Permuted',4006)]:
    if name=='Permuted':table.append(r'\addlinespace[2pt]')
    for seed in ('20261206','20261207','20261208'):
        def block(data):return [r for r in data if (r['cohort'],r['seed'])==(cohort,seed)]
        bits={tuple(int(r[k]) for k in ('A_original','A_changed','B_original','B_changed')):int(r['positions']) for r in block(cells)}
        t={r['M0']+r['M1_Para']:int(r['positions']) for r in block(flows)}
        assert len(bits)==len(t)==16 and sum(bits.values())==sum(t.values())==N
        assert all(n>=0 for n in [*t.values(),*bits.values()])
        def n(f):return sum(count for b,count in bits.items() if f(*b))
        for scope in ('all_pages','common_success'):
            u,v,g=[counts[seed,cohort,z,scope] for z in ('original',change,'gap')]
            near(float(g['delta_pp']),float(v['delta_pp'])-float(u['delta_pp']))
            if scope=='common_success':
                kept=u
                assert int(kept['retained'])==200-int(kept['failed_union'])
            else:
                orig,alter,gap=u,v,g
                assert [N-int(r[p+'_num']) for r in (u,v) for p in ('a','b')]==[n(lambda *b:b[i]) for i in (0,2,1,3)]
        common=n(lambda a,b,c,d:a and c)
        both_net=n(lambda a,b,c,d:c and d)-n(lambda a,b,c,d:a and b)
        gain=n(lambda a,b,c,d:a and c and d and not b)
        loss=n(lambda a,b,c,d:a and c and b and not d)
        old=t['BD']-t['DB']
        other=t['CD']-t['DC']
        assert common==sum(t[x+y] for x in 'BCD' for y in 'BCD')
        assert (gain,loss)==(t['BD']+t['CD'],t['DB']+t['DC'])
        assert gain-loss==old+other and both_net==old+other+t['AD']-t['DA']
        series={r['scope']:r for r in block(paired)}
        assert both_net==int(series['all']['net']) and common==int(series['common_original']['positions'])
        assert gain-loss==int(series['common_original']['net'])
        near(100*both_net/N,float(series['all']['delta_pp']))
        result=dict(seed=seed,cohort=name,positions=N,
            original_errors_M0=int(orig['a_num']),original_errors_M1_Para=int(orig['b_num']),
            original_error_delta=net(orig),kept_sources=int(kept['retained']),
            original_delta_kept=net(kept),other_sources=200-int(kept['retained']),
            original_delta_other=net(orig)-net(kept),
            changed_error_delta=net(alter),both_versions_net=both_net,
            common_original=common,gains=gain,losses=loss,net=gain-loss,
            old_to_right=t['BD'],right_to_old=t['DB'],old_net=old,
            other_to_right=t['CD'],right_to_other=t['DC'],other_net=other,
            old_net_pct_of_net=round(100*old/(gain-loss),5) if gain!=loss else '')
        for part,r in [('original',orig),('changed',alter),('gap',gap)]:
            for k in ['delta_pp','low_pp','high_pp']:
                result[part+'_'+k]=f"{float(r[k]):.8f}"
        results.append(result)
        table.append(' & '.join([name,seed,fmt(orig),fmt(alter),fmt(gap)])+r'\\')
        print('PASS',name,seed,'Original errors, all / kept / other',net(orig),net(kept),net(orig)-net(kept),
              'Changed',net(alter),'common gains from B and C, net',old,other,'of',gain-loss)
table.extend([r'\bottomrule\end{tabular*}',
              r'\par\smallskip\noindent Difference is Changed minus Original within the same run. All 200 sources enter both rates. Intervals use paired draws for each contrast separately and are unadjusted for multiple comparisons. Negative values indicate lower error for M1-Para or a smaller increase after the change.'])
with (base/'version_checks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(results)
(base.parent/'supplement/tables/tab_version_checks.tex').write_text('\n'.join(table)+'\n')
for name in ('Random','Permuted'):
    chunk=[r for r in results if r['cohort']==name]
    print('Equal-seed means in pp',name,
          [round(mean(float(row[k+'_delta_pp']) for row in chunk),5) for k in ('original','changed','gap')])
