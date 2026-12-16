"""Build Table 3A and S30 from fixed aggregate exports. No model or raw records."""
import csv,json,statistics
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parent
def load(name):
    with (base/(name+'.csv')).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def frac(r):return int(r['numerator'])/int(r['denominator'])
rates={(r['cohort'],r['seed'],r['model'],r['condition'],r['metric']):r for r in load('seed_rates')}
cs={(r['cohort'],r['seed'],r['condition'],r['metric']):r for r in load('seed_contrasts')
    if (r['scope'],r['baseline'],r['candidate'])==('all_pages','M0','M1-Para')}
def check(g,s,cond,metric):
    r=cs[g,s,cond,metric]
    a,b=[rates[g,s,m,cond,metric] for m in ('M0','M1-Para')]
    assert abs(frac(b)-frac(a)-float(r['value']))<1.e-10
    assert int(r['finite_bootstrap'])==5000 and int(r['source_pages'])==200
    return [frac(a)*100,frac(b)*100]+[100*float(r[k]) for k in ('value','low','high')]
def fmt(x):
    return '$%+.2f$ $[%+.2f,%+.2f]$'%tuple(x)
def write(file,lines):file.write_text('\n'.join(lines)+'\n')
tex=[r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule',
     r'Cohort & Seed & Standard (\%) & CF-LoRA (\%) & $\Delta$ paired (pp) [95\% CI] & $\Delta$ edit rate (pp) [95\% CI] \\',
     r'\midrule']
for name,g,cond in [('Random','validation','replaced'),('Permuted','permuted','permuted')]:
    records=[]
    if g=='permuted':tex.append(r'\midrule')
    for i in range(3):
        s=str(20261206+i)
        pair=check(g,s,'both_versions','both_correct')
        edit=check(g,s,cond,'numeric_edit')
        records.append([*pair[:3],edit[2]])
        tex.append(' & '.join([name if not i else '',s,'%.2f'%pair[0],'%.2f'%pair[1],fmt(pair[2:]),fmt(edit[2:])])+r' \\')
    avg=[statistics.mean(x) for x in zip(*records)]
    print(name,avg)
    tex.append(r'\addlinespace[1pt] & \textbf{Mean} & \textbf{%.2f} & \textbf{%.2f} & $\mathbf{%+.2f}$ & $\mathbf{%+.2f}$ \\'%tuple(avg))
tex.append(r'\bottomrule\end{tabular*}')
write(root/'manuscript/tables/seed_overview.tex',tex)
def read(n):return json.loads((base/'cord'/(n+'.json')).read_text())
q,b,c,d=map(read,['DEV17_PAIRS','DEV17_PROFILE','DEV17_REPLAY','DEV18_FIELDS'])
assert c['mechanical_gate'] and d['reference_gate'] and b['training_seed']==20261206
assert c['records']==d['records']==100 and b['totals']['all_readings']==200
assert sum(c['reference_flow'].values())==100 and c['reference_flow']['eligible']==96
assert sum(v['entries'] for v in d['reference_flow'].values())==1219
assert d['reference_flow']['price']['entries']==568 and d['reference_flow']['quantity']['entries']==242
assert d['pressure_tests']['eligible']==639
p=d['paired']
assert Counter(p['all']['unordered_pairs'])==Counter(p['price']['unordered_pairs'])+Counter(p['quantity']['unordered_pairs'])
assert [p['all'][k] for k in ['receipts','receipts_with_strict_digit_discordance']]==[99,2]
tex=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule',
     r' & & \multicolumn{3}{c}{Strict outcome} & \multicolumn{3}{c}{Reason for a single pass} \\',
     r'\cmidrule(lr){3-5}\cmidrule(l){6-8}Field & Pairs & Both & One & Neither & Digits & Format & Unlocated \\','\\midrule']
for name,data in [('Total',q),('Other prices',p['price']),('Quantities',p['quantity']),('Non-total fields',p['all'])]:
    basecounts=Counter(); why=Counter();n=data.get('fields',data.get('eligible_receipts'))
    for m,accept in [('strict',{'literal'}),('relaxed' if name=='Total' else 'format_relaxed',{'literal','format_only'})]:
        basecounts.clear();why.clear();t=data[m]
        for key,z in data['unordered_pairs'].items():
            pair=key.split(' + ')
            hits=sum(s in accept for s in pair)
            basecounts[hits]+=z
            if hits==1:why[next(s for s in pair if s not in accept)]+=z
        assert sum(basecounts.values())==n and sum(why.values())==basecounts[1]
        assert [basecounts[k] for k in (2,1,0)]==[t[j] for j in ['both_pass','one_pass','neither_pass']]
        assert why==Counter(t.get('nonpassing_side',t.get('nonpassing_side_when_only_one_passes')))
        if name=='Total':
            assert basecounts[2]*2+basecounts[1]==b['totals']['primary_correct' if m=='strict' else 'relaxed_correct']
        if m=='strict':
            if name in ('Other prices','Non-total fields'):tex.append(r'\midrule')
            tex.append(' & '.join([name]+[str(z) for z in [n,basecounts[2],basecounts[1],basecounts[0],why['digit_mismatch'],why['format_only'],why['unlocated']]])+r' \\')
assert p['all']['format_relaxed']['one_pass']==11
assert sum(k for pair,k in p['all']['unordered_pairs'].items() if 'failed' in pair or 'unlocated' in pair)==210
assert c['probes']['two_omissions_attempted']==72 and c['probes']['two_omissions_strict_credit']==0
assert c['probes']['wrapped_strict_credit']==81
assert c['probes']['two_omissions_v16_credit']==33 and c['probes']['wrapped_v16_credit']==95
assert b['totals']['eligible_readings']==192 and b['totals']['digit_string_somewhere_when_unlocated']==21
assert sum(row['unlocated'] for row in b['by_failed'].values())==27
assert b['by_failed']['0']['unlocated']==q['mutually_exclusive_outputs']['unlocated']==24
assert b['totals']['all_failed']==q['mutually_exclusive_outputs']['failed']==5
assert p['all']['strict']['receipts_with_one_pass']==9
assert p['price']['receipts_with_strict_digit_discordance']==2
assert p['quantity']['receipts_with_strict_digit_discordance']==0
tex.append(r'\bottomrule\end{tabular*}')
write(root/'supplement/tables/cord_summary.tex',tex)
print('PASS six matched-seed and page edit contrasts, CORD anonymous summary checks')
