"""Regenerate the matched-seed panels and the Permuted edit decomposition.
Run from the source root using Python 3 and Matplotlib. The two source CSVs are
unchanged aggregate exports. This script checks point estimates, not bootstraps.
"""
from pathlib import Path
import csv, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
dst=base.parent/'supplement'
def read(k):
    with (base/('seed_'+k+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
rs=read('rates')
cs=read('contrasts')
R={(int(r['seed']),r['model'],r['cohort'],r['condition'],r['metric']):r for r in rs}
C={(int(r['seed']),r['baseline'],r['candidate'],r['cohort'],r['condition'],r['metric'],r['scope']):r for r in cs}
assert len(R)==len(rs)==1608 and len(C)==len(cs)==3216
for (s,m,g,t,k),v in R.items():
    if t=='gap':
        o='serif_original' if g=='serif' else 'original'
        c={'validation':'replaced','serif':'serif_replaced','permuted':'permuted','scan':'permuted'}[g]
        x=float(R[s,m,g,c,k]['value'])-float(R[s,m,g,o,k]['value'])
    else:
        x=int(v['numerator'])/int(v['denominator'])
    assert abs(x-float(v['value']))<1e-10
for (s,b,a,g,t,k,u),v in C.items():
    if u=='all_pages':
        assert abs(float(R[s,a,g,t,k]['value'])-float(R[s,b,g,t,k]['value'])-float(v['value']))<1e-10
seeds=[20261206,20261207,20261208]
def pp(r): return tuple(float(r[q])*100 for q in ['low','value','high'])
panels=[('validation','both_versions','both_correct'),('permuted','both_versions','both_correct'),('tables','table','substitution')]
pairs=[('M0','M1-Para'),('M1','M1-Linear')]
fig=plt.figure(figsize=(6.52,3.95))
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10,'axes.unicode_minus':True})
for j,(title,sub) in enumerate(zip(['Random','Permuted','Dense tables'],['Both correct (pp)','Both correct (pp)','Substitutions (pp)'])):
    fig.text(.275+.282*j,.969,title,fontsize=11,weight='bold',ha='center',va='top',color='#12283c')
    fig.text(.275+.282*j,.924,sub,fontsize=10,ha='center',va='top',color='#33465b')
for row,((b,a),title,col) in enumerate(zip(pairs,['(a)  M1-Para minus M0     /     Paragraph augmentation','(b)  M1-Linear minus M1     /     Within-cell anchor jitter'],['#006d67','#414b95'])):
    fig.text(.015,.823-row*.423,title,fontsize=10.8,ha='left',color=col,weight='bold')
    for j,panel in enumerate(panels):
        ax=fig.add_axes([.160+.282*j,.513-.423*row,.230,.280])
        xx=[]
        for y,s in enumerate(seeds):
            r=C[(s,b,a,*panel,'all_pages')]
            assert int(r['finite_bootstrap'])==5000
            lo,x,hi=pp(r);xx.append(x)
            ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',ms=5.9,capsize=3,color=col,ecolor=col,mew=1,elinewidth=1.55,zorder=3)
        print(a,b,panel,xx,st.mean(xx),st.stdev(xx))
        ax.axvline(0,color='#657786',lw=.85,ls='--')
        ax.set_ylim(2.47,-.47)
        ax.set_yticks([0,1,2],[str(s) for s in seeds] if j==0 else [])
        ax.tick_params(axis='y',length=0,labelsize=9.7,colors='#24394b',pad=6)
        ax.spines[['left','top','right']].set_visible(False)
        ax.spines['bottom'].set_color('#b6c3cc')
        ax.tick_params(axis='x',length=2.5,labelsize=9.7,pad=3,colors='#33465b')
        ax.set_axisbelow(True);ax.grid(axis='y',color='#e1e8ee',linewidth=.6)
        if not row:
            lim=[(-.5,8),(-.7,14.5),(-2.1,2.1)][j]
            ticks=[[0,2,4,6,8],[0,4,8,12],[-2,-1,0,1,2]][j]
        else:
            lim=(-2.1,2.1);ticks=[-2,-1,0,1,2]
        ax.set_xlim(*lim);ax.set_xticks(ticks)
        for s in seeds:
            l,_,h=pp(C[(s,b,a,*panel,'all_pages')])
            assert lim[0]<=l<h<=lim[1],(panel,l,h)
fig.savefig(dst/'figures/fig_seed_results.pdf',metadata={'CreationDate':None})
plt.close(fig)
dense_diff=[100*(float(R[s,'M1','tables','table','substitution']['value'])-
                 float(R[s,'M1-Para','tables','table','substitution']['value'])) for s in seeds]
assert round(st.mean(dense_diff),2)==-16.65
print('Dense substitution difference in pp (M1 minus M1-Para)',dense_diff,st.mean(dense_diff))
lines=[]
for s in seeds:
    d=[]
    for k in ['sequence_substitution','sequence_deletion','sequence_insertion','numeric_edit']:
        v=[R[s,m,'permuted','permuted',k] for m in ['M0','M1-Para']]
        assert all(r['denominator']=='5662' for r in v)
        d.append(int(v[1]['numerator'])-int(v[0]['numerator']))
    assert sum(d[:3])==d[-1]
    key=(s,'M0','M1-Para','permuted','permuted','numeric_edit')
    lo,x,hi=pp(C[(*key,'all_pages')])
    assert abs(100*d[-1]/5662-x)<1e-8
    lines.append(str(s)+' & '+' & '.join('$%+d$'%q for q in d)+' & $%+.2f$ & $[%+.2f,%+.2f]$'%(x,lo,hi)+r' \\')
table=r"""\begin{table}[p]
\centering\small
\caption{Whole-page numeric edits on Permuted pages, M1-Para minus M0. All 200 source pages and all 5,662 reference numbers are included for each seed.}\label{supp:seed-edits}
\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.22}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Seed & $\Delta S$ & $\Delta D$ & $\Delta I$ & $\Delta$ edits & $\Delta$ rate (pp) & 95\% CI (pp) \\
\midrule
"""+'\n'.join(lines)+r"""
\bottomrule
\end{tabular*}
\par\medskip\begin{minipage}{\linewidth}\footnotesize
$S$, $D$ and $I$ count substitutions, deletions and insertions from alignment of the full number sequences. The rate difference is $100(\Delta S+\Delta D+\Delta I)/5{,}662$. Intervals use 5,000 paired source-page resamples within each fitted seed. In the final run, 623 extra insertions outweighed 533 fewer substitutions and deletions combined.\par\smallskip
As a post hoc sensitivity check, excluding a source whenever either model failed on either version retained 195, 194 and 195 sources in seed order. The corresponding rate differences were $-9.70$, $-10.85$ and $-10.23$ pp. In the final run, the 195 retained sources contributed 566 fewer edits with M1-Para (1,064 versus 1,630). The other five contributed 656 more (724 versus 68). The net change was therefore $+90$. This subset depends on the outputs. The primary comparison retains all pages.
\end{minipage}
\end{table}
"""
values=[round(pp(C[s,'M0','M1-Para','permuted','permuted','numeric_edit','common_success'])[1],2) for s in seeds]
assert values==[-9.70,-10.85,-10.23],values
assert [int(C[s,'M0','M1-Para','permuted','permuted','numeric_edit','common_success']['source_pages']) for s in seeds]==[195,194,195]
(dst/'tables/tab_seed_edits.tex').write_text(table)
