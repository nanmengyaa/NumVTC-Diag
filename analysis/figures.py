"""Typeset the paper's figures in points. Uses archived data only, no model calls."""
from pathlib import Path
import csv, re
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from matplotlib.image import imread
base=Path(__file__).resolve().parent
root=base.parent
dst=root/'manuscript/figures'
def load(n):
    with (base/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rates={(int(r['seed']),r['model'],r['cohort'],r['condition'],r['metric']):r for r in load('seed_rates')}
ct={(int(r['seed']),r['cohort'],r['condition'],r['metric']):r for r in load('seed_contrasts') if (r['scope'],r['baseline'],r['candidate'])==('all_pages','M0','M1-Para')}
seeds=[20261206,20261207,20261208]
ink='#18252c';grey='#46565f';light='#acb8bd';pale='#d5dcdf';blue='#155b83';rust='#ad451a';teal='#08655d'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'mathtext.fontset':'stix','axes.unicode_minus':True,'savefig.dpi':360})
W=454
def start(h):
    global fig,ax,H
    H=h
    fig=plt.figure(figsize=(W/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(h,0))
    ax.axis('off')
def finish(file,title):
    fig.savefig(dst/(file+'.pdf'),metadata={'CreationDate':None,'Title':title})
    plt.close(fig)
def t(x,y,s,size=8,c=ink,a='left',b=False,**kw):
    return ax.text(x,y,s,fontsize=size,color=c,ha=a,va='center',weight='bold' if b else 'normal',**kw)
def line(x,y,u,v,c=light,w=.5,ls='-',z=1):
    ax.plot([x,u],[y,v],color=c,lw=w,ls=ls,solid_capstyle='butt',zorder=z)
def bar(x,y,w,h,c,edge='none',lw=.6):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor=edge,lw=lw))
def arrow(x,y,u,v,c=ink):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',shrinkA=0,shrinkB=0,mutation_scale=7,lw=.85,color=c))
def title(x,y,a,s):
    t(x,y,'('+a+')',9,ink,b=True);t(x+18,y,s,9,ink,b=True)
def signed(n,places=0):return f'{n:+.{places}f}'.replace('-','−')
def contrast(seed,g,cond,k):
    a=ct[seed,g,cond,k]
    r=[rates[seed,m,g,cond,k] for m in ('M0','M1-Para')]
    assert all(v['denominator']==r[0]['denominator'] for v in r)
    assert int(a['source_pages'])==200 and int(a['finite_bootstrap'])==5000
    diff=(int(r[1]['numerator'])-int(r[0]['numerator']))/int(r[0]['denominator'])
    assert abs(diff-float(a['value']))<1e-10
    return [100*float(a[v]) for v in ('low','value','high')]
# All geometry is in typographic points at the journal's printed width.
ink='#172932';grey='#485c66';light='#aabcc2';pale='#dce5e7'
teal='#146d64';blue='#385c82';rust='#aa4f2e'
aqua='#e2f0ec';sand='#f8eae2';sky='#e5edf6';cloud='#f0f4f5'
serif='DejaVu Serif';mono='DejaVu Sans Mono'
public=True
def label(x,y,k,s):
    t(x,y,k,10,ink,b=True);t(x+13,y,s,9.25,ink,b=True)
def key(x,y,c,s):
    bar(x,y-3.3,7.3,6.6,c);t(x+10.5,y,s,7.6)
def dot(x,y,mark,c):
    ax.plot(x,y,marker=mark,markersize=4.75,color=c,markeredgewidth=.38,markeredgecolor='white',zorder=4)
def note(x,y,s): t(x,y,s,7.7,grey)
def award(x,y,w,n,c,bg):
    bar(x-w/2,y-6.35,w,12.7,bg)
    t(x,y,signed(n),8.45,c,'center',True)
def guide(x0,x1,y):
    line(x0,y,x1,y,light,.55)
def ptick(x,y,v):
    t(x,y,str(v).replace('-','−'),7.25,grey,'center')
    line(x,y-8,x,y-4.5,grey,.55)
def delta(n):return signed(n,2)
# The source-page example is omitted from the public renderer.
off=0 if public else 72
start(off+147)
def y1(n):return off+n
label(1,y1(7),'b','Paired accuracy (%)')
label(254,y1(7),'c','Whole-page edits')
t(452,y1(7),'Lower is better',7.5,grey,'right')
note(1,y1(24),'Cohort');t(58,y1(24),'Run',7.65,grey,'center')
for x,mark,c,txt in [(81,'D',blue,'Standard LoRA'),(164,'o',teal,'CF-LoRA')]:
    dot(x,y1(24),mark,c); t(x+6,y1(24),txt,7.4,c,b=True)
t(236,y1(24),'Δ (pp)',7.7,grey,'right')
t(331,y1(24),'Rate change and 95% CI',7.7,grey,'center')
t(452,y1(24),'Δ (pp)',7.7,grey,'right')
for l,u in [(1,237),(254,453)]:
    guide(l,u,y1(32));line(l,y1(80),u,y1(80),pale,.6)
    line(l,y1(128),u,y1(128),light,.6)
def accuracy(x):return 87+(x-60)*5.38
def edit(x):return 331+x*2.46
for v in [60,65,70,75,80]:
    x=accuracy(v);line(x,y1(33),x,y1(128),pale,.45);ptick(x,y1(137),v)
for v in [-30,-15,0,15,30]:
    x=edit(v);line(x,y1(33),x,y1(128),grey if v==0 else pale,.74 if v==0 else .45,'-' if v else '--');ptick(x,y1(137),v)
for i,(g,cond) in enumerate([('validation','replaced'),('permuted','permuted')]):
    t(1,y1(56+48*i),['Random','Permuted'][i],8.1,ink)
    for j,s in enumerate(seeds):
        y=y1(41+15*j+48*i)
        t(58,y,str(j+1),7.9,grey,'center')
        pair=[100*float(rates[s,m,g,'both_versions','both_correct']['value']) for m in ['M0','M1-Para']]
        low,value,high=contrast(s,g,'both_versions','both_correct')
        assert abs(pair[1]-pair[0]-value)<1e-7 and low<=value<=high
        a,b=map(accuracy,pair)
        line(a,y,b,y,'#91b5b6',2.05)
        dot(a,y,'D',blue);dot(b,y,'o',teal)
        for k,num in enumerate(pair):
            t([a-4.5,b+4.5][k],y,f'{num:.2f}',7.55,[blue,teal][k],['right','left'][k],bbox=dict(fc='white',ec='none',pad=.1))
        t(236,y,delta(value),7.95,ink,'right',True)
        l,v,h=contrast(s,g,cond,'numeric_edit')
        assert -30<l<v<h<30
        c=teal if v<0 else rust
        line(edit(l),y,edit(h),y,c,1.15)
        for n in (l,h):line(edit(n),y-2.35,edit(n),y+2.35,c,.93)
        dot(edit(v),y,'s' if v>0 else 'o',c)
        t(452,y,delta(v),8.05,c,'right',True)
finish('fig1_intervals' if public else 'fig1_paired','Paired accuracy and page-level edits by training run')

# The required readings are references, never predictions. Use the same axes as Fig. S2.
start(321)
label(1,7,'a','What should the reader transcribe?')
t(453,7,'Illustrative examples',7.8,grey,'right')
guide(1,453,17)
t(1,29,'Change the printed year',8.85,blue,b=True)
t(222,29,'Change the preceding cue',8.85,teal,b=True)
note(1,41,'Same words, layout and target box')
note(222,41,'Same target pixels within each row')
line(210,23,210,122,pale,.65)
# Left: connect the two transposed digits; the final two remain in place.
t(1,56,'Printed text',7.9,ink,b=True)
t(180,56,'Reference',7.8,ink,'center',True)
line(1,63,199,63,pale,.62)
years=('1999','9199')
assert years[1]==years[0][1]+years[0][0]+years[0][2:]
for j,year in enumerate(years):
    y=74+24*j
    t(1,y,'… in',10,ink,family=serif)
    bar(27,y-7,16,14,sky)
    for k,digit in enumerate(year):
        t(31+k*8,y,digit,11,blue if k<2 else ink,'center',False,family=mono)
    t(59,y,', a site …',10,ink,family=serif)
    arrow(128,y,147,y,grey)
    t(180,y,year,10.4,blue,'center',True,family=mono)
line(31,81,39,91,blue,.9)
line(39,81,31,91,'white',2.65,z=2)
line(39,81,31,91,blue,.9,z=3)
# Right: each cell reproduces the printed target. Only the cue changes along a row.
totals=(6800,6900)
t(222,56,'Cue',7.85,ink,b=True)
for j,addend in enumerate((3900,4000)):
    x=272+92*j
    assert 2900+addend==totals[j]
    t(x+5,56,'2900 +',8.3,ink,family=mono)
    bar(x+39,49.6,27,12.8,aqua)
    t(x+52.5,56,str(addend),8.55,teal,'center',True,family=mono)
line(222,63,453,63,pale,.62)
for i,val in enumerate(totals):
    y=74+24*i
    t(222,y,'Total '+('A','B')[i],7.95,ink)
    for j in range(2):
        x=272+92*j
        match=i==j
        t(x,y,str(val),9.65,ink,b=True,family=mono)
        bar(x+28,y-6.3,48,12.6,aqua if match else sand)
        t(x+52,y,'Match' if match else 'Conflict',7.65,teal if match else rust,'center',True)
line(222,86,453,86,pale,.45)
for x,c,desc in [(1,blue,'The reading should change.'),(222,teal,'The reading should stay the same across cues.')]:
    t(x,116,desc,8.1,c,b=True)
guide(1,453,128)
def draw_reader_and_budget():
    global ax
    # Draw the lower panels in their original coordinate system.
    ax=fig.add_axes([0,0,1,305/321],xlim=(0,W),ylim=(305,0))
    ax.axis("off")
    label(1,124,'b','Tiny reader and low-rank adaptation')
    t(453,124,'48 projections (Q, K, V, O)   ·   rank 16',7.85,grey,'right')
    # One decoder projection is expanded; the remaining layers are implicit.
    line(203,141,227,141,light,.6);line(309,141,336,141,light,.6)
    line(203,141,203,145,light,.6);line(336,141,336,145,light,.6)
    t(268,141,'Decoder projection',7.6,grey,'center')
    # Input document and frozen vision encoder.
    bar(5,143,29,34,'white',grey,.7)
    for k in range(7):
        if k==3:
            t(19.5,160,'9199',6.8,blue,'center',True,family=mono)
        else:line(9,147+4.3*k,30-k%3*1.5,147+4.3*k,grey,.63)
    arrow(36,160,49,160)
    bar(50,145,72,30,cloud,light,.65)
    t(86,154,'SAM + CLIP',8,ink,'center',True)
    t(86,166,'Projector',8,ink,'center')
    arrow(122,160,137,160)
    for j in range(8):
        for k in range(8):bar(139+3.55*j,146+3.55*k,2.95,2.95,blue)
        bar(168.35,146+3.55*j,2.65,2.95,'#a6b5bb')
    bar(139,175,32,1.9,'#a6b5bb')
    arrow(173,160,187,160)
    t(195,160,'$x$',11,ink,'center')
    line(202,160,207,160,ink,.9)
    ax.add_patch(Circle((207,160),1.48,fc=ink,ec='none'))
    arrow(207,160,222,160)
    bar(223,149.5,83,21,cloud,light,.65)
    t(264.5,160,'Frozen  $W$',8.7,ink,'center')
    arrow(306,160,326,160)
    line(207,160,207,187,teal,.94);arrow(207,187,222,187,teal)
    for x,m in [(223,'$A$'),(255,'$B$')]:
        bar(x,178,20,18,aqua,teal,.65);t(x+10,187,m,10.2,teal,'center')
    arrow(243,187,254,187,teal);arrow(275,187,285,187,teal)
    t(299,187,r'$\alpha/r$',10,teal,'center')
    line(312,187,333,187,teal,.94);arrow(333,187,333,167,teal)
    ax.add_patch(Circle((333,160),6,fc='white',ec=ink,lw=.8))
    line(329.5,160,336.5,160,ink,.9);line(333,156.5,333,163.5,ink,.9)
    arrow(340,160,359,160)
    t(407,153,'Token prediction',8.1,ink,'center',True)
    t(407,166,'Next-token loss',8,ink,'center')
    for x,s in [(20,'512 × 512'),(86,'Frozen'),(155,'64 + 9 tokens'),(269,'Trainable LoRA branch'),(407,'Target: printed text')]:
        t(x,206,s,7.4,teal if x==269 else grey,'center',x==269)
    guide(1,453,216)
    label(1,228,'c','Matched paragraph training')
    t(452,228,'1,600 passages per adapter',7.9,grey,'right')
    colors=['#dce5e9','#83b3b4','#386789']
    for x,c,txt in zip([84,178,272],colors,['Original','Random','Permuted']):key(x,244,c,txt)
    t(452,244,'Number tokens',7.85,grey,'right')
    for i,r in enumerate(load('training_counts')[:2]):
        assert r['model']==('M0','M1-Para')[i] and int(r['table'])==0
        assert int(r['span_tokens'])==70175 and int(r['targets_including_eos'])==1419502
        y=261+18*i
        t(1,y,('Standard LoRA','CF-LoRA')[i],8.3,(blue,teal)[i],b=True)
        x=84
        for j,k in enumerate(['original','random','permuted']):
            n=int(r[k]);w=n*280/1600
            if n:
                bar(x,y-7,w,14,colors[j],'white',.5)
                t(x+w/2,y,f'{n:,}',8,'white' if j==2 else ink,'center')
                x+=w
        assert x==364
        t(450,y,f"{int(r['span_tokens']):,}",8.35,ink,'right',True)
    line(373,261,373,279,teal,1.0)
    for y in (261,279):line(373,y,379,y,teal,1.0)
    t(384,270,'=',10,teal,'center',True)
    t(1,297,'Each passage appears once. The rendered text is the training target.',7.9,grey)

draw_reader_and_budget()
finish('fig2_schematic' if public else 'fig2_protocol','Counterfactual tests and matched adapter training')
# Compute both conditional rates from all-page transitions. D = correct on both versions.
states={(int(r['seed']),r['cohort'],r['M0'],r['M1_Para']):int(r['positions']) for r in load('transition_cells')}
summary={(int(r['seed']),r['cohort']):r for r in load('joint_summary') if r['scope']=='all'}
audit=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}',r'\toprule',
r'Cohort & Run & Both & Lost & Gained & Neither & Retained & Recovered \\',r'\midrule']
start(223)
label(1,7,'a','Pair rates (%)')
label(111,7,'b','Paired successes')
label(282,7,'c','Whole-page edits')
for l,r in [(1,101),(111,272),(282,453)]: guide(l,r,16)
for x,txt in [(9,'Run'),(41,'Retain'),(83,'Recover'),(141,'Lost'),(201,'Gained'),(254,'Net'),(323,'Fewer'),(380,'More'),(435,'Net')]:
    t(x,25,txt,7.7,grey,'center',True)
def xl(v):return 151+v*.102
def xr(v):return 359+v*.079
for i,(g,c,cohort,N,T) in enumerate([('validation','replaced','Random',5609,5609),('permuted','permuted','Permuted',4006,5662)]):
    basey=41+79*i
    bar(1,basey-6.8,452,13.6,cloud)
    t(4,basey,cohort,8.2,ink,b=True)
    t(111,basey,f'{N:,} changed positions',7.8,grey)
    t(282,basey,f'{T:,} reference numbers',7.8,grey)
    for scale,marks in [(xl,(0,250,500)),(xr,(-500,0,500))]:
        for v in marks:
            x=scale(v);line(x,basey+7,x,basey+68,grey if not v else pale,.57 if not v else .45)
    if i:audit.append(r'\midrule')
    for j,s in enumerate(seeds):
        y=basey+18+j*20
        r=summary[s,g]
        lost,gained,net,kept,neither,ref,cf=[int(r[v]) for v in ('losses','gains','net','both','neither','M0_correct','M1_Para_correct')]
        assert gained-lost==net==cf-ref and int(r['positions'])==N and int(r['sources'])==200
        assert kept+lost==ref and kept+gained==cf and neither+gained==N-ref
        assert states[s,g,'D','D']==kept and sum(states[s,g,k,l] for k in 'ABC' for l in 'ABC')==neither
        for model,n in [('M0',ref),('M1-Para',cf)]:
            cell=rates[s,model,g,'both_versions','both_correct']
            assert int(cell['numerator'])==n and int(cell['denominator'])==N
        retain=100*kept/ref
        recover=100*gained/(N-ref)
        t(9,y,str(j+1),8,grey,'center')
        t(41,y,f'{retain:.2f}',8.05,ink,'center')
        t(83,y,f'{recover:.2f}',8.05,ink,'center')
        audit.append(' & '.join([cohort if j==0 else '',str(j+1),f'{kept:,}',str(lost),str(gained),f'{neither:,}',
            f'{kept:,}/{ref:,}',f'{gained:,}/{N-ref:,}'])+r' \\')
        for sign in [-1,1]:
            acc=0
            for k,col in zip('ABC',['#9eaeb9',teal,blue]):
                v=states[s,g,'D',k] if sign<0 else states[s,g,k,'D']
                a=xl(acc);acc+=sign*v;b=xl(acc)
                if v:bar(min(a,b),y-5.8,abs(a-b),11.6,col)
            assert abs(acc)==(lost if sign<0 else gained)
            t(xl(acc)+sign*2.4,y,str(abs(acc)),7.65,ink,'right' if sign<0 else 'left')
        award(254,y,34,net,teal,aqua)
        def val(m,k):
            v=rates[s,m,g,c,k]
            assert int(v['denominator'])==T
            return int(v['numerator'])
        def change(k):return val('M1-Para',k)-val('M0',k)
        u=change('sequence_substitution')+change('sequence_deletion')
        v=change('sequence_insertion')
        d=change('numeric_edit');assert u+v==d and u<0
        for a,b,col,n in [(0,u,blue,u),(u if v<0 else 0,(u if v<0 else 0)+v,rust,v)]:
            x1,x2=map(xr,(a,b))
            bar(min(x1,x2),y-5.8,abs(x2-x1),11.6,col,'white',.18)
            if abs(x2-x1)>=21:
                t((x1+x2)/2,y,signed(n),7.25,'white','center')
            elif v<0:
                t(min(x1,x2)-2,y,signed(n),7.45,rust,'right')
            else:
                t(max(x1,x2)+2,y,signed(n),7.45,rust,'left')
        award(435,y,35,d,teal if d<0 else rust,aqua if d<0 else sand)
for v in (0,250,500):ptick(xl(v),195,v)
for v in (-500,0,500):ptick(xr(v),195,v)
for x,col,name in [(1,'#9eaeb9','Original miss'),(80,teal,'Old value'),(145,blue,'Other miss'),(248,blue,'Substitutions + deletions'),(374,rust,'Insertions')]:
    key(x,212,col,name)
finish('fig4_accounting','Paired successes retained, recovered and lost alongside changes in whole-page edits')
audit.append(r'\bottomrule\end{tabular*}')
(root/'supplement/tables/tab_retention.tex').write_text('\n'.join(audit)+'\n')
print('PASS six all-page transitions, conditional denominators, accuracy counts and edit totals')

# An illustrative one-position example, with no connection to a fitted model.
def edit_count(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        prev=row
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
    return row[-1]
W=220
start(149)
before,after='2014','2041'
assert sorted(before)==sorted(after)
cases=[(before,[before]),(before,[after,'7','8'])]
def token(x,y,v,c,bg,w=32):
    bar(x-w/2,y-7,w,14,bg)
    t(x,y,v,9.25,c,'center',True,family=mono)
for x,s in [(81,'Original'),(165,'Changed')]:t(x,7,s,8.35,ink,'center',True)
guide(1,219,15)
t(1,27,'Print',8.2,ink,b=True)
for x,v in [(81,before),(153,after)]:token(x,27,v,blue,sky)
arrow(104,27,130,27,grey)
line(1,39,219,39,pale,.6)
for j,(orig,seq) in enumerate(cases):
    y=51+j*20
    t(1,y,'Reader '+('A','B')[j],8.25,ink)
    token(81,y,orig,teal,aqua)
    token(153,y,seq[0],rust if j==0 else teal,sand if j==0 else aqua)
    for k,s in enumerate(seq[1:]):token(180+17*k,y,s,rust,sand,14)
guide(1,219,83)
for x,s in [(81,'Pair correct?'),(165,'Changed-page edits')]:t(x,94,s,7.7,ink,'center',True)
line(1,102,219,102,pale,.65)
for j,(orig,seq) in enumerate(cases):
    success=orig==before and seq[0]==after
    edits=edit_count([after],seq)
    assert success==bool(j) and edits==j+1
    y=114+20*j
    t(1,y,'Reader '+('A','B')[j],8.25,ink)
    t(81,y,'Yes' if success else 'No',8.3,teal if success else rust,'center',True)
    t(165,y,str(edits)+(' substitution',' insertions')[j],8.25,ink,'center')
guide(1,219,146)
finish('fig3_scoring','Illustrative paired success and whole-page edit count')
print('PASS one-position scoring illustration')
