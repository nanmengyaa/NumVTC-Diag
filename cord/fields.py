"""One CPU-only exploratory diagnostic on sealed DEV17 outputs. No model, training or test split."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json,os,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import paired_audit as pa
from review17 import require,boundary
from reference import rows,xc
from scorer import TOKEN,money,split_lines
from dev_input import read_dev

def family(cat):
    if cat=='total.total_price': return 'prior_total'
    end=cat.rsplit('.',1)[-1].lower()
    if end in ('cnt','sub_cnt','qty','quantity','sub_qty'): return 'quantity'
    if end.endswith(('price','itemsubtotal')): return 'price'
    return 'other'

# Replace every numeric candidate, including malformed groups, by the same delimiter.
# Numeric length, signs and values are not available to the row selector.
def shape(line):
    s=TOKEN.sub('#',line.replace('#',' '))
    key=''.join(c for c in s.casefold() if c.isalpha() or c=='#')
    return key.replace('#',''),key

def index(lines):
    table=defaultdict(list)
    for i,line in enumerate(lines):
        label,key=shape(line)
        if label: table[label].append((key,i))
    return table

@dataclass(frozen=True)
class Target:
    family:str
    row:int
    slot:int
    raw:str
    label:str
    key:str

def reference(g):
    ordered=rows(g)
    lines=[]; spans={}
    for i,row in enumerate(ordered):
        line=''
        for w in row:
            if line: line+=' '
            j=len(line)
            line+=w['text'].strip()
            spans[id(w)]=(i,j,len(line))
        lines.append(line)
    tab=index(lines)
    candidates=[]; flow=defaultdict(Counter)
    for part in g['valid_line']:
        group=family(part['category'])
        ws=[w for w in part['words'] if w['is_key']==0]
        if group in ('prior_total','other'):
            flow[group]['entries']+=1
            flow[group]['containing_digits']+=int(any(re.search(r'\d',w['text']) is not None for w in ws))
            continue
        fc=flow[group]; fc['entries']+=1
        if not ws:
            fc['no_value']+=1; continue
        bounds=[spans[id(w)] for w in sorted(ws,key=xc)]
        if len({i for i,_,_ in bounds})!=1:
            fc['multiple_rows']+=1;continue
        i=bounds[0][0]
        raw=' '.join(w['text'].strip() for w in sorted(ws,key=xc))
        if (group=='quantity' and not re.fullmatch('[0-9]+',raw)) or money(raw) is None:
            fc['unsupported_value']+=1;continue
        label,key=shape(lines[i])
        if not label or len(tab[label])!=1:
            fc['weak_or_repeated_label']+=1;continue
        starts,ends=bounds[0][1],bounds[-1][2]
        hits=[(k,t) for k,t in enumerate(TOKEN.finditer(lines[i])) if t.span()==(starts,ends)]
        if len(hits)!=1 or hits[0][1].group()!=raw or boundary(lines[i],hits[0][1]):
            fc['unclear_boundaries']+=1;continue
        candidates.append(Target(group,i,hits[0][0],raw,label,key))
    slots=Counter((v.row,v.slot) for v in candidates)
    targets=[]
    for t in candidates:
        if slots[t.row,t.slot]>1: flow[t.family]['duplicate_slot']+=1
        else: targets.append(t);flow[t.family]['eligible']+=1
    return lines,targets,flow

def locate(label,key,slot,tab):
    found=tab.get(label,())
    if len(found)!=1 or found[0][0]!=key: return None
    return found[0][1],slot

def grade(t,lines,tab,failed=False):
    if failed: return 'failed'
    where=locate(t.label,t.key,t.slot,tab)
    if where is None: return 'unlocated'
    j,k=where
    token=list(TOKEN.finditer(lines[j]))[k]
    raw=token.group()
    if boundary(lines[j],token): return 'unclear'
    v=money(raw)
    if v is None: return 'invalid_format'
    if t.family=='quantity' and not re.fullmatch('[0-9]+',raw): return 'invalid_format'
    if raw==t.raw:return 'literal'
    u=money(t.raw)
    if (u.sign,u.scale)!=(v.sign,v.scale): return 'scale_or_sign'
    return 'format_only' if u.digits==v.digits else 'digit_mismatch'

def stress(lines,targets,stats):
    tab=index(lines)
    for t in targets:
        stats['eligible']+=1
        stats['self_check_errors']+=int(locate(t.label,t.key,t.slot,tab)!=(t.row,t.slot) or
                                        grade(t,lines,tab)!='literal')
        line=lines[t.row]
        token=list(TOKEN.finditer(line))[t.slot]
        wrong=re.sub('[0-9]',lambda m:str((int(m[0])+1)%10),t.raw,count=1)
        for name,repl in [('one_digit',wrong),('delete',''),('extra',t.raw+' 42')]:
            probe=lines.copy()
            probe[t.row]=line[:token.start()]+repl+line[token.end():]
            val=grade(t,probe,index(probe))
            stats[name+'_false_pass']+=int(val in ('literal','format_only'))
            if name=='one_digit':
                stats['one_digit_not_classified']+=int(val!='digit_mismatch')
        probe=lines+[line]
        stats['duplicate_row_false_pass']+=int(grade(t,probe,index(probe)) in ('literal','format_only'))
        rest=lines[:t.row]+lines[t.row+1:]+[t.raw]
        stats['removed_row_credit']+=int(grade(t,rest,index(rest)) in ('literal','format_only'))
        stats['failed_credit']+=int(grade(t,lines,tab,True) in ('literal','format_only'))
        peers=[u for u in targets if u.row==t.row and u.slot!=t.slot and
               u.family==t.family and money(u.raw).digits!=money(t.raw).digits]
        if peers:
            u=peers[0]; stats['swap_attempts']+=1
            tokens=list(TOKEN.finditer(line)); text=line
            for k,repl in sorted([(u.slot,t.raw),(t.slot,u.raw)],reverse=True):
                a=tokens[k];text=text[:a.start()]+repl+text[a.end():]
            probe=lines.copy();probe[t.row]=text
            stats['swap_false_pass']+=int(grade(t,probe,index(probe)) in ('literal','format_only'))

def summarize(data):
    pairs=Counter(); per=Counter(); signal=Counter()
    for i,a,b in data:
        x,y=sorted((a,b));pairs[x+' + '+y]+=1;per[i]+=1
        if (x,y)==('digit_mismatch','literal'):signal[i]+=1
    out=dict(fields=len(data),receipts=len(per),unordered_pairs=dict(pairs),
             strict_digit_discordances=sum(signal.values()),receipts_with_strict_digit_discordance=len(signal),
             most_strict_digit_discordances_on_one_receipt=max(signal.values(),default=0))
    for name,ok in [('strict',{'literal'}),('format_relaxed',{'literal','format_only'})]:
        z=Counter(); missed=Counter(); discord=Counter()
        for i,x,y in data:
            c=int(x in ok)+int(y in ok);z[c]+=1
            if c==1:
                discord[i]+=1;missed[y if x in ok else x]+=1
        require(sum(z.values())==len(data) and z[1]==sum(missed.values()),'pair totals')
        out[name]=dict(both_pass=z[2],one_pass=z[1],neither_pass=z[0],
            receipts_with_one_pass=len(discord),nonpassing_side=dict(missed))
    return out

def prepare(stream):
    all_targets=[];flow=defaultdict(Counter);checks=Counter()
    for _,g in stream:
        require(g['meta']['split']=='valid' and g['meta']['version']=='2.0.0','split')
        lines,targets,f=reference(g)
        for k,v in f.items():flow[k].update(v)
        stress(lines,targets,checks)
        all_targets.append(targets)
    for k in ('price','quantity'):
        require(sum(v for n,v in flow[k].items() if n!='entries')==flow[k]['entries'],'coverage')
    passed=checks['eligible']>0 and all(v==0 for k,v in checks.items() if k not in ('eligible','swap_attempts'))
    return all_targets,dict(reference_flow=flow,pressure_tests=checks,reference_gate=passed,
           scope='CORD_v2_validation_existing_outputs_only',records=len(all_targets))
def score_all(targets,arms):
    data=[]
    for i,(ts,left,right) in enumerate(zip(targets,*arms,strict=True)):
        texts=[split_lines(g.text) for g in (left,right)]
        tables=[index(lines) for lines in texts]
        for t in ts:
            a,b=[grade(t,ls,tab,g.failed) for ls,tab,g in zip(texts,tables,(left,right),strict=True)]
            data.append((t.family,i,a,b))
    return {key:summarize([(i,a,b) for fam,i,a,b in data if key in (fam,'all')])
            for key in ('price','quantity','all')}
def run(work,shard):
    targets,out=prepare(read_dev(shard))
    require(len(targets)==100,'page count')
    if not out['reference_gate']: return out
    refs,images=pa.load_refs(shard)
    arms=pa.load_outputs(work,images)
    pa.check_profile(refs,arms,pa.read(work/'DEV17_PROFILE.json'))
    require(pa.paired(refs,arms)==pa.read(ROOT/'expected_pairs.json'),'DEV17 pairs mismatch')
    scores=score_all(targets,arms)
    require(scores['all']['fields']==out['pressure_tests']['eligible'],'denominator')
    out['paired']=scores
    return out

if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)!=4:sys.exit('Usage: fields.py WORK VALIDATION NEW_DIRECTORY')
    try:
        work,shard,out=[Path(s).resolve() for s in sys.argv[1:]]
        require(not out.exists() and not out.is_relative_to(work) and not out.is_relative_to(ROOT),'fresh directory')
        result=run(work,shard)
        out.mkdir(mode=0o700)
        with (out/'DEV18_FIELDS.json').open('x') as fd:
            json.dump(result,fd,indent=2,sort_keys=True,allow_nan=False);fd.write('\n')
        print('DONE' if result['reference_gate'] else 'STOP at reference checks')
    except Exception as exc:
        sys.exit('STOP '+type(exc).__name__+' at '+__import__('traceback').extract_tb(exc.__traceback__)[-1].name)
