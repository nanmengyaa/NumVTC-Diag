"""Proposed validation-only cross-check. The v16 package is unchanged."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'v16'
sys.path.insert(0, str(BASE))
from scorer import TOKEN, layout, locate, score, split_lines, digits
from generation import Generation

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

@dataclass(frozen=True)
class Reading:
    state: str
    reason: str
    failed: bool
    v16_success: int
    digit_anywhere: bool
    @property
    def literal(self):
        return self.state == 'literal'
    @property
    def primary(self):
        return int(self.literal and not self.failed)
    @property
    def relaxed(self):
        return int(self.state in ('literal', 'format_only') and not self.failed)

def boundary(line, tok):
    # The original numeric lexer does not consume trailing signs or percents.
    # Keep these cases out of both literal and relaxed successes. Do not
    # infer the sign of parenthesized numbers from local convention.
    left=line[:tok.start()].rstrip()
    right=line[tok.end():].lstrip()
    if right.startswith(('%','％','‰','+','-','−','﹣','－','＋')):
        return 'trailing_sign_or_rate'
    if (left.endswith('(') and right.startswith(')')) or (left.endswith('（') and right.startswith('）')):
        return 'parenthesized_amount'
    if right.startswith(('.',',')) or left.endswith(('.',',')) and tok.start()>0 and not line[tok.start()-1].isspace():
        return 'loose_separator'
    return ''

def inspect_output(ref, text, failed=False):
    """V16 chooses a slot with masked values. Extra checks never choose a different one."""
    require(ref.status=='eligible','Ineligible reference')
    lines=split_lines(text)
    shapes=layout(lines)
    selected=locate(ref.field.anchor,shapes)
    def finish(state, why):
        return Reading(state,why,failed,old.correct,old.anywhere)
    risk=None
    if selected.row is not None:
        j=selected.row
        if selected.reason=='wrapped':
            # For a newly wrapped amount, require the nearest following label
            # to survive. A missing adjacent key can create the same output.
            following=next((s.label for s in shapes[j+1:] if s.label),None)
            after=ref.field.anchor.after
            reference_pick=locate(ref.field.anchor,layout(ref.lines))
            if after and following!=after[0]:
                risk=('unlocated','wrap_lost_next_label')
            elif not after and reference_pick.reason!='wrapped':
                risk=('unlocated','wrap_no_reference_anchor')
        picked=list(TOKEN.finditer(lines[j]))[selected.slot]
        flag=boundary(lines[j],picked)
        if flag and not risk:
            risk=('ambiguous_boundary',flag)
    # Reference value is used for comparison only after structural decisions.
    old=score(ref.field,text,failed=failed)
    if risk:
        return finish(*risk)
    if old.status=='unlocated':
        return finish('unlocated',old.reason)
    if old.status=='different':
        return finish('different',old.reason)
    return finish('literal' if old.literal_equal else 'format_only',old.reason)

def stress(refs):
    """Run controlled counterexamples on reconstructed reference lines only."""
    from audit_dev import replace_slot
    c=Counter()
    for ref in refs:
        if ref.status!='eligible':
            continue
        c['eligible']+=1
        j,k=ref.gold
        raw=list(TOKEN.finditer(ref.lines[j]))[k].group()
        out='\n'.join(ref.lines)
        choice=locate(ref.field.anchor,layout(ref.lines))
        c['gold_slot']+=int((choice.row,choice.slot)==ref.gold)
        c['reference_literal']+=inspect_output(ref,out).primary
        c['failure_credit']+=inspect_output(ref,out,True).primary
        wrong=re.sub('[0-9]',lambda m: str((int(m[0])+1)%10),raw,count=1)
        for name,v in [('wrong',wrong),('missing',''),('duplicate', raw+' '+wrong),
                       ('trailing_minus',raw+'-'),('percent',raw+'%'),
                       ('parentheses','('+raw+')'),('wrapped','\n'+raw)]:
            z=inspect_output(ref,replace_slot(ref,v))
            c[name+'_v16_credit']+=z.v16_success
            c[name+'_strict_credit']+=z.primary
        # Make the next row lose its label and the total lose its amount.
        # The number retained below is the actual NEXT row's number.
        if j+1>=len(ref.lines) or choice.reason!='same_line':
            continue
        nxt=ref.lines[j+1]
        tokens=list(TOKEN.finditer(nxt))
        if not layout([nxt])[0].label or len(tokens)!=1:
            continue
        c['two_omissions_attempted']+=1
        altered=replace_slot(ref,'').split('\n')
        altered[j+1]=tokens[0].group()
        z=inspect_output(ref,'\n'.join(altered))
        c['two_omissions_v16_credit']+=z.v16_success
        c['two_omissions_strict_credit']+=z.primary
        c['two_omissions_located']+=int(z.state!='unlocated')
    return dict(sorted(c.items()))

def stress_ok(c):
    return (c.get('eligible',0)>0 and c['reference_literal']==c['gold_slot']==c['eligible']
            and all(c.get(k,0)==0 for k in ('failure_credit','wrong_strict_credit',
                 'missing_strict_credit','duplicate_strict_credit','trailing_minus_strict_credit',
                 'percent_strict_credit','parentheses_strict_credit','two_omissions_strict_credit')))

def repeated_elsewhere(ref):
    row,_=ref.gold
    return any(digits(tok.group())==digits(ref.field.value) for i,line in enumerate(ref.lines)
               if i!=row for tok in TOKEN.finditer(line))

def pooled(refs, outputs):
    """Anonymous diagnostics. No method-specific gains, seed comparison or test inference."""
    require(len(outputs)==2 and all(len(rows)==len(refs) for rows in outputs),'Incomplete development replay')
    count=Counter()
    reasons=Counter()
    strata={str(i):Counter() for i in (0,1)}
    peer={'repeated':Counter(),'unique':Counter()}
    for ref, a, b in zip(refs,*outputs,strict=True):
        if ref.status=='eligible':
            group=peer['repeated' if repeated_elsewhere(ref) else 'unique']
            group['images']+=1
        for g in (a,b):
            require(isinstance(g,Generation),'Generation metadata absent')
            count['all_readings']+=1
            count['all_failed']+=int(g.failed)
            if ref.status!='eligible':
                continue
            y=inspect_output(ref,g.text,g.failed)
            group['readings']+=1
            group['unlocated']+=int(y.state=='unlocated')
            group['unlocated_with_digit_string_somewhere']+=int(y.state=='unlocated' and y.digit_anywhere)
            group['boundary_ambiguous']+=int(y.state=='ambiguous_boundary')
            group['failed']+=int(g.failed)
            group['v16_success_lost_to_wrap_guard']+=int(y.v16_success and y.state=='unlocated')
            reasons[y.reason]+=1
            count['eligible_readings']+=1
            count['primary_correct']+=y.primary
            count['relaxed_correct']+=y.relaxed
            count['v16_correct']+=y.v16_success
            count['lost_to_failure']+=int(y.literal and g.failed)
            count['digit_string_somewhere_when_unlocated']+=int(y.digit_anywhere and y.state=='unlocated')
            count['v16_success_now_unlocated']+=int(y.v16_success and y.state=='unlocated')
            count['v16_success_now_boundary_ambiguous']+=int(y.v16_success and y.state=='ambiguous_boundary')
            strata[str(int(g.failed))][y.state]+=1
    states=['literal','format_only','different','unlocated','ambiguous_boundary']
    for group in strata.values():
        for state in states:
            group[state]+=0
    require(sum(sum(g.values()) for g in strata.values())==sum(reasons.values())==count['eligible_readings'],
            'Accounting error')
    require(strata['0']['literal']==count['primary_correct'],'Endpoint mismatch')
    require(count['primary_correct']<=count['relaxed_correct']<=count['v16_correct'],'Nested counts')
    require(sum(g['readings'] for g in peer.values())==count['eligible_readings'],'Subgroup mismatch')
    return dict(totals=dict(count),by_failed=dict(strata),reason_counts=dict(reasons),
                by_reference_digit_repetition=peer)
