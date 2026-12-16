"""Reference qualification independent of any model output. Never export per-page objects."""
from collections import defaultdict
from dataclasses import dataclass, replace
from scorer import Field, TOKEN, context, layout, mask, money

TARGET='total.total_price'
def value(v):
    return ' '.join(w['text'].strip() for w in v['words'] if w['is_key']==0).strip()

def entries(gt):
    return [v for v in gt['valid_line'] if v['category']==TARGET]

def parsed(gt):
    total=gt['gt_parse'].get('total',{})
    if not isinstance(total,dict):return None
    return total.get('total_price')

def quad_ok(w,width,height):
    q=w.get('quad',{})
    keys=[(f'x{i}',f'y{i}') for i in range(1,5)]
    if not all(type(q.get(k)) is int for pair in keys for k in pair):return False
    pts=[(q[a],q[b]) for a,b in keys]
    if not all(0<=x<=width and 0<=y<=height for x,y in pts):return False
    x,y=zip(*pts)
    det=[(x[i]-x[i-1])*(y[i-1]-y[i-2])-(y[i]-y[i-1])*(x[i-1]-x[i-2]) for i in range(4)]
    return min(det)>0 or max(det)<0

def row_ok(w):
    return type(w.get('row_id')) is int and w['row_id']>=0
def xc(w):
    return sum(w['quad'][f'x{i}'] for i in range(1,5))/4
def yc(w):
    return sum(w['quad'][f'y{i}'] for i in range(1,5))/4
def rows(gt):
    result=defaultdict(list)
    for v in gt['valid_line']:
        for w in v['words']:
            result[w['row_id']].append(w)
    return [sorted(row,key=xc) for _,row in sorted(result.items())]

@dataclass(frozen=True)
class Reference:
    status:str
    field:Field|None=None
    lines:tuple=()
    gold:tuple=()
    # gold is the independently tracked row and token index by box membership.
    # It is never passed to locate or score.

def qualify(gt,width,height):
    ts=entries(gt)
    if not ts:return Reference('missing_annotation' if parsed(gt) is None else 'parse_only')
    if len(ts)>1:
        return Reference('duplicate_target' if len({value(t) for t in ts})==1 else 'ambiguous_values')
    t=ts[0]
    raw=value(t)
    if not raw:return Reference('missing_value')
    if money(raw) is None:return Reference('unsupported_value')
    if parsed(gt)!=raw:return Reference('parse_disagreement')
    size=gt['meta']['image_size']
    if (width,height)!=(size['width'],size['height']):return Reference('size_conflict')
    words=[w for v in gt['valid_line'] for w in v['words']]
    if not all(row_ok(w) and quad_ok(w,width,height) and w.get('is_key') in (0,1)
               and isinstance(w.get('text'),str) and w['text'].strip()
               and len(w['text'].strip().splitlines())==1 for w in words):
        return Reference('invalid_geometry_or_word')
    boxes=[tuple(sorted(w['quad'].items())) for w in words]
    if len(set(boxes))!=len(boxes):return Reference('duplicate_box')
    key=[w for w in t['words'] if w['is_key']]
    val=[w for w in t['words'] if not w['is_key']]
    if not key or len({w['row_id'] for w in key})!=1:return Reference('weak_label')
    if len({w['row_id'] for w in val})!=1:return Reference('split_value')
    anchor_label=mask(' '.join(w['text'] for w in sorted(key,key=xc))).label
    if not anchor_label:return Reference('weak_label')
    krow,vrow=key[0]['row_id'],val[0]['row_id']
    ordered=rows(gt)
    lines=tuple(' '.join(w['text'].strip() for w in row) for row in ordered)
    ridx={row[0]['row_id']:i for i,row in enumerate(ordered)}
    shapes=layout(lines)
    i,j=ridx[krow],ridx[vrow]
    anchor=context(shapes,i)
    if anchor.label!=anchor_label:return Reference('mixed_labels')
    if not (anchor.before or anchor.after):return Reference('weak_context')
    # Determine the numeric slot from its annotated words, without a value search.
    spans=[]
    offset=0
    for w in ordered[j]:
        end=offset+len(w['text'].strip())
        if any(w is q for q in val):spans.append((offset,end))
        offset=end+1
    idx=[n for n,tok in enumerate(TOKEN.finditer(lines[j]))
         if any(a<tok.end() and b>tok.start() for a,b in spans)]
    if len(idx)!=1:return Reference('ambiguous_value_slots')
    gold=(j,idx[0])
    if i!=j and (vrow!=krow+1 or shapes[i].trailing or shapes[j].label):
        return Reference('cross_row_conflict')
    if shapes[j].trailing!=1:return Reference('competing_slots')
    if sum(s.label==anchor.label for s in shapes)!=1:return Reference('ambiguous_reference_label')
    if i==j and max(map(xc,key))>=min(map(xc,val)):return Reference('not_after_key')
    if i!=j and j+1<len(shapes) and not shapes[j+1].label and shapes[j+1].slots:
        return Reference('ambiguous_continuation')
    # If another bare number follows the target in the reference, a deletion
    # is indistinguishable from a wrapped amount. Do not borrow the next slot.
    if j+1<len(shapes) and not shapes[j+1].label and shapes[j+1].slots:
        anchor=replace(anchor,allow_wrap=False)
    return Reference('eligible',Field(anchor,raw),lines,gold)
