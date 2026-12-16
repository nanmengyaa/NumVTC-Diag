"""Pure scoring functions. The locator only receives text labels and slot structure."""
from dataclasses import dataclass
from decimal import Decimal
import re

# Broad tokenization masks even ill-formed numeric syntax. It is not a validator.
TOKEN = re.compile(r'(?:[+\-−][ \t]*)?(?:(?<![^\W\d_])rp\.?[ \t]*)?(?:[+\-−][ \t]*)?\d+(?:[.,]+\d+)*', re.I)
NUMBER = re.compile(r'([+\-−]?)\s*(?:rp\.?\s*)?([+\-−]?)([0-9][0-9.,]*)',re.I)
MARK='\ufffc'

@dataclass(frozen=True)
class Money:
    digits:str
    scale:int
    sign:int
    fmt:str
    @property
    def value(self):
        return Decimal(self.digits).scaleb(-self.scale)*self.sign
    def same(self,other):
        return bool(other and (self.digits,self.scale,self.sign)==(other.digits,other.scale,other.sign))

def digits(x):
    return ''.join(c for c in x if c.isdecimal())

def money(s):
    """Conservative CORD-dev grammar. A two-place dot tail and a 3-place group differ."""
    m=NUMBER.fullmatch(s.strip())
    if not m:return None
    first,second,raw=m.groups()
    if first and second:return None
    if re.fullmatch('[0-9]+',raw):
        fmt,scale='plain',0
    elif re.fullmatch(r'[0-9]{1,3}(?:,[0-9]{3})+',raw):
        fmt,scale='comma_group',0
    elif re.fullmatch(r'[0-9]{1,3}(?:\.[0-9]{3})+',raw):
        fmt,scale='dot_group',0
    elif re.fullmatch(r'[0-9]+\.[0-9]{2}',raw):
        fmt,scale='dot_two',2
    else:return None
    return Money(digits(raw),scale,-1 if (first+second) in ('-','−') else 1,fmt)

@dataclass(frozen=True)
class Shape:
    label:str
    slots:int
    leading:int
    @property
    def trailing(self):
        return self.slots-self.leading

@dataclass(frozen=True)
class Anchor:
    label:str
    before:tuple
    after:tuple
    allow_wrap:bool=True

@dataclass(frozen=True)
class Field:
    anchor:Anchor
    value:str

@dataclass(frozen=True)
class Decision:
    row:int|None
    slot:int|None
    reason:str

@dataclass(frozen=True)
class Score:
    status:str
    reason:str
    anywhere:bool
    elsewhere:bool|None
    digits_equal:bool|None
    literal_equal:bool|None
    generation_failed:bool
    @property
    def correct(self):
        return int(self.status=='exact' and not self.generation_failed)

def mask(line):
    # Remove numbers before deriving a label or even looking at a neighbour.
    hidden=TOKEN.sub(MARK,line.replace(MARK,' '))
    hidden=re.sub(r'(?<!\w)rp\.?\s*$','',hidden,flags=re.I)
    letters=[i for i,c in enumerate(hidden) if c.isalpha()]
    a=''.join(hidden[i] for i in letters).casefold()
    return Shape(a,hidden.count(MARK),hidden[:letters[-1]].count(MARK) if letters else 0)

def layout(lines):
    return tuple(mask(line) for line in lines)

def context(shapes,i):
    def side(seq):
        return tuple(s.label for s in seq if s.label)[:2]
    return Anchor(shapes[i].label,side(shapes[:i][::-1]),side(shapes[i+1:]))

def locate(anchor,shapes):
    """No amounts, lengths, currency, punctuation, hidden values or truth-line indices here."""
    if not anchor.label or not (anchor.before or anchor.after):
        return Decision(None,None,'weak_reference')
    candidates=[i for i,s in enumerate(shapes) if s.label==anchor.label]
    if not candidates:return Decision(None,None,'no_label')
    def evidence(i):
        c=context(shapes,i)
        return (bool(set(c.before)&set(anchor.before)), bool(set(c.after)&set(anchor.after)))
    if len(candidates)==1:
        i=candidates[0]
        if not any(evidence(i)):return Decision(None,None,'no_context')
    else:
        trusted=[i for i in candidates if all(evidence(i))]
        if len(trusted)!=1:return Decision(None,None,'repeated_label')
        i=trusted[0]
    s=shapes[i]
    if s.trailing>1:return Decision(None,None,'multiple_slots')
    if s.trailing==1:return Decision(i,s.leading,'same_line')
    # Accept just one adjacent bare continuation. Never take a labelled cash/change line.
    if not anchor.allow_wrap:return Decision(None,None,'adjacent_reference_number')
    j=i+1
    if j>=len(shapes) or shapes[j].label or shapes[j].slots==0:
        return Decision(None,None,'missing_slot')
    if shapes[j].slots!=1 or (j+1<len(shapes) and not shapes[j+1].label and shapes[j+1].slots):
        return Decision(None,None,'multiple_slots')
    return Decision(j,0,'wrapped')

def split_lines(output):
    return tuple(x.strip() for x in output.splitlines() if x.strip())

def score(field,output,*,failed):
    if type(failed) is not bool:raise ValueError('explicit generation status required')
    lines=split_lines(output)
    pick=locate(field.anchor,layout(lines))
    # This is the first use of the target amount. The decision above is immutable.
    truth=money(field.value)
    if truth is None:raise ValueError('reference not eligible')
    observed={(i,j):m.group(0) for i,line in enumerate(lines) for j,m in enumerate(TOKEN.finditer(line))}
    key=(pick.row,pick.slot)
    hits={k for k,v in observed.items() if digits(v)==truth.digits}
    if pick.row is None:
        return Score('unlocated',pick.reason,bool(hits),None,None,None,failed)
    raw=observed[key]
    val=money(raw)
    match=truth.same(val)
    why=(pick.reason if match else ('bad_format' if val is None else
        'digit_mismatch' if truth.digits!=val.digits else 'scale_or_sign'))
    return Score('exact' if match else 'different',why,bool(hits),
                 bool(hits-{key}),digits(raw)==truth.digits,raw==field.value,failed)
