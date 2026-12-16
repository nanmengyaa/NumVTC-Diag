"""Offline validation only. Prints aggregate JSON. No learned model, OCR, or human judgements."""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json,struct,sys,re
from PIL import Image
from reference import entries, parsed, value, TARGET, quad_ok, row_ok, rows, qualify, yc
from scorer import TOKEN, money, mask, digits, layout, locate, score, context, Field
from dev_input import read_dev

def rgb_hash(im):
    return sha256(struct.pack('>QQ',*im.size)+im.convert('RGB').tobytes()).digest()

def snapshot(obj):
    return dict(sorted(obj.items()))

def flag(counter,name,yes):
    counter[name]+=int(yes)

def canonical(x):
    return x.replace('subtotal.','sub_total.')

def collisions(g,t):
    # Single syntactically supported amount per non-target *price* field.
    # No concatenation of separate numeric slots. Payment totals may overlap.
    m=money(value(t))
    groups=defaultdict(set)
    unsupported=set()
    for v in g['valid_line']:
        cat=canonical(v['category'])
        if cat==TARGET or not cat.endswith('price'):continue
        raw=value(v).lstrip(':').strip()
        if cat=='menu.unitprice':raw=raw.removeprefix('@').strip()
        alt=money(raw)
        if not alt:
            unsupported.add(cat)
            continue
        if m.digits==alt.digits:groups['same_digits'].add(cat)
        if m.value==alt.value:groups['same_amount'].add(cat)
        if m.same(alt):groups['same_digits_scale_sign'].add(cat)
    groups['unsupported_peer']=unsupported
    return groups

MAJOR={'sub_total.subtotal_price','total.cashprice','total.changeprice','total.creditcardprice','total.emoneyprice'}
def peers(groups, counts):
    for label in ('same_digits','same_amount','same_digits_scale_sign','unsupported_peer'):
        cats=groups[label]
        for cat in (MAJOR | cats):flag(counts[label],cat,cat in cats)
        flag(counts[label],'any_price',bool(cats))
        flag(counts[label],'any_major',bool(cats & MAJOR))
        flag(counts[label],'subtotal_cash_change',bool(cats & {'sub_total.subtotal_price','total.cashprice','total.changeprice'}))
        flag(counts[label],'cash_and_subtotal',{'sub_total.subtotal_price','total.cashprice'}<=cats)
        flag(counts[label],'two_or_more_price_categories',len(cats)>1)

def replace_slot(ref,replacement):
    j,k=ref.gold
    lines=list(ref.lines)
    slot=list(TOKEN.finditer(lines[j]))[k]
    lines[j]=lines[j][:slot.start()]+replacement+lines[j][slot.end():]
    return '\n'.join(lines)

def replay(ref,stats):
    field=ref.field
    lines=ref.lines
    original='\n'.join(lines)
    r,k=ref.gold
    raw=list(TOKEN.finditer(lines[r]))[k].group()
    decision=locate(field.anchor,layout(lines))
    flag(stats,'gold_slot_recovered',(decision.row,decision.slot)==ref.gold)
    ans=score(field,original,failed=False)
    flag(stats,'exact',ans.correct)
    flag(stats,'literal',ans.literal_equal is True)
    flag(stats,'same_digits_elsewhere',ans.elsewhere is True)
    flag(stats,'same_digits_different_row',any(digits(tok.group())==digits(field.value)
            for j,line in enumerate(lines) if j!=r for tok in TOKEN.finditer(line)))
    # Same layout, alter only one digit. Identical prices in other fields stay untouched.
    wrong=re.sub('[0-9]',lambda m:str((int(m.group())+1)%10),raw,count=1)
    mutated=replace_slot(ref,wrong)
    changed=score(field,mutated,failed=False)
    flag(stats,'mutated_same_locator',locate(field.anchor,layout(mutated.splitlines()))==decision)
    flag(stats,'mutated_different',changed.status=='different')
    flag(stats,'mutated_false_credit',changed.correct)
    flag(stats,'mutated_elsewhere',changed.elsewhere is True)
    # Development audit only. Isolate the original unguarded wrap decision.
    before=replace(field,anchor=replace(field.anchor,allow_wrap=True))
    old=score(before,replace_slot(ref,''),failed=False)
    flag(stats,'initial_removed_wrong_slot',old.status!='unlocated')
    flag(stats,'initial_removed_credited',old.correct)
    flag(stats,'guard_active',not field.anchor.allow_wrap)
    if not field.anchor.allow_wrap:
        bad=replace_slot(ref,'').splitlines()
        bad[r+1]=raw
        flag(stats,'initial_adjacent_equal_probe_credited',score(before,'\n'.join(bad),failed=False).correct)
        flag(stats,'adjacent_equal_probe_credited',score(field,'\n'.join(bad),failed=False).correct)
    for label,token in [('removed',''),('two_slots',raw+' '+wrong),('wrapped','\n'+raw),
                        ('irrelevant_equal','')]:
        text=replace_slot(ref,token)
        if label=='irrelevant_equal':text+='\nAuxiliary '+raw
        test=score(field,text,failed=False)
        flag(stats,label+'_unlocated',test.status=='unlocated')
        flag(stats,label+'_credited',test.correct)
        flag(stats,label+'_different',test.status=='different')
    # Whole-line deletion, and a duplicated full context with conflicting values.
    dropped=score(field,'\n'.join(x for j,x in enumerate(lines) if j!=r),failed=False)
    flag(stats,'row_removed_credited',dropped.correct)
    flag(stats,'row_removed_unlocated',dropped.status=='unlocated')
    doubled=score(field,original+'\n'+mutated,failed=False)
    flag(stats,'duplicate_context_credited',doubled.correct)
    flag(stats,'duplicate_context_unlocated',doubled.status=='unlocated')
    flag(stats,'generation_failure_credited',score(field,original,failed=True).correct)

def audit(stream):
    page,word,formats,status,replayed=map(lambda _:Counter(),range(5))
    image,encoded,identifiers=Counter(),Counter(),Counter()
    hist=Counter()
    diagnostic=Counter()
    peers_all=defaultdict(Counter)
    peers_ok=defaultdict(Counter)
    for blob,g in stream:
        if g['meta']['version']!='2.0.0' or g['meta']['split']!='valid':
            raise ValueError('not CORD v2 validation')
        with Image.open(BytesIO(blob)) as im:
            wh=im.size
            image[rgb_hash(im)]+=1
        encoded[sha256(blob).digest()]+=1
        identifiers[g['meta']['image_id']]+=1
        page['all']+=1
        page['decodable']+=1
        flag(page,'metadata_size_matches',wh==(g['meta']['image_size']['width'],g['meta']['image_size']['height']))
        flag(page,'has_dontcare',bool(g['dontcare']))
        flag(page,'has_repeating_symbol',bool(g['repeating_symbol']))
        t=entries(g)
        hist[str(len(t))]+=1
        raw_values=[value(x) for x in t]
        flag(page,'multiple_targets',len(t)>1)
        flag(page,'multiple_distinct_target_values',len(set(raw_values))>1)
        flag(page,'repeated_target_value_annotations',len(t)!=len(set(raw_values)))
        flag(page,'multiple_digit_slots_in_target_values',any(len(TOKEN.findall(x))>1 for x in raw_values))
        flag(page,'no_parsed_target',parsed(g) is None)
        flag(page,'parsed_equals_unique_annotated',len(t)==1 and raw_values[0]==parsed(g))
        allwords=[w for v in g['valid_line'] for w in v['words']]
        tw=[w for v in t for w in v['words']]
        word['valid_line_entries']+=len(g['valid_line'])
        for prefix,ws in [('all',allwords),('target',tw)]:
            word[prefix+'_words']+=len(ws)
            word[prefix+'_valid_row_id']+=sum(map(row_ok,ws))
            word[prefix+'_valid_quad']+=sum(quad_ok(w,*wh) for w in ws)
            word[prefix+'_keys']+=sum(w['is_key']==1 for w in ws)
            word[prefix+'_values']+=sum(w['is_key']==0 for w in ws)
            flag(page,prefix+'_duplicate_quad',len(ws)!=len(set(tuple(sorted(w['quad'].items())) for w in ws)))
        ordered=rows(g)
        word['distinct_rows_summed']+=len(ordered)
        centers=[sum(map(yc,row))/len(row) for row in ordered]
        flag(page,'vertical_order_inversion',any(a>b for a,b in zip(centers,centers[1:])))
        ref=qualify(g,*wh)
        status[ref.status]+=1
        if len(t)!=1:continue
        target=t[0]
        raw=value(target)
        m=money(raw)
        formats[m.fmt if m else 'unsupported']+=1
        flag(formats,'rp_no_dot',bool(re.match(r'(?i)rp(?!\.)',raw)))
        flag(formats,'rp_dot',bool(re.match(r'(?i)rp\.',raw)))
        flag(formats,'no_currency',not raw.lower().startswith('rp'))
        flag(formats,'two_or_more_commas',raw.count(',')>=2)
        flag(formats,'dot_tail_two_digits',bool(re.search(r'\.\d\d$',raw)))
        flag(page,'price_split_over_words',sum(w['is_key']==0 for w in tw)>1)
        flag(page,'target_key_contains_digit',any(digits(w['text']) for w in tw if w['is_key']))
        flag(page,'target_has_multiple_currency_tokens',sum('rp' in w['text'].lower() for w in tw if not w['is_key'])>1)
        flag(page,'target_key_value_same_row',len({w['row_id'] for w in tw})==1)
        flag(page,'target_with_key_and_amount',any(w['is_key'] for w in tw) and m is not None)
        keyrow=next(w['row_id'] for w in tw if w['is_key'])
        valrow=next(w['row_id'] for w in tw if not w['is_key'])
        kwords=next(r for r in ordered if r[0]['row_id']==keyrow)
        vwords=next(r for r in ordered if r[0]['row_id']==valrow)
        if not ref.field:
            # Diagnostic on the two ambiguous layouts ONLY, without promoting either
            # to eligibility. Show why a forced label-row match cannot be used.
            txt=[' '.join(w['text'] for w in row) for row in ordered]
            pos=next(i for i,row in enumerate(ordered) if row[0]['row_id']==keyrow)
            shape=layout(txt)
            anchor=context(shape,pos)
            pred=locate(anchor,shape)
            test=score(Field(anchor,raw),'\n'.join(txt),failed=False)
            diagnostic[ref.status+'_'+test.status]+=1
            flag(diagnostic,'forced_wrong_value_row',pred.row is not None and ordered[pred.row][0]['row_id']!=valrow)
        kshape=mask(' '.join(w['text'] for w in kwords))
        flag(page,'key_row_multiple_numbers',kshape.slots>1)
        flag(page,'key_row_multiple_after_label',kshape.trailing>1)
        flag(page,'key_row_numeric_before_label',kshape.leading>0)
        flag(page,'cross_row_intervening_number',keyrow!=valrow and kshape.trailing>0)
        flag(page,'any_competing_after_label',kshape.trailing>1 or (keyrow!=valrow and kshape.trailing>0))
        flag(page,'target_row_other_fields',any(all(w is not u for u in tw) for w in vwords))
        flag(page,'target_key_repeated_as_row',sum(mask(' '.join(w['text'] for w in row)).label==kshape.label for row in ordered)>1)
        for cat in sorted(MAJOR):
            flag(page,'peer_present_'+cat,any(canonical(v['category'])==cat for v in g['valid_line']))
        col=collisions(g,target)
        peers(col,peers_all)
        flag(page,'same_digits_other_price_field_token_no_format_check',any(
            digits(tok.group())==m.digits for v in g['valid_line'] if v is not target and v['category'].endswith('price')
            for tok in TOKEN.finditer(value(v))))
        flag(page,'unsupported_peer_same_digit_token',any(
            digits(tok.group())==m.digits for v in g['valid_line'] if v['category'] in col['unsupported_peer']
            for tok in TOKEN.finditer(value(v))))
        flag(page,'same_digits_in_other_annotated_word_slots',any(
            digits(tok.group())==m.digits for v in g['valid_line'] if v is not target
            for w in v['words'] for tok in TOKEN.finditer(w['text'])))
        if ref.field:
            peers(col,peers_ok)
            replay(ref,replayed)
    page['distinct_rgb_images']=len(image)
    page['distinct_encoded_images']=len(encoded)
    page['distinct_source_ids']=len(identifiers)
    page['largest_image_cluster']=max(image.values())
    return dict(pages=snapshot(page),words=snapshot(word),target_counts=snapshot(hist),
                formats=snapshot(formats),reference_flow=snapshot(status),
                forced_ineligible_diagnostic=snapshot(diagnostic),
                peer_flags_all_unique=peers_all,peer_flags_eligible=peers_ok,replay=snapshot(replayed))

if __name__=='__main__':
    result=audit(read_dev(sys.argv[1]))
    print(json.dumps(result,indent=2,sort_keys=True))
