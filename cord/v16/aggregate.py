"""Prospective aggregation only. No dataset, disk or inference entry point."""
from collections import Counter
from generation import Generation
from paired import SEEDS,compare
from scorer import score

METHODS=('M0','M1-Para','M1')
def summarize(refs,clusters,frozen):
    """Dictionaries keyed by the same private opaque receipt keys in manifest order.
    frozen[(seed,method)][key] = Generation. refs[key] = qualified Reference.
    Only returns aggregate quantities. Call after all protocol gates pass.
    """
    keys=tuple(refs)
    eligible=[k for k in keys if refs[k].status=='eligible']
    if not eligible or set(keys)!=set(clusters) or set(frozen)!={(s,m) for s in SEEDS for m in METHODS}:
        raise ValueError('incomplete comparison')
    if any(set(rows)!=set(keys) for rows in frozen.values()):
        raise ValueError('outputs do not cover the identical manifest')
    seen={}
    for k in keys:
        c=clusters[k]
        if not isinstance(c,str) or not c.strip():raise ValueError('missing image cluster')
        info=(refs[k].status,refs[k].field)
        if seen.setdefault(c,info)!=info:raise ValueError('within-image reference conflict')
    arrays={m:[[] for k in eligible] for m in METHODS}
    aux=[]
    for s in SEEDS:
        for m in METHODS:
            out=frozen[s,m]
            if not all(isinstance(g,Generation) for g in out.values()):
                raise ValueError('missing generation metadata')
            counts=Counter()
            for i,k in enumerate(eligible):
                g=out[k]
                r=score(refs[k].field,g.text,failed=g.failed)
                arrays[m][i].append(r.correct)
                counts[r.status]+=1
                counts['primary_correct']+=r.correct
                counts['failure']+=g.failed
                counts['exact_and_failed']+=g.failed and r.status=='exact'
                counts['digits_anywhere']+=r.anywhere
                counts['digits_elsewhere']+=r.elsewhere is True
                counts['elsewhere_unknown']+=r.elsewhere is None
                counts['elsewhere_absent']+=r.elsewhere is False
                counts['elsewhere_but_wrong_slot_value']+=r.elsewhere is True and r.status=='different'
                counts['anywhere_unlocated']+=r.anywhere and r.status=='unlocated'
                counts['digits_equal_at_slot']+=r.digits_equal is True
                counts['literal_at_slot']+=r.literal_equal is True
                counts['wrong_digit_string']+=r.digits_equal is False
                counts['invalid_format']+=r.reason=='bad_format'
                counts['sign_or_scale']+=r.reason=='scale_or_sign'
                counts['same_digits_but_invalid_or_sign_scale']+=r.status=='different' and r.digits_equal is True
                counts['wrapped_exact']+=r.reason=='wrapped'
            for state in ['exact','different','unlocated']:counts[state]+=0
            if sum(counts[x] for x in ['exact','different','unlocated'])!=len(eligible):
                raise ValueError('accounting')
            aux.append(dict(model=m,seed=s,all_generation_failures=sum(g.failed for g in out.values()),
                            all_records=len(keys),eligible=len(eligible),**counts))
    def contrast(m):
        report=compare(arrays['M0'],arrays[m],[clusters[k] for k in eligible])
        report['all_records_zero_fill_delta_pp']=report['delta_pp']*len(eligible)/len(keys)
        return report
    return dict(flow=dict(Counter(r.status for r in refs.values())),all_images=len(seen),
                by_seed_and_model=aux,primary=contrast('M1-Para'),secondary=contrast('M1'))
