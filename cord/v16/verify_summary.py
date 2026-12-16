"""Check aggregate identities for this development replay, never for a new evaluation."""
from pathlib import Path
import json,csv
def check(ok):
    if not ok:raise ValueError('inconsistent development aggregates')
def verify(base):
    s=json.loads((base/'dev_summary.json').read_text())
    p=s['pages'];r=s['replay'];q=s['reference_flow'];f=s['formats'];w=s['words']
    n=q['eligible']
    one=s['target_counts']['1']
    check(sum(q.values())==sum(s['target_counts'].values())==p['all']==100)
    check(p['distinct_rgb_images']==p['distinct_encoded_images']==p['distinct_source_ids']==100)
    check(q['missing_annotation']==s['target_counts']['0']==2)
    check(n==96 and q['competing_slots']==q['cross_row_conflict']==1)
    check(one==n+p['any_competing_after_label']==p['parsed_equals_unique_annotated']==98)
    check(f['comma_group']+f['dot_group']+f['dot_two']==one)
    check(f['rp_dot']+f['rp_no_dot']+f['no_currency']==one)
    for k in ('all_','target_'):
        check(w[k+'keys']+w[k+'values']==w[k+'words']==w[k+'valid_quad']==w[k+'valid_row_id'])
    for subset in ('peer_flags_eligible','peer_flags_all_unique'):
        row=s[subset]
        check(row['same_amount']==row['same_digits_scale_sign']==row['same_digits'])
        peer=row['same_amount']
        check(peer['subtotal_cash_change']==peer['total.cashprice']+peer['sub_total.subtotal_price']-peer['cash_and_subtotal'])
        check(peer['total.changeprice']==0)
    check(r['exact']==r['gold_slot_recovered']==r['literal']==r['mutated_same_locator']==r['mutated_different']==n)
    check(r['same_digits_elsewhere']==r['same_digits_different_row']==r['mutated_elsewhere']==57)
    check(r['wrapped_credited']+r['wrapped_unlocated']==n)
    check(r['guard_active']==r['initial_removed_wrong_slot']==r['initial_adjacent_equal_probe_credited']==1)
    check(r['adjacent_equal_probe_credited']==r['mutated_false_credit']==r['generation_failure_credited']==0)
    for k in ('removed','row_removed','duplicate_context','two_slots','irrelevant_equal'):
        check(r[k+'_unlocated']==n and not r[k+'_credited'])
    with (base/'adapters.csv').open() as f:
        fits=list(csv.DictReader(f))
    check(len({x['sha256'] for x in fits})==len(fits)==9)
    check({(int(x['seed']),x['model']) for x in fits}==
          {(s,m) for s in range(20261206,20261209) for m in ('M0','M1-Para','M1')})
    print('PASS denominator, image, format, overlap, adversarial replay and nine adapter checks')
if __name__=='__main__':
    verify(Path(__file__).resolve().parent)
