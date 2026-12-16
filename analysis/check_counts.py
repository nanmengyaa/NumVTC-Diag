"""Reconcile the six source-page summaries with aggregate seed counts. Standard library only."""
import csv
from pathlib import Path

root=Path(__file__).resolve().parents[1]
def rows(filename):
    with (root/filename).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def reconcile():
    if not __debug__:raise RuntimeError('Enable assertions')
    counts=rows('stats/seed_counts.csv')
    six=rows('analysis/source_counts.csv')
    assert len(six)==6
    assert {(int(r['seed']),r['cohort']) for r in six}=={(seed,group) for seed in range(20261206,20261209) for group in ('Random','Permuted')}
    for row in six:
        seed,label=row['seed'],row['cohort']
        group,alter,n={'Random':('validation','replaced',5609),'Permuted':('permuted','permuted',4006)}[label]
        data={(x['condition'],x['scope']):x for x in counts if (x['seed'],x['cohort'],x['baseline'],x['candidate'])==(seed,group,'M0','M1-Para')}
        assert len(data)==4
        orig,changed,kept=data['original','all_pages'],data[alter,'all_pages'],data['original','common_success']
        def num(k):return int(row[k])
        assert num('positions')==n and num('sources')==int(orig['retained'])==int(changed['retained'])==200
        assert num('kept_sources')==int(kept['retained'])==200-num('other_sources')
        assert int(kept['failed_union'])==num('other_sources')
        for arm,model in [('a_','M0'),('b_','M1_Para')]:
            assert int(orig[arm+'truth'])==int(changed[arm+'truth'])==int(orig[arm+'changed_positions'])==n
            assert int(orig[arm+'error'])==num('original_errors_'+model)
            assert int(changed[arm+'error'])==num('changed_errors_'+model)
            assert int(orig[arm+'both_correct'])==int(changed[arm+'both_correct'])==num('both_correct_'+model)
            assert int(kept[arm+'error'])==num('kept_original_'+model)
            assert num('original_errors_'+model)==num('kept_original_'+model)+num('other_original_'+model)
        for base,total in [('original_errors','original_delta'),('changed_errors','changed_delta'),('both_correct','both_net'),('kept_original','kept_original_delta'),('other_original','other_original_delta')]:
            assert num(total)==num(base+'_M1_Para')-num(base+'_M0')
        assert num('original_delta')==num('kept_original_delta')+num('other_original_delta')
        print('PASS',label,seed,'original errors',num('original_delta'),'changed errors',num('changed_delta'),'both correct',num('both_net'))
if __name__=='__main__':
    reconcile()
