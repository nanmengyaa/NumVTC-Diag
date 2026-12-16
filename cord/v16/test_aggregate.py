import unittest
from dataclasses import replace
from aggregate import METHODS,SEEDS,summarize
from reference import Reference
from generation import Generation
from test_scorer import invented,ref,output

def fixture():
    target=ref(invented())
    refs={'a':target,'b':target,'c':Reference('missing_annotation')}
    clusters={k:k for k in refs}
    good=Generation(output('23,456'),15,True,False,False,False)
    wrong=replace(good,text=output('55'))
    fail=replace(good,error=True)
    missing=replace(good,text=output(''))
    rows={(s,m):{'a':wrong,'b':missing,'c':fail} for s in SEEDS for m in METHODS}
    for s in SEEDS:rows[s,'M1-Para']['a']=good
    rows[SEEDS[0],'M1-Para']['a']=fail
    return refs,clusters,rows

class Aggregate(unittest.TestCase):
    def test_order_coverage_and_failure(self):
        refs,clusters,rows=fixture()
        rows[SEEDS[0],'M0']=dict(reversed(list(rows[SEEDS[0],'M0'].items())))
        s=summarize(refs,clusters,rows)
        self.assertEqual(s['primary']['receipts'],2)
        self.assertAlmostEqual(s['primary']['delta_pp'],100/3)
        self.assertAlmostEqual(s['primary']['all_records_zero_fill_delta_pp'],200/9)
        self.assertAlmostEqual(s['secondary']['delta_pp'],0)
        self.assertEqual(len(s['by_seed_and_model']),9)
        row=s['by_seed_and_model'][1]
        self.assertEqual((row['exact'],row['exact_and_failed'],row['unlocated'],row['primary_correct']),(1,1,1,0))
        self.assertEqual((row['failure'],row['all_generation_failures']),(1,2))
        self.assertEqual(row['elsewhere_unknown'],1)
        self.assertNotIn('23,456',str(s))
    def test_refuse_missing(self):
        for mode in ('model','receipt','generation','conflict'):
            refs,c,rows=fixture()
            key=(SEEDS[1],'M1')
            if mode=='model':del rows[key]
            elif mode=='receipt':del rows[key]['c']
            elif mode=='generation':rows[key]['a']=None
            else:c['b']=c['c']
            with self.assertRaises(ValueError):summarize(refs,c,rows)
if __name__=='__main__':
    unittest.main()
