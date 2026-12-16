"""Tests with made-up outcomes only."""
import unittest
import numpy as np
from paired import compare, SEEDS

class Paired(unittest.TestCase):
    def test_ticket_then_cluster(self):
        # Two identical first receipts and one other. Resampling rows instead
        # of whole clusters gives a different distribution in general.
        a=[[0,0,0],[0,0,0],[1,1,1]]
        b=[[1,1,0],[1,1,0],[1,0,0]]
        stats=compare(a,b,['a','a','b'])
        self.assertEqual(stats['images'],2)
        self.assertEqual(stats['receipts'],3)
        self.assertAlmostEqual(stats['delta_pp'],200/9)
        self.assertEqual(stats['ci95_pp'],[-200/3,200/3])
        self.assertEqual([x['seed'] for x in stats['seed_results']],list(SEEDS))
        self.assertEqual([x['wins'] for x in stats['seed_results']],[2,2,0])
        self.assertEqual([x['losses'] for x in stats['seed_results']],[0,1,1])
        self.assertEqual(compare(a,b,['a','a','b']),stats)
        self.assertAlmostEqual(compare(b,a,['a','a','b'])['delta_pp'],-200/9)
    def test_shared_draws(self):
        a=[[1,0,1],[0,1,0]]
        b=[[0,1,1],[1,0,0]]
        stats=compare(a,b,['a','b'])
        self.assertEqual(stats['ci95_pp'],[0,0])
        self.assertEqual(stats['seed_results'][0]['ci95_pp'],[-100,100])
    def test_independent_cluster_oracle(self):
        a=np.zeros((8,3),int)
        b=np.array([[1,0,1]]*3+[[0,1,0]]*2+[[0,0,1],[1,1,1],[0,0,0]])
        c=['a','a','a','b','b','c','d','e']
        z=compare(a,b,c)
        choices=np.random.Generator(np.random.PCG64(20261215)).integers(0,5,size=(10000,5))
        groups=[[0,1,2],[3,4],[5],[6],[7]]
        vals=[b[[i for j in draw for i in groups[j]]].mean()*100 for draw in choices]
        np.testing.assert_allclose(np.quantile(vals,[.025,.975]),z['ci95_pp'])
    def test_incomplete_inputs(self):
        a=[[1,0,1],[0,1,0]]
        for b,c in [(a,['a','a']), (a,['a',None]), (a[:1],['a','b']),
                    ([[1,0,np.nan],[1,0,1]],['a','b']),([[1,0],[1,1]],['a','b'])]:
            with self.assertRaises(ValueError):
                compare(a,b,c)
if __name__=='__main__':
    unittest.main()
