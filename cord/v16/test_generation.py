import unittest
from generation import inspect_tokens

def run(ids,**kwargs):
    return inspect_tokens(ids,7,lambda xs: ''.join({7:'<s>',0:' ',1:'A',2:'B'}[i] for i in xs),**kwargs)

class GenerationTests(unittest.TestCase):
    def test_right_padding(self):
        r=run([1,0,2,7,7,0,0])
        self.assertEqual((r.text,r.length,r.failed),('A B',4,False))
        self.assertFalse(run([1,7],max_tokens=2).truncated)
    def test_failure(self):
        for g in [run([7]),run([]),run([0,7]),run([1,7],error=True),run([1]),
                  run([1,2],max_tokens=2),run([1]*32+[7])]:
            self.assertTrue(g.failed)
        self.assertTrue(run([1,2],max_tokens=2).truncated)
        self.assertFalse(run([1]*31+[7]).failed)
if __name__=='__main__':
    unittest.main()
