"""No real CORD examples or OCR weights required."""
from dataclasses import replace
import unittest
from review17 import inspect_output,stress,stress_ok,pooled,Generation
from test_scorer import invented,ref
from scorer import score

def same_cash():
    g=invented()
    g['valid_line'][2]['words'][1]['text']='23,456'
    return ref(g)

def output(value):
    return 'Subtotal 23,456\nTotal '+value+'\nCash 23,456'

class CrossCheck(unittest.TestCase):
    def setUp(self):
        self.r=same_cash()
    def test_same_value_wrong_adjoining_row(self):
        t='Subtotal 23,456\nTotal\n23,456'
        self.assertEqual(score(self.r.field,t,failed=False).correct,1)
        y=inspect_output(self.r,t)
        self.assertEqual((y.state,y.reason,y.primary),('unlocated','wrap_lost_next_label',0))
    def test_context_is_directional(self):
        t='Subtotal 23,456\nTotal\n23,456\nCHANGE 0'
        self.assertEqual(inspect_output(self.r,t).primary,0)
        self.assertEqual(inspect_output(self.r,output('\n23,456')).primary,1)
    def test_verbatim(self):
        for s in ('23456','23.456','Rp. 23,456'):
            y=inspect_output(self.r,output(s))
            self.assertEqual((y.primary,y.relaxed,y.v16_success),(0,1,1))
    def test_broken_sign(self):
        for s in ('23,456-', '23,456%', '23,456％','(23,456)','23,456,'):
            y=inspect_output(self.r,output(s))
            self.assertEqual((y.primary,y.relaxed,y.v16_success),(0,0,1))
    def test_changed_and_missing(self):
        self.assertEqual(inspect_output(self.r,output('23,465')).state,'different')
        self.assertEqual(inspect_output(self.r,output('')).state,'unlocated')
        self.assertEqual(inspect_output(self.r,output('23,456'),True).primary,0)
    def test_stress(self):
        s=stress([self.r])
        self.assertTrue(stress_ok(s))
        self.assertEqual(s['two_omissions_v16_credit'],1)
        self.assertEqual(s['two_omissions_strict_credit'],0)
        self.assertFalse(stress_ok(dict(s,wrong_strict_credit=1)))
    def test_pool(self):
        good=Generation(output('23,456'),14,True,False,False,False)
        pair=[[good,replace(good,text=output('23456'))],[replace(good,error=True),replace(good,text='')]]
        s=pooled([self.r]*2,pair)
        self.assertEqual(s['totals']['primary_correct'],1)
        self.assertEqual(s['totals']['relaxed_correct'],2)
        self.assertEqual(s['totals']['lost_to_failure'],1)
        self.assertEqual(s['by_reference_digit_repetition']['repeated']['readings'],4)
        self.assertEqual(s,pooled([self.r]*2,pair[::-1]))
        with self.assertRaises(ValueError):
            pooled([self.r]*2,pair[:1])
if __name__=='__main__':
    unittest.main()
