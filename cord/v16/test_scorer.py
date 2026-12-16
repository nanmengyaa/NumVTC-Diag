"""Entirely invented strings, coordinates and amounts. No real receipts or recorded outputs."""
from dataclasses import replace
from copy import deepcopy
import unittest
from scorer import Anchor,Field,score,mask,layout,locate,split_lines,money
from reference import qualify, TARGET
from dev_input import read_dev

F=Field(Anchor('total',('subtotal',),('cash','change')),'23,456')
def grade(text,field=F,fail=False):
    return score(field,text,failed=fail)
def output(x):
    return 'Subtotal 23,456\nTotal '+x+'\nCash 30,000\nChange 6,544'

class Match(unittest.TestCase):
    def test_same_subtotal_wrong_total(self):
        x=grade(output('23,465'))
        self.assertEqual((x.status,x.correct,x.elsewhere,x.anywhere),('different',0,True,True))
    def test_cross_payment_and_change(self):
        for a in ['30,000','6,544']:
            t='Subtotal 17,000\nTotal '+a+'\nCash 23,456\nChange 23,456'
            r=grade(t)
            self.assertEqual((r.correct,r.status,r.elsewhere),(0,'different',True))
        self.assertEqual(grade('Subtotal 23,456\nCash 23,456\nChange 6,544').reason,'no_label')
    def test_missing_amount_and_missing_label(self):
        for t in [output(''),output('Rp.'),'Subtotal 23,456\nCash 23,456',output('??')]:
            r=grade(t)
            self.assertEqual((r.status,r.elsewhere,r.correct),('unlocated',None,0))
            self.assertTrue(r.anywhere)
    def test_repeated_label_tied(self):
        for t in [output('23,456')+'\n'+output('23,465'),output('23,465')+'\n'+output('23,456')]:
            self.assertEqual(grade(t).reason,'repeated_label')
    def test_duplicate_resolvable_from_both_neighbours(self):
        t='Books 10\nTotal 23,456\nExtra 18\nFees 50\n'+output('23,466')
        self.assertEqual(grade(t).status,'different')
        self.assertTrue(grade(t).elsewhere)
    def test_no_context(self):
        self.assertEqual(grade('Else 123\nTotal 23,456\nEnd').reason,'no_context')
        self.assertEqual(grade('Subtotal 23,456\nGrand Total 23,456\nCash 5').reason,'no_label')
    def test_wrapped(self):
        for x in ['\n23,456','\nRp. 23,456','Rp.\n23,456','\n\n 23,456']:
            self.assertEqual(grade(output(x)).reason,'wrapped')
        for x in ['\nCash 23,456','\n23,456\n32,456','\n23,456 23,456','2 3456','\nChange 23,456']:
            self.assertEqual(grade(output(x)).status,'unlocated')
    def test_adjacent_reference_number(self):
        blocked=replace(F,anchor=replace(F.anchor,allow_wrap=False))
        self.assertEqual(grade(output('\n23,456'),blocked).reason,'adjacent_reference_number')
        self.assertEqual(grade(output('23,456'),blocked).correct,1)
    def test_slot_disambiguation(self):
        for t in ['23,456 34,560','34,560 23,456','23.456 23,456']:
            self.assertEqual(grade(output(t)).reason,'multiple_slots')
        r=grade('Subtotal 12\n23,456 Total 987\nCash 12')
        self.assertEqual((r.status,r.elsewhere),('different',True))
    def test_grouping_and_precision(self):
        for x in ['2,34,56','234,56','2..3456','23,45.6','2.34.56']:
            a=grade(output(x))
            self.assertEqual((a.correct,a.digits_equal,a.reason),(0,True,'bad_format'))
        for x in ['23.456','23456','Rp. 23,456','Rp23456']:
            self.assertEqual(grade(output(x)).correct,1)
            self.assertFalse(grade(output(x)).literal_equal)
        for x in ['234.56','-23,456','023456','23,465']:
            self.assertEqual(grade(output(x)).correct,0)
        self.assertEqual(grade(output('234.56')).reason,'scale_or_sign')
        self.assertFalse(money('005.40').same(money('5.40')))
        self.assertEqual(money('12345.67').scale,2)
        self.assertEqual(money('1,234,567').scale,0)
        self.assertIsNone(money('1.234,567'))
    def test_truth_not_used_for_location(self):
        self.assertEqual(mask('Total 98.765'),mask('Total 1'))
        self.assertEqual(mask('Total 1,00,003'),mask('Total 8888'))
        t=output('87,654')
        pick=locate(F.anchor,layout(split_lines(t)))
        self.assertEqual((pick.row,pick.slot),(1,0))
        for val in ['23,456','87,654','00,112','6,544','30,000']:
            a=grade(t,replace(F,value=val))
            self.assertEqual(a.correct,int(val=='87,654'))
        for n in range(1,101):
            self.assertEqual(locate(F.anchor,layout(split_lines(output(str(n))))),pick)
    def test_failed_generation_does_not_disappear(self):
        r=grade(output('23,456'),fail=True)
        self.assertEqual((r.status,r.generation_failed,r.correct),('exact',True,0))
        self.assertEqual(grade('',fail=True).correct,0)
        with self.assertRaises(ValueError):
            grade('',fail=None)
    def test_complete_tokens_only(self):
        r=grade('Subtotal 123,456\nTotal 11\nCash 23,456,789')
        self.assertFalse(r.anywhere)
        self.assertFalse(r.elsewhere)

def word(t,r,i,key):
    x,y=10+60*i,20*r
    q={'x1':x,'y1':y,'x2':x+40,'y2':y,'x3':x+40,'y3':y+10,'x4':x,'y4':y+10}
    return dict(text=t,row_id=r,quad=q,is_key=int(key))
def invented():
    lines=[dict(category=cat,words=[word(name,r,0,True),word(amount,r,1,False)])
           for r,(cat,name,amount) in enumerate([('sub_total.subtotal_price','Subtotal','23,456'),
                  (TARGET,'Total','23,456'),('total.cashprice','Cash','40,000')])]
    return dict(meta=dict(image_size=dict(width=300,height=300)),
                gt_parse={'total':{'total_price':'23,456'}},valid_line=lines)
def ref(g):
    return qualify(g,300,300)

class ReferenceTests(unittest.TestCase):
    def test_valid(self):
        r=ref(invented())
        self.assertEqual((r.status,r.gold),('eligible',(1,0)))
        self.assertEqual(grade('\n'.join(r.lines),r.field).correct,1)
    def test_repeated_annotation_and_multiple_values(self):
        for x,status in [('23,456','duplicate_target'),('1,111','ambiguous_values')]:
            g=invented()
            other=deepcopy(g['valid_line'][1])
            other['words'][1]['text']=x
            g['valid_line'].append(other)
            self.assertEqual(ref(g).status,status)
    def test_missing_no_proxy_and_mismatch(self):
        g=invented()
        g['valid_line'].pop(1)
        self.assertEqual(ref(g).status,'parse_only')
        g['gt_parse']['total']={}
        self.assertEqual(ref(g).status,'missing_annotation')
        g=invented()
        g['gt_parse']['total']['total_price']='17'
        self.assertEqual(ref(g).status,'parse_disagreement')
    def test_defective_geometry(self):
        g=invented()
        g['valid_line'][1]['words'][1]['quad']['x2']=700
        self.assertEqual(ref(g).status,'invalid_geometry_or_word')
        g=invented()
        g['valid_line'][1]['words'][1]['row_id']=-1
        self.assertEqual(ref(g).status,'invalid_geometry_or_word')
    def test_multiple_slots_and_intervening_field(self):
        g=invented()
        g['valid_line'].append(dict(category='total.changeprice',words=[word('11,111',1,2,False)]))
        self.assertEqual(ref(g).status,'competing_slots')
        g['valid_line'][1]['words'][1]=word('23,456',2,2,False)
        self.assertEqual(ref(g).status,'cross_row_conflict')
    def test_wrong_shard_rejected(self):
        with self.assertRaises(ValueError):
            list(read_dev(__file__))

if __name__=='__main__':
    unittest.main()
