import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fields import *
from test_scorer import invented,word,ref
from test_pairs17 import g,fixture
from unittest.mock import patch

def data():
    t=invented()
    t['meta'].update(split='valid',version='2.0.0')
    for i,(k,s) in enumerate([('menu.nm','Coffee'),('menu.cnt','2'),('menu.unitprice','4,000'),('menu.price','8,000')]):
        t['valid_line'].append(dict(category=k,words=[word(s,3,i,False)]))
    return t
def read(t,txt):
    lines=split_lines(txt)
    return grade(t,lines,index(lines))

class Tests(unittest.TestCase):
    def test_geometry_and_flow(self):
        lines,ts,flow=reference(data())
        self.assertEqual([(t.row,t.slot) for t in ts],[(0,0),(2,0),(3,0),(3,1),(3,2)])
        self.assertEqual(flow['prior_total']['entries'],1)
        self.assertEqual(flow['quantity']['eligible'],1)
        _,r=prepare([(None,data())])
        self.assertTrue(r['reference_gate'])
        self.assertEqual(r['pressure_tests']['swap_attempts'],2)
    def test_position_over_amount(self):
        _,ts,_=reference(data())
        a,b=ts[-2:]
        line='Coffee 2 8,000 4,000'
        self.assertEqual([read(x,line) for x in (a,b)],['digit_mismatch']*2)
        self.assertEqual(read(a,'Coffee 2 4000 8,000'),'format_only')
        self.assertEqual(read(a,'Coffee 2 -4,000 8,000'),'scale_or_sign')
        self.assertEqual(read(a,'Coffee 2 4,000% 8,000'),'unclear')
        self.assertEqual(read(a,'Coffee 2 4,,000 8,000'),'invalid_format')
    def test_ambiguity(self):
        _,ts,_=reference(data())
        s='Coffee 2 4,000 8,000'
        for t in ('Coffee 4,000 8,000',s+'\n'+s,'Coffee 2\n4,000 8,000','Tea 2 4,000 8,000',s+' 4,000'):
            self.assertEqual(read(ts[-2],t),'unlocated')
        obj=data()
        obj['valid_line'].append(dict(category='menu.nm',words=[word('Coffee',4,0,False)]))
        self.assertEqual(len(reference(obj)[1]),2)
    def test_symmetry_and_denominators(self):
        lines,ts,_=reference(data())
        a=g('\n'.join(lines));b=g(a.text.replace('8,000','7,000'))
        q=score_all([ts,ts],[[a,a],[b,g(a.text,True)]])
        self.assertEqual(q,score_all([ts,ts],[[b,g(a.text,True)],[a,a]]))
        self.assertEqual(q['all']['fields'],10)
        self.assertEqual(q['all']['strict_digit_discordances'],1)
        self.assertEqual(q['all']['receipts_with_strict_digit_discordance'],1)
        self.assertEqual(q['all']['strict']['nonpassing_side']['failed'],5)
        self.assertNotIn('Coffee',str(q))
    def test_reference_without_output(self):
        test=data()
        test['valid_line'][-1]['words'][0]['text']='NA'
        self.assertEqual(reference(test)[2]['price']['unsupported_value'],1)
        test['meta']['split']='train'
        with self.assertRaises(ValueError): prepare([(None,test)])
    def test_simulated_flow(self):
        refs,arms,old=fixture()
        synthetic=pa.paired(refs,arms)
        def lookup(p):
            return synthetic if p.name=='expected_pairs.json' else old
        with patch('fields.read_dev',return_value=[(None,data()) for _ in range(100)]), patch.object(pa,'load_refs',return_value=(refs,list(range(100)))), patch.object(pa,'load_outputs',return_value=arms), patch.object(pa,'read',side_effect=lookup):
            report=__import__('fields').run(Path('.'),None)
        self.assertTrue(report['reference_gate'])
        self.assertEqual(report['paired']['all']['fields'],500)
        self.assertNotIn('Coffee',json.dumps(report))
if __name__=='__main__':unittest.main()
