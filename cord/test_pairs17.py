"""Invented test data only. No real images, adapters, or outputs."""
from dataclasses import asdict,replace
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired_audit as pa
from reference import Reference
from test_scorer import ref,invented,output

r=ref(invented())
unique=replace(r,lines=('Subtotal 11,111','Total 23,456','Cash 40,000'))
def g(s,bad=False):
    return pa.Generation(s,11,True,False,False,bad)
a=g(output('23,456'))
b=g(output('23456'))
c=g(output('23,455'))
d=g(output('-23,456'))
e=g(output(''))
f=g('Subtotal 12\nTotal\nCash 40,000')
def fixture():
    refs=[r]*57+[unique]*39+[Reference('missing_annotation')]*4
    ra=[replace(e,error=True)]*2+[e]*14+[f]*2+[replace(a,error=True)]+[a]*95
    rb=[replace(e,error=True)]+[e]*4+[f]*4+[replace(a,error=True)]+[b]*18+[c]*3+[d]+[a]*46
    rows=ra+rb+[a]*8
    arms=[rows[::2],rows[1::2]]
    profile=pa.pooled(refs,arms)
    profile.update(scope='validation_only_pooled_no_method_contrast',training_seed=20261206,
        methods=2,distinct_rgb_images=100,eligible_images=96,human_or_ai_adjudication=False)
    return refs,arms,profile

class Audit(TestCase):
    def test_anonymous_and_failed_first(self):
        arms=[[a,a,b,c,replace(a,error=True),a],[c,b,c,e,a,a]]
        q=pa.paired([r]*6,arms)
        self.assertEqual(q,pa.paired([r]*6,arms[::-1]))
        self.assertEqual(q['strict']['one_pass'],3)
        self.assertEqual(q['relaxed']['one_pass'],3)
        self.assertEqual(q['single_pass_in_both_rules'],2)
        self.assertEqual(q['both_generated_and_located'],4)
        self.assertEqual(q['relaxed']['nonpassing_side_when_only_one_passes']['digit_mismatch'],2)
        self.assertNotIn('23,456',json.dumps(q))
    def test_missing(self):
        with self.assertRaises(ValueError):
            pa.paired([r],[[a],[]])
    def test_margins_without_pair_identity(self):
        q=pa.paired([r,r],[[a,c],[a,c]])
        s=pa.paired([r,r],[[a,c],[c,a]])
        self.assertEqual(q['mutually_exclusive_outputs'],s['mutually_exclusive_outputs'])
        self.assertEqual((q['strict']['one_pass'],s['strict']['one_pass']),(0,2))
    def test_aggregate_and_locks(self):
        refs,arms,summary=fixture()
        pa.check_profile(refs,arms,summary)
        with self.assertRaises(ValueError): pa.check_profile(refs,arms,{})
        with TemporaryDirectory() as root:
            w=Path(root)
            def save(path,obj):path.write_text(json.dumps(obj))
            ids=list(range(100))
            save(w/'private_images.json',dict(hashes=ids,manifest=pa.MANIFEST))
            save(w/'DEV17_REPLAY.json',dict(mechanical_gate=True))
            save(w/'DEV17_PROFILE.json',summary)
            with (pa.BASE/'v16/adapters.csv').open() as fd:
                weights={x['model']:x['sha256'] for x in pa.csv.DictReader(fd) if x['seed']=='20261206'}
            for m,arm in zip(('M0','M1-Para'),arms):
                (w/m).mkdir()
                p=w/m/'private_outputs.json'
                save(p,[asdict(x) for x in arm])
                save(w/m/'private_lock.json',dict(images=pa.digest(w/'private_images.json'),script=pa.MANIFEST,
                    method=m,seed=20261206,decoder_seed=20261203,adapter=weights[m],output=pa.digest(p),
                    gpu='synthetic',driver='synthetic'))
            with patch.object(pa,'load_refs',return_value=(refs,ids)):
                report=pa.audit(w,None)
                self.assertEqual(report['eligible_receipts'],96)
                self.assertEqual(report['mutually_exclusive_outputs']['unlocated'],24)
                self.assertNotIn('M0',json.dumps(report))
                p.write_text('[]')
                with self.assertRaisesRegex(ValueError,'sealed output'):
                    pa.audit(w,None)
if __name__=='__main__':main()
