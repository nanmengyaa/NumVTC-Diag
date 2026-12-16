"""CPU-only interface checks using mocked tokens, images and summaries."""
import contextlib
from dataclasses import asdict, replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import run_dev as d
from test_review17 import same_cash,output
from reference import Reference

class MockEngine:
    def __init__(self,n=73):
        self.n=n
        self.tokenizer=SimpleNamespace(eos_token_id=7,decode=self.decode)
    def decode(self,ids,skip_special_tokens,clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError('Unexpected cleanup')
        return ''.join({1:'A',7:'<EOS>'}[int(i)] for i in ids)
    def _ds(self,pages,mode,anti,kwargs,official,replay):
        self.args=mode,anti,kwargs,official,replay
        return SimpleNamespace(sequences=np.array([[8,9,1,7,7]]*len(pages))),2,[self.n]*len(pages),None

class Driver(unittest.TestCase):
    def test_vision_and_decoding(self):
        engine=MockEngine()
        for n in (4,8):
            result=d.batch(engine,[{'image':'demo'}]*n)
            self.assertEqual(result,[d.Generation('A',2,True,False,False,False)]*n)
        mode,anti,kw,official,replay=engine.args
        self.assertEqual((mode,anti,official,replay),('Tiny',False,False,False))
        self.assertEqual((kw['do_sample'],kw['max_new_tokens'],kw['num_beams']),(False,2048,1))
    def test_fail_closed(self):
        for rows in ([],[{'image':'sample','truth':'secret'}],[{'image':'demo'}]*9):
            with self.assertRaises(ValueError):
                d.batch(MockEngine(),rows)
        with self.assertRaises(ValueError):
            d.batch(MockEngine(72),[{'image':'demo'}])
    def test_unapproved_input(self):
        with self.assertRaisesRegex(ValueError,'validation shard only'):
            list(d.read_dev(Path(__file__)))
    def test_images_are_keyless(self):
        from PIL import Image
        with TemporaryDirectory() as root:
            work=Path(root)
            pics=work/'rgb'
            pics.mkdir()
            hashes=[]
            for i in range(100):
                im=Image.new('RGB',(2,2),color=(i,1,2))
                im.save(pics/f'{i:03d}.png')
                hashes.append(d.rgb_hash(im).hex())
            d.save(work/'private_images.json',dict(hashes=hashes,manifest=d.digest(d.HERE/'SHA256SUMS')))
            d.save(work/'DEV17_REPLAY.json',dict(mechanical_gate=True))
            self.assertEqual(d.read_gpu_inputs(work),[dict(image=str(pics/f'{i:03d}.png')) for i in range(100)])
            im.save(pics/'000.png')
            with self.assertRaisesRegex(ValueError,'Image mismatch'):
                d.read_gpu_inputs(work)
    def test_profile_and_lock(self):
        ref=same_cash()
        unique=replace(ref,lines=('Subtotal 11,111','Total 23,456','Cash 30,000'))
        refs=[ref]*57+[unique]*39+[Reference('missing_annotation')]*2+[Reference('competing_slots'),Reference('cross_row_conflict')]
        prior=d.Generation(output('23,456'),14,True,False,False,False)
        ids=[str(i) for i in range(100)]
        with TemporaryDirectory() as root, patch.object(d,'load_refs',return_value=(refs,ids)), contextlib.redirect_stdout(io.StringIO()):
            work=Path(root)
            manifest=d.digest(d.HERE/'SHA256SUMS')
            d.save(work/'private_images.json',dict(hashes=ids,manifest=manifest))
            d.save(work/'DEV17_REPLAY.json',dict(mechanical_gate=True))
            for method in ('M0','M1-Para'):
                folder=work/method
                folder.mkdir()
                dest=folder/'private_outputs.json'
                g=prior if method=='M0' else replace(prior,text=output('23456'))
                d.save(dest,[asdict(g)]*100)
                d.save(folder/'private_lock.json',dict(output=d.digest(dest),method=method,seed=20261206,
                     images=d.digest(work/'private_images.json'),script=manifest,decoder_seed=20261203,
                     adapter=d.expected_adapter(method),gpu='mock',driver='mock'))
            d.profile(None,work)
            report=d.read(work/'DEV17_PROFILE.json')
            self.assertEqual(report['eligible_images'],96)
            self.assertEqual(report['by_reference_digit_repetition']['unique']['readings'],78)
            self.assertEqual(report['totals']['primary_correct'],96)
            self.assertEqual(report['totals']['relaxed_correct'],192)
            for phrase in ('M1-Para','M0','23,456','mock','Subtotal'):
                self.assertNotIn(phrase,str(report))
            with self.assertRaises(FileExistsError):
                d.profile(None,work)
            dest.write_text('[]')
            with self.assertRaisesRegex(ValueError,'Output changed'):
                d.profile(None,work)

if __name__=='__main__':
    unittest.main()
