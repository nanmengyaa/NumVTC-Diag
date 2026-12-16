"""Offline unit tests using invented strings, no corpus, model, weights or OCR."""
if not __debug__: raise RuntimeError("Enable assertions")
from pathlib import Path
import ast, importlib, itertools, random, shutil, sys, tempfile
import matplotlib
from PIL import ImageFont, Image, ImageDraw
base=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as tmp:
    # The legacy helpers create empty log folders at import. Work on a temporary copy.
    tree=Path(tmp)/'experiment'
    shutil.copytree(base/'experiment',tree)
    sys.path.insert(0,str(tree/'exp_revision/scripts/stage9_posthoc'))
    score=importlib.import_module('05_score_sroie')
    edit=score.edit
    # Avoid loading the tokenizer and model dependencies of the full page generator.
    src=ast.parse((tree/'ocr5/p4_prepare07.py').read_text())
    funcs=[n for n in src.body if isinstance(n,ast.FunctionDef) and n.name in ('permute_number','render')]
    assert len(funcs)==2
    exec(compile(ast.Module(body=funcs,type_ignores=[]),'renderer','exec'))
    font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'),20)
    number,ok=permute_number('231',random.Random(20261102))
    assert ok and number!='231' and sorted(number)==list('123')
    text=f'Our sample has {number} beads in 45 boxes.'
    original='Our sample has 231 beads in 45 boxes.'
    a,img=render(original,font,None)
    b,new=render(text,font,None)
    assert len(a)==len(b)==1 and img.size==new.size==(1280,1280) and img.tobytes()!=new.tobytes()
    import render_pages
    original_image,u=render_pages.render(render_pages.wrap(original))
    changed_image,v=render_pages.render(render_pages.wrap(text))
    assert [n['bbox'] for n in u]==[n['bbox'] for n in v] and len(v)==2
    assert original_image.tobytes()==img.tobytes() and changed_image.tobytes()==new.tobytes()
    print('PASS synthetic paired page, digit permutation and 1280 x 1280 rendering')
    # A scripted OCR error and one additional number. No generation is called.
    fixture=original+' 88'
    left,right,matched,extra=edit.align.numeric_alignment(text,fixture)
    assert matched=={0:0,1:1} and extra==[2]
    assert sum(left[i].group()==right[j].group() for i,j in matched.items())==1
    e=edit.sequence_edits(text,fixture)
    assert (e['truth_numbers'],e['substitutions'],e['deletions'],e['insertions'],e['edit_errors'])==(2,1,0,1,2)
    print('PASS alignment 1/2 correct, full-page edits 2/2 including one insertion')
    ref=['Example fee 8.50','Grand Total 9.50']
    loc=score.locate([dict(text=s) for s in ref],'9.50','total')
    assert loc['status']=='mapped'
    for out,want in [(ref,'correct'),(['Example fee 9.50','Grand Total 8.50'],'value_mismatch'),
                     ([ref[0],'Grand Total 9.50 9.50'],'ambiguous_or_missing_output_slot')]:
        result=score.score_field(ref,out,score.align_rows(ref,out),'total',loc)
        assert result['reason']==want
    print('PASS fictional amount, wrong row and extra slot controls')
