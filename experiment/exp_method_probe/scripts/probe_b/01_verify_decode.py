"""Compare teacher-forced logits with actual official incremental generation."""
import contextlib
import io
import torch
from common import ROOT, Runner, require_free, jsonl, write, ocr
from model import prepare
require_free('B0_decode')
r=Runner('deepseek')
m=r.model
pages=list(jsonl(ROOT/'ocr2/p4_results/p4_pages.jsonl'))[:2]
records=[]
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),contextlib.redirect_stdout(io.StringIO()):
    for page in pages:
        for mode in ('Tiny','Base'):
            captured={}
            def capture(ids,**kwargs):
                kwargs.update(max_new_tokens=8,do_sample=False,num_beams=1,no_repeat_ngram_size=0,
                              repetition_penalty=1.0,output_scores=True,return_dict_in_generate=True)
                kwargs.pop('temperature',None)
                result=r.generate(ids,**kwargs)
                captured.update(ids=ids,result=result)
                return result.sequences
            with ocr.patch_generate(m,capture):
                official=m.infer(r.tokenizer,image_file=page['image'],**r.infer_options(mode))
            prompt, data=prepare(r,page,mode)
            assert torch.equal(prompt,captured['ids'])
            seq=captured['result'].sequences
            length=seq.shape[1]-prompt.shape[1]
            data['images_seq_mask']=torch.cat([data['images_seq_mask'],torch.zeros((1,length),dtype=torch.bool,device=seq.device)],1)
            direct=m(input_ids=seq,use_cache=False,**data).logits[0,prompt.shape[1]-1:-1]
            incremental=torch.stack(captured['result'].scores)[:,0].float()
            difference=(direct-incremental).abs()
            records.append(dict(page=page['id'],mode=mode,steps=length,max_abs=float(difference.max()),
                                mean_abs=float(difference.mean()),argmax_agreement=int((direct.argmax(-1)==incremental.argmax(-1)).sum()),
                                official_exact=ocr.decode(r.tokenizer,seq[0,prompt.shape[1]:].tolist(),True).strip()==official.strip()))
            print(records[-1],flush=True,file=__import__("sys").__stdout__)
            assert difference.mean()<0.25 and difference.max()<1.5
            assert records[-1]['official_exact']
write('B0_incremental.json',records)
print('B0 incremental verification complete',records,flush=True)
