"""Check official prompt alignment and measure real training/teacher throughput."""
import contextlib
import io
import time
import torch
from common import OUT, ROOT, require_free, Runner, write, jsonl, ocr
from model import prepare, batch, attach, training_mode
gpu = require_free('B0')
r = Runner('deepseek')
m = r.model
inventory = []
for name, module in m.named_modules():
    if isinstance(module, torch.nn.Linear) or name in ('model.sam_model','model.vision_model','model.projector','model.layers','model','lm_head'):
        params = list(module.parameters())
        inventory.append(dict(name=name, type=type(module).__name__, parameters=sum(p.numel() for p in params), dtypes=sorted({str(p.dtype) for p in params})))
write('module_inventory.json', inventory)
pages = list(jsonl(ROOT/'ocr2/p4_results/p4_pages.jsonl'))[:2]
checks=[]
with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16), contextlib.redirect_stdout(io.StringIO()):
    for page in pages:
        for mode in ('Tiny','Base'):
            prompt, kw = prepare(r,page,mode)
            captured={}
            def generate(ids, **inputs):
                captured['ids']=ids
                captured['kwargs']={k:inputs[k] for k in ('images','images_seq_mask','images_spatial_crop')}
                output=m(input_ids=ids, use_cache=False, **captured['kwargs'])
                captured['logits']=output.logits[:,-1].clone()
                return torch.cat([ids,output.logits[:,-1].argmax(-1)[:,None]],1)
            with ocr.patch_generate(m,generate):
                m.infer(r.tokenizer, image_file=page['image'], **r.infer_options(mode))
            assert torch.equal(prompt,captured['ids'])
            direct=m(input_ids=prompt,use_cache=False,**kw).logits[:,-1]
            assert torch.equal(direct,captured['logits'])
            full, labels, kw, pos, n = batch(r,page,mode)
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            result=m(input_ids=full, labels=labels, use_cache=False, **kw)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            diff=(direct-result.logits[:,n-1]).abs()
            checks.append(dict(page=page['id'],mode=mode,first_step_exact=True,teacher_forced_prefix_max_abs=float(diff.max()),prefix_mean_abs=float(diff.mean()),first_argmax_same=bool(torch.equal(direct.argmax(-1),result.logits[:,n-1].argmax(-1))),loss=float(result.loss),seconds=elapsed,peak_GiB=torch.cuda.max_memory_allocated()/2**30))
            assert diff.max()<0.5 and torch.isfinite(result.loss)
            del result
write('B0_forward.json',checks)
adapters=attach(m)
training_mode(m)
optimizer=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4)
training=[]
for page in pages:
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with torch.autocast('cuda',dtype=torch.bfloat16), contextlib.redirect_stdout(io.StringIO()):
        full,labels,kw,pos,n=batch(r,page,'Tiny')
        result=m(input_ids=full,labels=labels,use_cache=False,**kw)
        loss=result.loss
    assert torch.isfinite(loss)
    loss.backward()
    gradients=[p.grad for p in m.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().max()>0 for g in gradients)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    training.append(dict(page=page['id'],seconds=time.monotonic()-start,loss=float(loss.detach()),peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
    del result,loss
write('B0_train.json',dict(gpu=gpu, total_parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),adapter_names=list(adapters),training=training,aux_loss_alpha=m.config.aux_loss_alpha))
print('B0 complete',training,flush=True)
