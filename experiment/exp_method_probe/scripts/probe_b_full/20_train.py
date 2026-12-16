"""Resume or train the three matched Tiny-budget LoRA ablations."""
import argparse
import contextlib
import io
import random
import time
import torch
from common import HISTORY, OUT, Runner, SEED, adapter, attach, batch, read, require_free, sha, training_mode, write
from projector import unlock

def measure(runner, pages):
    runner.model.eval()
    values=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),contextlib.redirect_stdout(io.StringIO()):
        for page in pages:
            ids,labels,kw,_,_=batch(runner,page,'Tiny')
            loss=runner.model(input_ids=ids,labels=labels,use_cache=False,**kw).loss
            values.append(float(loss))
    return sum(values)/len(values)

def loss_for(runner,page):
    with torch.autocast('cuda',dtype=torch.bfloat16),contextlib.redirect_stdout(io.StringIO()):
        ids,labels,kw,pos,prefix=batch(runner,page,'Tiny')
        assert ids[0,prefix:].tolist()==page['target_ids']
        assert (pos-prefix+1).tolist()==page['digit_token_indices']
        return runner.model(input_ids=ids,labels=labels,use_cache=False,**kw).loss

def audit(runner, rows, adapters):
    model=runner.model
    page=rows[0]
    model.eval()
    original=measure(runner,[page])
    unlock(model)
    patched=measure(runner,[page])
    assert original==patched,(original,patched)
    training_mode(model)
    cache={}
    def capture(module, inputs, output):
        cache['x']=inputs[0].detach().float()
        def retain(gradient):
            cache['g']=gradient.detach().float()
        output.register_hook(retain)
    linear=next(m for m in model.model.projector.modules() if isinstance(m,torch.nn.Linear))
    hook=linear.register_forward_hook(capture)
    loss=loss_for(runner,page)
    hook.remove()
    loss.backward()
    projectors=list(model.model.projector.parameters())
    gradients=[p.grad for p in projectors]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert all(p.grad is None for main in (model.model.sam_model,model.model.vision_model) for p in main.parameters())
    adapter_grad=sum(float(m.b.grad.float().norm()) for m in adapters.values())
    assert adapter_grad>0 and sum(float(g.norm()) for g in gradients)>0
    x,g=cache['x'],cache['g']
    expected=g.flatten(0,-2).T @ x.flatten(0,-2)
    direction=expected/expected.norm()
    eps=0.03
    with torch.no_grad():
        a=torch.nn.functional.linear(x,linear.weight+eps*direction,linear.bias)
        b=torch.nn.functional.linear(x,linear.weight-eps*direction,linear.bias)
        numeric=float((((a-b)/(2*eps))*g).sum())
    analytical=float((linear.weight.grad*direction).sum())
    rel=abs(analytical-numeric)/abs(numeric)
    assert rel<0.05,(analytical,numeric)
    info=dict(status='passed',loss=float(loss),original_eval_loss=original,patch_eval_loss=patched,
              projector_gradient_norms=[float(g.norm()) for g in gradients],sum_lora_b_gradient_norm=adapter_grad,
              projector_parameters=sum(p.numel() for p in projectors),directional_gradient=analytical,
              fp32_centered_difference=numeric,relative_difference=rel,epsilon=eps,
              original_forward='outer visual fusion in no_grad',patched_forward='instance-only, grad in train mode')
    write('projector_audit.json',info)
    print(info,flush=True)
    model.zero_grad(set_to_none=True)

def atomic_save(data, path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('M1-Para','M1-2ep','M1-Proj'))
    args=parser.parse_args()
    mode=args.mode
    gpu=require_free(mode+'_train')
    dir=OUT/mode
    dir.mkdir(exist_ok=True)
    ds=read(HISTORY/'dataset.json')
    heldout=read(HISTORY/'heldout.json')
    rows=read(OUT/'para_dataset.json') if mode=='M1-Para' else ds['cf']
    assert len(rows)==1600
    torch.manual_seed(SEED)
    runner=Runner('deepseek')
    torch.manual_seed(SEED)
    model=runner.model
    adapters=attach(model)
    proj_initial={}
    if mode=='M1-Proj':
        proj_initial={k:v.detach().float().clone() for k,v in model.model.projector.named_parameters()}
        try:
            audit(runner,rows,adapters)
        except (RuntimeError,AssertionError) as exc:
            write('projector_audit.json',dict(status='failed',error=repr(exc)))
            raise
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.01)
    first=list(rows)
    random.Random(SEED).shuffle(first)
    if mode=='M1-2ep':
        assert [p['id'] for p in first]==read(HISTORY/'M1/plan.json')['ordered_pages']
        second=list(rows)
        random.Random(SEED+1).shuffle(second)
        rows=first+second
    else:
        rows=first
    ckpt=dir/'resume.pt'
    initialized='seed'
    state=None
    if ckpt.is_file():
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        initialized='local_checkpoint'
    elif mode=='M1-2ep' and (HISTORY/'M1/resume.pt').is_file():
        state=torch.load(HISTORY/'M1/resume.pt',map_location='cpu',weights_only=True)
        frozen=torch.load(adapter('M1'),map_location='cpu',weights_only=True)
        assert state['step']==1600 and all(torch.equal(pair[key],frozen[name][key])
                                          for name,pair in state['adapter'].items() for key in ('a','b'))
        initialized='frozen_M1_epoch1_optimizer_and_adapter'
    if state is not None:
        for name,module in adapters.items():
            module.a.data.copy_(state['adapter'][name]['a'])
            module.b.data.copy_(state['adapter'][name]['b'])
        for name,param in model.model.projector.named_parameters():
            if name in proj_initial:
                param.data.copy_(proj_initial[name]+state['projector_delta'][name].to(param.device))
        optimizer.load_state_dict(state['optimizer'])
    start_step=state['step'] if state else 0
    history=list(state['history']) if state else [dict(step=0,validation_loss=measure(runner,heldout))]
    plan=dict(model=mode,gpu=gpu,epochs=len(rows)//1600,rank=16,alpha=32,lr=1e-4,gradient_accumulation=4,
              seed=SEED,ordered_pages=[p['id'] for p in rows],start_step=start_step,initialized=initialized,
              projector_trainable=bool(proj_initial), trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
              dataset_sha256=sha(OUT/'para_dataset.json' if mode=='M1-Para' else HISTORY/'dataset.json'))
    write(f'{mode}/plan.json',plan)
    training_mode(model)
    elapsed_start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    losses=[]
    def weights():
        a={name:dict(a=module.a.detach().cpu(),b=module.b.detach().cpu()) for name,module in adapters.items()}
        delta={name:(p.detach()-proj_initial[name]).cpu() for name,p in model.model.projector.named_parameters()
               if name in proj_initial}
        return dict(adapter=a,projector_delta=delta)
    for i,page in enumerate(rows[start_step:],start_step+1):
        loss=loss_for(runner,page)
        assert torch.isfinite(loss)
        (loss/4).backward()
        losses.append(float(loss.detach()))
        if i%4==0:
            torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if i%100==0:
            record=dict(step=i,seconds=time.monotonic()-elapsed_start,ce=sum(losses)/len(losses),
                        peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            losses.clear()
            if i%400==0:
                record['validation_loss']=measure(runner,heldout)
                training_mode(model)
            history.append(record)
            atomic_save(dict(**weights(),optimizer=optimizer.state_dict(),step=i,history=history),ckpt)
            write(f'{mode}/history.json',history)
            print(mode,record,flush=True)
    path=adapter(mode)
    atomic_save(weights(),path)
    hashed=sha(path)
    assert sha(path)==hashed
    write(f'{mode}/complete.json',dict(pages=len(rows),start_step=start_step,seconds=time.monotonic()-elapsed_start,
                                      peak_GiB=torch.cuda.max_memory_allocated()/2**30,adapter_sha256=hashed,history=history))
    if ckpt.is_file():
        ckpt.unlink()
    if mode=='M1-Para':
        generated=OUT/'para_training'
        for page in rows:
            p=__import__('pathlib').Path(page['image'])
            if p.parent==generated and p.suffix=='.png':
                p.unlink(missing_ok=True)
    print(mode,'training complete',hashed,flush=True)

if __name__=='__main__':
    main()
