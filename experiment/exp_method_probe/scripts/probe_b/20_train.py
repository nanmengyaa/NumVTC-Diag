"""Train one matched epoch, with optional offline Base numeric KL."""
import argparse
import contextlib
import io
import math
import random
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from common import OUT, SEED, Runner, require_free, read, write, sha
from model import attach, batch, training_mode

def cache_teacher(runner, pages):
    dest=OUT/'teacher'
    dest.mkdir(exist_ok=True)
    runner.model.eval()
    start=time.monotonic()
    samples=0
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,page in enumerate(pages):
            path=dest/f"{page['id']}.pt"
            if path.exists():
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                ids, labels, kw, pos, prefix=batch(runner,page,'Base')
                assert ids[0,prefix:].tolist()==page['target_ids']
                assert (pos-prefix+1).tolist()==page['digit_token_indices']
                out=runner.model(input_ids=ids,use_cache=False,**kw)
            logits=out.logits[0,pos].float()
            log_probs=logits.log_softmax(-1)
            # Exact KL over 64 highest-probability classes and the aggregate tail.
            vals,inds=log_probs.topk(64,dim=-1)
            tail=(1-vals.exp().sum(-1)).clamp_min(0)
            tmp=path.with_suffix('.tmp')
            torch.save(dict(indices=inds.cpu().to(torch.int32),logp=vals.cpu(),tail=tail.cpu(),
                            text_sha256=page['text_sha256'], positions=(pos-prefix+1).cpu()),tmp)
            tmp.replace(path)
            del out,logits,log_probs
            samples+=1
            if (i+1)%100==0:
                print('teacher',i+1,'/',len(pages),'elapsed',time.monotonic()-start,flush=True)
    write('teacher_complete.json',dict(pages=len(pages),new_pages=samples,seconds=time.monotonic()-start,topk=64,
                                      peak_GiB=torch.cuda.max_memory_allocated()/2**30))

def distill(logits,pos,teacher,page):
    assert teacher['text_sha256']==page['text_sha256']
    assert len(pos)==len(teacher['positions']) and teacher['positions'].tolist()==page['digit_token_indices']
    lp=logits[0,pos].float().log_softmax(-1)
    idx=teacher['indices'].to(lp.device,dtype=torch.long)
    t=teacher['logp'].to(lp.device)
    p=t.exp()
    student=lp.gather(-1,idx)
    tail=teacher['tail'].to(lp.device)
    s_tail=(1-student.exp().sum(-1)).clamp_min(1e-8)
    return ((p*(t-student)).sum(-1)+tail*(tail.clamp_min(1e-8).log()-s_tail.log())).mean()

def validation(runner, heldout):
    runner.model.eval()
    results=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),contextlib.redirect_stdout(io.StringIO()):
        for page in heldout:
            ids,labels,kw,pos,_=batch(runner,page,'Tiny')
            out=runner.model(input_ids=ids,labels=labels,use_cache=False,**kw)
            results.append(float(out.loss))
    return sum(results)/len(results)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('M0','M1','M2','teacher'))
    args=parser.parse_args()
    gpu=require_free(args.mode)
    dataset=read(OUT/'dataset.json')
    assert read(OUT/'data_audit.json')['zero_document_row_overlap']
    audit=read(OUT/'independent_audit.json')
    assert not audit['hits'] and audit['source_rows_overlap']==0 and audit['seeds_disjoint']
    assert audit['dataset_sha256']==sha(OUT/'dataset.json')
    torch.manual_seed(SEED)
    runner=Runner('deepseek')
    if args.mode=='teacher':
        cache_teacher(runner,dataset['cf'])
        return
    model=runner.model
    torch.manual_seed(SEED)
    adapters=attach(model)
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=1e-4,weight_decay=0.01)
    pages=list(dataset['m0' if args.mode=='M0' else 'cf'])
    random.Random(SEED).shuffle(pages)
    heldout=read(OUT/'heldout.json')
    assert len(heldout)==40
    if args.mode=='M2':
        assert read(OUT/'teacher_complete.json')['pages']==len(pages)
    directory=OUT/args.mode
    directory.mkdir(exist_ok=True)
    # Full fixed epoch with 4-page gradient accumulation. Periodic adapter-only
    # checkpoints permit exact continuation after an interrupted optimizer step.
    ckpt=directory/'resume.pt'
    state=None
    start_index=0
    if ckpt.exists():
        state=torch.load(ckpt,map_location='cpu',weights_only=True)
        for name,module in adapters.items():
            module.a.data.copy_(state['adapter'][name]['a'])
            module.b.data.copy_(state['adapter'][name]['b'])
        optimizer.load_state_dict(state['optimizer'])
        start_index=state['step']
    plan=dict(model=args.mode,gpu=gpu,epochs=1,rank=16,alpha=32,lr=1e-4,gradient_accumulation=4,
              kl_weight=1.0 if args.mode=='M2' else 0.0,teacher_topk=64,seed=SEED,ordered_pages=[p['id'] for p in pages],
              trainable_parameters=sum(p.numel() for p in trainable),dataset_sha256=sha(OUT/'dataset.json'))
    write(f'{args.mode}/plan.json',plan)
    def save(step,history):
        weights={name:dict(a=module.a.detach().cpu(),b=module.b.detach().cpu()) for name,module in adapters.items()}
        tmp=ckpt.with_suffix('.tmp')
        torch.save(dict(adapter=weights,optimizer=optimizer.state_dict(),step=step,history=history),tmp)
        tmp.replace(ckpt)
        return weights
    history=state['history'] if state else []
    if not state:
        history.append(dict(step=0,validation_loss=validation(runner,heldout)))
    training_mode(model)
    start=time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    losses=[]
    for i,page in enumerate(pages[start_index:],start_index):
        with torch.autocast('cuda',dtype=torch.bfloat16),contextlib.redirect_stdout(io.StringIO()):
            ids,labels,kw,pos,prefix=batch(runner,page,'Tiny')
            assert page['target_ids']==ids[0,prefix:].tolist()
            assert page['digit_token_indices']==(pos-prefix+1).tolist()
            result=model(input_ids=ids,labels=labels,use_cache=False,**kw)
            ce=result.loss
            kl=torch.zeros((),device=ce.device)
            if args.mode=='M2':
                path=OUT/'teacher'/f"{page['id']}.pt"
                teacher=torch.load(path,weights_only=True)
                kl=distill(result.logits,pos,teacher,page)
            loss=ce+kl
        assert torch.isfinite(loss)
        (loss/4).backward()
        losses.append((float(ce.detach()),float(kl.detach())))
        del result,ce,kl,loss
        if (i+1)%4==0:
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (i+1)%100==0:
            info=dict(step=i+1,ce=sum(x[0] for x in losses)/len(losses),kl=sum(x[1] for x in losses)/len(losses),
                      seconds=time.monotonic()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            losses.clear()
            if (i+1)%400==0:
                info['validation_loss']=validation(runner,heldout)
                training_mode(model)
            history.append(info)
            save(i+1,history)
            write(f'{args.mode}/history.json',history)
            print(args.mode,info,flush=True)
    weights=save(len(pages),history)
    torch.save(weights,directory/'adapter.pt')
    write(f'{args.mode}/complete.json',dict(pages=len(pages),seconds=time.monotonic()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                                           adapter_sha256=sha(directory/'adapter.pt'),history=history))
    print(args.mode,'complete',flush=True)
if __name__=='__main__':
    main()
