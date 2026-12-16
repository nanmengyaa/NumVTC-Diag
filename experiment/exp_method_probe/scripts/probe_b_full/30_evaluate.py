"""Evaluate complete frozen cohorts with the historical batch-8 greedy runner."""
import argparse
import json
from pathlib import Path
import time
import torch
from common import ADAPTED, HISTORY, OUT, ROOT, Runner, SLICES, adapter, attach, cohort, jsonl, merge, ocr, read, require_free, sha, write
from common import require_disk

def group_records(path, group):
    return [r for r in jsonl(path) if r['group']==group]

def evaluation_rows(model, group):
    folder=OUT/model/group
    receipt=read(folder/'complete.json')
    if receipt['reuse_rows']:
        source=Path(receipt['reuse_source'])
        yield from group_records(source,group)
    formal=folder/'eval.jsonl'
    if formal.exists():
        yield from jsonl(formal)

def frozen_rows(group, mode):
    p4=lambda i:ROOT/f'ocr{i}/p4_results'
    paths={
        'validation':[p4(2)/'p4_outputs_deepseek.jsonl'],
        'permuted':[Path(read(p4(5)/'p4_original_selection07_deepseek.json')['source']),
                    p4(5)/'p4_outputs_deepseek_permuted.jsonl',
                    ROOT/'exp_revision/outputs/stage2/raw/permuted_ds/Base.jsonl'],
        'serif':[p4(3)/'p4_outputs_serif.jsonl'],
        'tables':[p4(3)/'p4_outputs_tables.jsonl'],
        'scan':[ROOT/'exp_revision/outputs/stage2/raw/scan'/f'{mode}.jsonl'],
    }
    if group=='serif' and mode=='Base':
        yield from evaluation_rows('Base_serif',group)
    else:
        wanted={p['id'] for p in cohort()[group]}
        for source in paths[group]:
            for row in jsonl(source):
                if row['mode']==mode and row['prompt_kind']=='free' and row['page_id'] in wanted:
                    yield row

def append(path, records, group):
    with path.open('a',encoding='utf-8') as stream:
        for row in records:
            row['group']=group
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush()

def optional_reuse(runner, model, group, pages, mode, gpu):
    source=HISTORY/model/'eval.jsonl'
    if model not in ('M0','M1','M2','Base_serif'):
        return [],dict(reason='new_adapter')
    old=group_records(source,group)
    recorded=read(HISTORY/model/'eval_complete.json')['gpu']
    if recorded['uuid']!=gpu['uuid']:
        return [],dict(reason='different_physical_device',historical=recorded['index'],current=gpu['index'])
    mapping={p['id']:p for p in pages}
    batch=[mapping[r['page_id']] for r in old[:8]]
    actual=runner.run(batch,mode,False,1.0,replay=True)
    match_ids=[a['page_id'] for a,b in zip(actual,old)
               if a['text']==b['text'] and [t['id'] for t in a['tokens']]==[t['id'] for t in b['tokens']]]
    exact_records=sum(a['page_id']==b['page_id'] and a['tokens']==b['tokens'] for a,b in zip(actual,old))
    max_p_diff=max((abs(a['tokens'][i]['probability']-old[j]['tokens'][i]['probability'])
                    for j,a in enumerate(actual) if a['page_id'] in match_ids
                    for i in range(len(a['tokens']))),default=0)
    info=dict(checked=len(batch),exact_token_pages=len(match_ids),exact_token_record_pages=exact_records,
              max_matching_probability_diff=max_p_diff,
              source=str(source),historical=recorded['index'],current=gpu['index'])
    append(OUT/model/group/'reuse_check.jsonl',actual,group)
    if len(match_ids)!=len(batch):
        return [],dict(info,reason='token_mismatch')
    if exact_records!=len(batch):
        return [],dict(info,reason='token_record_mismatch')
    return old,dict(info,reason='identical_batch_replay')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=(*ADAPTED,'Base_serif'))
    args=parser.parse_args()
    model=args.model
    all_groups=cohort()
    slices=('serif',) if model=='Base_serif' else SLICES
    total_pages=sum(len(all_groups[g]) for g in slices)
    if all((OUT/model/group/'complete.json').exists() for group in slices):
        write(f'{model}/eval_complete.json',dict(slices=list(slices),pages=total_pages))
        return
    gpu=require_free(model+'_eval')
    require_disk()
    mode='Base' if model=='Base_serif' else 'Tiny'
    runner=Runner('deepseek')
    hash=None
    if model in ADAPTED:
        path=adapter(model)
        hash=sha(path)
        weights=torch.load(path,map_location='cpu',weights_only=True)
        modules=attach(runner.model)
        lora=weights.get('adapter',weights)
        assert len(modules)==48 and modules.keys()==lora.keys()
        for name,module in modules.items():
            module.a.data.copy_(lora[name]['a'])
            module.b.data.copy_(lora[name]['b'])
        for name,delta in weights.get('projector_delta',{}).items():
            param=runner.model.model.projector.get_parameter(name)
            param.data.copy_((param.data.float()+delta.to(param.device)).to(param.dtype))
        merge(runner.model,modules)
        assert all(runner.model.get_submodule(name) is module.base for name,module in modules.items())
    runner.model.eval()
    for group in slices:
        folder=OUT/model/group
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            continue
        pages=all_groups[group]
        preflight=folder/'preflight.json'
        if preflight.exists():
            receipt=read(preflight)
            assert receipt['adapter_sha256']==hash and receipt['gpu']['uuid']==gpu['uuid']
        else:
            if model in ('M0','M1','M2','Base_serif'):
                historical=group_records(HISTORY/model/'eval.jsonl',group)
                ids={row['page_id'] for row in historical}
                pick=[p for p in pages if p['id'] not in ids] or pages
            else:
                pick=pages
            serial=[runner.run([p],mode,False,1.0,official=True)[0] for p in pick[:5]]
            replay=runner.run(pick[:5],mode,False,1.0,replay=True)
            for label,rows in [('official_preflight',serial),('batch_preflight',replay)]:
                path=folder/(label+'.jsonl')
                path.write_text('',encoding='utf-8')
                append(path,rows,group)
                for row in jsonl(path):
                    ocr.assert_saved(row,mode)
                    assert row['text'].strip()==row['official_text'].strip()
            receipt=dict(adapter_sha256=hash,gpu=gpu,official_pages=5,batch_pages=5,
                         official_batch_exact_ids=sum([t['id'] for t in a['tokens']]==[t['id'] for t in b['tokens']]
                                                      for a,b in zip(serial,replay)))
            write(f'{model}/{group}/preflight.json',receipt)
            print('preflight passed',model,group,receipt,flush=True)
        reuse_path=folder/'reuse.json'
        if reuse_path.exists():
            reuse=read(reuse_path)
            old=group_records(Path(reuse['source']),group) if reuse['reason']=='identical_batch_replay' else []
        else:
            old,reuse=optional_reuse(runner,model,group,pages,mode,gpu)
            write(f'{model}/{group}/reuse.json',reuse)
        path=folder/'eval.jsonl'
        done={r['page_id'] for r in old}
        todo=[p for p in pages if p['id'] not in done]
        existing=[]
        if path.exists():
            ocr.recover_tail(path)
            for position,r in enumerate(jsonl(path)):
                assert r['page_id'] not in done
                assert r['page_id']==todo[position]['id']
                done.add(r['page_id'])
                if position%8==0:
                    existing.clear()
                existing.append(r)
                if len(existing)==8:
                    existing.clear()
        start=time.monotonic()
        completed=len(done)-len(old)
        print(model,group,'reuse',len(old),'remaining',len(todo)-completed,flush=True)
        first_batch=completed-completed%8 if completed<len(todo) else len(todo)
        for i in range(first_batch,len(todo),8):
            require_disk()
            rows=runner.run(todo[i:i+8],mode,False,1.0)
            for row in rows:
                ocr.assert_saved(row,mode)
            for a,b in zip(existing,rows):
                assert a['page_id']==b['page_id'] and [t['id'] for t in a['tokens']]==[t['id'] for t in b['tokens']]
            append(path,rows[len(existing):],group)
            existing.clear()
            done.update(r['page_id'] for r in rows)
            print(model,group,len(done),'/',len(pages),flush=True)
        assert done=={p['id'] for p in pages}
        write(f'{model}/{group}/complete.json',
              dict(pages=len(done),reuse_rows=len(old),reuse_source=reuse.get('source'),gpu=gpu,
                   new_pages=len(todo),seconds=time.monotonic()-start,adapter_sha256=hash,
                   visual_positions=273 if mode=='Base' else 73,
                   peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    write(f'{model}/eval_complete.json',dict(slices=list(slices),pages=total_pages))

if __name__=='__main__':
    main()
