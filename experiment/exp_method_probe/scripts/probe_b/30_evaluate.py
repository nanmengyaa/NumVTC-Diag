"""Evaluate merged adapters on the immutable 430-page cohort."""
import argparse
import json
import time
from pathlib import Path
import torch
from common import ROOT, OUT, Runner, require_free, read, jsonl, write, ocr, sc, sha
from model import attach, merge

def cohort():
    groups = {
        'validation': [p for p in sc.validation() if p['index']<50],
        'permuted': [p for p in sc.training() if p['index']<50],
        'serif': [p for p in jsonl(ROOT/'ocr3/p4_results/p4_pages_serif.jsonl') if p['index']<50],
        'tables': [p for p in jsonl(ROOT/'ocr3/p4_results/p4_pages_table.jsonl') if p['index']<30],
        'scan': list(jsonl(ROOT/'exp_revision/outputs/stage2/scan_pages.jsonl')),
    }
    assert [len(p) for p in groups.values()]==[100,100,100,30,100]
    return [(group,page) for group,pages in groups.items() for page in pages]

def frozen():
    paths={
      'validation':[ROOT/'ocr2/p4_results/p4_outputs_deepseek.jsonl'],
      'permuted':[Path(read(ROOT/'ocr5/p4_results/p4_original_selection07_deepseek.json')['source']),
                  ROOT/'ocr5/p4_results/p4_outputs_deepseek_permuted.jsonl',
                  ROOT/'exp_revision/outputs/stage2/raw/permuted_ds/Base.jsonl'],
      'serif':[ROOT/'ocr3/p4_results/p4_outputs_serif.jsonl',OUT/'Base_serif/eval.jsonl'],
      'tables':[ROOT/'ocr3/p4_results/p4_outputs_tables.jsonl'],
      'scan':[ROOT/'exp_revision/outputs/stage2/raw/scan'/f'{mode}.jsonl' for mode in ('Tiny','Base')]
    }
    pages=cohort()
    wanted={(g,p['id']) for g,p in pages}
    results={}
    for group,sources in paths.items():
        for source in sources:
            for row in jsonl(source):
                if (group,row['page_id']) not in wanted or row['mode'] not in ('Tiny','Base') or row['prompt_kind']!='free':
                    continue
                key=(group,row['page_id'],row['mode'])
                assert key not in results,key
                results[key]=row
    assert len(results)==860,len(results)
    return results

def append(path,records):
    with path.open('a',encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
        f.flush()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('M0','M1','M2','Base_serif'))
    args=parser.parse_args()
    gpu=require_free(args.mode+'_eval')
    runner=Runner('deepseek')
    mode='Base' if args.mode=='Base_serif' else 'Tiny'
    pages=cohort()
    if args.mode=='Base_serif':
        pages=[(g,p) for g,p in pages if g=='serif']
        adapter_hash=None
    else:
        adapter_file=OUT/args.mode/'adapter.pt'
        state=torch.load(adapter_file,map_location='cpu',weights_only=True)
        adapters=attach(runner.model)
        for name,module in adapters.items():
            module.a.data.copy_(state[name]['a'])
            module.b.data.copy_(state[name]['b'])
        merge(runner.model,adapters)
        adapter_hash=sha(adapter_file)
    runner.model.eval()
    assert all(not hasattr(m,'scale') or not hasattr(m,'a') for m in runner.model.modules())
    folder=OUT/args.mode
    folder.mkdir(exist_ok=True)
    receipt=folder/'preflight.json'
    if not receipt.exists():
        selected=[p for _,p in pages[:5]] if args.mode=='Base_serif' else [next(p for g,p in pages if g==group) for group in ('validation','permuted','serif','tables','scan')]
        serial=[runner.run([p],mode,False,1.0,official=True)[0] for p in selected]
        batch=runner.run(selected,mode,False,1.0,replay=True)
        for name,rows in [('serial',serial),('batch',batch)]:
            dest=folder/f'{name}_preflight.jsonl'
            dest.write_text('',encoding='utf-8')
            append(dest,rows)
            for row in jsonl(dest):
                ocr.assert_saved(row,mode)
                assert row['text'].strip()==row['official_text'].strip()
        write(f'{args.mode}/preflight.json',dict(gpu=gpu,serial=5,batch=5,adapter_sha256=adapter_hash,
                     exact_token_sequences=sum([x['id'] for x in a['tokens']]==[x['id'] for x in b['tokens']] for a,b in zip(serial,batch))))
    out=folder/'eval.jsonl'
    done=set()
    if out.exists():
        ocr.recover_tail(out)
        for row in jsonl(out):
            key=(row['group'],row['page_id'])
            assert key not in done
            done.add(key)
    start=time.monotonic()
    for group in ('validation','permuted','serif','tables','scan'):
        todo=[p for g,p in pages if g==group and (g,p['id']) not in done]
        for i in range(0,len(todo),8):
            batch=runner.run(todo[i:i+8],mode,False,1.0)
            for row in batch:
                ocr.assert_saved(row,mode)
                row['group']=group
            append(out,batch)
            done.update((group,r['page_id']) for r in batch)
            print(args.mode,'eval',group,len(done),'/',len(pages),flush=True)
    assert len(done)==len(pages)
    write(f'{args.mode}/eval_complete.json',dict(pages=len(done),gpu=gpu,seconds=time.monotonic()-start,
                                               peak_GiB=torch.cuda.max_memory_allocated()/2**30))
if __name__=='__main__':
    main()
