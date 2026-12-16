"""Score missing jobs on the frozen text-only FP32 model."""
from collections import defaultdict
import importlib
import json
import time
from common import OUT, jsonl, ocr, require_free, write
from stage1_bridge import load

def main():
    assay=importlib.import_module('41_mechanism_jobs')
    records=OUT/'lm_scores_fp32.jsonl'
    if records.exists():
        ocr.recover_tail(records)
    existing=assay.cache()
    pending=defaultdict(list)
    for row in jsonl(OUT/'lm_jobs.jsonl'):
        if row['id'] not in existing:
            pending[row['group']].append(row)
    gpu=require_free('text_fp32')
    _,jobs,scorer,_=load()
    decoder=scorer.TextDecoder('deepseek','cuda','float32',4)
    torch=decoder.torch
    start=time.monotonic()
    count=0
    with torch.inference_mode():
        scorer.validate(decoder)
        with records.open('a',encoding='utf-8') as stream:
            for i,(group,rows) in enumerate(sorted(pending.items(),key=lambda kv:(kv[0] not in jobs.NEUTRAL,kv[0])),1):
                chunk=96 if group in jobs.NEUTRAL else len(rows)
                for k in range(0,len(rows),chunk):
                    results=scorer.score_group(decoder,rows[k:k+chunk],batch=12)
                    for result in results:
                        stream.write(json.dumps(dict(result,dtype='float32',device='cuda'),allow_nan=False)+'\n')
                    count+=len(results)
                stream.flush()
                if i%10==0 or i in (1,len(pending)):
                    print('FP32 groups',i,'/',len(pending),'new candidates',count,flush=True)
    write('lm_fp32_complete.json',dict(new_scores=count,seconds=time.monotonic()-start,gpu=gpu,
                                      peak_GiB=torch.cuda.max_memory_allocated()/2**30,precision='float32'))

if __name__=='__main__':
    main()
