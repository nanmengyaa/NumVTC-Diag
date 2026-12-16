"""Check independent counts, identities, budgets, and historical references."""
from collections import Counter
import importlib
import importlib.metadata
import sys
import numpy as np
from transformers import AutoTokenizer
from common import ADAPTED, DS, HISTORY, METHODS, OUT, ROOT, SLICES, adapter, cohort, jsonl, ocr, read, sha, write

def main():
    evaluator=importlib.import_module('30_evaluate')
    jobs=importlib.import_module('41_mechanism_jobs')
    metrics=read(OUT/'metrics.json')
    mechanisms=read(OUT/'mechanisms.json')
    audit=read(OUT/'reuse_audit.json')
    assert metrics['bootstrap']==mechanisms['bootstrap']==5000
    assert audit['frozen_dataset_sha256']==sha(HISTORY/'dataset.json')
    assert all(sha(adapter(method))==digest for method,digest in audit['frozen_adapter_hashes'].items())
    base=read(ROOT/'ocr2/p4_results/p4_model_reverified.json')
    assert sha(base['file'])==base['sha256']
    versions={name:importlib.metadata.version(name) for name in ('torch','transformers','numpy','rapidfuzz','scikit-learn')}
    tokenizer=AutoTokenizer.from_pretrained(DS,trust_remote_code=True,local_files_only=True)
    groups=cohort()
    counts={}
    methods=[m for m in METHODS if m!='M1-Proj' or read(OUT/'projector_audit.json')['status']=='passed']
    for group,pages in groups.items():
        group_results=metrics['groups'][group]
        assert group_results['methods']==methods
        page_ids={p['id'] for p in pages}
        counts[group]={}
        for model in methods:
            mode='Base' if model=='Base' else 'Tiny'
            iterator=evaluator.frozen_rows(group,model) if model in ('Tiny','Base') else evaluator.evaluation_rows(model,group)
            seen=set()
            failure=0
            for row in iterator:
                assert row['page_id'] not in seen
                seen.add(row['page_id'])
                ocr.assert_saved(row,mode)
                ids=[t['id'] for t in row['tokens']]
                windows=[tuple(ids[i:i+31]) for i in range(len(ids)-30)]
                repeated=len(windows)!=len(set(windows))
                overlong=len(ids)>2*row['truth_tokens']
                truncated=len(ids)==2048 and ids[-1]!=tokenizer.eos_token_id
                assert (repeated,overlong,truncated)==(row['repeat_31gram'],row['length_over2x'],row['truncated'])
                assert row['runaway']==(repeated or overlong)
                failure+=int(row['runaway'] or row['truncated'])
                if model in ADAPTED or model=='Base' and group=='serif':
                    text=ocr.decode(tokenizer,ids,True)
                    assert text==row['text']
            assert seen==page_ids
            counts[group][model]=len(seen)
            if model in ADAPTED or model=='Base' and group=='serif':
                tag='Base_serif' if model=='Base' else model
                folder=OUT/tag/group
                done=read(folder/'complete.json')
                receipt=read(folder/'preflight.json')
                assert done['pages']==done['reuse_rows']+done['new_pages']==len(seen)
                assert receipt['official_pages']==receipt['batch_pages']==5
                assert done['gpu']['uuid']==receipt['gpu']['uuid']
                assert done['adapter_sha256']==receipt['adapter_sha256']==(sha(adapter(model)) if model!='Base' else None)
                for name in ('official_preflight','batch_preflight'):
                    saved=list(jsonl(folder/(name+'.jsonl')))
                    assert len(saved)==5 and len({r['page_id'] for r in saved})==5
                    for row in saved:
                        ocr.assert_saved(row,mode)
                        assert row['text'].strip()==row['official_text'].strip()
                if done['reuse_rows']:
                    replay=read(folder/'reuse.json')
                    assert replay['checked']==replay['exact_token_pages']==replay['exact_token_record_pages']==8
                    assert replay['reason']=='identical_batch_replay'
            pooled=group_results['all_pages']['pooled'][model]
            k=pooled['counts']
            assert k['pages']==len(pages) and k['failure']==failure
            assert k['truth']==k['correct']+k['substitution']+k['deletion']
            assert np.isclose(pooled['estimates']['substitution']['value'],k['substitution']/k['truth'])
            assert pooled['estimates']['substitution']['finite_bootstrap']==5000
            assert pooled['estimates']['wer']['finite_bootstrap']==5000
        print('Verified',group,len(page_ids),'pages per model',flush=True)
    new=[k for k in ('M1-Para','M1-2ep','M1-Proj') if k in methods]
    reference=read(HISTORY/'M1/plan.json')
    paragraphs=read(OUT/'para_dataset.json')
    assert Counter(p['kind'] for p in paragraphs)=={'original':600,'random':500,'permuted':500}
    assert [p['natural_id'] for p in paragraphs]==[p['id'] for p in read(HISTORY/'dataset.json')['m0']]
    assert len({p['id'] for p in paragraphs}&set(reference['ordered_pages']))==1400
    for method in new:
        folder=OUT/method
        plan=read(folder/'plan.json')
        done=read(folder/'complete.json')
        assert sha(adapter(method))==done['adapter_sha256']
        assert plan['epochs']*1600==done['pages']==done['history'][-1]['step']
        assert all(plan[k]==reference[k] for k in ('rank','alpha','lr','seed','gradient_accumulation'))
        if method in ('M1-2ep','M1-Proj'):
            assert plan['ordered_pages'][:1600]==reference['ordered_pages']
        if method=='M1-2ep':
            assert set(plan['ordered_pages'][1600:])==set(reference['ordered_pages'])
    for group in SLICES:
        for method in ADAPTED:
            complete=read(OUT/method/group/'complete.json')
            assert complete['pages']==len(groups[group])
            if complete['reuse_rows']:
                reuse=read(OUT/method/group/'reuse.json')
                assert reuse['checked']==reuse['exact_token_pages']==reuse['exact_token_record_pages']==8
                assert reuse['reason']=='identical_batch_replay'
    assert all(sum(x.values())==len(x)*len(groups[g]) for g,x in counts.items())
    assert len(mechanisms['prior'])==300
    assert len(mechanisms['restoration'])==30
    assert len(mechanisms['frozen_prior_replay'])==60
    assert all(row['exact'] for row in mechanisms['frozen_prior_replay'])
    assert read(OUT/'lm_fp32_complete.json')['precision']=='float32'
    write('verification.json',dict(page_coverage=counts,methods=methods,total_pages_per_model=sum(map(len,groups.values())),
                                   mechanism_rows=len(mechanisms['prior']),restoration_rows=len(mechanisms['restoration']),
                                   historical_hashes_unchanged=True,historical_tertiles_and_table4_replayed=True,
                                   historical_prior_rows_exact=60,base_revision=base['revision'],base_sha256=base['sha256'],
                                   python=sys.executable,package_versions=versions))
    print('Full token/text budget, data, replays, and scoring coverage verified.',flush=True)
if __name__=='__main__':
    main()
