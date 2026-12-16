"""Independently verify metric denominators, gates, and generated record coverage."""
from collections import Counter
import importlib
from math import isclose

import numpy as np
from sklearn.metrics import roc_auc_score
from common import OUT, SEED, DS, jsonl, read, sha
from transformers import AutoTokenizer

ev = importlib.import_module('30_evaluate')
methods = ('Tiny','Base','M0','M1','M2')
pages = read(OUT/'page_metrics.json')
metrics = read(OUT/'metrics.json')
assert metrics['bootstrap']==5000
assert set(metrics['methods'])==set(methods)
assert len(pages)==430
assert {(row['group'],row['id']) for row in pages}=={(g,p['id']) for g,p in ev.cohort()}
plans = {mode:read(OUT/mode/'plan.json') for mode in ('M0','M1','M2')}
dataset = read(OUT/'dataset.json')
dataset_hash=sha(OUT/'dataset.json')
tokenizer=AutoTokenizer.from_pretrained(DS,trust_remote_code=True,local_files_only=True)
for key in ('epochs','rank','alpha','lr','gradient_accumulation','seed','trainable_parameters'):
    assert len({plan[key] for plan in plans.values()})==1
assert [plans[mode]['kl_weight'] for mode in plans]==[0.0,0.0,1.0]
assert plans['M1']['ordered_pages']==plans['M2']['ordered_pages']
assert Counter(row['kind'] for row in dataset['cf'])=={'original':500,'random':500,'permuted':400,'table':200}
assert Counter(row['kind'] for row in dataset['m0'])=={'original':500,'m0_random':500,'m0_permuted':400,'m0':200}
for row in dataset['m0']:
    if row['kind'] in ('m0_random','m0_permuted'):
        counterpart=next(p for p in dataset['cf'] if p['index']==row['index'] and p['kind']==row['kind'][3:])
        assert row['source_rows']==counterpart['source_rows']
        assert row['text_sha256']!=counterpart['text_sha256']
for mode in ('M0','M1','M2','Base_serif'):
    expected = {(g,p['id']) for g,p in ev.cohort() if mode!='Base_serif' or g=='serif'}
    seen = set()
    folder = OUT/mode
    visual_mode='Base' if mode=='Base_serif' else 'Tiny'
    gpu=str(read(folder/'eval_complete.json')['gpu']['index'])
    for row in jsonl(folder/'eval.jsonl'):
        key = row['group'],row['page_id']
        assert key not in seen
        seen.add(key)
        ev.ocr.assert_saved(row,visual_mode)
        assert ev.ocr.decode(tokenizer,[t['id'] for t in row['tokens']],True)==row['text']
        assert row['gpu']==gpu
    assert seen==expected
    receipt = read(folder/'preflight.json')
    assert receipt['serial']==receipt['batch']==5
    sequences={}
    for check in ('serial','batch'):
        records=list(jsonl(folder/f'{check}_preflight.jsonl'))
        assert len(records)==5
        sequences[check]={}
        for row in records:
            ev.ocr.assert_saved(row,visual_mode)
            tokens=[t['id'] for t in row['tokens']]
            sequences[check][row['page_id']]=tokens
            text=ev.ocr.decode(tokenizer,tokens,True)
            assert text==row['text'] and text.strip()==row['official_text'].strip()
    assert sequences['serial'].keys()==sequences['batch'].keys()
    assert sum(sequences['serial'][page]==sequences['batch'][page] for page in sequences['serial'])==receipt['exact_token_sequences']
    if mode!='Base_serif':
        assert sha(folder/'adapter.pt')==receipt['adapter_sha256']
        training = read(folder/'complete.json')
        plan = plans[mode]
        assert training['pages']==1600
        assert set(plan['ordered_pages'])=={row['id'] for row in dataset['m0' if mode=='M0' else 'cf']}
        assert training['history'][-1]['step']==1600
        assert training['adapter_sha256']==receipt['adapter_sha256']
        assert plan['dataset_sha256']==dataset_hash
        assert plan['gpu']['index']==receipt['gpu']['index']
    print(mode, len(seen), 'complete records, preflight and adapter checked')

for scope, results in metrics['results'].items():
    group,kind=scope.split('/')
    selection=[row for row in pages if row['group']==group and (kind=='pooled' or row['kind']==kind)]
    group_indices=sorted({page['index'] for page in selection})
    draws=np.random.default_rng(SEED).integers(len(group_indices),size=(5000,len(group_indices)))
    by_mode={}
    for mode in methods:
        row=results[mode]
        samples=[page['methods'][mode] for page in selection]
        assert len(samples)==row['pages']
        for metric,denom in [('substitution','numbers'),('deletion','numbers'),
                             ('total','numbers'),('wer','words'),('cer','chars')]:
            mx=row['intervals'][metric]
            assert mx['finite_bootstrap']==5000
            assert isclose(mx['value'],sum(s[metric] for s in samples)/sum(s[denom] for s in samples))
        assert all(s['total']==s['substitution']+s['deletion'] for s in samples)
        assert isclose(row['intervals']['failure']['value'],sum(s['failure'] for s in samples)/len(samples),abs_tol=1e-12)
        assert isclose(row['mean_generated_tokens'],sum(s['generated_tokens'] for s in samples)/len(samples))
        counts=np.asarray([[sum(page['methods'][mode][metric] for page in selection if page['index']==idx)
                            for metric in ('substitution','numbers','failure','wer','words')]
                           for idx in group_indices])
        boot=counts[draws].sum(axis=1)
        by_mode[mode]={'substitution':boot[:,0]/boot[:,1],
                       'failure':boot[:,2]/len(samples),'wer':boot[:,3]/boot[:,4]}
        if group=='validation':
            obs=[(q,y) for sample in samples for q,y in sample['scores']]
            auc=row['intervals']['auroc']['value']
            if len({label for _,label in obs})==2:
                scores,labels=zip(*obs)
                assert isclose(auc,roc_auc_score(labels,scores),abs_tol=1e-12)
            else:
                assert auc is None and row['intervals']['auroc']['finite_bootstrap']==0
        budget=273 if mode=='Base' else 73
        assert all(sample['positions']==budget for sample in samples)
    for mode,z in results.items():
        for metric,array in by_mode[mode].items():
            expected=np.percentile(array,[2.5,97.5])
            actual=z['intervals'][metric]
            assert np.allclose(expected,[actual['low'],actual['high']],atol=1e-12,rtol=0)
            for ref in ('Tiny','M0','M1'):
                expected=np.percentile(array-by_mode[ref][metric],[2.5,97.5])
                actual=z['deltas'][ref][metric]
                assert np.allclose(expected,[actual['low'],actual['high']],atol=1e-12,rtol=0)
print('Verified page counts, matched training plans, AUROC, visual positions, and independently replayed paired substitution, WER and failure intervals.')
