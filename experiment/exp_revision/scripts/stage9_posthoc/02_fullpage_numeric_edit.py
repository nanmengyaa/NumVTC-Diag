#!/usr/bin/env python3
"""Post-hoc full-page numeric-sequence edit analysis from frozen transcripts/outputs."""
import importlib.util, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

P4=(Path(__file__).resolve().parents[3]); OUT=P4/'exp_revision/outputs/stage9_posthoc'
FULL=P4/'exp_method_probe/outputs/probe_b_full'; B=5000; SEED=20261210
MODELS=['Tiny','M0','M1-Para','M1','Small']
sys.path.insert(0,str(P4/'exp_revision/scripts/stage2')); import stage2_common as sc
sys.path.insert(0,str(P4/'ocr5'))
spec=importlib.util.spec_from_file_location('p4align_frozen',P4/'ocr5/p4_align.py')
align=importlib.util.module_from_spec(spec); spec.loader.exec_module(align)
NUMBER=re.compile(r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')

def jl(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def pages_for(cohort): return sc.validation() if cohort=='validation' else sc.training()
def adapted(model,cohort):
    folder=FULL/model/cohort; completion=json.loads((folder/'complete.json').read_text()); wanted={p['id'] for p in pages_for(cohort)}; rows=[]
    if completion.get('reuse_rows'):
        rows.extend(r for r in jl(completion['reuse_source']) if r.get('group')==cohort and r.get('page_id') in wanted)
    rows.extend(r for r in jl(folder/'eval.jsonl') if r.get('page_id') in wanted)
    return rows

def frozen(model,cohort):
    if cohort=='validation':
        paths=[P4/'ocr2/p4_results/p4_outputs_deepseek.jsonl']
        mode=model
    else:
        if model=='Tiny':
            paths=[P4/'ocr5/p4_results/p4_outputs_deepseek_original07.jsonl',P4/'ocr5/p4_results/p4_outputs_deepseek_permuted.jsonl']
        else:
            paths=[P4/f'exp_revision/outputs/stage2/raw/permuted_ds/{model}.jsonl']
        mode=model
    wanted={p['id'] for p in pages_for(cohort)}
    rows=[]
    for path in paths:
        rows.extend(r for r in jl(path) if r.get('page_id') in wanted and r.get('mode')==mode and r.get('prompt_kind','free')=='free')
    return rows

def raw_for(model,cohort): return adapted(model,cohort) if model in ('M0','M1-Para','M1') else frozen(model,cohort)
def page_map(cohort): return {p['id']:p for p in pages_for(cohort)}
def number_sequence(text): return [m.group() for m in NUMBER.finditer(text)]
def sequence_edits(truth,pred):
    a,b=number_sequence(truth),number_sequence(pred); subs=dels=ins=0
    for tag,i,j,k,l in Levenshtein.opcodes(a,b):
        if tag=='replace':
            paired=min(j-i,l-k); subs+=paired; dels+=(j-i)-paired; ins+=(l-k)-paired
        elif tag=='delete': dels+=j-i
        elif tag=='insert': ins+=l-k
    assert subs + dels + ins == Levenshtein.distance(a, b)
    assert len(a) - dels + ins == len(b)
    return {'truth_numbers':len(a),'output_numbers':len(b),'substitutions':subs,'deletions':dels,'insertions':ins,'edit_errors':subs+dels+ins,'rate':(subs+dels+ins)/len(a) if a else None,'truth_sequence':a,'output_sequence':b}

def percentile(vals): return [float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))]
def bootstrap_rate(rows,key_num='edit_errors'):
    pids=sorted(rows); n=len(pids); picks=np.random.default_rng(SEED).integers(0,n,size=(B,n))
    nums=np.array([rows[p][key_num] for p in pids],float); den=np.array([rows[p]['truth_numbers'] for p in pids],float)
    draws=nums[picks].sum(1)/den[picks].sum(1); return float(nums.sum()/den.sum()),percentile(draws)
def paired_diff(a,b):
    pids=sorted(a); assert pids==sorted(b)
    picks=np.random.default_rng(SEED).integers(0,len(pids),size=(B,len(pids)))
    an=np.array([a[p]['edit_errors'] for p in pids],float); ad=np.array([a[p]['truth_numbers'] for p in pids],float)
    bn=np.array([b[p]['edit_errors'] for p in pids],float); bd=np.array([b[p]['truth_numbers'] for p in pids],float)
    draws=bn[picks].sum(1)/bd[picks].sum(1)-an[picks].sum(1)/ad[picks].sum(1)
    return {'difference':float(bn.sum()/bd.sum()-an.sum()/ad.sum()),'ci95':percentile(draws)}

def main():
    result={'analysis':'post-hoc','tokenization':{'regex':NUMBER.pattern,'rule':'extract signed integer/decimal tokens; comma-grouped thousands and decimal point remain inside token; ignore all other punctuation and whitespace'},'numeric_edit_rate':'(substitutions + deletions + insertions) / count of numeric tokens in full reference transcription','target_position_metric_retained':'See PAA v6 transition_results.json and transition_summary.csv; denominators remain target positions, including 4,006 reorderable positions in Permuted. Full-page insertion is never added to that denominator.','bootstrap_replicates':B,'seed':SEED,'cohorts':{}}
    page_records=[]; insertion_pages={}
    for cohort in ('validation','permuted'):
        pmap=page_map(cohort); cr={'models':{},'pairwise_vs_M0':{}}
        per_model={}
        for model in MODELS:
            rows=raw_for(model,cohort); byid={r['page_id']:r for r in rows}
            assert len(rows)==len(byid)==400,(model,cohort,len(rows),len(byid))
            assert set(byid)==set(pmap)
            model_pages={}; page_inserts={}
            for pid,page in pmap.items():
                raw=byid[pid]; truth=Path(page['truth']).read_text(encoding='utf-8'); pred=raw['text']
                rec=sequence_edits(truth,pred)
                rec.update({'page_id':pid,'source_page_id':int(page['index']),'kind':page['kind'],'failure':bool(raw.get('runaway') or raw.get('truncated')),'runaway':bool(raw.get('runaway')),'truncated':bool(raw.get('truncated'))})
                model_pages[pid]=rec
                # Frozen p4_align numeric insertions, independently replayed from full text.
                analyzed=align.analyze(page,raw)
                assert analyzed['n_truth_numbers']==len(rec['truth_sequence'])
                page_inserts[pid]={'count':analyzed['n_inserted_numbers'],'failure':rec['failure'],'inserted_numbers':analyzed['inserted_numbers'],'truth_numbers':rec['truth_sequence'],'output_numbers':rec['output_sequence'],'page_id':pid,'index':int(page['index']),'kind':page['kind']}
            per_model[model]=model_pages; insertion_pages[model]=page_inserts
            model_out={}
            for kind in ('original','replaced' if cohort=='validation' else 'permuted'):
                subset={pid:r for pid,r in model_pages.items() if r['kind']==kind}
                point,ci=bootstrap_rate(subset)
                rowsum={k:sum(r[k] for r in subset.values()) for k in ('truth_numbers','output_numbers','substitutions','deletions','insertions','edit_errors')}
                model_out[kind]={'pages':len(subset),**rowsum,'numeric_edit_error_rate':point,'ci95':ci,'failure_pages':sum(r['failure'] for r in subset.values()),'failed_page_insertions':sum(page_inserts[pid]['count'] for pid in subset if page_inserts[pid]['failure']),'nonfailed_page_insertions':sum(page_inserts[pid]['count'] for pid in subset if not page_inserts[pid]['failure'])}
            cr['models'][model]=model_out
        changed='replaced' if cohort=='validation' else 'permuted'
        ids=sorted(pid for pid,p in pmap.items() if p['kind']==changed)
        for model in MODELS:
            changed_rows={pid:per_model[model][pid] for pid in ids}
            cr['models'][model]['changed_page_detail']=changed_rows
            if model!='M0': cr['pairwise_vs_M0'][model]=paired_diff({pid:per_model['M0'][pid] for pid in ids},changed_rows)
        cr['models']['_M0_vs_M1Para_page_paired']=paired_diff({pid:per_model['M0'][pid] for pid in ids},{pid:per_model['M1-Para'][pid] for pid in ids})
        result['cohorts'][cohort]=cr
        for model in MODELS:
            for pid,rec in per_model[model].items(): page_records.append({'cohort':cohort,'model':model,**rec})

    (OUT/'fullpage_numeric_edit.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'fullpage_numeric_edit_by_page.jsonl').open('w') as f:
        for r in page_records: f.write(json.dumps(r)+'\n')
    (OUT/'p4align_insertions_by_page.json').write_text(json.dumps(insertion_pages,indent=2)+'\n')
    # Summarize the table-5 insertion totals and page-failure contribution for Permuted.
    expected={'M1-Para':547,'M0':301,'M1':268}
    ins_summary={}
    for model,total in expected.items():
        subset=[r for r in insertion_pages[model].values() if r['kind']=='permuted']
        observed=sum(r['count'] for r in subset)
        ins_summary[model]={'expected_table5':total,'replayed_insertions':observed,'failed_pages':sum(r['failure'] for r in subset),'failed_page_insertions':sum(r['count'] for r in subset if r['failure']),'normal_pages':sum(not r['failure'] for r in subset),'normal_page_insertions':sum(r['count'] for r in subset if not r['failure']),'pages_with_insertions':sum(r['count']>0 for r in subset)}
        ins_summary[model]['matches_v6']=(observed==total)
    (OUT/'permuted_insertion_audit.json').write_text(json.dumps(ins_summary,indent=2)+'\n')
    print(json.dumps({'cohorts':{c:{m:{k:v for k,v in d.items() if k in ('original','replaced','permuted')} for m,d in x['models'].items() if not m.startswith('_')} for c,x in result['cohorts'].items()},'permuted_insertion_audit':ins_summary},indent=2))


if __name__ == '__main__':
    main()
