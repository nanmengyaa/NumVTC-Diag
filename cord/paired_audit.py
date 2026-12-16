"""Read-only CPU diagnostics for the fixed DEV17 validation run. No model import."""
from collections import Counter
from pathlib import Path
from hashlib import file_digest,sha256
from io import BytesIO
import csv,json,os,struct,sys
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from review17 import require,inspect_output,pooled,Generation
from reference import qualify
from dev_input import read_dev
MANIFEST='64aa0779186e23ca4f184679b2ee4f700bf94394595c0d577baf41545df2668c'
CLASSES=['literal','format_only','digit_mismatch','scale_or_sign','bad_format',
         'unlocated','ambiguous_boundary','failed']
def digest(f):
    with f.open('rb') as fd:
        return file_digest(fd,'sha256').hexdigest()
def read(f):
    return json.loads(f.read_text(encoding='utf-8'))
def load_refs(path):
    from PIL import Image
    refs=[]; images=[]
    for blob,g in read_dev(path):
        require(g['meta']['version']=='2.0.0' and g['meta']['split']=='valid','split')
        with Image.open(BytesIO(blob)) as im:
            images.append(sha256(struct.pack('>QQ',*im.size)+im.convert('RGB').tobytes()).hexdigest())
            refs.append(qualify(g,*im.size))
    require(len(set(images))==len(images)==100,'validation images')
    require(Counter(r.status for r in refs)==dict(eligible=96,missing_annotation=2,
             competing_slots=1,cross_row_conflict=1),'reference flow')
    return refs,images
def load_outputs(work,images):
    meta=work/'private_images.json'
    require(read(meta)==dict(hashes=images,manifest=MANIFEST),'input order')
    require(read(work/'DEV17_REPLAY.json')['mechanical_gate'] is True,'prior gate')
    with (BASE/'v16/adapters.csv').open() as f:
        weights={x['model']:x['sha256'] for x in csv.DictReader(f) if x['seed']=='20261206'}
    rows=[]; devices=set()
    for arm in ['M0','M1-Para']:
        path=work/arm/'private_outputs.json'
        lock=read(work/arm/'private_lock.json')
        expect=dict(images=digest(meta),script=MANIFEST,method=arm,seed=20261206,
                    decoder_seed=20261203,adapter=weights[arm],output=digest(path))
        require(all(lock.get(k)==v for k,v in expect.items()),'sealed output')
        devices.add((lock['gpu'],lock['driver']))
        group=[Generation(**item) for item in read(path)]
        require(len(group)==100,'arm length')
        rows.append(group)
    require(len(devices)==1,'device')
    return rows
def classify(y):
    if y.failed: return 'failed'
    c=y.reason if y.state=='different' else y.state
    require(c in CLASSES,'unknown class')
    return c
def paired(refs,outputs):
    require(len(outputs)==2 and all(len(a)==len(refs) for a in outputs),'paired input')
    pairs=Counter(); totals=Counter(); n=0
    for ref,x,y in zip(refs,*outputs,strict=True):
        if ref.status!='eligible': continue
        n+=1
        both=sorted(classify(inspect_output(ref,g.text,g.failed)) for g in (x,y))
        pairs[tuple(both)]+=1
        totals.update(both)
    def by_endpoint(success):
        cells=Counter()
        reasons=Counter()
        for (x,y),k in pairs.items():
            i=int(x in success)+int(y in success)
            cells[i]+=k
            if i==1: reasons[y if x in success else x]+=k
        require(sum(cells.values())==n and sum(reasons.values())==cells[1],'paired accounting')
        require(2*cells[2]+cells[1]==sum(totals[a] for a in success),'numerator')
        return dict(both_pass=cells[2],one_pass=cells[1],neither_pass=cells[0],
                    nonpassing_side_when_only_one_passes={a:reasons[a] for a in CLASSES if a not in success})
    strict=by_endpoint({'literal'})
    relaxed=by_endpoint({'literal','format_only'})
    both_loc=sum(k for (x,y),k in pairs.items() if {x,y}.issubset(set(CLASSES[:5])))
    require(sum(totals.values())==2*n,'marginal')
    return dict(scope='DEV17_validation_anonymous_pairs',eligible_receipts=n,
        mutually_exclusive_outputs={a:totals[a] for a in CLASSES},
        both_generated_and_located=both_loc,strict=strict,relaxed=relaxed,
        single_pass_in_both_rules=sum(k for (x,y),k in pairs.items()
                                  if 'literal' in (x,y) and 'format_only' not in (x,y) and x!=y),
        unordered_pairs={' + '.join(p):k for p,k in sorted(pairs.items())})
def check_profile(refs,outputs,saved):
    value=pooled(refs,outputs)
    value.update(scope='validation_only_pooled_no_method_contrast',training_seed=20261206,
        methods=2,distinct_rgb_images=100,eligible_images=96,human_or_ai_adjudication=False)
    require(value==saved,'profile mismatch')
    require(value['by_failed']=={'0':dict(literal=141,format_only=18,different=4,unlocated=24,ambiguous_boundary=0),
           '1':dict(literal=2,format_only=0,different=0,unlocated=3,ambiguous_boundary=0)},'DEV17 table mismatch')
    t=value['totals']
    require([t[k] for k in ['all_readings','all_failed','eligible_readings','primary_correct',
            'relaxed_correct','v16_correct','digit_string_somewhere_when_unlocated']]==[200,5,192,141,159,159,21],'totals')
    require([value['reason_counts'][k] for k in ['digit_mismatch','scale_or_sign']]==[3,1],'numeric reasons')
    for group,counts in [('repeated',[57,114,3,18,16]),('unique',[39,78,2,9,5])]:
        row=value['by_reference_digit_repetition'][group]
        require([row[k] for k in ['images','readings','failed','unlocated',
            'unlocated_with_digit_string_somewhere']]==counts,'reference repetition')
def audit(work,shard):
    refs,images=load_refs(shard)
    rows=load_outputs(work,images)
    check_profile(refs,rows,read(work/'DEV17_PROFILE.json'))
    result=paired(refs,rows)
    require(result['mutually_exclusive_outputs']['digit_mismatch']==3,'digit count')
    return result
if __name__=='__main__':
    os.umask(0o077)
    if len(sys.argv)!=4: sys.exit('Usage: paired_audit.py WORK VALIDATION NEW_OUTPUT_DIR')
    try:
        work,shard,out=[Path(p).resolve() for p in sys.argv[1:]]
        require(not out.exists() and not out.is_relative_to(work) and not out.is_relative_to(BASE),'new folder')
        result=audit(work,shard)
        out.mkdir(mode=0o700)
        with (out/'DEV17_PAIRS.json').open('x',encoding='utf8') as f:
            json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
            f.write('\n')
        print('PASS anonymous aggregate only')
    except Exception as exc:
        sys.exit('STOP '+type(exc).__name__+' at '+__import__('traceback').extract_tb(exc.__traceback__)[-1].name+' (no private details)')
