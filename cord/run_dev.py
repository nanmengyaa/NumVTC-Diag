"""Validation only. This program has no test data loader or effect estimator."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
import csv
from hashlib import file_digest
from importlib import import_module
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from review17 import BASE, require, stress, stress_ok, pooled
from generation import inspect_tokens, Generation
from dev_input import read_dev
from reference import qualify
from audit_dev import rgb_hash

def digest(f):
    with f.open('rb') as fd:
        return file_digest(fd,'sha256').hexdigest()

def read(f):
    return json.loads(f.read_text(encoding='utf8'))

def save(f,data):
    with f.open('x',encoding='utf8') as fd:
        json.dump(data,fd,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        fd.write('\n')

def check_package():
    require(__debug__,'Assertions must be enabled')
    for row in (HERE/'SHA256SUMS').read_text().splitlines():
        h,n=row.split('  ',1)
        path=(HERE/n).resolve()
        require(path.is_relative_to(HERE) and digest(path)==h,'Package changed')
    require(sys.version_info[:2]==(3,12),'Use the recorded Python 3.12 environment')

def load_refs(shard,pics=None):
    from PIL import Image
    refs=[]
    images=[]
    for i,(blob,g) in enumerate(read_dev(shard)):
        require(g['meta']['split']=='valid' and g['meta']['version']=='2.0.0','Not the validation split')
        with Image.open(BytesIO(blob)) as im:
            raw=im.convert('RGB')
            images.append(rgb_hash(raw).hex())
            refs.append(qualify(g,*im.size))
            if pics:
                # No original filenames, EXIF, annotations or semantic keys in the image directory.
                clean=Image.frombytes('RGB',raw.size,raw.tobytes())
                clean.save(pics/f'{i:03d}.png')
    require(len(refs)==len(set(images))==100,'Validation count mismatch')
    require(Counter(r.status for r in refs)==read(BASE/'dev_summary.json')['reference_flow'],'Reference flow drift')
    return refs,images

def prepare(shard,work):
    from audit_dev import audit
    require(not work.exists(),'Use a fresh private work directory')
    work.mkdir(mode=0o700)
    require(json.loads(json.dumps(audit(read_dev(shard))))==read(BASE/'dev_summary.json'),
            'Original validation summary changed')
    pics=work/'rgb'
    pics.mkdir(mode=0o700)
    refs,images=load_refs(shard,pics)
    ctr=stress(refs)
    passed=stress_ok(ctr)
    save(work/'DEV17_REPLAY.json',dict(scope='validation_reference_only',records=len(refs),
         reference_flow=dict(Counter(r.status for r in refs)),probes=ctr,mechanical_gate=passed))
    require(passed,'Reference replay requires review. Do not proceed to GPU')
    save(work/'private_images.json',dict(hashes=images,manifest=digest(HERE/'SHA256SUMS')))
    print('PASS validation and reference probes only')

def read_gpu_inputs(work):
    from PIL import Image
    meta=read(work/'private_images.json')
    require(meta['manifest']==digest(HERE/'SHA256SUMS') and len(meta['hashes'])==100,'Manifest changed')
    require(read(work/'DEV17_REPLAY.json')['mechanical_gate'] is True,'CPU gate')
    pages=[]
    for i,h in enumerate(meta['hashes']):
        path=work/'rgb'/f'{i:03d}.png'
        with Image.open(path) as im:
            require(im.mode=='RGB' and rgb_hash(im).hex()==h,'Image mismatch')
        pages.append({'image':str(path)})
    return pages

def expected_adapter(method):
    with (BASE/'adapters.csv').open() as fd:
        row,=[r for r in csv.DictReader(fd) if r['seed']=='20261206' and r['model']==method]
    return row['sha256']

def select_adapter(project,method):
    sub='probe_b' if method=='M0' else 'probe_b_full'
    folder=project/'exp_method_probe/outputs'/sub/method
    src=folder/'adapter.pt'
    require(digest(src)==expected_adapter(method)==read(folder/'complete.json')['adapter_sha256'],'Adapter changed')
    return src

def validate_sources(project):
    from execution_lock import inventory
    import verify_base
    require(inventory(project)==read(BASE/'execution_lock.json'),'Unexpected package or implementation inventory')
    verify_base.inventory(project)
    helpers={
        'exp_revision/scripts/stage2/stage2_common.py':'0b4de53178b6ba0c15303ba99348e10a5912caff7ca340a5110d2517677a1c31',
        'exp_revision/scripts/stage2/gpu_guard.py':'75f840c56a98b7dda977a0ecf5296320e920d0c42e469375fa64125326840124',
        'exp_method_probe/scripts/probe_b/common.py':'3945930a62752ad63a58f57d41a1c5550f1baa067763b417af3a0a960471affc',
    }
    for rel,h in helpers.items():
        require(digest(project/rel)==h,'Historical helper changed')

def batch(runner,pages):
    # Bypass the old run() wrapper, which accesses teacher/reference strings.
    # Only use the verified image-preparation and generation route.
    require(1<=len(pages)<=8 and all(set(p)=={'image'} for p in pages),'Image-only interface required')
    kwargs=dict(do_sample=False,num_beams=1,max_new_tokens=2048,use_cache=True,
                output_scores=False,return_dict_in_generate=True,no_repeat_ngram_size=0,
                repetition_penalty=1.0)
    result,n,counts,_=runner._ds(pages,'Tiny',False,kwargs,False,False)
    require(counts==[73]*len(pages) and len(result.sequences)==len(pages) and n>0,'Unexpected image budget')
    tok=runner.tokenizer
    def decode(ids):
        return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    return [inspect_tokens(seq[n:].tolist(),tok.eos_token_id,decode) for seq in result.sequences]

def infer(project,work,method):
    require(method in ('M0','M1-Para'),'Unknown arm')
    require(re.fullmatch('[0-9]+',os.environ.get('CUDA_VISIBLE_DEVICES','')),'Allocate one idle physical GPU')
    pages=read_gpu_inputs(work)
    require(not (work/'DEV17_PROFILE.json').exists(),'Existing combined results')
    run=work/method
    require(not run.exists(),'Do not overwrite a prior run')
    validate_sources(project)
    weights=select_adapter(project,method)
    run.mkdir(mode=0o700)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      HF_MODULES_CACHE=str(run/'hf_modules'),MPLCONFIGDIR=str(run/'mpl'))
    sys.path.insert(0,str(project/'exp_revision/scripts/stage2'))
    sys.path.insert(0,str(project/'exp_method_probe/scripts/probe_b'))
    # common.py initializes historical locations. Redirect its outputs before using any functions.
    common=import_module('common')
    common.sc.OUT=common.OUT=common.ocr.OUT=run
    os.environ['HF_MODULES_CACHE']=str(run/'hf_modules')
    os.environ['MPLCONFIGDIR']=str(run/'mpl')
    with redirect_stdout(StringIO()):
        gpu=common.require_free('dev17')
    from gpu_guard import query
    require(os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','Set the same physical GPU index order')
    driver=query('--id='+gpu['uuid'],'--query-gpu=driver_version','--format=csv,noheader')
    require('RTX A6000' in gpu['name'] and common.ocr.SEED==20261203,'Unexpected device or decode seed')
    require(common.ocr.DS.resolve()==(project/'ocr/p4_models/p4_deepseek_ocr').resolve(),'Base model path mismatch')
    if method=='M1-Para':
        first=read(work/'M0/private_lock.json')
        require(gpu['uuid']==first['gpu'] and driver==first['driver'],'Use the same physical GPU and driver')
    import torch
    from model import attach,merge
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),'BF16 GPU required')
    with redirect_stdout(StringIO()):
        runner=common.ocr.Runner('deepseek')
    options=runner.infer_options('Tiny',False)
    require(options['prompt']=='<image>\nFree OCR.' and not options['crop_mode']
            and options['base_size']==options['image_size']==512,'Unexpected Tiny configuration')
    lora=torch.load(weights,map_location='cpu',weights_only=True)
    state=lora.get('adapter',lora)
    modules=attach(runner.model)
    require(len(modules)==48 and modules.keys()==state.keys() and not lora.get('projector_delta'),
            'Unexpected LoRA configuration')
    with torch.no_grad():
        for name,layer in modules.items():
            layer.a.copy_(state[name]['a'])
            layer.b.copy_(state[name]['b'])
        merge(runner.model,modules)
    runner.model.eval()
    require(hasattr(runner,'_ds'),'Original image route missing')
    output=[]
    for j in range(0,100,8):
        with torch.inference_mode(), redirect_stdout(StringIO()):
            output.extend(batch(runner,pages[j:j+8]))
        print('Validation records completed',len(output),flush=True)
    require(len(output)==100,'Missing outputs')
    dest=run/'private_outputs.json'
    save(dest,[asdict(g) for g in output])
    save(run/'private_lock.json',dict(gpu=gpu['uuid'],driver=driver,output=digest(dest),images=digest(work/'private_images.json'),
           adapter=digest(weights),method=method,seed=20261206,decoder_seed=20261203,script=digest(HERE/'SHA256SUMS')))
    print('Validation output locked')

def profile(shard,work):
    refs,images=load_refs(shard)
    meta=read(work/'private_images.json')
    require(meta['hashes']==images and meta['manifest']==digest(HERE/'SHA256SUMS'),'Source mismatch')
    require(read(work/'DEV17_REPLAY.json')['mechanical_gate'] is True,'CPU replay missing')
    all_rows=[]; devices=set()
    for method in ('M0','M1-Para'):
        result=work/method/'private_outputs.json'
        lock=read(work/method/'private_lock.json')
        require(lock['output']==digest(result) and lock['method']==method and lock['seed']==20261206 and
                lock['images']==digest(work/'private_images.json') and lock['script']==meta['manifest'] and
                lock['decoder_seed']==20261203 and lock['adapter']==expected_adapter(method),'Output changed')
        devices.add((lock['gpu'],lock['driver']))
        all_rows.append([Generation(**v) for v in read(result)])
    require(len(devices)==1,'Device mismatch')
    report=pooled(refs,all_rows)
    groups=report['by_reference_digit_repetition']
    require(groups['repeated']['images']==57 and groups['unique']['images']==39,'Reference repetition drift')
    require(len(refs)==100 and report['totals']['all_readings']==200 and
            report['totals']['eligible_readings']==192,'Development count drift')
    report.update(scope='validation_only_pooled_no_method_contrast',training_seed=20261206,
                  methods=2,distinct_rgb_images=100,eligible_images=sum(r.status=='eligible' for r in refs),
                  human_or_ai_adjudication=False)
    save(work/'DEV17_PROFILE.json',report)
    print('PASS pooled validation profile. No test evaluation.')

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    for cmd in ('prepare','infer','profile'):
        g=sub.add_parser(cmd)
        g.add_argument('work',type=Path)
        if cmd=='infer':
            g.add_argument('project',type=Path)
            g.add_argument('model',choices=['M0','M1-Para'])
        else:
            g.add_argument('validation',type=Path)
    a=p.parse_args()
    check_package()
    work=a.work.resolve()
    if a.action=='prepare':
        prepare(a.validation,work)
    elif a.action=='infer':
        infer(a.project.resolve(strict=True),work,a.model)
    else:
        profile(a.validation,work)

if __name__=='__main__':
    try:
        main()
    except Exception as err:
        # Do not publish keys, inputs or paths in a chat transcript.
        print('STOP',type(err).__name__,'See the restricted error file for details.',file=sys.stderr)
        if os.environ.get('DEV17_LOCAL_ERROR'):
            import traceback
            with Path(os.environ['DEV17_LOCAL_ERROR']).open('x') as fd:
                traceback.print_exc(file=fd)
        sys.exit(1)
