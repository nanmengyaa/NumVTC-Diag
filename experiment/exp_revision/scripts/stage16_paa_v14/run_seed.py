"""Train a fresh matched adapter, then evaluate all frozen OCR cohorts.

Run train and evaluate as separate processes so inference starts from the
frozen base weights and a round-tripped adapter.
"""
import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.getenv('PAA_V14_OUT', ROOT / 'exp_revision/outputs/stage16_paa_v14')).resolve()
os.environ['HF_MODULES_CACHE'] = str(OUT / 'hf_modules')
sys.path.insert(0, str(ROOT / 'exp_method_probe/scripts/probe_b_full'))
import common
os.environ['MPLCONFIGDIR'] = str(OUT / 'matplotlib')
import torch

train_baseline = importlib.import_module('20_train')
evaluate_baseline = importlib.import_module('30_evaluate')


def rng_state():
    return dict(cpu=torch.random.get_rng_state(), cuda=torch.cuda.get_rng_state())


def train(mode, seed, folder, manifest):
    if (folder / 'complete.json').is_file():
        assert common.sha(folder / 'adapter.pt') == common.read(folder / 'complete.json')['adapter_sha256']
        return
    gpu = common.require_free('train')
    datasets = common.read(manifest)
    pages = list(datasets[mode])
    monitor = datasets['monitor']
    assert len(pages) == 1600 and len(monitor) == 40
    random.Random(seed).shuffle(pages)
    if mode == 'M1-Linear':
        audit = common.read(manifest.with_name('layout_audit.json'))
        assert audit['fixed_ruling_and_headers'] and len(audit['tables']) == 200
        paired = {p['id']: p for p in datasets['M1']}
        assert len(paired) == len(pages) == len({p['id'] for p in pages})
        for page in pages:
            source = paired[page['id']]
            assert {k:v for k,v in page.items() if k not in ('image','image_sha256')} == {
                k:v for k,v in source.items() if k not in ('image','image_sha256')}
            assert (page['image_sha256'] != source['image_sha256']) == (page['kind'] == 'table')
        if seed == 20261206:
            assert [p['id'] for p in pages] == common.read(common.HISTORY / 'M1/plan.json')['ordered_pages']
    recipe = dict(model=mode, seed=seed, epochs=1, optimizer='AdamW', lr=1e-4,
                   weight_decay=.01, gradient_accumulation=4, clip_norm=1,
                   batch_size=1, steps=400, visual_positions=73, rank=16, alpha=32,
                   ordered_pages=[p['id'] for p in pages], dataset_sha256=common.sha(manifest))
    plan = folder / 'plan.json'
    if plan.is_file():
        receipt = common.read(plan)
        binding = receipt['binding']
        assert {k:v for k,v in binding.items() if k!='device_name'} == recipe
    else:
        binding = dict(recipe, device_name=gpu['name'])
        receipt = dict(binding=binding, gpu=gpu)
        common.write('plan.json', dict(binding=binding, gpu=gpu))
    checkpoints = folder / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    latest = sorted(checkpoints.glob('step_*.pt'))
    state = torch.load(latest[-1], map_location='cpu', weights_only=True) if latest else None
    start = state['step'] if state else 0
    if state:
        assert state['binding'] == binding and start % 4 == 0
    previous_gpu = state.get('gpu', receipt['gpu']) if state else receipt['gpu']
    attempts = folder / 'train_segments.jsonl'
    if gpu['uuid'] != previous_gpu['uuid']:
        assert state and os.getenv('PAA_V14_ALLOW_GPU_MIGRATION') == '1'
        assert 'A6000' in gpu['name']
        assert previous_gpu['name'] == binding['device_name'] or 'A6000' in previous_gpu['name']
    with attempts.open('a') as stream:
        stream.write(json.dumps(dict(start_page=start, previous_gpu=previous_gpu, gpu=gpu,
                                     checkpoint=latest[-1].name if state else None,
                                     checkpoint_sha256=common.sha(latest[-1]) if state else None))+'\n')
    print('training segment', str(gpu['name']), 'starting after page', start, flush=True)
    runner = common.Runner('deepseek')
    torch.manual_seed(seed)
    random.seed(seed)
    model = runner.model
    adapters = common.attach(model)
    assert len(adapters) == 48 and not any(m.base.weight.requires_grad for m in adapters.values())
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 96
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=.01)
    initial = {n:(m.a.detach().cpu().clone(),m.b.detach().cpu().clone()) for n,m in adapters.items()}
    if state:
        for name, adapter in adapters.items():
            adapter.a.data.copy_(state['adapter'][name]['a'])
            adapter.b.data.copy_(state['adapter'][name]['b'])
        optimizer.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['rng']['cpu'])
        torch.cuda.set_rng_state(state['rng']['cuda'])
        history = state['history']
    else:
        history = [dict(step=0, validation_loss=train_baseline.measure(runner, monitor))]
    trace = state['first_step'] if state else None
    losses = []
    optimizer.zero_grad(set_to_none=True)
    common.training_mode(model)
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    carried = state['elapsed_seconds'] if state else 0

    def weights():
        return {n:dict(a=m.a.detach().cpu(), b=m.b.detach().cpu()) for n,m in adapters.items()}

    for i, page in enumerate(pages[start:], start+1):
        loss = train_baseline.loss_for(runner,page)
        assert torch.isfinite(loss)
        (loss/4).backward()
        losses.append(float(loss.detach()))
        del loss
        if i % 4 == 0:
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            if i == 4:
                b_grad = sum(float(m.b.grad.norm()) for m in adapters.values())
                assert b_grad > 0
            optimizer.step()
            if i == 4:
                b_change = sum(float(m.b.detach().norm()) for m in adapters.values())
                assert b_change > 0
                trace = dict(accumulated_grad_norm=float(norm), clipped_b_grad_sum=b_grad, b_delta_sum=b_change)
            optimizer.zero_grad(set_to_none=True)
        if i % 100 == 0:
            common.require_disk()
            elapsed = carried + time.monotonic()-begin
            record = dict(step=i, seconds=elapsed, ce=sum(losses)/len(losses),
                          peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            losses.clear()
            if i % 400 == 0:
                record['validation_loss'] = train_baseline.measure(runner, monitor)
                common.training_mode(model)
            history.append(record)
            train_baseline.atomic_save(dict(binding=binding, step=i, history=history, adapter=weights(),
                                           optimizer=optimizer.state_dict(), rng=rng_state(),
                                           first_step=trace, elapsed_seconds=elapsed, gpu=gpu),
                                       checkpoints / f'step_{i:04d}.pt')
            common.write('history.json',history)
            print(mode, seed, record, flush=True)

    endpoint = weights()
    path = folder / 'adapter.pt'
    train_baseline.atomic_save(dict(adapter=endpoint), path)
    reload = torch.load(path, map_location='cpu', weights_only=True)['adapter']
    assert all(torch.equal(endpoint[n][k], reload[n][k]) for n in endpoint for k in ('a','b'))
    delta = {k:sum(float((w[k] - initial[n][j]).norm()) for n,w in endpoint.items())
             for j,k in enumerate(('a','b'))}
    assert min(delta.values()) > 0
    common.write('complete.json',dict(
        binding=binding, gpu=gpu, first_step=trace, adapter_sha256=common.sha(path),
        training_segments=list(common.jsonl(attempts)),
        reloaded_exact=True, lora_delta_norm_sums=delta, history=history,
        seconds=carried+time.monotonic()-begin,
        peak_GiB=max(r.get('peak_GiB',0) for r in history)))


def evaluate(mode, folder):
    # Bind the historical evaluator's writes and adapter to this seed's directory.
    # The new label disables all historical prediction reuse.
    evaluate_baseline.OUT = folder
    evaluate_baseline.ADAPTED = ('fresh',)
    evaluate_baseline.adapter = lambda name: folder / 'adapter.pt'
    train_receipt = common.read(folder / 'complete.json')
    assert common.sha(folder / 'adapter.pt') == train_receipt['adapter_sha256']
    sys.argv = [sys.argv[0], 'fresh']
    evaluate_baseline.main()
    for cohort, pages in common.cohort().items():
        path = folder / 'fresh' / cohort
        rec = common.read(path / 'complete.json')
        assert rec['new_pages'] == len(pages) and rec['reuse_rows'] == 0
        assert rec['adapter_sha256'] == train_receipt['adapter_sha256']


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('phase', choices=('train','evaluate'))
    cli.add_argument('model', choices=('M0','M1-Para','M1','M1-Linear'))
    cli.add_argument('seed', type=int, choices=(20261206,20261207,20261208))
    args = cli.parse_args()
    assert (args.model == 'M1-Linear') or args.seed != 20261206, 'Historical seed is already trained'
    if args.model == 'M1-Linear' and args.seed == 20261206:
        # The frozen matched M1 run used this physical device for both phases.
        original = common.read(common.HISTORY / 'M1/plan.json')['gpu']
        os.environ['CUDA_VISIBLE_DEVICES'] = str(original['index'])
        from gpu_guard import query
        assert query('--id='+str(original['index']), '--query-gpu=uuid',
                     '--format=csv,noheader') == original['uuid']
    folder = OUT / 'runs' / str(args.seed) / args.model
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common.OUT = common.sc.OUT = common.ocr.OUT = folder
        os.environ['HF_MODULES_CACHE'] = str(folder / 'hf_modules')
        from transformers.utils import hub
        import transformers.dynamic_module_utils as dynamic
        hub.HF_MODULES_CACHE = dynamic.HF_MODULES_CACHE = str(folder / 'hf_modules')
        if args.phase=='train':
            manifest = OUT / 'datasets.json'
            if args.model == 'M1-Linear':
                manifest = OUT / 'fixed_ruling_training/datasets.json'
            train(args.model, args.seed, folder, manifest)
        else:
            evaluate(args.model,folder)


if __name__ == '__main__':
    main()
