"""Official image preprocessing, teacher forcing and mergeable attention LoRA."""
import contextlib
import io
import math
from pathlib import Path
import torch
from torch import nn
from common import Runner, NUMBER, SEED

class LoRA(nn.Module):
    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha/rank

    def forward(self, x):
        return self.base(x) + self.scale * torch.nn.functional.linear(torch.nn.functional.linear(x, self.a), self.b)

def attach(model):
    model.requires_grad_(False)
    modules = {}
    for name, module in list(model.named_modules()):
        if name.startswith('model.layers.') and '.self_attn.' in name and isinstance(module, nn.Linear):
            adapter = LoRA(module)
            parent, key = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), key, adapter)
            modules[name] = adapter
    assert modules
    return modules

def merge(model, modules):
    with torch.no_grad():
        for name, module in modules.items():
            module.base.weight.copy_((module.base.weight.float()+module.scale*(module.b@module.a)).to(module.base.weight.dtype))
            parent, key = name.rsplit('.',1)
            setattr(model.get_submodule(parent), key, module.base)

def prepare(runner, page, mode):
    capture = {}
    def collect(ids, **kwargs):
        capture.update(ids=ids, **kwargs)
        return ids
    from common import ocr
    with ocr.patch_generate(runner.model, collect), contextlib.redirect_stdout(io.StringIO()):
        runner.model.infer(runner.tokenizer, image_file=page['image'], **runner.infer_options(mode))
    prompt = capture['ids']
    mask = capture['images_seq_mask']
    assert int(mask.sum()) == {'Tiny':73,'Base':273}[mode]
    return prompt, {k:capture[k] for k in ('images','images_spatial_crop','images_seq_mask')}

def targets(tokenizer, text):
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding['input_ids']
    offsets = encoding['offset_mapping']
    spans = [m.span() for m in NUMBER.finditer(text)]
    selected = [i for i,(a,b) in enumerate(offsets) if any(a<d and b>c for c,d in spans)]
    assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text
    return ids+[tokenizer.eos_token_id], selected

def batch(runner, page, mode):
    prompt, kwargs = prepare(runner, page, mode)
    ids, selected = targets(runner.tokenizer, Path(page['truth']).read_text(encoding='utf-8'))
    target = torch.tensor([ids], device=prompt.device)
    full = torch.cat([prompt, target],1)
    labels = full.clone()
    labels[:,:prompt.shape[1]] = -100
    kwargs['images_seq_mask'] = torch.cat([kwargs['images_seq_mask'], torch.zeros_like(target, dtype=torch.bool)],1)
    positions = torch.tensor(selected, device=prompt.device)+prompt.shape[1]-1
    return full, labels, kwargs, positions, prompt.shape[1]

def training_mode(model):
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.model.sam_model.eval()
    model.model.vision_model.eval()
    model.model.projector.eval()
    # The shipped implementation injects a router auxiliary loss in train
    # mode. Keep its positive coefficient, report it in the audit.
    model.config.use_cache = False
