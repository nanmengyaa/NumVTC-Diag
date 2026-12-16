"""Static code and package inventory only. Standard output contains no server paths."""
import hashlib,json,sys,platform
from pathlib import Path
from importlib.metadata import version
def inventory(p):
    base=p/'ocr/p4_models/p4_deepseek_ocr'
    items=[p/'exp_revision/scripts/stage2/21_run_ocr.py',p/'exp_method_probe/scripts/probe_b/model.py']
    items+=sorted(base.glob('*.py'))+[base/'processor_config.json',base/'special_tokens_map.json']
    packages='numpy pyarrow Pillow torch torchvision transformers tokenizers safetensors accelerate einops addict easydict'.split()
    return {'python':platform.python_version(),'packages':{k:version(k) for k in packages},
            'implementation_sha256':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in items}}
if __name__=='__main__':
    print(json.dumps(inventory(Path(sys.argv[1])),indent=2))
