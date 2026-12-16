from p4_common import *
import subprocess
old=read(OLD/'p4_results/p4_pages.jsonl');pages=[p for p in old if p['kind'] in ['original','replaced']];assert len(pages)==400
(OUT/'p4_pages_reused.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pages))
previous=json.loads((ROOT.parent/'ocr/p4_results/p4_qwen_previous_provenance.json').read_text(encoding='utf-8'))
for r in previous['records']:
 assert sha(QMODEL/r['file'])==r['sha256'],r['file']
write(OUT/'p4_qwen_provenance.json',dict(**previous,task05_verified=stamp()))
assert sha(MODEL/'model-00001-of-000001.safetensors')=='1169e7cdc28ff2fb6186556acb2175db148ad26a62097df4c45a17e523180d3f'
oldfreeze=json.loads((OLD/'p4_results/p4_frozen.json').read_text(encoding='utf-8'));files={str(OLD/k):v for k,v in oldfreeze['files'].items()}
for k,v in files.items():assert sha(k)==v,k
for p in [ROOT/'p4_protocol.json',OUT/'p4_pages_reused.jsonl']:
 files[str(p)]=sha(p)
write(OUT/'p4_frozen.json',dict(time=stamp(),files=files))
write(OUT/'p4_run_code_initial.json',{str(p):sha(p) for p in ROOT.glob('p4_*.py')})
print('VERIFIED',len(files),'files; 400 frozen pages; model weights')
