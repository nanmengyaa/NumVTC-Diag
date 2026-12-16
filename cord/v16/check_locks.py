"""Read-only SHA-256 preflight for nine already fitted adapters, run inside the project only."""
import csv, json, hashlib, sys
from pathlib import Path

def collect(root):
    p=Path(root)
    probe=p/'exp_method_probe/outputs/probe_b'
    full=probe.with_name('probe_b_full')
    runs=p/'exp_revision/outputs/stage16_paa_v14/runs'
    for s in ('20261206','20261207','20261208'):
        for m in ('M0','M1-Para','M1'):
            base=(full if m=='M1-Para' else probe) if s=='20261206' else runs/s
            with (base/m/'adapter.pt').open('rb') as fd:
                actual=hashlib.file_digest(fd,'sha256').hexdigest()
            if actual!=json.loads((base/m/'complete.json').read_text())['adapter_sha256']:
                raise RuntimeError('historical adapter digest mismatch')
            yield [s,m,actual]

if __name__=='__main__':
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['seed','model','sha256'])
    w.writerows(collect(sys.argv[1]))
