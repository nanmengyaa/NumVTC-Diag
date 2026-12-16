"""Permit only a single exclusive, presently idle physical GPU for a process."""
import os
import subprocess
from datetime import datetime, timezone
from stage2_common import write

GPU_BUSY = 75


def query(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).strip()


def require_free(label):
    physical = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not physical.isdigit():
        raise SystemExit('Specify one physical index in CUDA_VISIBLE_DEVICES')
    snapshot = query('--id='+physical, '--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu',
                     '--format=csv,noheader,nounits')
    index, uuid, name, used, free, util = [v.strip() for v in snapshot.split(',')]
    processes = query('--id='+physical, '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader,nounits')
    info = dict(index=int(index), uuid=uuid, name=name, memory_used_MiB=int(used), memory_free_MiB=int(free),
                utilization=int(util), processes=processes, time_utc=datetime.now(timezone.utc).isoformat())
    write(f'gpu/{label}.json', info)
    if processes or int(used) > 256 or int(util) > 2:
        print(f'GPU {physical} became occupied before model loading: {info}', flush=True)
        raise SystemExit(GPU_BUSY)
    print('Idle GPU verified', info, flush=True)
    return info
