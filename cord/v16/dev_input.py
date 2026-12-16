"""Offline loader. Verify the official validation object BEFORE any Parquet decoding."""
from pathlib import Path
import json, hashlib
DEV_HASH='0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15'
def read_dev(path):
    import pyarrow.parquet as pq
    with Path(path).open('rb') as stream:
        if stream.seek(0,2)!=242080800:
            raise ValueError('validation shard only')
        stream.seek(0)
        h=hashlib.sha256()
        while chunk:=stream.read(1<<20):
            h.update(chunk)
        if h.hexdigest()!=DEV_HASH:
            raise ValueError('validation digest required')
        stream.seek(0)
        pf=pq.ParquetFile(stream)
        if pf.metadata.num_rows!=100:
            raise ValueError('unexpected count')
        for batch in pf.iter_batches(batch_size=4,columns=['image','ground_truth'],use_threads=False):
            for row in batch.to_pylist():
                yield row['image']['bytes'],json.loads(row['ground_truth'])
