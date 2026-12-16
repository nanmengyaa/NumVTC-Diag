"""Hash-only comparison. Does not import the OCR code or load weights."""
from pathlib import Path
import csv,hashlib,sys
def inventory(root):
    d=Path(root)/'ocr/p4_models/p4_deepseek_ocr'
    with Path(__file__).with_name('base_files.csv').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=4:
        raise ValueError('missing file metadata')
    for row in rows:
        name=row['upstream_file']
        if name!=Path(name).name:
            raise ValueError('unexpected filename')
        with (d/name).open('rb') as fd:
            if hashlib.file_digest(fd,'sha256').hexdigest()!=row['sha256']:
                raise ValueError('base asset mismatch')
    print('PASS four base hashes')
if __name__=='__main__':
    inventory(sys.argv[1])
