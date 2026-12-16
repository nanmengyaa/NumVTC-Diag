"""Check a single lawfully obtained upstream resource offline. No model is loaded."""
import argparse,csv,hashlib
from pathlib import Path

def main():
    with (Path(__file__).resolve().parents[1]/'input_fingerprints.csv').open() as f:
        rows=list(csv.DictReader(f))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resource',choices=sorted({r['resource'] for r in rows}))
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    files=[r for r in rows if r['resource']==args.resource]
    for r in files:
        relative=Path(r['upstream_file'])
        if relative.is_absolute() or '..' in relative.parts:raise SystemExit('Invalid relative name')
        path=args.directory/relative
        if not path.is_file():raise SystemExit('Missing file '+str(relative))
        if path.stat().st_size!=int(r['bytes']):raise SystemExit('Size mismatch '+str(relative))
        with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=r['sha256']:raise SystemExit('Digest mismatch '+str(relative))
    print('PASS',args.resource,files[0]['version'],len(files),'listed files')
if __name__=='__main__':main()
