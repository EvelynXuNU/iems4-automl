"""Curate reproducible numeric evidence and assemble a shareable local ZIP.

No raw images, course PDF, credentials, environment, weights, or test label arrays.
"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def copytree(source,destination):
    shutil.copytree(ROOT/source,ROOT/destination,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.tmp','driver.log'))


def main():
    copytree('runs/evidence/validation','evidence/validation')
    if (ROOT/'runs/evidence_momentum/validation/ml').exists():
        copytree('runs/evidence_momentum/validation/ml','evidence/validation/ml')
    else:
        assert (ROOT/'evidence/validation/ml/summary.json').exists(), 'Run the ML validation suite first'
    copytree('runs/audit','evidence/audit')
    keys=set()
    for p in (ROOT/'runs/main').glob('*_seed*/result.json'):
        r=json.loads(p.read_text());assert r['complete']
        copytree(str(p.parent.relative_to(ROOT)),str(Path('evidence/main')/p.parent.name))
        keys.update(c['key'] for c in r['objective_calls'])
    grid=json.loads((ROOT/'runs/audit/grid.json').read_text())
    keys.update(r['key'] for r in grid['records'])
    evaluation=ROOT/'evidence/main/evaluations';evaluation.mkdir(parents=True,exist_ok=True)
    for key in sorted(keys):
        shutil.copy2(ROOT/f'runs/main/evaluations/{key}.json',evaluation/f'{key}.json')
    shutil.copy2(ROOT/'runs/main/decisions.json',ROOT/'evidence/main/decisions.json')
    final=ROOT/'evidence/final';final.mkdir(parents=True,exist_ok=True)
    for name in ['ga_final.json','bo_final.json','test_access.json']:
        shutil.copy2(ROOT/'runs/final'/name,final/name)
    shutil.copy2(ROOT/'data/digits/metadata.json',ROOT/'evidence/data_metadata.json')
    allowed=['automl','tests','scripts','configs','reports','evidence']
    files=[]
    for directory in allowed:
        files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and
                     '__pycache__' not in p.parts and p.suffix not in ['.pyc','.tmp'])
    files.extend(ROOT/f for f in ['README.md','pyproject.toml','requirements-lock.txt','.gitignore','.gitattributes'])
    files.append(ROOT/'output/pdf/assignment4_report.pdf')
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    output=ROOT/'output/iems4-automl-source.zip'
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files): archive.write(p,Path('iems4-automl')/p.relative_to(ROOT))
        archive.writestr('iems4-automl/SHA256SUMS.json',json.dumps(hashes,indent=2)+'\n')
    print(f'Prepared local source/evidence ZIP: {output}; {len(files)} files')


if __name__=='__main__':main()
