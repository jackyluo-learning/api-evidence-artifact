"""Study-local integrity, persistence and pinning without historical launch globals."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib,json,os,subprocess
ROOT=Path(__file__).resolve().parents[2]
HOME=ROOT/'.ai/research/studies/exposure_evidence_20261004'
SECRETS=('committee_eligible','conflict_review_required')
ARMS=('M_E00','M_E10','M_E01')
def require(condition,message):
    if not condition: raise RuntimeError(message)
def utc(): return datetime.now(timezone.utc).isoformat()
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)
def rows(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():yield json.loads(line)
def configuration(): return read(HOME/'configs/base.json'),read(HOME/'configs/seeds.json')
def output_root(): return Path(os.environ.get('EXPOSURE_OUTPUT',str(ROOT/'artifacts/exposure_evidence_20261004')))
def code_pin():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
def source_hash():
    paths=list((ROOT/'experiments/exposure_evidence').glob('*.py'))
    paths += [ROOT/'experiments/relational_schema/domain.py',ROOT/'experiments/relational_schema/common.py']
    paths += [p for p in (ROOT/'scripts/slurm/exposure_evidence').glob('*') if p.is_file()]
    return digest({str(p.relative_to(ROOT)):file_hash(p) for p in sorted(paths)})
def manifest(root):
    return [{'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in sorted(Path(root).rglob('*')) if p.is_file() and p.name!='manifest.json' and not p.name.endswith('.tmp')]
def opaque(prefix,namespace,index):
    n=int.from_bytes(hashlib.sha256(f'exposure_evidence_20261004|{namespace}|{prefix}|{index}'.encode()).digest()[:8],'big')%10**12
    return f'{prefix}_{n:012d}'
def config_hash(base,arm,pilot=False):
    c={'model':base['model'],'training':base['training'],'data':base['data'],'evaluation':base['evaluation'],'prompts':base['prompts'],'runtime':base['runtime'],'arm':arm,'arm_data':base['arms'][arm],'pilot':base['pilot'] if pilot else None}
    if c['pilot']:c['pilot']={k:v for k,v in c['pilot'].items() if k not in ('approved','proposed_total_accelerator_hours_ceiling')}
    return digest(c)
