"""Study CLI: no model import before role and budget gate."""
from __future__ import annotations
import argparse,json,os
from .common import HOME,read,require,output_root

def main():
 p=argparse.ArgumentParser(description='W1 exposure/evidence study; CPU gates precede model loading')
 p.add_argument('command',choices=['prepare','self-check','formal-check','pilot','forecast','collect','run','reproduce','analyze','backup'])
 p.add_argument('--study',default='exposure_evidence_20261004');p.add_argument('--config');p.add_argument('--seeds');p.add_argument('--seed',type=int);p.add_argument('--arm',choices=['M_E00','M_E10','M_E01'],default='M_E00');p.add_argument('--role',default='scientific');p.add_argument('--structure-only',action='store_true')
 p.add_argument('--output');p.add_argument('--resume-from')
 a=p.parse_args();require(a.study=='exposure_evidence_20261004','Unexpected study')
 if a.output:os.environ['EXPOSURE_OUTPUT']=a.output
 if a.command=='self-check':
  from .prepare import structure_fixture
  from .common import configuration
  r=structure_fixture(configuration()[0])
 elif a.command=='prepare':
  from .prepare import prepare
  tokenizer=None
  if not a.structure_only:
   from .runtime import tokenizer_for
   from .runtime import cpu_environment_and_license
   cpu_environment_and_license()
   tokenizer=tokenizer_for()
  r=prepare(a.config,a.seeds,tokenizer)
 elif a.command=='formal-check':
  from .formal import preflight
  r=preflight()
 elif a.command in ('run','reproduce'):
  require(a.role=='scientific' or (a.command=='reproduce' and a.role=='repro_check_only'),'Unsupported execution role')
  from .formal import execute
  r=execute(a.command,a.seed,a.arm,a.resume_from)
 elif a.command=='pilot':
  from .runtime import execute
  r=execute(a.command,a.seed,a.arm)
 elif a.command=='forecast':
  from .runtime import forecast
  r=forecast()
 elif a.command=='collect':
  from .runtime import collect
  r=collect()
 else:
  raise RuntimeError('Analysis/backup stage not enabled before scientific runs; use current phase gates')
 print(json.dumps(r,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
