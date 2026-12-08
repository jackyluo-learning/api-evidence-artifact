"""Validate all retained full states from an independent formal cloud restore.

CPU deserialization and RNG restoration only; does not train, infer or score.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess

def read(path):return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify_manifest(folder):
    entries=read(folder/'manifest.json')['files']
    for entry in entries:
        path=folder/entry['path'];path.resolve().relative_to(folder.resolve())
        assert path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256'],str(path)
    return len(entries)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();root=args.root;out=root/'artifacts/exposure_evidence_20261004';repo=root/'repo'
    audit=read(out/'audits/formal_completion.json');assert audit['integrity_passed'] and audit['scientific_cells']==9
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()=='897b6d3be8abcf37d01a6ce01a342c774fc909d4'
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo)
    data_files=0
    for entry in read(out/'data/manifest.json')['files']:
        path=out/'data'/entry['path'];path.resolve().relative_to(out.resolve())
        assert path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256'];data_files+=1
    import numpy as np
    import torch
    from safetensors.torch import load_file
    attempts=[];scientific=[];checkpoint_count=0
    for folder in sorted((out/'formal').glob('r*/M_E*/*/*')):
        terminal=folder/'completion.json'
        if not terminal.exists():terminal=folder/'failure.json'
        complete=read(terminal);identity=complete['identity'];arm=identity['arm']
        assert read(repo/'.ai/research/studies/exposure_evidence_20261004/configs/resolved'/('main_'+arm+'.json'))['config_hash']==identity['config_hash']
        verified_files=verify_manifest(folder)
        for name,key in [('train','training_sha256'),('queries','queries_sha256')]:
            assert sha(out/('data/formal/r%02d'%identity['replicate'])/(arm+'-'+name+'.jsonl'))==identity[key]
        checkpoints=[]
        for ckpt in sorted((folder/'checkpoints').iterdir()):
            verify_manifest(ckpt);meta=read(ckpt/'manifest.json')
            state=torch.load(ckpt/'state.pt',map_location='cpu',weights_only=False)
            adapter=load_file(str(ckpt/'adapter/adapter_model.safetensors'));update=meta['update']
            assert state['identity']==identity and state['update']==update and state['cursor']==4*update
            moments=list(state['optimizer']['state'].values())
            assert len(moments)==len(adapter)==112 and all(int(m['step'])==update for m in moments)
            assert all(torch.isfinite(t).all() for t in adapter.values())
            assert all(torch.isfinite(m[k]).all() for m in moments for k in ('exp_avg','exp_avg_sq'))
            assert sorted(tuple(t.shape) for t in adapter.values())==sorted(tuple(m['exp_avg'].shape) for m in moments)
            random.setstate(state['rng']['python']);np.random.set_state(state['rng']['numpy']);torch.set_rng_state(state['rng']['torch_cpu'])
            assert state['rng']['torch_cuda'] and all(x.dtype==torch.uint8 for x in state['rng']['torch_cuda'])
            checkpoints.append({'name':ckpt.name,'update':update,'cursor':state['cursor'],'adapter_tensors':len(adapter),
                'optimizer_states':len(moments),'CPU_rng_restored':True,'CUDA_rng_serialization_verified':True})
            checkpoint_count+=1
        if complete['run_status']=='completed':
            final=load_file(str(folder/'final_adapter/adapter_model.safetensors'));ck=load_file(str(folder/'checkpoints/final/adapter/adapter_model.safetensors'))
            assert final.keys()==ck.keys() and all(torch.equal(final[k],ck[k]) for k in final)
            if identity['role']=='scientific':scientific.append(identity['logical_run_id'])
        attempts.append({'attempt_id':identity['attempt_id'],'slurm_job_id':identity['slurm_job_id'],
            'run_status':complete['run_status'],'verified_files':verified_files,'checkpoints':checkpoints})
        print('RESTORE VERIFIED: r%d/%s/%s %s'%(identity['replicate'],arm,identity['role'],identity['slurm_job_id']),flush=True)
    assert len(scientific)==len(set(scientific))==9 and len(attempts)==12
    result={'passed':True,'scope':'Complete independent cloud archive byte restore, frozen Git/config/data verification, all retained adapters/optimizer checkpoints and CPU RNG deserialization. No GPU inference or fresh training.',
        'scientific_models':9,'terminal_attempts':len(attempts),'checkpoint_count':checkpoint_count,'verified_data_files':data_files,
        'optimizer_updates_executed':0,'attempts':attempts,'torch_version':torch.__version__,'numpy_version':np.__version__,
        'restored_root':str(root),'at':datetime.now(timezone.utc).isoformat()}
    assert not args.report.exists();args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='attempts'},indent=2),flush=True)

if __name__=='__main__':main()
