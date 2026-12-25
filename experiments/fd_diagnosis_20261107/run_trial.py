"""Run a verified 35k trial, or use --check for a real-data backward pass."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

suite=Path(__file__).resolve().parent
root=suite.parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['damping','potential','lie'])
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    trial=suite/'trials'/args.mode
    ws=trial/'workspace'
    cfg=json.loads((trial/'config.json').read_text())
    for rel,digest in json.loads((trial/'manifest.json').read_text()).items():
        assert hashlib.sha256((trial/rel).read_bytes()).hexdigest()==digest,rel
    if args.check:
        sys.path[:0]=[str(ws),str(ws/'lib'),str(ws/'exps/fd_simlpe_h36m')]
        from common import seed_all
        from lib.datasets.fd_h36m import FDH36M
        from lib.geometry.skeleton import JOINTS
        from lib.models.fd_simlpe import FDSiMLPe
        from lib.losses.fd_losses import fd_loss
        from diagnosis_stats import record
        import torch
        seed_all(888); model=FDSiMLPe(cfg).cuda()
        helper=object.__new__(FDH36M)
        poses=helper._preprocess(str(root/'data/h3.6m/S1/walking_1.txt'))[:,JOINTS]/1000
        windows=torch.stack([poses[i:i+60] for i in range(4)]).cuda()
        hist=windows[:,:50]; result=model(hist)
        loss,parts=fd_loss(result,windows[:,50:],cfg); loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        aux=result['aux']
        if args.mode=='damping': assert aux['kappa'].count_nonzero()==0 and aux['damping'].min()>0
        if args.mode=='potential': assert aux['damping'].count_nonzero()==0 and aux['kappa'].min()>0
        if args.mode=='lie': assert 'omega' not in aux
        checks=trial/'preflight';checks.mkdir(exist_ok=True)
        record(checks,model,result,hist,{k:v.item() for k,v in parts.items()},0)
        (checks/'check.json').write_text(json.dumps(dict(passed=True,parameters=sum(p.numel() for p in model.parameters()),optimizer_updates=0,device=torch.cuda.get_device_name(0))))
        return
    assert json.loads((trial/'preflight/check.json').read_text())['passed']
    with (trial/'train_stdout.log').open('x') as stdout,(trial/'train_stderr.log').open('x') as stderr:
        subprocess.run([sys.executable,'-Bu','exps/fd_simlpe_h36m/train.py','--config',str(trial/'config.json')],cwd=ws,stdout=stdout,stderr=stderr,check=True)
    run=ws/cfg['output_dir']
    best=json.loads((run/'best.json').read_text())
    score=json.loads((run/f"validation-{best['iteration']}.json").read_text())
    with (trial/'selected_s11.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['time_ms','mpjpe_mm']);w.writerows(zip(score['time_ms'],score['mpjpe_mm']))

if __name__=='__main__': main()
