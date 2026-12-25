"""S11 paired frozen inference and first-block integrator sensitivity."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parents[1]
OUT = SUITE / "results"
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT), str(ROOT / "lib"), str(ROOT / "exps/fd_simlpe_h36m")]
from common import seed_all
from lib.models.fd_simlpe import FDSiMLPe, rollout
from lib.models.fd_dynamics import integrate
from lib.geometry.skeleton import JOINTS
from lib.geometry.so3 import swing
from lib.datasets.fd_h36m import FDH36M, ACTIONS
from exps.fd_simlpe_h36m.evaluate import FRAMES, TIMES

RUNS = {
    "fd": ROOT / "experiments/fd_chain_20261103/trials/full_control35k/workspace/runs/full_control35k",
    "lie": ROOT / "experiments/fd_diagnosis_20261107/trials/lie/workspace/runs/lie",
}
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, data): p.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
def arr(v): return v.detach().cpu().numpy()
def filled(pred, target):
    x=target.clone()
    x[:,:,JOINTS]=pred
    x[:,:,[16,20,23,24,28,31]]=x[:,:,[13,19,22,13,27,30]]
    return x

@torch.no_grad()
def collect():
    seed_all(888)
    torch.set_num_threads(4)
    ds=FDH36M(ROOT/"data","validation",50,25)
    models={}; hashes={}; configs={}
    for name,run in RUNS.items():
        cp=run/read(run/"best.json")["checkpoint"]
        state=torch.load(cp,map_location="cpu",weights_only=False)
        model=FDSiMLPe(state["config"]).cuda().eval()
        model.load_state_dict(state["model"])
        models[name]=model; hashes[name]=sha(cp); configs[name]=sha(run/"config.json")
        for rel,h in state["source_sha256"].items():
            if rel.replace('\\','/').startswith(('lib/models/','lib/geometry/','lib/datasets/','exps/baseline_h36m/')):
                assert sha(ROOT/rel)==h,rel
    data={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'data/h3.6m').glob('S*/*.txt'))}
    git=subprocess.run(['git','status','--porcelain','--branch'],cwd=ROOT,capture_output=True,text=True)
    manifest=dict(root=str(ROOT),git=(git.stdout or git.stderr).strip(),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),seed=888,workers=0,eval_split='S11',data=data,checkpoints=hashes,configs=configs,source={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'lib/datasets/fd_h36m.py',ROOT/'lib/utils/misc.py',ROOT/'exps/fd_simlpe_h36m/evaluate.py',Path(__file__)]},joint_ids=JOINTS,rollout=[10,10,5],units=['m','mm'],samples=len(ds))
    with (SUITE/'protocol_manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2)
    parts=defaultdict(list); ids=[]; drows=[]; counts=Counter()
    s=models['fd'].skeleton; parents,children=zip(*s.edges)
    for offset,(history,target,actions) in enumerate(torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False)):
        x=history[:,:,JOINTS].cuda(); target=target.cuda()
        for i,a in enumerate(actions.tolist()):
            seq,start,act=ds.samples[offset*64+i]; assert act==a
            key=f'S11/{ACTIONS[a]}/{seq%2+1}/{start}';counts[key]+=1
            ids.append(dict(sample_id=f'{key}/{counts[key]}',subject='S11',action=ACTIONS[a],sequence_id=f'S11/{ACTIONS[a]}/{seq%2+1}',start_frame=start))
        parts['history_speed'].append(arr((x[:,1:]-x[:,:-1]).norm(dim=-1).mean((1,2))*25))
        parts['gt'].append(arr(target[:,FRAMES]))
        enc=models['fd'].encoder(x); mask=enc['edge_valid']
        parts['valid'].append(arr(mask))
        for name,m in models.items():
            pred,blocks=rollout(m,x,25)
            parts[name+'_xyz'].append(arr(pred[:,FRAMES]))
            parts[name+'_err'].append(arr((filled(pred,target)-target).norm(dim=-1)*1000))
            prev=torch.cat([x[:,-1:],pred[:,:-1]],1)
            gt=target[:,:,JOINTS]; gtprev=torch.cat([x[:,-1:],gt[:,:-1]],1)
            parts[name+'_vel'].append(arr(((pred-prev)-(gt-gtprev)).norm(dim=-1).mean(-1)*25000))
            u=torch.cat([v['u'] for v in blocks],1)
            true_u=torch.nn.functional.normalize(gt[:,:,children]-gt[:,:,parents],dim=-1)
            parts[name+'_angle_deg'].append(arr(torch.rad2deg(torch.acos((u*true_u).sum(-1).clamp(-1,1)))))
            parts[name+'_length_mm'].append(arr(((pred[:,:,children]-pred[:,:,parents]).norm(dim=-1)-enc['context']['lengths'][:,None]).abs().mean(-1)*1000))
            owner={i:i for i in s.roots}
            for p,c in s.edges:owner[c]=owner[p]
            origins=[owner[i] for i in range(22)]
            parts[name+'_aligned_mm'].append(arr(((pred-pred[:,:,origins])-(gt-gt[:,:,origins])).norm(dim=-1).mean(-1)*1000))
            parts[name+'_roots_mm'].append(arr((pred[:,:,s.roots]-gt[:,:,s.roots]).norm(dim=-1).mean(-1)*1000))
            if name=='lie':
                before=torch.cat((enc['u'][:,-1:],u[:,:-1]),1)
                increments,valid=swing(before,u)
                parts['lie_swing_speed'].append(arr(increments.norm(dim=-1)*25))
                continue
            for key in ['energy','energy_residual','active_power','damping_power','projected_control','removed_control','omega','controls_raw']:
                parts['fd_'+key].append(arr(torch.cat([v[key] for v in blocks],1)))
            parts['fd_horizontal'].append(arr((torch.cat([v['omega'] for v in blocks],1)*u).sum(-1).abs()))
            a=blocks[0]; prev_xyz=pred[:,:10]; base_xyz=prev_xyz
            for n in [1,2,4]:
                torch.cuda.synchronize(); tic=time.perf_counter()
                st=integrate(enc['u'][:,-1],enc['omega'][:,-1],a['controls_raw'],a['damping'],a['kappa'],a['preferred_cos'],s.pairs,.04,n,mask)
                torch.cuda.synchronize(); ms=(time.perf_counter()-tic)*1000
                xyz=s.reconstruct(st['u'],enc['context']['lengths'],base_xyz[:,:,s.roots])
                err=(filled(xyz,target[:,:10])-target[:,:10]).norm(dim=-1).mean(-1)*1000
                diff=(xyz-prev_xyz).norm(dim=-1)*1000
                parts[f'sub{n}_trajectory_delta_mm'].append(arr(diff))
                for t in range(10):
                    drows.append([n,t+1,err[:,t].mean().item(),diff[:,t].mean().item(),st['energy_residual'].reshape(len(x),10,n)[:,t].sum(-1).abs().mean().item(),ms,st['unit_error'].item(),st['horizontal_error'].item(),st['omega'][:,t].norm(dim=-1).max().item(),((xyz[:,:,children]-xyz[:,:,parents]).norm(dim=-1)-enc['context']['lengths'][:,None]).abs()[:,t].mean().item()*1000])
                prev_xyz=xyz
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    for name in models:
        ref=read(RUNS[name]/'validation-35000.json')['mpjpe_mm']
        np.testing.assert_allclose(arrays[name+'_err'][:,FRAMES].astype('float64').mean((0,2)),ref,atol=.001,rtol=0)
    np.savez_compressed(OUT/'sample_arrays.npz',**arrays)
    pd.DataFrame(ids).to_csv(OUT/'windows.csv',index=False)
    t=pd.DataFrame(drows,columns=['substeps','frame','true_legacy32_mm','delta_vs_previous_mm','abs_energy_residual','batch_integrator_ms','unit_error_peak','horizontal_error_peak','omega_peak','length_error_mm'])
    t.to_csv(OUT/'D1_batches.csv',index=False)
    t.groupby(['substeps','frame']).mean().to_csv(OUT/'D1_by_frame.csv')

if __name__=='__main__':collect()
