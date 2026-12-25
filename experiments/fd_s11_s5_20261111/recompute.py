"""Recompute each S11 window, verify historical action scores, archive aligned poses."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

S = Path(__file__).resolve().parent
B = S.parent / "fd_next_20261109"
ROOT = S.parents[1]
P = S / "protocol"
D = S / "diagnostics"
for folder in (P,D): folder.mkdir(exist_ok=True)
ws = B / "trials/B_lie_304/workspace"
sys.path[:0] = [str(ws),str(ws/"lib"),str(ws/"exps/fd_simlpe_h36m")]
from common import seed_all
from lib.datasets.fd_h36m import FDH36M, SPLITS, ACTIONS
from lib.models.fd_simlpe import FDSiMLPe, rollout
from lib.geometry.skeleton import JOINTS
from exps.fd_simlpe_h36m.evaluate import FRAMES, TIMES

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path): return json.loads(path.read_text(encoding="utf-8"))
def save(path,obj): path.write_text(json.dumps(obj,indent=2),encoding="utf-8")

@torch.no_grad()
def run():
    seed_all(304)
    torch.set_num_threads(4)
    assert SPLITS == {"train":("S1","S6","S7","S8","S9"),"validation":("S11",),"test":("S5",)}
    windows=pd.read_csv(B/"results/windows.csv")
    ds=FDH36M(ROOT/"data","validation",50,25)
    assert len(ds)==len(windows)==3840 and windows.sample_id.is_unique
    for (seq,start,act),row in zip(ds.samples,windows.itertuples()):
        assert (row.sequence_id,row.start_frame,row.subject)==(f"S11/{ACTIONS[act]}/{seq%2+1}",start,"S11")
    windows.to_csv(P/"s11_windows_manifest.csv",index=False)
    files=["exps/fd_simlpe_h36m/test.py","exps/fd_simlpe_h36m/evaluate.py","lib/datasets/fd_h36m.py","lib/datasets/h36m_eval.py","lib/utils/misc.py"]
    save(P/"eval_protocol.json",dict(route="A",split=SPLITS,frames_zero_based=FRAMES,times_ms=TIMES,joints=JOINTS,action_order=ACTIONS,sha256={p:sha(ws/p) for p in files},manifest_sha256=sha(P/"s11_windows_manifest.csv"),tolerance_mm=0.001))
    checks=[]
    for seed in (304,2026):
        for mode in ("full","lie"):
            tag=f"{mode}_{seed}"
            run=B/f"trials/B_{tag}/workspace/runs/{mode}"
            path=run/read(run/"best.json")["checkpoint"]
            ck=torch.load(path,map_location="cpu",weights_only=False)
            for rel,h in ck["source_sha256"].items():
                if not rel.endswith("train.py"): assert sha(ws/rel)==h,rel
            save(P/f"{tag}_locked.yaml",ck["config"])
            model=FDSiMLPe(ck["config"]).cuda().eval()
            model.load_state_dict(ck["model"])
            errors=[]; poses=[]; truth=[]
            for history,target,_ in torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False):
                pred,_=rollout(model,history[:,:,JOINTS].cuda(),25)
                target=target[:,FRAMES].cuda()
                selected=pred[:,FRAMES]
                filled=target.clone()
                filled[:,:,JOINTS]=selected
                filled[:,:,[16,20,23,24,28,31]]=filled[:,:,[13,19,22,13,27,30]]
                errors.extend(((filled-target).norm(dim=-1).mean(-1)*1000).cpu().numpy())
                poses.extend(selected.cpu().numpy())
                truth.extend(target[:,:,JOINTS].cpu().numpy())
            values=np.asarray(errors)
            expected=read(run/"validation-35000.json")["per_action_mm"]
            diff=max(np.abs(values[windows.action==a].astype(float).mean(0)-expected[a]).max() for a in ACTIONS)
            assert diff<=0.001,(tag,diff)
            np.savez_compressed(D/f"{tag}.npz",errors=values,poses=poses)
            if tag=="full_304": np.save(D/"s11_target.npy",truth)
            checks.append(dict(model=tag,checkpoint_sha256=sha(path),max_action_horizon_difference_mm=diff))
            print(tag,diff,flush=True)
    save(P/"C0_verified.json",checks)
if __name__=="__main__": run()
