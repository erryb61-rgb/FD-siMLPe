"""S11 baseline recomputation and gradient attribution on fixed S1 batch."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
S=Path(__file__).resolve().parent
ROOT=S.parents[1];WS=S/"template"
sys.path[:0]=[str(WS),str(WS/"lib"),str(WS/"exps/fd_simlpe_h36m")]
from common import seed_all
from lib.datasets.fd_h36m import FDH36M
from lib.geometry.skeleton import JOINTS
from lib.models.fd_simlpe import FDSiMLPe
from lib.losses.fd_losses import fd_loss
from exps.fd_simlpe_h36m.evaluate import evaluate
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
def main():
    seed_all(304);torch.set_num_threads(4)
    out=S/"diagnostics";out.mkdir(exist_ok=True)
    ds=FDH36M(ROOT/"data","validation",50,25)
    helper=object.__new__(FDH36M)
    seq=helper._preprocess(str(ROOT/"data/h3.6m/S1/walking_1.txt")).float()[:,JOINTS]/1000
    batch=torch.stack([seq[i:i+60] for i in (0,75,150,225)]).cuda()
    save(out/"fixed_batch.json",dict(subject="S1",sequence="walking_1",starts=[0,75,150,225],input=50,target=10,augmentation=False))
    rows=[];verification=[]
    for seed in (304,2026):
        run=ROOT/f"experiments/fd_next_20261109/trials/B_full_{seed}/workspace/runs/full"
        cfg=read(run/"config.json")
        model=FDSiMLPe(cfg).cuda()
        for step in (5000,15000,35000):
            cp=run/f"model-iter-{step}.pth"
            checkpoint=torch.load(cp,map_location="cpu",weights_only=False)
            model.load_state_dict(checkpoint["model"])
            result=model(batch[:,:50]);_,parts=fd_loss(result,batch[:,50:],cfg)
            parameters=list(model.parameters())
            names=[n for n,_ in model.named_parameters()]
            grad={}
            for name,loss in parts.items():
                if name=="total":continue
                gs=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
                chunks={"control":[],"roots":[],"history_head":[]}
                for pname,p,g in zip(names,parameters,gs):
                    g=torch.zeros_like(p) if g is None else g
                    if pname.startswith("backbone.motion_fc_out"):
                        chunks["control"].append(g[:3*model.k].flatten())
                        chunks["roots"].append(g[3*model.k:].flatten())
                    elif pname.startswith("dynamics_head"):chunks["history_head"].append(g.flatten())
                weight={"xyz":1,"velocity":cfg["lambda_velocity"],"control":cfg["lambda_control"],"control_smooth":cfg["lambda_control_smooth"]}[name]
                grad[name]={k:torch.cat(v)*weight for k,v in chunks.items()}
            for loss in grad:
                for branch,g in grad[loss].items():
                    ref=grad["xyz"][branch]
                    cosine=float(torch.dot(g,ref)/(g.norm()*ref.norm()).clamp_min(1e-20))
                    rows.append(dict(seed=seed,step=step,loss=loss,branch=branch,raw_loss=float(parts[loss]),weighted_grad_norm=float(g.norm()),cosine_to_xyz=cosine))
            if step==35000:
                score=evaluate(model,torch.utils.data.DataLoader(ds,batch_size=32),"cuda")
                expected=read(run/"validation-35000.json")
                diff=float(np.max(np.abs(np.array(score["mpjpe_mm"])-expected["mpjpe_mm"])))
                assert diff<=.001
                verification.append(dict(seed=seed,max_horizon_difference_mm=diff,checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest()))
            print("diagnosed",seed,step,flush=True)
        del model
    save(out/"gradient_attribution.json",rows);save(out/"baseline_recomputed.json",verification)
    save(out/"decision.json",dict(status="passed",regularization_sweep="exploratory; test all eight as preregistered",note="Fixed-batch gradients are observations, not proof of causal performance gains"))
if __name__=="__main__":main()
