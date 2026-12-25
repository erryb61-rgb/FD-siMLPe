"""Frozen S5 evaluation v1. No training or selection based on test metrics."""
import datetime
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
WS=D/"models/full_304/workspace"
sys.path[:0]=[str(WS),str(WS/"lib"),str(WS/"exps/fd_simlpe_h36m")]
from common import seed_all
from lib.models.fd_simlpe import FDSiMLPe,rollout
from lib.geometry.skeleton import JOINTS
from lib.datasets.fd_h36m import FDH36M,ACTIONS
from exps.fd_simlpe_h36m.config import DEFAULT
from exps.fd_simlpe_h36m.evaluate import evaluate,FRAMES,TIMES

ORDER=["simlpe","full_304","full_2026","full_888","lie_304","lie_2026","lie_888"]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    temp.replace(p)
def status(stage,**kw):
    save(D/"status.json",dict(stage=stage,time=datetime.datetime.now().astimezone().isoformat(),**kw))
def archive_lie():
    dst=D/"models/lie_888"
    run=D/"Lie_888/workspace/runs/lie"
    assert read(run/"status.json")==dict(state="completed",iteration=35000)
    assert len(list(run.glob("validation-*.json")))==7
    dst.mkdir(exist_ok=False)
    for folder in ("exps","lib"):
        shutil.copytree(D/"Lie_888/workspace"/folder,dst/"workspace"/folder,ignore=shutil.ignore_patterns("__pycache__"))
    best=read(run/"best.json")
    for p in (run/best["checkpoint"],run/"config.json",run/"best.json",run/"environment.json",run/f"validation-{best['iteration']}.json",run/"initial_rng_states.pth"):
        shutil.copy2(p,dst/p.name)
    save(dst/"archive_sha256.json",{str(p.relative_to(dst)):sha(p) for p in dst.rglob("*") if p.is_file()})
def load(name):
    folder=D/"models"/name
    if name=="simlpe":
        cfg=dict(DEFAULT,mode="baseline",device="cuda")
        model=FDSiMLPe(cfg)
        raw=torch.load(folder/"h36m_model_35000.pth",map_location="cpu",weights_only=True)
        state={k.replace("motion_transformer.transformer.","motion_mlp.mlps."):v for k,v in raw.items()}
        assert len(state)==len(raw)
        model.backbone.load_state_dict(dict(state,dct=model.backbone.dct),strict=True)
    else:
        best=read(folder/"best.json")
        ck=torch.load(folder/best["checkpoint"],map_location="cpu",weights_only=False)
        model=FDSiMLPe(ck["config"]);model.load_state_dict(ck["model"],strict=True)
        for rel,h in ck["source_sha256"].items():
            assert sha(folder/"workspace"/rel)==h,(name,rel)
            if rel.startswith(("lib/geometry","lib/models","lib/losses","lib/datasets","exps/baseline_h36m")):
                # full_888 has an inactive initialization option, checked below.
                if name=="full_888" and rel.endswith("fd_simlpe.py"):continue
                assert sha(WS/rel)==h,(name,rel)
    return model.cuda().eval()

@torch.no_grad()
def main():
    seed_all(888);torch.set_num_threads(4)
    assert not (D/"protocol/model_freeze_manifest.json").exists()
    archive_lie()
    old=(WS/"lib/models/fd_simlpe.py").read_text()
    new=(D/"models/full_888/workspace/lib/models/fd_simlpe.py").read_text()
    start=new.index("        if config.get('orthogonal_input_init'")
    end=new.index("        if self.mode in ('free_control'",start)
    assert new[:start]+new[end:]==old
    assert not read(D/"models/full_888/config.json")["orthogonal_input_init"]
    for name in ORDER[1:]:
        folder=D/"models"/name
        for rel,h in read(folder/"archive_sha256.json").items():assert sha(folder/rel)==h
    val=FDH36M(ROOT/"data","validation",50,25)
    fixed=torch.stack([val[i][0][:,JOINTS] for i in range(32)]).cuda()
    compatibility=[];modelmeta=[]
    for name in ORDER:
        m=load(name)
        before={k:v.clone() for k,v in m.state_dict().items()}
        x,_=rollout(m,fixed,25);y,_=rollout(m,fixed,25)
        assert x.shape==(32,25,22,3) and torch.isfinite(x).all()
        assert torch.equal(x,y)
        assert all(torch.equal(before[k],v) for k,v in m.state_dict().items())
        if name=="simlpe":
            sys.path.insert(0,str(WS/"exps/baseline_h36m"))
            from exps.baseline_h36m.model import siMLPe
            from easydict import EasyDict as E
            cfg=E(motion=E(dim=66,h36m_input_length_dct=50),motion_fc_in=E(temporal_fc=False),motion_fc_out=E(temporal_fc=False),motion_mlp=E(seq_len=50,hidden_dim=66,num_layers=48,with_normalization=True,spatial_fc_only=False,norm_axis="spatial"))
            original=siMLPe(cfg).cuda().eval()
            original.load_state_dict({k:v for k,v in m.backbone.state_dict().items() if k!="dct"},strict=True)
            hist=fixed.clone();parts=[];dct=m.backbone.dct
            for n in (10,10,5):
                pred=((dct.T@original(dct@hist.flatten(2)))[:,:n]+hist[:,-1:].flatten(2)).reshape(32,n,22,3)
                parts.append(pred);hist=torch.cat((hist[:,n:],pred),1)
            torch.testing.assert_close(torch.cat(parts,1),x,rtol=0,atol=0)
            save(D/"models/simlpe/config.json",dict(m.config,training_seed="unknown",training_config_provenance="inference architecture verified from strict state load; original training configuration unavailable"))
            shutil.copytree(WS/"exps/baseline_h36m",D/"models/simlpe/original_source",ignore=shutil.ignore_patterns("__pycache__"))
        if name=="lie_888":
            v=evaluate(m,torch.utils.data.DataLoader(val,batch_size=32),"cuda")
            expected=read(D/"models/lie_888/validation-35000.json")
            np.testing.assert_allclose(v["mpjpe_mm"],expected["mpjpe_mm"],atol=.001,rtol=0)
            save(D/"logs/lie888_s11_recomputed.json",v)
        folder=D/"models"/name
        cp=folder/("h36m_model_35000.pth" if name=="simlpe" else read(folder/"best.json")["checkpoint"])
        modelmeta.append(dict(name=name,checkpoint=str(cp.relative_to(D)),sha256=sha(cp),params=sum(p.numel() for p in m.parameters()),s11_mm=None if name=="simlpe" else read(folder/"best.json")["validation_mean_mm"]))
        compatibility.append(dict(name=name,shape=list(x.shape),finite=True,repeat_exact=True,state_unchanged=True,max_abs_m=float(x.abs().max())))
        del m
        print("Compatibility passed",name,flush=True)
    save(D/"logs/compatibility_check.json",compatibility)
    config=dict(version=1,order=ORDER,subject="S5",joint_ids=JOINTS,frames=FRAMES,times_ms=TIMES,rollout=[10,10,5],batch_size=32,action_equal=True,time_equal=True,fill_dst=[16,20,23,24,28,31],fill_src=[13,19,22,13,27,30],warmup=10,timing_repeats=30,timing_scope="CUDA resident same S11 batch, full 25-frame rollout, excludes transfers and loading",precision="float32, no autocast",script_sha256=sha(Path(__file__)),window_sha256=sha(D/"protocol/s5_test_window_manifest.json"))
    save(D/"protocol/evaluator_config.json",config)
    freeze=dict(created=datetime.datetime.now().astimezone().isoformat(),models=modelmeta,files={str(p.relative_to(D)):sha(p) for folder in ("models","protocol") for p in (D/folder).rglob("*") if p.is_file() and "__pycache__" not in str(p)},script_sha256=sha(Path(__file__)),selection="S11 only; complete frozen matrix; no S5-based decisions")
    save(D/"protocol/model_freeze_manifest.json",freeze)
    status("frozen_before_S5",S5_started=False)
    ds=FDH36M(ROOT/"data","test",50,25)
    manifest=read(D/"protocol/s5_test_window_manifest.json")
    assert len(ds)==manifest["samples"]
    for (seq,start,act),w in zip(ds.samples,manifest["windows"]):
        assert w["sequence"]==f"S5/{ACTIONS[act]}_{seq%2+1}" and w["start25hz"]==start
    for seq in manifest["sequences"]:
        assert sha(ROOT/("data/h3.6m/"+seq["sequence"]+".txt"))==seq["data_sha256"]
    loader=torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False)
    results=[];actions=[];eff=[]
    for meta in modelmeta:
        name=meta["name"];status("S5_running",active=name,S5_started=True)
        assert sha(Path(__file__))==freeze["script_sha256"]
        for rel,h in freeze["files"].items():assert sha(D/rel)==h,rel
        m=load(name)
        for _ in range(10):rollout(m,fixed,25)
        durations=[]
        torch.cuda.reset_peak_memory_stats()
        for _ in range(30):
            torch.cuda.synchronize();t=time.perf_counter();rollout(m,fixed,25);torch.cuda.synchronize()
            durations.append((time.perf_counter()-t)*1000/32)
        eff.append(dict(model=name,params=meta["params"],ms_per_sample_mean=np.mean(durations),ms_per_sample_sd=np.std(durations,ddof=1),peak_mb=torch.cuda.max_memory_allocated()/2**20,repeats=30,warmup=10,batch=32))
        xyz=[];errors=[];gt=[]
        state={k:v.clone() for k,v in m.state_dict().items()}
        for history,target,acts in loader:
            pred,_=rollout(m,history[:,:,JOINTS].cuda(),25)
            assert torch.isfinite(pred).all()
            target=target.cuda();filled=target.clone()
            filled[:,:,JOINTS]=pred
            filled[:,:,[16,20,23,24,28,31]]=filled[:,:,[13,19,22,13,27,30]]
            xyz.append(pred.cpu().numpy());gt.append(target.cpu().numpy())
            errors.append(((filled-target).norm(dim=-1).mean(-1)*1000).cpu().numpy())
        assert all(torch.equal(state[k],v) for k,v in m.state_dict().items())
        a,_=rollout(m,fixed,25);b,_=rollout(m,fixed,25);assert torch.equal(a,b)
        error=np.concatenate(errors)
        np.savez_compressed(D/f"predictions/{name}.npz",prediction=np.concatenate(xyz),error_mm=error)
        if name=="simlpe":np.save(D/"predictions/target_xyz_m.npy",np.concatenate(gt))
        means=[]
        for act in ACTIONS:
            mask=np.array([w["action"]==act for w in manifest["windows"]])
            values=error[mask][:,FRAMES].astype(float).mean(0);means.append(values)
            actions.append(dict(model=name,action=act,mean8_mm=values.mean(),**{str(t):v for t,v in zip(TIMES,values)}))
        vals=np.mean(means,0)
        results.append(dict(model=name,mean8_mm=vals.mean(),**{str(t):v for t,v in zip(TIMES,vals)}))
        save(D/f"results/{name}_metadata.json",dict(checkpoint_sha256=meta["sha256"],script_sha256=config["script_sha256"],window_sha256=config["window_sha256"],time=datetime.datetime.now().astimezone().isoformat(),timing_samples=durations))
        print("S5 finished",name,vals.mean(),flush=True)
        del m
    pd.DataFrame(results).to_csv(D/"results/per_seed_per_horizon.csv",index=False)
    pd.DataFrame(actions).to_csv(D/"results/per_seed_per_action.csv",index=False)
    pd.DataFrame(eff).to_csv(D/"results/efficiency.csv",index=False)
    save(D/"logs/environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),python=sys.version,gpu=torch.cuda.get_device_name(),deterministic=torch.are_deterministic_algorithms_enabled(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32))
    status("S5_evaluation_complete_report_pending",S5_started=True,models=ORDER)

if __name__=="__main__":
    try:main()
    except BaseException as e:
        status("failed",error=repr(e));raise
