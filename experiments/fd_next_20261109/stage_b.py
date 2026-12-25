"""Prepare, check and sequentially train paired FD/Lie runs. S11 selection only."""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

S=Path(__file__).resolve().parent
ROOT=S.parents[1]
R=S/'results'
OLD=ROOT/'experiments/fd_diagnosis_20261107'
BASE=OLD/'trials/lie'
ORDER=[(seed,mode) for seed in (304,2026) for mode in ('full','lie')]
REF={'full':ROOT/'experiments/fd_chain_20261103/trials/full_control35k/workspace/runs/full_control35k','lie':BASE/'workspace/runs/lie'}
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(p)
def trial(seed,mode):return S/'trials'/f'B_{mode}_{seed}'
def config(t):return read(t/'config.json')
def target(t):return t/'workspace'/config(t)['output_dir']

def prepare():
    for seed,mode in ORDER:
        t=trial(seed,mode);ws=t/'workspace';ws.mkdir(parents=True,exist_ok=False)
        for folder in ['exps','lib','tests']:
            for p in (BASE/'workspace'/folder).rglob('*.py'):
                dest=ws/p.relative_to(BASE/'workspace');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        cfg=read(BASE/'config.json')
        cfg.update(mode=mode,seed=seed,data_root=str(ROOT/'data'),output_dir='runs/'+mode)
        save(t/'config.json',cfg)
        # Match augmentation RNG across architectures after their different head initialization.
        trainer=ws/'exps/fd_simlpe_h36m/train.py'
        code=trainer.read_text()
        anchor='    if resume:\n        checkpoint ='
        assert code.count(anchor)==1
        trainer.write_text(code.replace(anchor,"    torch.manual_seed(config['seed'])  # paired data augmentation stream\n"+anchor))
        save(t/'source_manifest.json',{str(p.relative_to(t)):digest(p) for p in t.rglob('*') if p.is_file()})
        subprocess.run([sys.executable,'-B',str(S/'stage_b.py'),'check',str(seed),mode],check=True)
    summary()

def check(seed,mode):
    import torch
    t=trial(seed,mode);ws=t/'workspace'
    sys.path[:0]=[str(ws),str(ws/'lib'),str(ws/'exps/fd_simlpe_h36m')]
    from common import seed_all
    from lib.datasets.fd_h36m import FDH36M
    from lib.geometry.skeleton import JOINTS
    from lib.models.fd_simlpe import FDSiMLPe,rollout
    from lib.losses.fd_losses import fd_loss
    from diagnosis_stats import record
    cfg=config(t);seed_all(seed)
    helper=object.__new__(FDH36M); seq=helper._preprocess(str(ROOT/'data/h3.6m/S1/walking_1.txt'))[:,JOINTS]/1000
    batch=torch.stack([seq[i:i+60] for i in range(4)])
    cpu=FDSiMLPe(cfg); gpu=FDSiMLPe(cfg).cuda();gpu.load_state_dict(cpu.state_dict())
    predictions=[]
    for model,data in [(cpu,batch),(gpu,batch.cuda())]:
        pred=model(data[:,:50]);loss,parts=fd_loss(pred,data[:,50:],cfg);loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        with torch.no_grad():predictions.append(rollout(model,data[:,:50],25)[0].cpu())
    torch.testing.assert_close(*predictions,rtol=1e-4,atol=1e-5)
    record(t,gpu,pred,batch[:,:50],{k:v.item() for k,v in parts.items()},0)
    (t/'gradient_dynamics_stats.jsonl').rename(t/'preflight_stats.jsonl')
    save(t/'preflight.json',dict(passed=True,seed=seed,mode=mode,updates=0,params=sum(p.numel() for p in gpu.parameters()),gpu=torch.cuda.get_device_name(),torch=torch.__version__,numpy=np.__version__,cudnn=torch.backends.cudnn.version(),cuda=torch.version.cuda))

def summary():
    rows=[];cost=[];idx=[]
    datahash=digest(S/'protocol_manifest.json')
    for seed in [888,304,2026]:
        for mode in ['full','lie']:
            t=trial(seed,mode);run=REF[mode] if seed==888 else target(t)
            complete=(run/'status.json').exists() and read(run/'status.json')['state']=='completed'
            cpname=read(run/'best.json')['checkpoint'] if complete else ''
            cfgpath=(run/'config.json' if seed==888 else t/'config.json')
            src=(run/'environment.json' if seed==888 else t/'source_manifest.json')
            idx.append(dict(experiment_id=f'{mode}_{seed}',variant=mode,seed=seed,config_hash=digest(cfgpath),source_manifest_hash=digest(src),protocol_manifest_hash=datahash,train_updates=35000,checkpoint=str((run/cpname).relative_to(ROOT)) if cpname else '',selection_split='S11',selection_metric='mean8_mm',status='completed' if complete else 'running' if (run/'train.jsonl').exists() else 'pending'))
            if not complete:continue
            b=read(run/'best.json');v=read(run/f"validation-{b['iteration']}.json")
            vals=v['mpjpe_mm'];np.testing.assert_allclose(np.mean(vals),b['validation_mean_mm'])
            rows.append(dict(variant=mode,seed=seed,s11_mean8_mm=np.mean(vals),best_step=b['iteration'],**{f'ms{i}':x for i,x in zip(v['time_ms'],vals)}))
            log=json.loads((run/'train.jsonl').read_text().splitlines()[-1])
            cost.append(dict(variant=mode,seed=seed,device=read(run/'environment.json')['gpu'],train_updates=log['iteration'],train_seconds=log['elapsed_seconds'],params=v['parameters'],trainable_params=v['parameters'],peak_eval_mb=v['peak_allocated_mb'],inference_ms_per_sample=v['milliseconds_per_sample'],microbatch=32))
    pd.DataFrame(idx).to_csv(R/'experiments_index.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(R/'metrics_per_seed.csv',index=False); pd.DataFrame(cost).to_csv(R/'compute_cost.csv',index=False)
    a=df[df.variant=='full'].set_index('seed'); b=df[df.variant=='lie'].set_index('seed')
    diff=(a[['s11_mean8_mm']+[c for c in df if c.startswith('ms')]]-b[['s11_mean8_mm']+[c for c in df if c.startswith('ms')]]).dropna()
    diff.to_csv(R/'paired_per_seed.csv')
    if len(diff)==3:
        d=diff.s11_mean8_mm;early=diff[['ms80','ms160','ms320','ms400']].mean(axis=1)
        passes=(d>=.5).sum()>=2 and (early>0).all() and (diff.ms1000>0).all() and (d>0).all() and d.mean()>=.5
        decision='B-pass' if passes else 'B-fail' if (d<=0).all() else 'B-ambiguous'
        # Student t interval, df=2, only three independent seed pairs.
        span=4.30265273*d.std()/np.sqrt(3)
        save(R/'B_decision.json',dict(decision=decision,mean=d.mean(),sd=d.std(),minimum=d.min(),maximum=d.max(),approx_t95=[d.mean()-span,d.mean()+span],first_block=early.tolist(),seeds=diff.index.tolist(),split='S11',next_review='C matched regularization/budget' if passes else 'review seed variability and D1'))

def queue():
    with (S/'queue_started.json').open('x') as f:json.dump(dict(pid=os.getpid(),order=ORDER),f)
    state={'pid':os.getpid(),'completed':[]}
    def update(**kw):
        state.update(kw,updated=datetime.datetime.now().astimezone().isoformat());save(S/'queue_status.json',state)
    try:
        for seed,mode in ORDER:
            t=trial(seed,mode)
            assert read(t/'preflight.json')['passed']
            for rel,h in read(t/'source_manifest.json').items():assert digest(t/rel)==h,rel
            update(active=t.name,state='training')
            with (t/'train_stdout.log').open('x') as o,(t/'train_stderr.log').open('x') as e:
                subprocess.run([sys.executable,'-Bu','exps/fd_simlpe_h36m/train.py','--config',str(t/'config.json')],cwd=t/'workspace',stdout=o,stderr=e,check=True)
            assert read(target(t)/'status.json')==dict(state='completed',iteration=35000)
            state['completed'].append(t.name);summary()
        update(active=None,state='completed')
    except BaseException as error:
        update(state='failed',error=repr(error));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','check','queue','summary']);parser.add_argument('seed',nargs='?',type=int);parser.add_argument('mode',nargs='?')
    args=parser.parse_args()
    if args.action=='check':check(args.seed,args.mode)
    else:globals()[args.action]()
