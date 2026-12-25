from pathlib import Path
import argparse, json, sys, subprocess, statistics
base = Path(__file__).resolve().parent
exp = base/'exps/fd_simlpe_h36m'
sys.path.insert(0, str(exp))
from common import seed_all
import torch
from exps.fd_simlpe_h36m.config import DEFAULT, device_name
from lib.models.fd_simlpe import FDSiMLPe, rollout
from lib.losses.fd_losses import fd_loss
from lib.datasets.fd_h36m import annotation_dir, ACTIONS, SPLITS

kinds = 'D R1 R2 R3 R4 C1 C2 C3 C4'.split()
p = argparse.ArgumentParser()
p.add_argument('task', choices=['check','smoke','pilot','train','report','all','diagnose'])
p.add_argument('models', nargs='*', choices=None)
p.add_argument('--seed', type=int, default=2026)
p.add_argument('--device', default='auto')
p.add_argument('--data', type=Path, default=base.parent/'data')
p.add_argument('--roll', action='store_true')
p.add_argument('--gpus')
a = p.parse_args()
if a.task=='all' and (a.models or a.seed!=2026):
    p.error('all uses the predefined model and seed schedule')
if a.task in ('all','train'):
    size = 6 if a.task=='all' else min(6,len(a.models))
    if a.gpus or a.device=='auto':
        ids = [int(i) for i in a.gpus.split(',')] if a.gpus else list(range(size))
        if len(ids)<size or any(i<0 or i>=torch.cuda.device_count() for i in ids):
            p.error('Provide enough valid GPU slots with --gpus')
        devices = [f'cuda:{i}' for i in ids]
    elif size==1:
        devices = [a.device]
    else:
        p.error('Use --gpus for multiple jobs')
if any(k not in kinds for k in a.models) or len(set(a.models)) != len(a.models):
    p.error('Choose distinct names from '+str(kinds))
if a.task in ('train','pilot') and not a.models:
    p.error('Specify model name(s)')
data = a.data.resolve()
runs = base/('runs_roll' if a.roll else 'runs')
device = device_name(a.device)
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def folder(k, seed):
    return runs/f'{k}_{seed}'
def cfg(k):
    c = dict(DEFAULT, mode='lie_plus', dual_branch=True, hidden_dim=204,
             prior_decay_mode='learnable', num_hypotheses=4, fusion='learnable',
             lambda_branch_wta=.1, gcn_every=1, gcn_layers=1,
             branch2_group_nodes=22, branch2_input_dim=66, branch2_c_per_node=9,
             branch2_global=6, seed=a.seed, data_root=str(data), device=device,
             output_dir=str(folder(k,a.seed)), lr_schedule='step', grad_clip='Infinity',
             iterations=35000, lr_drop=30000, learning_rate=.0003, learning_rate_after=.00001,
             batch_size=32, accumulation_steps=8, num_workers=0, save_every=5000)
    if k != 'D':
        c.update(anchor=k, ctx=64, lambda_delta=.001, k_low=5)
    if a.roll:
        c.update(rollout_train=True, train_target_length=25, train_segments=[10,10,5],
                 long_horizon_alpha=0., scheduled_sampling_p_end=30000)
    return c

def completed(k, seed):
    d = folder(k, seed)
    if read(d/'status.json')['state'] != 'completed':
        raise RuntimeError(str(d))
    best = read(d/'best.json')
    score = read(d/f"validation-{best['iteration']}.json")['mpjpe_mm']
    return d/best['checkpoint'], [statistics.mean(v) for v in (score,score[:4],score[4:])]

def report(k):
    rows = []
    for s in (2026,304,888):
        if not (folder(k,s)/'status.json').exists():
            print(k,s,'missing')
            continue
        _, values = completed(k,s)
        _, ref = completed('D',s)
        diff = [x-y for x,y in zip(values,ref)]
        print(k,s,'all/short/long',values,'delta',diff)
        rows.append((values,diff))
    if len(rows) == 3:
        print(k,'mean',statistics.mean(x[0] for x,_ in rows),
              'paired delta',statistics.mean(y[0] for _,y in rows),
              'wins',sum(y[0]<0 for _,y in rows))
    return rows

def smoke(k):
    import io
    from train import training_forward
    seed_all(a.seed)
    c = cfg(k)
    m = FDSiMLPe(c).to(device).eval()
    ref = FDSiMLPe(cfg('D')).to(device).eval()
    state = m.state_dict()
    ref.load_state_dict({key:state[key] for key in ref.state_dict()}, strict=True)
    x = torch.randn(2,50,22,3,device=device)*.15
    target = torch.randn(2,25 if a.roll else 10,22,3,device=device)*.15
    with torch.no_grad():
        for h in (5,10,25):
            y = rollout(m,x,h)[0]
            torch.testing.assert_close(y,rollout(ref,x,h)[0],atol=1e-5,rtol=1e-5)
    opt = torch.optim.Adam(m.parameters(),lr=.0003)
    m.train()
    for i in range(1,4):
        opt.zero_grad(set_to_none=True)
        out = training_forward(m,x,target,c,i)
        loss, _ = fd_loss(out,target,c)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if k != 'D':
            assert any(v.grad is not None and v.grad.abs().sum().item()>0
                       for name,v in m.named_parameters() if name not in ref.state_dict())
        opt.step()
    buf = io.BytesIO()
    torch.save(m.state_dict(),buf)
    buf.seek(0)
    clone = FDSiMLPe(c).to(device).eval()
    clone.load_state_dict(torch.load(buf,map_location=device,weights_only=True))
    with torch.no_grad():
        m.eval()
        y = rollout(m,x,25)[0]
        torch.testing.assert_close(y,rollout(clone,x,25)[0])
        parents, children = zip(*m.skeleton.edges)
        lengths = (x[:,:,children]-x[:,:,parents]).norm(dim=-1).sort(1).values[:,24:25]
        torch.testing.assert_close((y[:,:,children]-y[:,:,parents]).norm(dim=-1),
                                   lengths.expand(-1,25,-1),atol=1e-5,rtol=1e-5)
        if k != 'D':
            m.dual.enabled = False
            assert (y-rollout(m,x,25)[0]).abs().max().item()>0
    print('PASS',k, sum(v.numel() for v in m.parameters()),flush=True)

@torch.no_grad()
def diagnose():
    from lib.datasets.fd_h36m import FDH36M
    from lib.geometry.skeleton import JOINTS
    from torch.nn.functional import normalize
    path,_ = completed('D',a.seed)
    m = FDSiMLPe(cfg('D')).to(device).eval()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    sk = m.skeleton
    pa,ch = zip(*sk.edges)
    trunk = torch.tensor([JOINTS[j] in (12,13,14,15) for j in ch],device=device)
    sums = torch.zeros(15,4,25,dtype=torch.float64)
    count = torch.zeros(15)
    ds = FDH36M(data,'validation',50,25)
    for x,y,ids in torch.utils.data.DataLoader(ds,batch_size=32):
        x,y = x[:,:,JOINTS].to(device),y.to(device)
        gt = y[:,:,JOINTS]
        pred = rollout(m,x,25)[0]
        def dirs(z):
            return normalize(z[:,:,ch]-z[:,:,pa],dim=-1,eps=1e-7)
        u,v = dirs(pred),dirs(gt)
        lengths = (x[:,:,ch]-x[:,:,pa]).norm(dim=-1).sort(1).values[:,24]
        roots = pred[:,:,sk.roots]
        variants = [pred,sk.reconstruct(u,lengths,gt[:,:,sk.roots]),
                    sk.reconstruct(v,lengths,roots),
                    sk.reconstruct(torch.where(trunk[None,None,:,None],v,u),lengths,roots)]
        for i,z in enumerate(variants):
            filled = y.clone()
            filled[:,:,JOINTS] = z
            filled[:,:,[16,20,23,24,28,31]] = filled[:,:,[13,19,22,13,27,30]]
            err = (filled-y).norm(dim=-1).mean(-1)*1000
            sums[:,i].index_add_(0,ids,err.cpu().double())
        count.index_add_(0,ids,torch.ones_like(ids,dtype=count.dtype))
    assert count.min()>0
    values = (sums/count[:,None,None]).mean(0)[:,[1,3,7,9,13,17,21,24]]
    print('D0/D1/D2/D3 (mm)',values.tolist())

def batch(jobs):
    import math
    from concurrent.futures import ThreadPoolExecutor
    if not 1 <= len(jobs) <= 6 or len(set(jobs)) != len(jobs):
        raise ValueError(jobs)
    runs.mkdir(exist_ok=True)
    def worker(item, testing):
        i, (k, seed) = item
        dev = devices[i]
        d = folder(k,seed)
        def launch(cmd, phase):
            with (runs/f'{d.name}.{phase}.log').open('ab') as log:
                print(phase,d.name,dev,flush=True)
                subprocess.run([sys.executable,'-u',*map(str,cmd)],stdout=log,
                               stderr=subprocess.STDOUT,check=True)
        if not testing:
            c = dict(cfg(k),seed=seed,device=dev,output_dir=str(d))
            file = runs/f'{d.name}.json'
            if not d.exists():
                if file.exists() and read(file)!=c:
                    raise ValueError(file)
                if not file.exists():
                    with file.open('x',encoding='utf-8') as f:
                        json.dump(c,f,indent=2)
                launch([exp/'train.py','--config',file],'train')
            saved = read(d/'config.json')
            if any(saved.get(key)!=v for key,v in c.items()
                   if key not in ('device','data_root','output_dir')):
                raise ValueError(f'Config mismatch: {d}')
            ck, scores = completed(k,seed)
            if not ck.is_file() or not all(map(math.isfinite,scores)):
                raise RuntimeError(d)
            return scores[0]
        ck,_ = completed(k,seed)
        result = d/'S5.json'
        if not result.exists():
            launch([exp/'test.py','--model-pth',ck,'--split','test',
                    '--data-root',data,'--device',dev,'--output',result],'S5')
        record = read(result)
        values = record['mpjpe_mm']
        if (record['split']!='test' or Path(record['checkpoint']).name!=ck.name
            or record['iteration']!=read(d/'best.json')['iteration']
            or len(values)!=8 or not all(map(math.isfinite,values))):
            raise ValueError(result)
        print('S5',d.name,statistics.mean(values),flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        scores = list(pool.map(lambda item:worker(item,False),enumerate(jobs)))
        print('All training completed. Starting S5.',flush=True)
        list(pool.map(lambda item:worker(item,True),enumerate(jobs)))
    return dict(zip(jobs,scores))

def schedule():
    if a.task=='train':
        for i in range(0,len(a.models),6):
            batch([(k,a.seed) for k in a.models[i:i+6]])
        return
    scores = {}
    for group in (['D','R1','R2','C1','C2','R3'],['R4','C3','C4']):
        scores.update(batch([(k,2026) for k in group]))
    winner = min(kinds[1:], key=lambda k:scores[k,2026])
    print('S11 winner',winner,scores[winner,2026],flush=True)
    batch([(k,s) for s in (304,888) for k in ('D',winner)])
    report(winner)

if a.task not in ('smoke','report'):
    directory = annotation_dir(data)
    for split in (['train','validation','test'] if a.task in ('all','train') else ['train','validation']):
        for subject in SPLITS[split]:
            for action in ACTIONS:
                for n in (1,2):
                    path = directory/subject/f'{action}_{n}.txt'
                    if not path.is_file():
                        raise FileNotFoundError(path)
if a.task == 'check':
    print(torch.__version__,device,torch.zeros(1,device=device),directory)
    print(json.dumps(cfg('D'),indent=2))
elif a.task == 'smoke':
    for k in a.models or kinds:
        smoke(k)
elif a.task == 'pilot':
    for k in a.models:
        path = runs/f'pilot_{k}_{a.seed}'
        path.parent.mkdir(exist_ok=True)
        c = dict(cfg(k), iterations=40, batch_size=4, accumulation_steps=1,
                 print_every=10, save_every=40, output_dir=str(path))
        file = path.with_suffix('.json')
        with file.open('x',encoding='utf-8') as f:
            json.dump(c,f,indent=2)
        subprocess.run([sys.executable,str(exp/'train.py'),'--config',str(file)],check=True)
        assert read(path/'status.json')['state']=='completed'
        print('PILOT',k,read(path/'best.json'))
elif a.task in ('train','all'):
    schedule()
elif a.task == 'report':
    for k in a.models or kinds:
        report(k)
elif a.task == 'diagnose':
    diagnose()
