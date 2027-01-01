from pathlib import Path
import sys, json, subprocess, concurrent.futures, os
base = Path(__file__).resolve().parent
runs = base/'runs'
exp = base/'exps/fd_simlpe_h36m'
changes = {'C2T1':dict(alpha=1.), 'C2T2':dict(prior_decay_tau_init=3000.),
           'C2T3':dict(k_low=4), 'C2T4':dict(k_low=6), 'C2T5':dict(lambda_delta=.003), 'C2T6':dict(ema_decay=.999)}
def read(p): return json.loads(p.read_text(encoding='utf8'))
ref = read(runs/'C2_2026/config.json')
def config(name): return dict(ref, **{**changes[name], 'output_dir':str(runs/name)})

def check():
    sys.path.insert(0,str(exp))
    from common import seed_all
    import torch, copy
    from lib.models.fd_simlpe import FDSiMLPe
    from lib.losses.fd_losses import fd_loss
    seed_all(2026)
    x,y = [torch.randn(2,t,22,3,device='cuda')*.15 for t in (50,10)]
    for name in ['C2',*changes]:
        seed_all(2026)
        c = ref if name=='C2' else config(name)
        m = FDSiMLPe(c).cuda()
        out = m(x,horizon=10)
        loss,parts = fd_loss(out,y,c)
        assert 'anchor_penalty' not in out and torch.isfinite(loss)
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        assert torch.isfinite(grads).all()
        if name=='C2': original = (out['xyz'].detach(), loss.detach(), grads)
        if name in ('C2T3','C2T4','C2T5','C2T6'):
            assert all(torch.equal(a,b) for a,b in zip(original,(out['xyz'],loss,grads)))
        if name=='C2T1':
            expected = sum((out['xyz'][:,i]-y[:,i]).norm(dim=-1).mean()*(1+((i+1)/10)**2) for i in range(10))/10
            torch.testing.assert_close(expected,parts['xyz'])
        if name=='C2T6':
            ema = copy.deepcopy(m).requires_grad_(False)
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(m.parameters()),.001)
                for dest,src in zip(ema.buffers(),m.buffers()): dest.copy_(src)
        print(name,loss.item(),grads.norm().item(),flush=True)

def worker(name):
    d = runs/name
    def launch(stage,*args):
        with (runs/f'{name}.{stage}.log').open('a',encoding='utf8') as log:
            subprocess.run([sys.executable,'-u',*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    if not d.exists():
        p = runs/f'{name}.json'
        if p.exists(): assert read(p)==config(name)
        else: p.write_text(json.dumps(config(name),indent=2),encoding='utf8')
        launch('train',exp/'train.py','--config',p)
    assert read(d/'config.json')==config(name)
    assert read(d/'status.json')==dict(state='completed',iteration=35000)
    for suffix in (['','-raw'] if name=='C2T6' else ['']):
        scores = {i:sum(read(d/f'validation{suffix}-{i}.json')['mpjpe_mm'])/8 for i in range(5000,35001,5000)}
        step = min(scores,key=scores.get)
        best = read(d/f'best{suffix}.json')
        assert step==best['iteration'] and scores[step]==best['validation_mean_mm']
        ck = d/f'model-iter-{step}.pth'
        assert ck.name==best['checkpoint'] and ck.is_file()
        path = d/f'S5{suffix}.json'
        if not path.exists():
            launch('S5'+suffix,exp/'test.py','--model-pth',ck,'--device',ref['device'],'--output',path,*(['--raw'] if suffix else []))
        result = read(path)
        assert result['iteration']==step and result['split']=='test' and len(result['mpjpe_mm'])==8
        if name=='C2T6': assert result['weights']==('model' if suffix else 'ema')
        print(name,suffix,step,result['mpjpe_mm'],flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['check']: check()
    elif sys.argv[1:]==['run']:
        os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(worker,n) for n in changes]
            for job in concurrent.futures.as_completed(jobs): job.result()
        subprocess.run([sys.executable,base/'c2_report.py'],check=True)
    else: raise SystemExit('use check or run')
