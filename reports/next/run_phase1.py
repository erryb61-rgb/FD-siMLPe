import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = 'exps/fd_simlpe_h36m/ensemble_probe.py'


def call(tag, args):
    with (ROOT / f'reports/next/{tag}.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-u', SCRIPT, *args], cwd=ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    for name in ('c1','b1'):
        status = ROOT / f'runs/smoke/{name}/status.json'
        while not status.exists():
            time.sleep(10)
        if json.loads(status.read_text())['state'] != 'completed':
            raise RuntimeError(f'Smoke failed: {name}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(call, f'axis{axis}', ['predict','--legacy-model-pth',
                   'checkpoints/h36m_model_35000.pth','--split','validation','--device','cuda:0',
                   '--tta-axis',str(axis),'--out',f'preds/{{split}}_simlpe_ax{axis}.npz']) for axis in range(3)]
        for future in futures:
            future.result()
    sys.path.insert(0, str(ROOT/'exps/fd_simlpe_h36m'))
    sys.path.insert(0, str(ROOT))
    import torch
    import numpy as np
    from ensemble_probe import table
    torch.set_num_threads(2)
    gaps = {}
    for axis in range(3):
        d=np.load(ROOT/f'preds/val_simlpe_ax{axis}.npz')
        target=torch.from_numpy(d['target']); actions=torch.from_numpy(d['actions']).long()
        plain=table(torch.from_numpy(d['pred']),target,actions)[1]
        flipped=table(torch.from_numpy(d['pred_flip']),target,actions)[1]
        gaps[axis]=dict(plain=plain, flipped=flipped, gap=abs(plain-flipped))
    axis=min(gaps,key=lambda a:gaps[a]['gap'])
    (ROOT/'reports/next/axis_selection.json').write_text(json.dumps(dict(axis=axis, candidates=gaps),indent=2))
    if gaps[axis]['gap'] >= 1:
        raise RuntimeError('No axis meets the specified sub-mm flipped/plain criterion')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[]
        for seed in (304,2026,888):
            folder=ROOT/f'runs/dual/dual_seed{seed}'
            best=json.loads((folder/'best.json').read_text())['checkpoint']
            futures.append(pool.submit(call,f'dual_probe_{seed}', ['predict','--model-pth',str(folder/best),
                '--split','validation','--device','cuda:0','--tta-axis',str(axis),
                '--out',f'preds/{{split}}_dual_s{seed}.npz']))
        for future in futures:
            future.result()
    plans=[('cross_plain',f'simlpe=preds/{{split}}_simlpe_ax{axis}.npz','dual=preds/{split}_dual_s2026.npz'),
           ('cross_tta',f'simlpe=preds/{{split}}_simlpe_ax{axis}.npz#tta','dual=preds/{split}_dual_s2026.npz#tta'),
           ('same_family','dualA=preds/{split}_dual_s2026.npz','dualB=preds/{split}_dual_s304.npz')]
    for tag,a,b in plans:
        call(tag,['stack','--member',a,'--member',b,'--out',f'reports/next/{tag}.json'])
    print('Phase1 completed',flush=True)
