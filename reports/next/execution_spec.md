# FD-siMLPe 下一阶段方案 跨机器执行版

版本：2026-12-10 ｜ 目标机器：保存有 `runs/dual`、siMLPe 复现权重等全部训练记录的那台。

---

## 0. 核心结论

- **发现**：dual 训练日志显示**退火不足**——lr=3e-4 的 15k→30k 步 S11 只降 0.58mm，而 30k 后降到 1e-5 仅 5000 步就降 1.04mm。说明 35k 步没训透，更长退火还有空间。
- **假设**：siMLPe 朴素 XYZ 回归与 dual 的 Lie 递推错误来源不同，可能互补（dual 内部两分支 w≈0.6/0.4 已证明不同表征可互补）。
- **路线**：① 零训练探针先验证互补性（方案 A/D）；② 最便宜的退火改动吃下欠训练（方案 B）；③ 端到端 XYZ 分支融合（方案 C）。

| 方案 | 内容 | 类型 | 组数 |
|---|---|---|---|
| A | 逐帧堆叠：S11 上学习 siMLPe 与 dual 的融合权重 | 零训练 | 0 |
| D | 左右镜像 TTA | 零训练 | 0 |
| B | 延长/改良退火（cosine_tail） | 训练 | 2 组筛选 |
| C | HybridXYZ：dual + 朴素 XYZ 分支，逐帧门控 | 训练 | 2 组筛选 |

**训练总组数：6 组**（Phase 2 筛选 4 组 + Phase 3 种子确认 2 组）。

---

## 1. 代码改动（5 个脚本，全部内联）

在**项目根目录**创建 `next_plan_20261210/` 文件夹，放入下面 5 个脚本。`apply_patches.py` 会把 4 个脚本复制到位并打补丁。

### 1.1 `next_plan_20261210/apply_patches.py`

```python
#!/usr/bin/env python
"""Idempotent source patches. Run from project root: python next_plan_20261210/apply_patches.py
Every anchor must match exactly once, otherwise nothing is written for that file."""
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent

LR_FUNC = '''def lr_at(config, iteration):
    """'step' (default) or 'cosine_tail': constant until lr_drop, then cosine down to learning_rate_after."""
    import math
    if config.get('lr_schedule', 'step') == 'cosine_tail':
        if iteration <= config['lr_drop']:
            return config['learning_rate']
        frac = (iteration-config['lr_drop'])/max(config['iterations']-config['lr_drop'], 1)
        return config['learning_rate_after']+.5*(config['learning_rate']-config['learning_rate_after'])*(1+math.cos(math.pi*min(frac, 1.)))
    return config['learning_rate_after'] if iteration > config['lr_drop'] else config['learning_rate']


def run(config, resume=None):'''

PATCHES = {
    'lib/models/fd_simlpe.py': [(
        "        if config.get('dual_branch', False):\n"
        "            from lib.models.lie_plus import DualBranchLiePlus\n",
        "        if config.get('hybrid_xyz', False):\n"
        "            from lib.models.hybrid import HybridXYZ\n"
        "            self.dual = HybridXYZ(config, self.skeleton, dct_matrix(config['input_length']))\n"
        "            return\n"
        "        if config.get('dual_branch', False):\n"
        "            from lib.models.lie_plus import DualBranchLiePlus\n")],
    'lib/losses/fd_losses.py': [(
        "        total = xyz + config['lambda_velocity']*vel + config.get('lambda_branch_wta', .1)*branch_wta\n",
        "        total = xyz + config['lambda_velocity']*vel + config.get('lambda_branch_wta', .1)*branch_wta\n"
        "        if 'xyz_plain' in outputs:   # hybrid: keep both branches individually accurate\n"
        "            total = total + config.get('lambda_xyz_branch', .3)*(\n"
        "                (outputs['xyz_plain']-target).norm(dim=-1).mean()+(outputs['xyz_lie']-target).norm(dim=-1).mean())\n")],
    'exps/fd_simlpe_h36m/train.py': [
        ("def run(config, resume=None):", LR_FUNC),
        ("                lr = config['learning_rate_after'] if iteration > config['lr_drop'] else config['learning_rate']\n",
         "                lr = lr_at(config, iteration)\n"),
        ("    sources += [ROOT/'lib/models/lie_plus.py', ROOT/'lib/gcn.py']",
         "    sources += [ROOT/'lib/models/lie_plus.py', ROOT/'lib/models/hybrid.py', ROOT/'lib/gcn.py']")],
}


def main():
    shutil.copyfile(HERE/'hybrid.py', ROOT/'lib/models/hybrid.py')
    shutil.copyfile(HERE/'ensemble_probe.py', ROOT/'exps/fd_simlpe_h36m/ensemble_probe.py')
    shutil.copyfile(HERE/'gen_next_configs.py', ROOT/'exps/fd_simlpe_h36m/gen_next_configs.py')
    shutil.copyfile(HERE/'summarize_next.py', ROOT/'exps/fd_simlpe_h36m/summarize_next.py')
    ok = True
    for rel, edits in PATCHES.items():
        path = ROOT/rel
        raw = path.read_bytes().decode('utf-8')
        crlf = '\r\n' in raw
        text = raw.replace('\r\n', '\n')
        if ('lr_at(config' in text and rel.endswith('train.py')) or ('hybrid_xyz' in text) or ('xyz_plain' in text):
            print('already patched:', rel)
            continue
        for old, new in edits:
            if text.count(old) != 1:
                print(f'ANCHOR NOT UNIQUE/FOUND in {rel}: {old[:60]!r} (count={text.count(old)})')
                ok = False
                break
            text = text.replace(old, new)
        else:
            shutil.copyfile(path, str(path)+'.bak_20261210')
            path.write_bytes((text.replace('\n', '\r\n') if crlf else text).encode('utf-8'))
            print('patched:', rel)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
```

### 1.2 `next_plan_20261210/hybrid.py`

```python
"""HybridXYZ: dual Lie branches + a plain siMLPe XYZ branch, mixed by a learned per-frame gate."""
import torch
from torch import nn


class HybridXYZ(nn.Module):
    def __init__(self, config, skeleton, dct):
        super().__init__()
        from lib.models.fd_simlpe import ControlSiMLPe
        from lib.models.lie_plus import DualBranchLiePlus
        self.lie = DualBranchLiePlus(config, skeleton, dct)
        self.xyz = ControlSiMLPe(66, config.get('xyz_hidden', 66), 66,
                                 config['input_length'], config.get('xyz_layers', 48))
        # sigmoid(gate_raw[t]) = weight of the XYZ branch at frame t; init 0.5
        self.gate_raw = nn.Parameter(torch.zeros(config['output_length']))

    def forward(self, x_obs, horizon, observed_context=None):
        out = dict(self.lie(x_obs, horizon, observed_context))
        plain = self.xyz(x_obs.flatten(2), horizon).reshape(-1, horizon, 22, 3) + x_obs[:, -1:]
        g = torch.sigmoid(self.gate_raw[:horizon])[None, :, None, None]
        out.update(xyz_lie=out['xyz'], xyz_plain=plain, xyz=g*plain + (1-g)*out['xyz'])
        return out
```

### 1.3 `next_plan_20261210/gen_next_configs.py`

```python
#!/usr/bin/env python
"""Generate configs + queue. Run from project root.
  screen --from-config <dual_seed2026 config.json> --gpus 0,1,2,3
  seeds  --from-config <dual_seed2026 config.json> --name c2_hybrid_cos50k --gpus 0,1
"""
import argparse
import json
from pathlib import Path

SCREEN = {
    'b1_cos50k':       dict(iterations=50000, lr_schedule='cosine_tail', lr_drop=20000, learning_rate_after=1e-6),
    'b2_cos35k':       dict(iterations=35000, lr_schedule='cosine_tail', lr_drop=15000, learning_rate_after=1e-6),
    'c1_hybrid':       dict(hybrid_xyz=True, xyz_hidden=66, xyz_layers=48, lambda_xyz_branch=0.3),
    'c2_hybrid_cos50k': dict(hybrid_xyz=True, xyz_hidden=66, xyz_layers=48, lambda_xyz_branch=0.3,
                             iterations=50000, lr_schedule='cosine_tail', lr_drop=20000, learning_rate_after=1e-6),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['screen', 'seeds'])
    p.add_argument('--from-config', required=True)
    p.add_argument('--name')
    p.add_argument('--gpus', default='0')
    p.add_argument('--out-root', default='runs/next')
    args = p.parse_args()
    base = json.loads(Path(args.from_config).read_text(encoding='utf-8'))
    for key in ('output_dir', 'device'):
        base.pop(key, None)
    gpus = [int(g) for g in args.gpus.split(',')]
    cfg_dir = Path('exps/fd_simlpe_h36m/configs')
    jobs = []
    if args.mode == 'screen':
        plan = [(f'{n}_seed2026', 2026, o) for n, o in SCREEN.items()]
    else:
        if args.name not in SCREEN:
            raise SystemExit(f'--name must be one of {list(SCREEN)}')
        plan = [(f'{args.name}_seed{s}', s, SCREEN[args.name]) for s in (304, 888)]
    for i, (tag, seed, overrides) in enumerate(plan):
        cfg = dict(base, **overrides, seed=seed, output_dir=f'{args.out_root}/{tag}')
        (cfg_dir/f'{tag}.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        jobs.append(dict(config=f'exps/fd_simlpe_h36m/configs/{tag}.json', output_dir=f'{args.out_root}/{tag}',
                         gpu=gpus[i % len(gpus)]))
        print('wrote', tag)
    queue = cfg_dir/f'next_{args.mode}_queue.json'
    queue.write_text(json.dumps(jobs, indent=2), encoding='utf-8')
    print('queue ->', queue)


if __name__ == '__main__':
    main()
```

### 1.4 `next_plan_20261210/summarize_next.py`

```python
#!/usr/bin/env python
"""Print S11 (selection) and S5 (report only) of every run under a folder."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/next')
print(f"{'run':<34s}{'state':<11s}{'best_it':>8s}{'S11 mean':>10s}{'S5 mean':>9s}   S5 @ 80/160/320/400/560/720/880/1000")
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    def load(name):
        f = d/name
        return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None
    status, best, test = load('status.json'), load('best.json'), load('test.json')
    s5 = f"{sum(test['mpjpe_mm'])/8:9.3f}" if test else f"{'-':>9s}"
    pts = ' '.join(f'{v:.1f}' for v in test['mpjpe_mm']) if test else ''
    print(f"{d.name:<34s}{(status or {}).get('state', '?'):<11s}{(best or {}).get('iteration', 0):>8d}"
          f"{(best or {}).get('validation_mean_mm', float('nan')):>10.3f}{s5}   {pts}")
```

### 1.5 `next_plan_20261210/ensemble_probe.py`（方案 A/D 探针）

```python
#!/usr/bin/env python
"""Prediction dump + horizon-wise stacking.
  predict: run ONE model (rollout 10+10+5 -> 25 frames) on S11/S5, optional left/right-mirror TTA.
  stack:   fit per-frame member weights on S11 only; --final applies frozen S11 weights to S5 once."""
from common import seed_all
from exps.fd_simlpe_h36m.config import DEFAULT, resolve_path, device_name
from lib.datasets.fd_h36m import FDH36M
from lib.geometry.skeleton import JOINTS
from lib.models.fd_simlpe import FDSiMLPe, rollout
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

FRAMES = (1, 3, 7, 9, 13, 17, 21, 24)
DUP_DST = [16, 20, 23, 24, 28, 31]
DUP_SRC = [13, 19, 22, 13, 27, 30]
TAG = {'validation': 'val', 'test': 'test'}


def mirror_perm():
    pairs = {2: 7, 3: 8, 4: 9, 5: 10, 17: 25, 18: 26, 19: 27, 21: 29, 22: 30}
    pairs.update({v: k for k, v in pairs.items()})
    index = {j: i for i, j in enumerate(JOINTS)}
    if not all(j in index for j in pairs):
        raise RuntimeError('JOINTS does not contain the expected left/right pairs; TTA unavailable')
    return [index[pairs.get(j, j)] for j in JOINTS]


def build(args):
    cfg, ckpt = dict(DEFAULT), None
    if args.model_pth:
        ckpt = torch.load(resolve_path(args.model_pth), map_location='cpu', weights_only=False)
        cfg.update(ckpt['config'])
    else:
        cfg['mode'] = 'baseline'
    seed_all(cfg['seed'])
    device = device_name(args.device)
    model = FDSiMLPe(cfg).to(device)
    if ckpt:
        model.load_state_dict(ckpt['model'], strict=True)
    else:
        state = torch.load(resolve_path(args.legacy_model_pth), map_location='cpu', weights_only=True)
        model.backbone.load_state_dict(dict(state, dct=model.backbone.dct), strict=True)
    return cfg, model.eval(), device


@torch.no_grad()
def run_predict(args):
    cfg, model, device = build(args)
    dataset = FDH36M(resolve_path(cfg['data_root']), args.split, cfg['input_length'], 25)
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], num_workers=0)
    perm = mirror_perm() if args.tta_axis is not None else None
    plain, flipped, targets, actions = [], [], [], []
    for history, target, action in loader:
        h = history[:, :, JOINTS].to(device)
        plain.append(rollout(model, h, 25)[0].float().cpu())
        if perm is not None:
            axis = args.tta_axis
            x = h[:, :, perm].clone()
            c = x[..., axis].mean((1, 2), keepdim=True)
            x[..., axis] = 2*c - x[..., axis]
            y = rollout(model, x, 25)[0].clone()
            y[..., axis] = 2*c - y[..., axis]
            flipped.append(y[:, :, perm].float().cpu())
        targets.append(target.float())
        actions.append(action)
    out = dict(pred=torch.cat(plain).numpy(), target=torch.cat(targets).numpy(),
               actions=torch.cat(actions).numpy())
    if perm is not None:
        out['pred_flip'] = torch.cat(flipped).numpy()
    path = Path(args.out.replace('{split}', TAG[args.split]))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, **out)
    err = action_mean(legacy_error(torch.from_numpy(out['pred']), torch.from_numpy(out['target'])),
                      torch.from_numpy(out['actions']).long())
    print(f'saved {path}  plain 8-pt mean = {sum(float(err[i]) for i in FRAMES)/8:.3f} mm', flush=True)
    if perm is not None:
        err = action_mean(legacy_error(torch.from_numpy(out['pred_flip']), torch.from_numpy(out['target'])),
                          torch.from_numpy(out['actions']).long())
        print(f'   flipped-only 8-pt mean = {sum(float(err[i]) for i in FRAMES)/8:.3f} mm', flush=True)


def legacy_error(pred, target):
    filled = target.clone()
    filled[:, :, list(JOINTS)] = pred
    filled[:, :, DUP_DST] = filled[:, :, DUP_SRC]
    return (filled-target).norm(dim=-1).mean(-1)*1000


def action_mean(err, actions):
    return torch.stack([err[actions == a].mean(0) for a in range(15)]).mean(0)


def load_member(spec, tag):
    path, _, mode = spec.partition('#')
    d = np.load(path.replace('{split}', tag))
    pred = torch.from_numpy(d['pred'])
    if mode:
        if 'pred_flip' not in d.files:
            raise ValueError(f'{path} has no pred_flip')
        flip = torch.from_numpy(d['pred_flip'])
        pred = flip if mode == 'flip' else (pred+flip)/2
    return pred, torch.from_numpy(d['target']), torch.from_numpy(d['actions']).long()


def load_group(text, tag):
    name, _, specs = text.partition('=')
    preds, ref = [], None
    for spec in specs.split('+'):
        pred, target, actions = load_member(spec, tag)
        if ref is not None and not torch.equal(ref[0], target):
            raise ValueError('Members were evaluated on different windows')
        ref = (target, actions)
        preds.append(pred)
    return name, torch.stack(preds).mean(0), ref[0], ref[1]


def table(pred, target, actions):
    err = action_mean(legacy_error(pred, target), actions)
    pts = [float(err[i]) for i in FRAMES]
    return pts, sum(pts)/8


def line(name, pts, mean):
    return f'{name:<30s}' + ' '.join(f'{v:7.2f}' for v in pts) + f' | {mean:7.3f}'


def combine(members, w):
    return (w[None, :, :, None, None]*members).sum(1)


def fit(members, target, actions, degree, steps):
    m = members.shape[1]
    t = torch.linspace(-1, 1, 25)
    basis = torch.stack([t**k for k in range(degree+1)], 1)
    theta = torch.zeros(m, degree+1, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=0.05)
    for _ in range(steps):
        w = (theta @ basis.T).softmax(0)
        loss = action_mean(legacy_error(combine(members, w), target), actions).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (theta @ basis.T).softmax(0).detach()


def run_stack(args):
    groups = [load_group(g, 'val') for g in args.member]
    names = [g[0] for g in groups]
    members = torch.stack([g[1] for g in groups], 1)
    target, actions = groups[0][2], groups[0][3]
    print(f"{'S11 (validation)':<30s}" + ' '.join(f'{t:>7d}' for t in (80, 160, 320, 400, 560, 720, 880, 1000)) + ' |    mean')
    result = dict(members=names, frames_ms=[80, 160, 320, 400, 560, 720, 880, 1000])
    for i, name in enumerate(names):
        pts, mean = table(members[:, i], target, actions)
        print(line(name, pts, mean))
        result[f'single_{name}'] = dict(val=pts, val_mean=mean)
    pts, mean = table(members.mean(1), target, actions)
    print(line('uniform average', pts, mean))
    result['uniform'] = dict(val=pts, val_mean=mean)
    fitted = {}
    for degree in args.degrees:
        w = fit(members, target, actions, degree, args.steps)
        pts, mean = table(combine(members, w), target, actions)
        print(line(f'stacked (poly degree {degree})', pts, mean))
        fitted[degree] = w
        result[f'stack_deg{degree}'] = dict(weights=w.tolist(), val=pts, val_mean=mean)
    if args.final:
        print('\n=== FINAL: frozen S11 weights applied once to S5 ===', flush=True)
        test = [load_group(g, 'test') for g in args.member]
        if [g[0] for g in test] != names:
            raise ValueError('member order changed')
        tmembers = torch.stack([g[1] for g in test], 1)
        ttarget, tactions = test[0][2], test[0][3]
        for i, name in enumerate(names):
            pts, mean = table(tmembers[:, i], ttarget, tactions)
            print(line(name, pts, mean))
            result[f'single_{name}']['test'] = pts
            result[f'single_{name}']['test_mean'] = mean
        pts, mean = table(tmembers.mean(1), ttarget, tactions)
        print(line('uniform average', pts, mean))
        result['uniform'].update(test=pts, test_mean=mean)
        for degree, w in fitted.items():
            pts, mean = table(combine(tmembers, w), ttarget, tactions)
            print(line(f'stacked (poly degree {degree})', pts, mean))
            result[f'stack_deg{degree}'].update(test=pts, test_mean=mean)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('predict')
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument('--model-pth')
    g.add_argument('--legacy-model-pth')
    a.add_argument('--split', choices=['validation', 'test'], required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--device', default='auto')
    a.add_argument('--tta-axis', type=int, choices=[0, 1, 2])
    b = sub.add_parser('stack')
    b.add_argument('--member', action='append', required=True)
    b.add_argument('--degrees', type=int, nargs='+', default=[0, 3])
    b.add_argument('--steps', type=int, default=400)
    b.add_argument('--final', action='store_true')
    b.add_argument('--out')
    args = p.parse_args()
    run_predict(args) if args.cmd == 'predict' else run_stack(args)


if __name__ == '__main__':
    main()
```

---

## 2. 训练计划（6 组）

**Phase 2 筛选（4 组，seed 2026，并行）**：

| 名称 | 说明 |
|---|---|
| b1_cos50k | dual + 50k 步；3e-4 保持到 20k，再 cosine 降到 1e-6 |
| b2_cos35k | dual + 35k 步（预算不变）；15k 起 cosine 到 1e-6 |
| c1_hybrid | HybridXYZ，原 step 学习率（35k，30k 后 1e-5） |
| c2_hybrid_cos50k | HybridXYZ + b1 的学习率 |

**Phase 3 种子确认（2 组）**：Phase 2 胜出方案（S11 最低者）补 304/888。

对照基线（seed 2026）：dual S11=54.111，S5=65.29。

---

## 3. 执行

```bash
# ========== Step 0：部署 + 冒烟（必须先做） ==========
# 0.1 把 next_plan_20261210/ 放到项目根，打补丁
python next_plan_20261210/apply_patches.py

# 0.2 冒烟 1：学习率函数
python -c "import sys; sys.path.insert(0,'exps/fd_simlpe_h36m'); from train import lr_at; c=dict(learning_rate=3e-4,learning_rate_after=1e-6,lr_drop=20000,iterations=50000,lr_schedule='cosine_tail'); print([lr_at(c,i) for i in (1,20000,20001,35000,50000)])"
# 期望：3e-4, 3e-4, ≈3e-4, ≈1.5e-4, 1e-6

# 0.3 生成筛选配置 + 队列
python exps/fd_simlpe_h36m/gen_next_configs.py screen --from-config runs/dual/dual_seed2026/config.json --gpus 0,1,2,3

# 0.4 冒烟 2：hybrid 前向/反向/验证/落盘（40 步小 batch）
python exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/c1_hybrid_seed2026.json --output-dir runs/smoke/c1 --device cuda:0 --iterations 40 --batch-size 4 --accumulation-steps 1
python exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/b1_cos50k_seed2026.json --output-dir runs/smoke/b1 --device cuda:0 --iterations 40 --batch-size 4 --accumulation-steps 1
# 期望：都打印 SAVED model-iter-40.pth ...；status.json 为 completed。通过后删除 runs/smoke/

# ========== Phase 1：零训练探针（方案 A/D，不训练） ==========
mkdir -p preds
# (a) siMLPe 找左右镜像轴（三个轴各跑一次）
for ax in 0 1 2; do
  python exps/fd_simlpe_h36m/ensemble_probe.py predict --legacy-model-pth checkpoints/h36m_model_35000.pth \
    --split validation --device cuda:0 --tta-axis $ax --out preds/{split}_simlpe_ax$ax.npz
done
# 记下左右轴 AX（flipped-only 与 plain 只差 0.x mm 的那个轴）

# (b) dual 三个种子带 TTA
for s in 304 2026 888; do
  CK=$(python -c "import json;print(json.load(open('runs/dual/dual_seed$s/best.json'))['checkpoint'])")
  python exps/fd_simlpe_h36m/ensemble_probe.py predict --model-pth runs/dual/dual_seed$s/$CK \
    --split validation --device cuda:0 --tta-axis $AX --out preds/{split}_dual_s$s.npz
done

# (c) 堆叠评估
S=exps/fd_simlpe_h36m/ensemble_probe.py
python $S stack --member "simlpe=preds/{split}_simlpe_ax$AX.npz" --member "dual=preds/{split}_dual_s2026.npz"
python $S stack --member "simlpe=preds/{split}_simlpe_ax$AX.npz#tta" --member "dual=preds/{split}_dual_s2026.npz#tta"
python $S stack --member "dualA=preds/{split}_dual_s2026.npz" --member "dualB=preds/{split}_dual_s304.npz"

# ========== Phase 2：筛选训练（4 组） ==========
python exps/fd_simlpe_h36m/run_parallel.py --queue exps/fd_simlpe_h36m/configs/next_screen_queue.json --workers 4
python exps/fd_simlpe_h36m/summarize_next.py runs/next

# ========== Phase 3：种子确认（2 组） ==========
python exps/fd_simlpe_h36m/gen_next_configs.py seeds --from-config runs/dual/dual_seed2026/config.json --name <胜出名,如 c2_hybrid_cos50k> --gpus 0,1
python exps/fd_simlpe_h36m/run_parallel.py --queue exps/fd_simlpe_h36m/configs/next_seeds_queue.json --workers 2

# ========== Phase 4：最终 S5（只做一次，冻结权重套 S5） ==========
python exps/fd_simlpe_h36m/ensemble_probe.py stack --final --out runs/next/final_stack.json \
  --member "simlpe=preds/{split}_simlpe_s304.npz#tta+preds/{split}_simlpe_s2026.npz#tta+preds/{split}_simlpe_s888.npz#tta" \
  --member "hyb=preds/{split}_hyb_s304.npz#tta+preds/{split}_hyb_s2026.npz#tta+preds/{split}_hyb_s888.npz#tta"
```

---

## 4. 验收判读

- **冒烟**：`ANCHOR NOT UNIQUE/FOUND` = 目标机器源码与快照不一致，把报错文件发回来，不要硬改锚点。
- **Phase 1 互补性**：跨族 stacked（siMLPe+dual）比最优单模型低 ≥0.7，且明显大于同族对照（dual+dual）→ 互补成立，方案 C 值得。
- **Phase 2（只看 S11 `best.json.validation_mean_mm`）**：≤ 53.6（比 dual 的 54.111 低 ≥0.5）才算有效。
- **方案 C 门控体检**：训练后读 `sigmoid(gate_raw)`，全部贴近 0 或 1（>0.95/<0.05）= 某一路被吃掉，把 `lambda_xyz_branch` 提到 0.6 重跑 C1。

---

## 5. 纪律（必须遵守）

1. 选模/选方案/拟合权重**全部只用 S11**；S5 只在 Phase 4 做一次最终报告；`run_parallel.py` 自动测的 S5 只记录、不用于选择。
2. `--device` 必须显式写 `cuda:N`；`--output-dir`/`--out` 必须唯一。
3. 打补丁后新 run 不能续训旧 run（源码 SHA256 变了）。
4. 不要对 hybrid 用 `output_length=25`（门控长度 = output_length=10）。
5. 单模型（B/C）与集成（A/D）必须分开汇报：B/C 可对标论文 63.99，A/D 必须与"siMLPe 多种子集成"对照一起报。
