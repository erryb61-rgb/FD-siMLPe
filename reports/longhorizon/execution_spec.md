# FD-siMLPe 长时误差改进方案 自包含执行版（跨机器）

版本：2026-12-06 ｜ 目标机器：**一直用来调优的那台**（已部署 dual 双分支 `DualBranchLiePlus` + T1 先验衰减 + `train.py`/`test.py`/`evaluate.py`/`run_parallel.py`）。

本文自包含，codex 拿到即可执行。落地方案：**方案 5（零训练）+ 方案 1（滚动训练）+ 方案 2(a)（λ_min 先验下限）**；方案 3/4 后续。

---

## 0. 前提（务必先核对）

目标机器必须已有（这台调优机器应全部满足）：

1. `lib/models/lie_plus.py`：完整全模型 + `DualBranchLiePlus`（dual 双分支，65.30），含 `prior_decay_mode=learnable`（T1）、`wta_mode`、`gcn_every`、`frontend_gcn`、`num_hypotheses`。
2. `lib/models/fd_simlpe.py`（或 equivalent）里的 `rollout(model, history, horizon=25)` 滚动函数（10+10+5）。
3. `lib/losses/fd_losses.py` 的 `fd_loss(outputs, target, config)`。
4. `exps/fd_simlpe_h36m/train.py`、`test.py`、`evaluate.py`、`run_parallel.py`。
5. 数据根 `data/`（H36M 预处理完毕）。

**当前基线**：dual 双分支 S5 八点平均 65.30（种子 304/2026/888 = 65.47/65.29/65.16），短期 80ms=9.43、160ms=21.54。目标：短期不退（<0.3mm），长时（560/720/880/1000ms）显著下降。

---

## 1. 代码改动规格（3 个方案，7 个开关）

### 1.1 方案 5-A：中位数假设聚合（`hypothesis_aggregate`）— `lie_plus.py`

dual 的 `DualBranchLiePlus.forward` 里，假设聚合从均值改中位数。加 config 开关 `hypothesis_aggregate: 'mean' | 'median'`（默认 mean）：

```python
# 现状（均值）：
xyz1 = out1['xyz_hypotheses'].mean(1)     # [B,H,22,3]
xyz2 = out2['xyz_hypotheses'].mean(1)
# 方案5（中位数，评测用）：
if config.get('hypothesis_aggregate') == 'median':
    xyz1 = out1['xyz_hypotheses'].median(1).values
    xyz2 = out2['xyz_hypotheses'].median(1).values
```

中位数不可微，仅用于**评测**；训练仍用均值（WTA 已用 `branch_hypotheses` 回传，融合聚合方式不影响训练）。

### 1.2 方案 5-B：rollout 边界骨长投影（`rollout_bone_reproject`）— `fd_simlpe.py` 的 `rollout`

在滚动续接前，对每段预测做骨长投影，让续接姿态骨长守恒：

```python
# 现状（fd_simlpe.py rollout 内）：
history = torch.cat((history[:, step:], result['xyz']), dim=1)
# 方案5：续接前投影
seg = result['xyz']
if model.config.get('rollout_bone_reproject'):
    seg = reproject_bone(seg, model)
history = torch.cat((history[:, step:], seg), dim=1)
```

`reproject_bone` 参考实现（可复用方案 3 已实现版本）：

```python
def reproject_bone(xyz, model):
    # xyz [B,H,22,3]；沿骨架森林父子链固定骨长重建，森林起点不动
    out = xyz.clone()
    lengths = model._last_lengths           # [B,E] 模板骨长（forward 里已存，或从 context['lengths'] 取）
    for idx, (parent, child) in enumerate(model.skeleton.edges):
        d = out[:, :, child] - out[:, :, parent]
        n = d.norm(dim=-1, keepdim=True).clamp_min(1e-7)
        out[:, :, child] = out[:, :, parent] + d / n * lengths[:, idx][:, None, None]
    return out
```

（`model._last_lengths` 若不存在，用 `model.skeleton` 的初始模板骨长常量。）

### 1.3 方案 1-A：训练滚动循环（`rollout_train`）— `train.py`

训练从"单次前向预测 10 帧"改为"10+10+5 滚动预测 25 帧，与评测一致"。新增 config：

```python
rollout_train: True              # 启用滚动训练
train_target_length: 25          # 训练 target 帧数
train_segments: [10, 10, 5]      # 三段滚动段长
scheduled_sampling_p_end: 30000  # p 从 0 线性升到 1 的步数
```

**改动 1**：训练数据 target 长度改 25（train.py 数据加载处）：

```python
train = FDH36M(resolve_path(config['data_root']), 'train', config['input_length'],
               config.get('train_target_length', config['output_length']), config['data_aug'])
```

**改动 2**：训练循环把单次前向（约第 74-77 行）替换为三段滚动：

```python
# 现状：
# history, target, _ = next(iterator)
# result = model(history.to(device))
# loss, parts = fd_loss(result, target.to(device), config)

# 方案1（rollout_train=True 时）：
history, target, _ = next(iterator)
history = history.to(device); target = target.to(device)
p = min(1.0, iteration / config['scheduled_sampling_p_end'])
preds, context, last_result = [], None, None
h = history
offset = 0
for seg_len in config['train_segments']:
    last_result = model(h, horizon=seg_len, observed_context=context)
    context = last_result['context']
    seg_pred = last_result['xyz']                     # 融合输出 [B, seg_len, 22, 3]
    preds.append(seg_pred)
    offset += seg_len
    if offset < config['train_target_length']:        # 还有下一段，续接
        gt_seg = target[:, offset - seg_len: offset]  # 对应真值段
        use_pred = bool((torch.rand(1, device=device) < p).item())
        seg = seg_pred if use_pred else gt_seg
        if config.get('rollout_bone_reproject'):
            seg = reproject_bone(seg, model)
        h = torch.cat((h[:, seg_len:], seg), dim=1)
pred = torch.cat(preds, 1)                            # [B,25,22,3]
loss, parts = fd_loss({'xyz': pred, 'aux': last_result.get('aux', {}),
                       'branch_hypotheses': last_result.get('branch_hypotheses')}, target, config)
```

**要点**：
- 每段 `model(h, horizon=seg_len, observed_context=context)`，与 rollout 调用一致。
- scheduled sampling：`p = min(1, iteration/30000)`，早期纯真值续接，后期纯预测续接。
- 续接用融合 `xyz`（骨长投影后），与测试一致。
- MultiHyp 的 WTA 辅助损失沿用 `branch_hypotheses`（在 `fd_loss` 里处理，见 1.4）。

### 1.4 方案 1-B：长时加权损失（`long_horizon_alpha`）— `fd_losses.py`

`fd_loss` 里位置损失从"对时间等权"改为"分段加权，第 1 段（短期）权重=1 不动"：

```python
# fd_loss 内，pred = outputs['xyz']  [B, H, 22, 3]
if config.get('rollout_train') and config.get('long_horizon_alpha', 0) > 0:
    per_frame = (pred - target).norm(dim=-1).mean(-1)       # [B, H] 每帧误差
    w = torch.ones(pred.shape[1], device=pred.device)
    alpha = config['long_horizon_alpha']
    # 第1段(0..9)=1；第2段(10..19)=1+alpha；第3段(20..24)=1+2*alpha
    w[10:20] = 1 + alpha
    w[20:25] = 1 + 2 * alpha
    xyz = (per_frame * w).mean()
else:
    xyz = (pred - target).norm(dim=-1).mean()
# 速度损失 vel 保持等权不变
```

`long_horizon_alpha` 建议 0.5~1.0（默认 1.0）。

### 1.5 方案 2(a)：λ_min 先验下限（`prior_lambda_min`）— `lie_plus.py` 递推

T1 递推 `omega_t = P(λ_t·omega_{t-1} + inc_t)`，`λ_t = exp(-t·dt/τ)`。加下限：

```python
# 现状：
# lambda_t = exp(-t * dt / tau)
# 方案2(a)：
lambda_min = config.get('prior_lambda_min', 0.0)          # 0.0 = 严格退化为现状（无悔）
lambda_t = lambda_min + (1 - lambda_min) * exp(-t * dt / tau)
omega_t = P(lambda_t * omega_{t-1} + inc_t, state)
```

`prior_lambda_min` 建议扫 {0.2, 0.3, 0.4}；可学习则用 sigmoid 参数化（初始 0.3）。

---

## 2. config 生成脚本（`exps/fd_simlpe_h36m/generate_longhorizon_configs.py`）

```python
#!/usr/bin/env python
import json, os

BASE = {
    "model_name": "fd_simlpe",
    "mode": "lie_plus",
    "dual_branch": True,
    "fusion": "learnable",
    "prior_decay_mode": "learnable",
    "prior_decay_tau_init": 1000.0,
    "wta_mode": "hard",
    "lambda_branch_wta": 0.1,
    "frontend_gcn": True,
    "gcn_every": 1,
    "num_hypotheses": 4,
    "branch2_group_nodes": 22, "branch2_input_dim": 66,
    "branch2_c_per_node": 9, "branch2_global": 6,
    "input_length": 50, "output_length": 10, "fps": 25,
    "num_layers": 48, "hidden_dim": 204,
    "learning_rate": 3e-4, "learning_rate_after": 1e-5, "lr_drop": 30000,
    "weight_decay": 1e-4,
    "iterations": 35000, "batch_size": 32, "accumulation_steps": 8,
    "num_workers": 0, "data_aug": True,
    "save_every": 5000, "print_every": 100,
    "device": "auto", "data_root": "data",
}

OUT = "exps/fd_simlpe_h36m/configs"
os.makedirs(OUT, exist_ok=True)

def write(name, overrides):
    cfg = dict(BASE, **overrides)
    cfg["output_dir"] = f"runs/longhorizon/{name}"
    with open(f"{OUT}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("wrote", name)

# 方案1：滚动训练（3 种子）
for seed in [304, 2026, 888]:
    write(f"s1_rollout_seed{seed}", dict(
        seed=seed, rollout_train=True, train_target_length=25,
        train_segments=[10, 10, 5], scheduled_sampling_p_end=30000,
        long_horizon_alpha=1.0, rollout_bone_reproject=True))

# 方案2(a)：λ_min 下限（3 种子）
for seed in [304, 2026, 888]:
    write(f"s2_lambdamin_seed{seed}", dict(seed=seed, prior_lambda_min=0.3))
```

运行：`python exps/fd_simlpe_h36m/generate_longhorizon_configs.py`，生成 6 个 config。

---

## 3. 方案 5 零训练重测（先做，半天出结果）

方案 5 不训练，只改评测开关后对**现有 dual checkpoint** 重测。用 `test.py`：

```bash
# 现有 dual 三个 checkpoint 各重测一次（median 聚合 + 骨长投影）
python -u exps/fd_simlpe_h36m/test.py \
  --model-pth runs/dual/dual_seed304/model-iter-35000.pth --split test \
  --output runs/longhorizon/s5_median_reproj_seed304.json
```

需要 test.py 支持传 `hypothesis_aggregate` / `rollout_bone_reproject` 覆盖（若 test.py 只认 checkpoint 内 config，则先改 §1.1/1.2 代码 + 用 `--config` 覆盖；具体看 test.py 是否像 train.py 一样接受命令行覆盖）。重测后对比 median/mean 与有无骨长投影的差异，命中即保留，再进方案 1/2。

**注意**：方案 5 的 median 与骨长投影最终也写进方案 1 的 config（§2 里 `rollout_bone_reproject=True` 已含），故方案 1 训练+评测都用骨长投影；median 仅评测用。

---

## 4. 队列（`exps/fd_simlpe_h36m/configs/longhorizon_queue.json`）

```json
[
  {"config": "exps/fd_simlpe_h36m/configs/s1_rollout_seed304.json",  "output_dir": "runs/longhorizon/s1_rollout_seed304",  "gpu": 0},
  {"config": "exps/fd_simlpe_h36m/configs/s1_rollout_seed2026.json", "output_dir": "runs/longhorizon/s1_rollout_seed2026", "gpu": 1},
  {"config": "exps/fd_simlpe_h36m/configs/s1_rollout_seed888.json",  "output_dir": "runs/longhorizon/s1_rollout_seed888",  "gpu": 2},
  {"config": "exps/fd_simlpe_h36m/configs/s2_lambdamin_seed304.json",  "output_dir": "runs/longhorizon/s2_lambdamin_seed304",  "gpu": 3},
  {"config": "exps/fd_simlpe_h36m/configs/s2_lambdamin_seed2026.json", "output_dir": "runs/longhorizon/s2_lambdamin_seed2026", "gpu": 4},
  {"config": "exps/fd_simlpe_h36m/configs/s2_lambdamin_seed888.json",  "output_dir": "runs/longhorizon/s2_lambdamin_seed888",  "gpu": 5}
]
```

GPU 号按 `i % 实际卡数` 轮转；卡少则多进程共享卡或降 `--workers`。

---

## 5. 调度器 `run_parallel.py`（目标机器已有则跳过，没有则新建）

```python
#!/usr/bin/env python
"""并行训练+测试调度器：组内 train -> 读 best.json -> test，组间 ThreadPool 并行。"""
import argparse, json, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable

def run_job(job):
    cfg = str(ROOT / job['config'])
    out = str(ROOT / job['output_dir'])
    gpu = job['gpu']
    tag = Path(job['output_dir']).name
    (ROOT / 'logs').mkdir(exist_ok=True)
    logf = (ROOT / 'logs' / f'{tag}.log').open('a', encoding='utf-8')
    t0 = time.time()
    train = subprocess.run(
        [PY, '-u', 'exps/fd_simlpe_h36m/train.py',
         '--config', cfg, '--output-dir', out, '--device', f'cuda:{gpu}'],
        cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    if train.returncode != 0:
        logf.write(f'\n[{tag}] train failed rc={train.returncode}\n'); logf.close()
        return tag, 'train_failed'
    status = json.loads((ROOT / out / 'status.json').read_text())
    if status.get('state') != 'completed':
        logf.close(); return tag, f"state={status.get('state')}"
    best = json.loads((ROOT / out / 'best.json').read_text())
    ckpt = str(ROOT / out / best['checkpoint'])
    test = subprocess.run(
        [PY, '-u', 'exps/fd_simlpe_h36m/test.py',
         '--model-pth', ckpt, '--split', 'test', '--device', f'cuda:{gpu}',
         '--output', str(ROOT / out / 'test.json')],
        cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    ok = test.returncode == 0
    logf.write(f'\n[{tag}] {"ok" if ok else "test failed"} elapsed={time.time()-t0:.0f}s\n')
    logf.close()
    return tag, 'ok' if ok else 'test_failed'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', required=True)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    jobs = json.loads(Path(args.queue).read_text(encoding='utf-8'))
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, j): Path(j['output_dir']).name for j in jobs}
        for f in as_completed(futs):
            tag, state = f.result()
            results[tag] = state
            print(f'DONE {tag}: {state}', flush=True)
    failed = {k: v for k, v in results.items() if v != 'ok'}
    print('SUMMARY:', json.dumps(results, ensure_ascii=False))
    if failed:
        print('FAILED:', json.dumps(failed, ensure_ascii=False)); sys.exit(1)

if __name__ == '__main__':
    main()
```

---

## 6. 执行

```bash
# 第 0 步：落地 §1 的 7 个开关代码
# 第 1 步：方案 5 零训练重测（§3），先白捡 median/骨长投影收益
# 第 2 步：生成 config
python exps/fd_simlpe_h36m/generate_longhorizon_configs.py
# 第 3 步：6 组并行（组内 train -> best.json -> test 自动）
python exps/fd_simlpe_h36m/run_parallel.py \
  --queue exps/fd_simlpe_h36m/configs/longhorizon_queue.json --workers 6
```

**成本提醒**：方案 1 滚动训练三段前向，单组训练时间约 ×2~2.5；方案 2 只改递推、几乎不增时。6 组并行前用 `nvidia-smi` 确认显存，不足则降 `--workers` 或共享卡。

---

## 7. 验收判读

1. 6 组全部 `status.json == completed`，各有 `test.json` 八点 MPJPE。
2. **短期红线**：80/160ms 相对 dual（9.43/21.54）退化 **< 0.3mm**，否则方案失败回退。
3. **长时目标**：560/720/880/1000ms 相对 dual 改善 **≥ 1mm**，重点盯 **880ms**（当前 +6.6 重灾区）。
4. **综合目标**：八点平均逼近并争取低于 siMLPe 复现 63.75（当前 65.30）。
5. **种子纪律**：304/2026 初筛方向一致 → 命中扩 888 → 4/5 一致才定论。
6. **消融对照**：方案 1 建议补"无 scheduled sampling（p 恒 1 纯滚动）"消融，确认收益来自调度而非简单多段监督；方案 2 扫 `prior_lambda_min` ∈ {0.2, 0.3, 0.4}。

---

## 8. 诚实声明

长时误差根源（exposure bias）是训练协议的结构性缺陷，方案 1 对症、最可能带来量级改善；方案 2/5 是辅助。所有预期基于机制推断与文献，需本机同协议多种子验证。若方案 1 落地后长时仍不降，说明漂移另有来源（确定性回归的固有均值收缩），届时转向生成式（diffusion）手段。
