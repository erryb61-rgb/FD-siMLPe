# FD-siMLPe 第二轮方案 自包含执行文档（跨机器版，codex 可直接执行）

版本：2026-11-26。本文件是唯一执行依据，自包含，不引用其它文档。目标：把第二轮 6 个方案最大化并行跑起来。GPU 足够。

---

## 0. 环境与前提

- 数据根：`data/`（项目根相对路径），通过 `--data-root` 覆盖。H36M 训练主体 S1/S6/S7/S8/S9，验证 S11，测试 S5。
- 运行：从项目代码根执行，Python 3（目标机器现有环境），PyTorch + CUDA 可用。
- GPU：多卡；卡数不足时按 `i % gpu_count` 轮转共享。
- **前提（必须已满足）**：`lie_plus` 全集成模型已实现并可训练——它包含 `Wide`（hidden 204）、`Kinematic-Lie` 递推、`InterleavedTransMLP`（时间 MLP 内按 `gcn_every` 插 SpatialGCN）、前端骨段 GCN、`MultiHyp`（`num_hypotheses` 个并行输出头，hard WTA 训练、测试取均值）。已有 seed2026 的 S5 结果（八点平均 66.35 mm）作为基线。若该模型未实现，先完成它再读本文。

---

## 1. 七个代码开关的实现规格

改动文件：`lib/models/fd_simlpe.py`、`exps/baseline_h36m/mlp.py`、`lib/losses/fd_losses.py`、`exps/fd_simlpe_h36m/train.py`、`exps/fd_simlpe_h36m/config.py`。

### 1.1 `grad_clip`（有限梯度裁剪）— `train.py`

现状：`clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)`。

改为：

```python
grad = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                      config.get('grad_clip', float('inf')),
                                      error_if_nonfinite=True)
```

`config.py` 的 `DEFAULT` 加 `grad_clip=float('inf')`（保持旧行为）；方案1 的 config 覆盖 `1.0`。

### 1.2 `warmup_steps`（学习率预热）— `train.py`

现状：`lr = learning_rate_after if iteration > lr_drop else learning_rate`。

改为（在每次迭代设 lr 前插入）：

```python
if iteration <= config.get('warmup_steps', 0):
    lr = config['learning_rate'] * iteration / max(config.get('warmup_steps', 1), 1)
elif iteration > config['lr_drop']:
    lr = config['learning_rate_after']
else:
    lr = config['learning_rate']
```

`DEFAULT` 加 `warmup_steps=0`（默认关闭）。

### 1.3 `gcn_every=0`（关闭主干内空间混合层）— `mlp.py` 或 `fd_simlpe.py`

`InterleavedTransMLP` 的构造/前向中，当 `gcn_every <= 0` 时**不插入任何 SpatialGCN**，退化为纯 `num_layers` 层时间 MLP（等价旧 `TransMLP`）。实现：构造时若 `gcn_every<=0` 则只建时间 MLP 块；前向同样跳过图卷积。

### 1.4 `frontend_gcn=false`（关闭前端骨段 GCN）— `fd_simlpe.py`

`FDSiMLPe.forward` 中，几何编码后、DCT 前的前端骨段 GCN 分支用 `config.get('frontend_gcn', True)` 包裹：`false` 时跳过，直接展平 `u/ω` 特征进 DCT。关闭后 `dim_in` 契约回到 `6K+3R`（无 GCN 输出通道）。

### 1.5 `wta_mode=soft`（软 WTA）— `fd_losses.py`

`lie_plus` 的 `fd_loss` 中，`outputs` 含 `xyz_hypotheses`（`[B, K, H, J, 3]`）。把 hard WTA 改为可配置：

```python
hyps = outputs['xyz_hypotheses']                       # [B, K, H, J, 3]
err_k = (hyps - target[:, None]).norm(dim=-1).mean(dim=(-1, -2))  # [B, K]
if config.get('wta_mode', 'hard') == 'soft':
    T = config.get('wta_temperature', 1.0)
    w = torch.softmax(-err_k / T, dim=-1)              # softmin 权重 [B, K]
    # 加权位置损失（所有假设都获梯度）
    xyz = (w[:, :, None, None, None] * (hyps - target[:, None]).norm(dim=-1)).mean()
else:                                                  # hard WTA（现状）
    best = err_k.argmin(dim=1)                         # [B]
    xyz = (hyps[torch.arange(hyps.shape[0]), best] - target).norm(dim=-1).mean()
```

`DEFAULT` 加 `wta_mode='hard'`、`wta_temperature=1.0`。速度损失同样只对 `xyz` 口径（soft 时用加权均值后的输出）计算，避免与 WTA 语义冲突。

### 1.6 骨长重投影 — `fd_simlpe.py` 的 `rollout`

在 `rollout` 的每个 chunk 末尾，把预测输出投影到固定骨长流形，再作为下一块历史：

```python
def project_bone_lengths(xyz, skeleton, lengths):
    # xyz: [B, H, J, 3]；lengths: [B, K] 每骨段固定长度（来自初始观测模板）
    # 沿骨架森林父子链、从根到叶，对每条边 (p, c)：
    #   d = F.normalize(xyz[:, :, c] - xyz[:, :, p], dim=-1, eps=1e-7)
    #   xyz[:, :, c] = xyz[:, :, p] + lengths[:, None, e, None] * d
    # 森林起点（无父节点）保持不变
    return xyz
```

`rollout` 中把 `history = torch.cat((history[:, step:], result['xyz']), dim=1)` 改为：

```python
pred = result['xyz']
if getattr(model, 'config', {}).get('bone_reproject', False):
    pred = project_bone_lengths(pred, model.skeleton, model.encoder.observed_lengths(history))
history = torch.cat((history[:, step:], pred), dim=1)
```

（`observed_lengths` 若不存在，用 `encoded['context']['lengths']` 对应的历史中位骨长；投影开关 `bone_reproject` 默认 false，方案3 用 true。）

### 1.7 `prior_decay_mode`（恒角速度先验衰减）— `fd_simlpe.py`

Kinematic-Lie 递推中，把累积更新 `omega = P(omega + inc, state)` 改为先验可衰减：

```python
# 现状（累积增量）：omega_t = P(omega_{t-1} + inc_t, state)
# 方案5（可学习衰减）：
#   lambda_t = exp(-t*dt/tau)，tau 用 log 参数化、初始取大值（≈ lambda≈1，退化回现状，无悔）
#   omega_t = P(lambda_t * omega_{t-1} + inc_t, state)
```

config：`prior_decay_mode: none | learnable`（`none` 即现状；`learnable` 启用 τ 可学习）。保留累积残差语义，不换参数化。

---

## 2. 诊断实现（类别 A，零训练）

### 2.1 D0：崩溃时机定位

读失败种子（`runs/…/train.jsonl`）的逐步 `losses.total` 与 `gradient_norm`。判定：

- 前 5000 步内 grad norm 冲到极大值（如 >1e3）且 loss 震荡发散 → **早期爆**，根因 lr，方案1 对症；
- 前期平稳、中后段突然跳变 → **后期崩**，WTA/坏盆地，方案2 优先。

无需改代码，读日志即可，输出一段文字结论。

### 2.2 D2：Δω 随时域分布

- `fd_simlpe.py` 的 `forward` 中，在 `aux` 加 `delta_omega_norm`：形状 `[B, K_hyp, H, K_edge]`，为每个预测帧的角速度残差 `inc` 的范数（`inc.norm(dim=-1)`）。
- `evaluate.py` 聚合输出 `delta_omega_norm_by_frame`（25 个值，按预测帧平均）。
- **判定**：范数随帧单调增大 → 匀速先验在长时被对抗，方案5（T1）对症；始终很小 → 排除。

### 2.3 方案3 零训练验证

只开 `bone_reproject=true`（§1.6），用现有健康 checkpoint（如全模型 888）跑 `test.py`，对比开关关/开的 1000ms MPJPE。改善 → 机制实锤，进入正式训练；无改善 → 放弃方案3。

---

## 3. `run_parallel.py` 完整代码（新建 `exps/fd_simlpe_h36m/run_parallel.py`）

```python
#!/usr/bin/env python
"""并行训练+测试调度器：组内 train→读 best.json→test，组间 ThreadPool 并行。"""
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
    ap.add_argument('--workers', type=int, default=12)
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

## 4. 生成 12 个 config（新建 `exps/fd_simlpe_h36m/generate_round2_configs.py`）

```python
#!/usr/bin/env python
import json
from pathlib import Path
from exps.fd_simlpe_h36m.config import DEFAULT

BASE = dict(DEFAULT,
    mode='lie_plus', hidden_dim=204, c_per_edge=12, gcn_every=1, gcn_layers=1,
    num_hypotheses=4, wta_mode='hard', frontend_gcn=True,
    grad_clip=float('inf'), warmup_steps=0, bone_reproject=False,
    iterations=35000, batch_size=32, accumulation_steps=8, num_workers=0,
    learning_rate=3e-4, learning_rate_after=1e-5, lr_drop=30000, weight_decay=1e-4,
    data_aug=True, save_every=5000, print_every=100, data_root='data')

VARIANTS = [
    ('s1_lr1e4_seed304',     {'learning_rate':1e-4, 'grad_clip':1.0, 'warmup_steps':1500, 'seed':304}),
    ('s1_lr1e4_seed2026',    {'learning_rate':1e-4, 'grad_clip':1.0, 'warmup_steps':1500, 'seed':2026}),
    ('s1_lr3e4_seed304',     {'learning_rate':3e-4, 'grad_clip':1.0, 'warmup_steps':1500, 'seed':304}),
    ('s1_lr3e4_seed2026',    {'learning_rate':3e-4, 'grad_clip':1.0, 'warmup_steps':1500, 'seed':2026}),
    ('s2_softwta_seed304',   {'wta_mode':'soft', 'wta_temperature':1.0, 'seed':304}),
    ('s2_softwta_seed2026',  {'wta_mode':'soft', 'wta_temperature':1.0, 'seed':2026}),
    ('s2_nhyp2_seed304',     {'num_hypotheses':2, 'seed':304}),
    ('s2_nhyp2_seed2026',    {'num_hypotheses':2, 'seed':2026}),
    ('s4_nobg_seed304',      {'gcn_every':0, 'seed':304}),
    ('s4_nobg_seed2026',     {'gcn_every':0, 'seed':2026}),
    ('s4_nogcn_seed304',     {'gcn_every':0, 'frontend_gcn':False, 'seed':304}),
    ('s4_nogcn_seed2026',    {'gcn_every':0, 'frontend_gcn':False, 'seed':2026}),
    ('s3_reproj_seed304',    {'bone_reproject':True, 'seed':304}),
    ('s3_reproj_seed2026',   {'bone_reproject':True, 'seed':2026}),
    ('s5_t1learn_seed304',   {'prior_decay_mode':'learnable', 'seed':304}),
    ('s5_t1learn_seed2026',  {'prior_decay_mode':'learnable', 'seed':2026}),
]

out_dir = Path('exps/fd_simlpe_h36m/configs')
out_dir.mkdir(exist_ok=True)
for name, over in VARIANTS:
    cfg = dict(BASE, **over, output_dir=f'runs/round2/{name}')
    (out_dir / f'{name}.json').write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
print('wrote', len(VARIANTS), 'configs')
```

---

## 5. 队列文件（新建 `exps/fd_simlpe_h36m/configs/round2_queue.json`）

```json
[
  {"config": "exps/fd_simlpe_h36m/configs/s1_lr1e4_seed304.json", "output_dir": "runs/round2/s1_lr1e4_seed304", "gpu": 0},
  {"config": "exps/fd_simlpe_h36m/configs/s1_lr1e4_seed2026.json", "output_dir": "runs/round2/s1_lr1e4_seed2026", "gpu": 1},
  {"config": "exps/fd_simlpe_h36m/configs/s1_lr3e4_seed304.json", "output_dir": "runs/round2/s1_lr3e4_seed304", "gpu": 2},
  {"config": "exps/fd_simlpe_h36m/configs/s1_lr3e4_seed2026.json", "output_dir": "runs/round2/s1_lr3e4_seed2026", "gpu": 3},
  {"config": "exps/fd_simlpe_h36m/configs/s2_softwta_seed304.json", "output_dir": "runs/round2/s2_softwta_seed304", "gpu": 4},
  {"config": "exps/fd_simlpe_h36m/configs/s2_softwta_seed2026.json", "output_dir": "runs/round2/s2_softwta_seed2026", "gpu": 5},
  {"config": "exps/fd_simlpe_h36m/configs/s2_nhyp2_seed304.json", "output_dir": "runs/round2/s2_nhyp2_seed304", "gpu": 6},
  {"config": "exps/fd_simlpe_h36m/configs/s2_nhyp2_seed2026.json", "output_dir": "runs/round2/s2_nhyp2_seed2026", "gpu": 7},
  {"config": "exps/fd_simlpe_h36m/configs/s4_nobg_seed304.json", "output_dir": "runs/round2/s4_nobg_seed304", "gpu": 8},
  {"config": "exps/fd_simlpe_h36m/configs/s4_nobg_seed2026.json", "output_dir": "runs/round2/s4_nobg_seed2026", "gpu": 9},
  {"config": "exps/fd_simlpe_h36m/configs/s4_nogcn_seed304.json", "output_dir": "runs/round2/s4_nogcn_seed304", "gpu": 10},
  {"config": "exps/fd_simlpe_h36m/configs/s4_nogcn_seed2026.json", "output_dir": "runs/round2/s4_nogcn_seed2026", "gpu": 11},
  {"config": "exps/fd_simlpe_h36m/configs/s3_reproj_seed304.json", "output_dir": "runs/round2/s3_reproj_seed304", "gpu": 12},
  {"config": "exps/fd_simlpe_h36m/configs/s3_reproj_seed2026.json", "output_dir": "runs/round2/s3_reproj_seed2026", "gpu": 13},
  {"config": "exps/fd_simlpe_h36m/configs/s5_t1learn_seed304.json", "output_dir": "runs/round2/s5_t1learn_seed304", "gpu": 14},
  {"config": "exps/fd_simlpe_h36m/configs/s5_t1learn_seed2026.json", "output_dir": "runs/round2/s5_t1learn_seed2026", "gpu": 15}
]
```

---

## 6. 执行顺序

```bash
# 第 1 步：实现七个开关（§1）+ 生成 config
python exps/fd_simlpe_h36m/generate_round2_configs.py

# 第 2 步：类别 A 诊断（零训练）
#   D0：读失败种子 train.jsonl 定位崩溃时机
#   D2：改 evaluate 输出 delta_omega_norm_by_frame，用现有 checkpoint 跑一次
#   方案3零训练验证：bone_reproject=true 用现有 checkpoint 直测 S5

# 第 3 步：16 组立即并行
python exps/fd_simlpe_h36m/run_parallel.py --queue exps/fd_simlpe_h36m/configs/round2_queue.json --workers 16
```

卡数不足 16 时：把队列 `gpu` 改为 `i % 实际卡数`，或降低 `--workers` 分批。

---

## 7. S11 选模与 S5 测试规则

**每个方案的流程（`run_parallel.py` 已自动执行）**：

```
训练 35k 步（每 5000 步 S11 验证）
  → best.json 记录 S11 八点均值最小的 checkpoint（选模）
  → 训练结束立即对该 checkpoint 测 S5，写 test.json
```

即：**每个方案训练完就直接出 S5 结果，不做"冻结后统一测试"，无论 S11 结果好坏都测 S5。** 16 组各自跑完即各有 S5 成绩。

**S11 的作用**：仅用于选模（挑 best checkpoint），**不作为"是否测 S5"的门槛**。

**比较口径**：16 组全部出 S5 后，按 S5 八点均值比较；同时保留 S11（选模值）作参考，不混用。

**种子纪律（判断结论是否稳健，非测 S5 的前置门槛）**：方案需 304/2026 两方向一致才可信；命中后扩到 888，4/5 一致才作为最终结论。

**诚实边界**：S5 已在历史中查看，且本批每个方案都测 S5，最终比较属于"既有基准上的比较"，不能描述为完全未接触测试集的独立泛化验证；写论文时须如实说明。

---

## 8. 验收与后续

1. 16 组并行，`nvidia-smi` 无 OOM；每组 `output_dir/` 下有 `best.json`、`test.json`。
2. **看 seed304 是否被救活**：方案1/2/4 任一将 seed304 从 85.21 拉到 66–67 → 命中训练不稳定根因。
3. 看 seed2026 是否退化（健康组应维持 66.3–67.1）。
4. 失败组 `status.json` 标记，调度器非零退出。

唯一不在本批并行的是**方案6（AMASS 预训练）**：它硬依赖 AMASS 骨架适配代码（`lie_plus` 是 22 关节、AMASS 是 18 关节 SMPL），骨架适配可与训练并行写代码，写完后单独跑。

方案3（骨长重投影）与方案5（T1 先验衰减）已按"无悔"性质纳入本批并行：骨长投影让训练/测试更一致、无副作用；τ 可学习且初始大值，即使 D2 不命中也退化回现状。D2 结果出来只需决定是否保留，不重训。
