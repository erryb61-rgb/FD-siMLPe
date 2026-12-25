# FD-siMLPe 直接 25 帧（标准协议）执行方案 跨机器版

版本：2026-12-08 ｜ 目标机器：一直调优的那台。

**决策**：评测协议从"50→10+10+5 滚动"改为"50→直接一次性预测 25 帧"（H36M 标准协议，siMLPe 论文即此协议）。这是消除长时误差累积最根本、最彻底的改动，**比滚动训练更彻底**——滚动训练是在"必须滚动"约束下的次优解，直接 25 帧是去掉滚动这个约束本身。

---

## 0. 核心结论

1. **改动极小**：只需把 `output_length: 10 → 25`，训练和评测自动变成"直接 25 帧"——`rollout` 里 `step = min(left, output_length)`，output_length=25 时 step=25，`while` 循环只跑一次，**代码不用改 rollout**。
2. **正在跑的滚动训练（方案1）可以停掉**：直接 25 帧后不存在滚动，exposure bias 消失，滚动训练失去意义。
3. **协议变了，所有基线必须用 25 帧协议重测**才能公平对比。之前 siMLPe 复现 63.75 是滚动协议，需重跑 25 帧协议的新基线。

---

## 1. 改动清单

### 1.1 配置：`output_length` 改 25

config 里 `"output_length": 10` → `"output_length": 25`。其余不变。

### 1.2 确认训练前向传了 horizon

目标机器 `train.py` 训练循环里 `model(history.to(device))` 需确认等价于 `model(history, horizon=config['output_length'])`。若 forward 的 horizon 是必需参数且当前没显式传，则改为：

```python
result = model(history.to(device), horizon=config['output_length'])
```

### 1.3 （本轮不加）长时加权

第一轮只验证"直接 25 帧"本身的收益，**不加** `long_horizon_alpha`。若 25 帧后长时仍差，再对 25 帧的后半段（第 14–25 帧，对应 560–1000ms）加权。

---

## 2. 重训计划（6 组）

| 组 | 名称 | 说明 |
|---|---|---|
| 1 | dual25_seed304 | dual 双分支，output_length=25，种子 304 |
| 2 | dual25_seed2026 | dual 双分支，output_length=25，种子 2026 |
| 3 | dual25_seed888 | dual 双分支，output_length=25，种子 888 |
| 4 | simlpe25_seed304 | siMLPe 纯 MLP 复现，output_length=25（新基线） |
| 5 | simlpe25_seed2026 | siMLPe 纯 MLP 复现，output_length=25 |
| 6 | simlpe25_seed888 | siMLPe 纯 MLP 复现，output_length=25 |

siMLPe 纯 MLP 用 `exps/baseline_h36m/mlp.py`（或项目里已有的 baseline 入口），`mode=baseline`，`output_length=25`。目的：得到 25 帧协议下的 siMLPe 基线，作为新的对标锚点（论文 63.99 即此协议）。

---

## 3. config 生成脚本（`exps/fd_simlpe_h36m/generate_direct25_configs.py`）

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
    "input_length": 50, "output_length": 25, "fps": 25,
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

for seed in [304, 2026, 888]:
    cfg = dict(BASE, seed=seed, output_dir=f"runs/direct25/dual25_seed{seed}")
    with open(f"{OUT}/dual25_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("wrote", f"dual25_seed{seed}")

# siMLPe 基线（纯 MLP，无 dual/无动力学）
SIMLPE = {
    "model_name": "fd_simlpe", "mode": "baseline",
    "input_length": 50, "output_length": 25, "fps": 25,
    "num_layers": 48, "hidden_dim": 66,
    "learning_rate": 3e-4, "learning_rate_after": 1e-5, "lr_drop": 30000,
    "weight_decay": 1e-4, "iterations": 35000, "batch_size": 32,
    "accumulation_steps": 8, "num_workers": 0, "data_aug": True,
    "save_every": 5000, "print_every": 100, "device": "auto", "data_root": "data",
}
for seed in [304, 2026, 888]:
    cfg = dict(SIMLPE, seed=seed, output_dir=f"runs/direct25/simlpe25_seed{seed}")
    with open(f"{OUT}/simlpe25_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("wrote", f"simlpe25_seed{seed}")
```

> siMLPe 纯 MLP 的 hidden_dim 用原始 66（不是 204），走 `baseline` 模式；若目标机器 baseline 入口不同，按项目现有的 siMLPe 复现 config 改 output_length=25 即可。

---

## 4. 队列（`exps/fd_simlpe_h36m/configs/direct25_queue.json`）

```json
[
  {"config": "exps/fd_simlpe_h36m/configs/dual25_seed304.json",  "output_dir": "runs/direct25/dual25_seed304",  "gpu": 0},
  {"config": "exps/fd_simlpe_h36m/configs/dual25_seed2026.json", "output_dir": "runs/direct25/dual25_seed2026", "gpu": 1},
  {"config": "exps/fd_simlpe_h36m/configs/dual25_seed888.json",  "output_dir": "runs/direct25/dual25_seed888",  "gpu": 2},
  {"config": "exps/fd_simlpe_h36m/configs/simlpe25_seed304.json",  "output_dir": "runs/direct25/simlpe25_seed304",  "gpu": 3},
  {"config": "exps/fd_simlpe_h36m/configs/simlpe25_seed2026.json", "output_dir": "runs/direct25/simlpe25_seed2026", "gpu": 4},
  {"config": "exps/fd_simlpe_h36m/configs/simlpe25_seed888.json",  "output_dir": "runs/direct25/simlpe25_seed888",  "gpu": 5}
]
```

`run_parallel.py` 复用已有（`--workers 6`）。GPU 不足则降 workers 或 `i % 卡数` 共享卡。

---

## 5. 执行

```bash
# 第 1 步：改 config output_length=25（§1.1），确认训练前向传 horizon（§1.2）
# 第 2 步：生成 config
python exps/fd_simlpe_h36m/generate_direct25_configs.py
# 第 3 步：6 组并行
python exps/fd_simlpe_h36m/run_parallel.py \
  --queue exps/fd_simlpe_h36m/configs/direct25_queue.json --workers 6
```

---

## 6. 验收判读

1. **核心对照**：dual25 三种子 S5 八点平均 vs siMLPe25 三种子（新基线），看是否**低于 siMLPe**（论文 63.99 即 25 帧协议）。
2. **长时点**：重点看 560/720/880/1000ms 是否相对滚动协议的 dual（77.46/92.30/104.60/112.53）大幅下降——预期 880ms 降 2–3mm 以上。
3. **短期保住**：80/160ms 不应明显变差（直接 25 帧是标准协议，siMLPe 短期 9.6 说明没问题）。
4. **种子纪律**：304/2026/888 三方向一致。

---

## 7. 说明

- 直接 25 帧是"换到标准协议"，之前滚动协议下的所有数字（dual 65.30、siMLPe 63.75）不再直接可比；新基线和新结果都在 25 帧协议下重算。
- 若直接 25 帧后 dual 已低于 siMLPe，则目标达成，后续再叠加 AMASS 预训练/长时加权冲更高；若仍差，则继续用备用方案集（B/C/D）。
