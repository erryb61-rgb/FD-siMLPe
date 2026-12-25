# FD-siMLPe 双分支方案 自包含执行版（跨机器）

版本：2026-12-02。用途：在**最近一直调优的那台机器**（已部署 lie_plus 完整代码 + 已跑完 round2 / combo 两轮实验）上，把老师的双分支方案落地并训练、测试，跑出 3 个种子的 S5 结果。本文自包含，codex 拿到即可执行，无需其他文档。

---

## 0. 前提（务必先核对）

目标机器必须具备以下（这台调优机器应该全部满足）：

1. `lib/models/lie_plus.py` —— 完整全模型（Wide 主干 + 前端 GCN + 主干逐层 SpatialGCN + MultiHyp 4 假设 + Kinematic-Lie 递推 + 固定骨长重建）。
2. 已实现并验证的配置开关：`prior_decay_mode=learnable`（T1，`prior_decay_tau_init` 可配）、`wta_mode`（hard/soft）、`gcn_every`、`frontend_gcn`、`num_hypotheses`。
3. `exps/fd_simlpe_h36m/train.py`、`test.py`、`evaluate.py`（round2/combo 用的是同一套入口）。
4. 数据根 `data/`（H36M 已预处理，S1/S6/S7/S8/S9 训练、S11 验证、S5 测试）。
5. 若 `exps/fd_simlpe_h36m/run_parallel.py` 不存在，用本文 §4 内联的那份新建。

**当前最优基线**（双分支的对照锚点）：T1 单独版 S5 八点平均 = 65.71mm（304/2026 均值）、65.93mm（888）。

---

## 1. 代码改动规格（在 lie_plus 基础上新增，函数级）

### 1.1 速度编码（新增函数，放 `lib/models/lie_plus.py`）

```python
def velocity_features(x_obs):
    # x_obs: [B, 50, 22, 3]  观测 XYZ
    vel = x_obs[:, 1:] - x_obs[:, :-1]                        # [B, 49, 22, 3]
    vel = torch.cat((torch.zeros_like(x_obs[:, :1]), vel), dim=1)  # 首帧补 0 -> [B,50,22,3]
    return vel.flatten(2)                                     # [B, 50, 66]
```

### 1.2 关节图邻接（22 节点）

分支 2 用 **22 关节**图，邻接从 h36m 骨架森林的父子边构建（17 条骨段连接 22 关节）。在 `DualBranchLiePlus.__init__` 里：

```python
# 从 skeleton 的父子边构建 22x22 邻接（对称 + 自环）
adj = torch.eye(num_joints)          # num_joints = 22
for parent, child in skeleton.edges: # 或 skeleton 提供的 (parent, child) 列表
    adj[parent, child] = 1.0
    adj[child, parent] = 1.0
# 之后走与分支1 SpatialGCN 相同的 support-constrained renorm 逻辑，得到可学习邻接初值
```

分支 1 用骨段图（17 节点），分支 2 用关节图（22 节点），**两组邻接矩阵独立可学习**。

### 1.3 分支 2 的分组投影（按 22 关节）

现有 `GroupedBackbone` 的 grouped 投影按"边数（17）"分组。为分支 2 增加按"节点数（22）"分组的入口：新增配置

```python
branch2_group_nodes: 22      # 分组数 = 22 关节
branch2_input_dim: 66        # 速度特征维
branch2_c_per_node: 9        # 每关节通道（22*9=198）
branch2_global: 6            # 全局通道（198+6=204）
```

分支 2 的分组投影输出 = `22*9 + 6 = 204`，与分支 1 的 `17*12 = 204` 宽度对齐。分支 2 的前端 GCN 与主干 SpatialGCN 都按 22 关节分组（邻接用 §1.2 的关节图）。

### 1.4 双分支模型（新增 `DualBranchLiePlus`，放 `lib/models/lie_plus.py`）

```python
class DualBranchLiePlus(nn.Module):
    def __init__(self, config, skeleton, dct):
        super().__init__()
        # 分支1：现有完整全模型（骨段图 17 节点，独立参数）
        self.b1 = FullLiePlusBackbone(config, skeleton, dct)
        # 分支2：同构完整全模型（关节图 22 节点，独立参数）
        cfg2 = dict(config,
                    branch2_group_nodes=22, branch2_input_dim=66,
                    branch2_c_per_node=9, branch2_global=6)
        self.b2 = FullLiePlusBackbone(cfg2, skeleton, dct)
        self.fusion_raw = nn.Parameter(torch.zeros(1))   # w = sigmoid(0) = 0.5

    def forward(self, x_obs, horizon, observed_context=None):
        encoded = self.b1.encode(x_obs, observed_context)     # 几何编码：递推初态 + 分支1输入
        out1 = self.b1(encoded, horizon)                      # {'xyz_hypotheses': [B,K,H,22,3]}
        vel = velocity_features(x_obs)                        # [B,50,66]
        out2 = self.b2(encoded, horizon, features=vel)        # 共享初态，输入换成 vel
        w = torch.sigmoid(self.fusion_raw)
        xyz1 = out1['xyz_hypotheses'].mean(1)                 # [B,H,22,3]
        xyz2 = out2['xyz_hypotheses'].mean(1)
        xyz_fused = w * xyz1 + (1 - w) * xyz2
        xyz_out = project_bone_lengths(xyz_fused, self.skeleton, encoded)
        return {
            'xyz': xyz_out,
            'xyz_hypotheses': torch.stack((xyz1, xyz2), 1),  # [B,2,H,22,3]
            'branch_hypotheses': (out1['xyz_hypotheses'], out2['xyz_hypotheses']),
            'fusion_weight': w,
            'aux': {}, 'context': encoded['context'],
        }
```

**要点**：
- `FullLiePlusBackbone` 即现有 lie_plus 的完整前向（主干出控制量 → Kinematic-Lie 递推 → 固定骨长重建 → K 假设 XYZ）。
- 分支 2 的 `features=vel` 覆盖其主干输入特征；递推初态（u0/ω0/骨长模板）复用 `encoded`（速度差分不含绝对姿态）。
- 两分支的 `FullLiePlusBackbone` 各自独立实例化，参数独立。

### 1.5 骨长校正（复用固定骨长重建）

```python
def project_bone_lengths(xyz, skeleton, encoded):
    # 沿骨架森林父子链，把子关节投影到"父关节 + 模板骨长 * 当前方向"
    # 森林起点不动；lengths 来自 encoded['context']['lengths']（观测模板骨长）
    ...
```

若现有 lie_plus 已有固定骨长重建函数（从方向 + 骨长重建 XYZ），直接复用它；否则按上式实现。

### 1.6 训练损失（`lib/losses/fd_losses.py` 或 `train.py` 损失处）

`dual_branch=true` 时：

- **主损失**：对融合输出 `out['xyz']` 的 MPJPE 位置损失（+ 现有速度损失，权重沿用 T1 单独版）。
- **辅助损失（可关）**：对 `out['branch_hypotheses'][0]` 和 `[1]` 各自做 hard WTA（`min_k` 回传），乘以 `lambda_branch_wta`（默认 0.1）加到总损失，维持每分支 4 假设的多样性。

测试时不加辅助损失，直接取各分支 4 假设均值 → 融合 → 骨长校正。

### 1.7 配置新增字段汇总

| 字段 | 值 | 说明 |
|---|---|---|
| `dual_branch` | true | 启用双分支 |
| `fusion` | "learnable" | 可学习标量加权 |
| `lambda_branch_wta` | 0.1 | 各分支 WTA 辅助权重（可关=0） |
| `branch2_group_nodes` | 22 | 分支2 图节点数 |
| `branch2_input_dim` | 66 | 分支2 输入维 |
| `branch2_c_per_node` | 9 | 分支2 每节点通道 |
| `branch2_global` | 6 | 分支2 全局通道 |

其余字段继承 T1 单独最优配置（见 §2 生成脚本）。

---

## 2. config 生成脚本（`exps/fd_simlpe_h36m/generate_dual_configs.py`）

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
    "wta_temperature": 1.0,
    "lambda_branch_wta": 0.1,
    "frontend_gcn": True,
    "gcn_every": 1,
    "gcn_layers": 1,
    "num_hypotheses": 4,
    "branch2_group_nodes": 22,
    "branch2_input_dim": 66,
    "branch2_c_per_node": 9,
    "branch2_global": 6,
    "input_length": 50,
    "output_length": 10,
    "fps": 25,
    "num_layers": 48,
    "hidden_dim": 204,
    "learning_rate": 3e-4,
    "learning_rate_after": 1e-5,
    "lr_drop": 30000,
    "weight_decay": 1e-4,
    "iterations": 35000,
    "batch_size": 32,
    "accumulation_steps": 8,
    "num_workers": 0,
    "data_aug": True,
    "save_every": 5000,
    "print_every": 100,
    "device": "auto",
    "data_root": "data",
}

OUT = "exps/fd_simlpe_h36m/configs"
os.makedirs(OUT, exist_ok=True)
for seed in [304, 2026, 888]:
    cfg = dict(BASE, seed=seed, output_dir=f"runs/dual/dual_seed{seed}")
    with open(f"{OUT}/dual_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("wrote", f"{OUT}/dual_seed{seed}.json")
```

运行：`python exps/fd_simlpe_h36m/generate_dual_configs.py`，生成 `dual_seed304/2026/888.json`。

---

## 3. 队列（`exps/fd_simlpe_h36m/configs/dual_queue.json`）

```json
[
  {"config": "exps/fd_simlpe_h36m/configs/dual_seed304.json",  "output_dir": "runs/dual/dual_seed304",  "gpu": 0},
  {"config": "exps/fd_simlpe_h36m/configs/dual_seed2026.json", "output_dir": "runs/dual/dual_seed2026", "gpu": 1},
  {"config": "exps/fd_simlpe_h36m/configs/dual_seed888.json",  "output_dir": "runs/dual/dual_seed888",  "gpu": 2}
]
```

GPU 号按实际卡数轮转（`i % gpu_count`）；卡少时多进程共享同一卡或降 `--workers`。

---

## 4. 调度器 `run_parallel.py`（目标机器若已有则跳过，没有则新建）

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
    ap.add_argument('--workers', type=int, default=3)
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

## 5. 执行

```bash
# 第 1 步：落地 §1 的代码改动（新增 DualBranchLiePlus + 速度编码 + 关节图 + 损失分支）
# 第 2 步：生成 config
python exps/fd_simlpe_h36m/generate_dual_configs.py

# 第 3 步：3 组并行（组内 train -> best.json -> test 自动）
python exps/fd_simlpe_h36m/run_parallel.py \
  --queue exps/fd_simlpe_h36m/configs/dual_queue.json --workers 3
```

每组训练 35k 步 → S11 选模（`best.json`）→ 立即测 S5（`test.json`）。

**显存提醒**：双分支 = 两个完整主干（各 204 宽 + 各 48 层 SpatialGCN + 各 4 头），参数量约 T1 单独的 2 倍，单组显存与训练时间明显上升。3 组并行前先用 `nvidia-smi` 确认每卡显存足够，否则降 `--workers` 分批，或多进程共享卡。

---

## 6. 验收与判读

1. 3 组全部 `status.json == completed`，各自 `test.json` 有八点 MPJPE。
2. **核心判据**：双分支 3 种子 S5 八点平均须 **< 65.71**（优于 T1 单独 304/2026 均值），且 304/2026/888 三方向一致，才算速度分支有效。
3. **主战场**：看长时点（560/720/880/1000ms）是否改善——速度分支补的是全局平移，预期在长时漂移上见效。
4. **看 `fusion_weight`**（`test.json` 诊断字段或日志）：w→1（分支1主导）或 w→0（分支2主导）说明某一路冗余；w 在 0.3–0.7 说明两路互补。
5. 若双分支无改善（≥65.71），回退 T1 单独，转 AMASS 预训练（方案6）。

---

## 7. 诚实声明

双分支是老师提出的结构性方案，收益（能否补上剩余 ~2mm 中的长时部分）是待验证假设。分支 2 用关节图（22 节点）而非骨段图，是"速度是关节量"这一语义的必然要求；若需排除"图差异"带来的收益，可另加"分支 2 也强制用骨段图"的消融对照，但语义上不推荐。
