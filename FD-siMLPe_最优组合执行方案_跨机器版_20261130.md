# FD-siMLPe 最优组合执行方案（跨机器版）

版本：2026-11-30。用途：把第二轮 16 组实验验证出的最优组合落地训练。自包含。

---

## 1. 组合定义（基于第二轮 16 组结果）

第二轮 S5 八点平均（seed304/2026 均值，mm）：

| 单因素 | 结果 | 结论 |
|---|---|---|
| T1 先验衰减（learnable, τ_init=1000） | **65.71** | ✅ 唯一显著有效（−0.60） |
| 软 WTA（soft） | 66.21 | ✅ 微弱有效（−0.10） |
| 砍主干 GCN（gcn_every=0） | 66.73 | ❌ 有害（+0.42），**保留** |
| 砍前端 GCN（frontend_gcn=false） | 67.91 | ❌ 有害（+1.60），**保留** |
| 降头数（num_hypotheses=2） | 66.66 | ❌ 有害（+0.35），**保留 4** |
| 降 lr（1e-4） | 67.42 | ❌ 有害（+1.07），**保持 3e-4** |

**最优组合 = T1（先验衰减）+ 软 WTA，其余全部保持 lie_plus 默认**：
- `prior_decay_mode: learnable`、`prior_decay_tau_init: 1000.0`（T1）
- `wta_mode: soft`、`wta_temperature: 1.0`（软 WTA）
- `gcn_every: 1`（**保留**主干 GCN）、`frontend_gcn: true`（**保留**前端 GCN）
- `num_hypotheses: 4`、`hidden_dim: 204`、`learning_rate: 3e-4`
- `grad_clip: Infinity`、`warmup_steps: 0`（第二轮证明不需要稳定化）

**注意**：第二轮数据显示"砍主干 GCN"是 +0.42mm 的有害操作，**不要砍**——之前把"砍主干 GCN"列为组合项是错的，此文件已纠正。

预期：T1（65.71）叠加软 WTA（微弱 −0.10）≈ **65.5–65.7 mm**。仍差 siMLPe（63.75）约 1.8mm，长时是后续双分支/预训练的主攻。

---

## 2. 完整配置（组合版，复制自 s5_t1learn 再加软 WTA）

```json
{
  "model_name": "fd_simlpe",
  "mode": "lie_plus",
  "input_length": 50,
  "output_length": 10,
  "grad_clip": "Infinity",
  "warmup_steps": 0,
  "frontend_gcn": true,
  "wta_mode": "soft",
  "wta_temperature": 1.0,
  "bone_reproject": false,
  "prior_decay_mode": "learnable",
  "prior_decay_tau_init": 1000.0,
  "fps": 25,
  "num_layers": 48,
  "hidden_dim": 204,
  "substeps": 1,
  "fixed_inertia": 1.0,
  "geometry_mode": "observable_forest",
  "backbone_mode": "standard_simlpe",
  "velocity_loss_uses_dt": false,
  "lambda_velocity": 1.0,
  "lambda_control": 1e-6,
  "lambda_control_smooth": 1e-6,
  "control_smooth_uses_dt": false,
  "batch_size": 32,
  "accumulation_steps": 8,
  "num_workers": 0,
  "iterations": 35000,
  "learning_rate": 3e-4,
  "learning_rate_after": 1e-5,
  "lr_drop": 30000,
  "weight_decay": 1e-4,
  "data_aug": true,
  "save_every": 5000,
  "print_every": 100,
  "data_root": "data",
  "c_per_edge": 12,
  "gcn_every": 1,
  "gcn_layers": 1,
  "num_hypotheses": 4
}
```

（`seed`、`device`、`output_dir` 按每组覆盖。）

---

## 3. 训练计划（4 组）

| 组 | 名称 | 说明 |
|---|---|---|
| 1 | combo_seed304 | 最优组合（T1 + 软WTA） |
| 2 | combo_seed2026 | 最优组合 |
| 3 | combo_seed888 | 最优组合（补 888，验证种子一致性） |
| 4 | t1_seed888 | 对照：仅 T1（补齐 T1 的 888 种子） |

每组训练 35k 步 → S11 选模 → 立即测 S5（沿用 `run_parallel.py`）。

---

## 4. 生成 config 与队列

新建 `exps/fd_simlpe_h36m/generate_combo_configs.py`：

```python
import json
from pathlib import Path

BASE = {
    "model_name": "fd_simlpe", "mode": "lie_plus", "input_length": 50, "output_length": 10,
    "grad_clip": "Infinity", "warmup_steps": 0, "frontend_gcn": True,
    "wta_mode": "soft", "wta_temperature": 1.0, "bone_reproject": False,
    "prior_decay_mode": "learnable", "prior_decay_tau_init": 1000.0,
    "fps": 25, "num_layers": 48, "hidden_dim": 204, "substeps": 1, "fixed_inertia": 1.0,
    "geometry_mode": "observable_forest", "backbone_mode": "standard_simlpe",
    "velocity_loss_uses_dt": False, "lambda_velocity": 1.0,
    "lambda_control": 1e-6, "lambda_control_smooth": 1e-6, "control_smooth_uses_dt": False,
    "batch_size": 32, "accumulation_steps": 8, "num_workers": 0, "iterations": 35000,
    "learning_rate": 3e-4, "learning_rate_after": 1e-5, "lr_drop": 30000,
    "weight_decay": 1e-4, "data_aug": True, "save_every": 5000, "print_every": 100,
    "data_root": "data", "c_per_edge": 12, "gcn_every": 1, "gcn_layers": 1, "num_hypotheses": 4,
}

# T1 单独对照：wta_mode 回 hard
T1_BASE = dict(BASE, wta_mode="hard")

VARIANTS = [
    ("combo_seed304",  BASE,    304),
    ("combo_seed2026", BASE,    2026),
    ("combo_seed888",  BASE,    888),
    ("t1_seed888",     T1_BASE, 888),
]

out_dir = Path("exps/fd_simlpe_h36m/configs")
out_dir.mkdir(exist_ok=True)
for name, base, seed in VARIANTS:
    cfg = dict(base, seed=seed, output_dir=f"runs/combo/{name}")
    (out_dir / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print("wrote", len(VARIANTS), "configs")
```

队列 `exps/fd_simlpe_h36m/configs/combo_queue.json`：

```json
[
  {"config": "exps/fd_simlpe_h36m/configs/combo_seed304.json", "output_dir": "runs/combo/combo_seed304", "gpu": 0},
  {"config": "exps/fd_simlpe_h36m/configs/combo_seed2026.json", "output_dir": "runs/combo/combo_seed2026", "gpu": 1},
  {"config": "exps/fd_simlpe_h36m/configs/combo_seed888.json", "output_dir": "runs/combo/combo_seed888", "gpu": 2},
  {"config": "exps/fd_simlpe_h36m/configs/t1_seed888.json", "output_dir": "runs/combo/t1_seed888", "gpu": 3}
]
```

---

## 5. 调度器 `run_parallel.py`（如目标机器已有可跳过，没有则新建）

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
    ap.add_argument('--workers', type=int, default=4)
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

## 6. 执行

```bash
# 第 1 步：生成 config
python exps/fd_simlpe_h36m/generate_combo_configs.py

# 第 2 步：4 组并行（组内 train→best.json→test 自动）
python exps/fd_simlpe_h36m/run_parallel.py --queue exps/fd_simlpe_h36m/configs/combo_queue.json --workers 4
```

---

## 7. 验收与判读

1. 4 组并行完成，每组 `test.json` 出八时点 S5。
2. **判读**：
   - `combo_seed304/2026/888` 三组 S5 八点均值应落在 **65.5–65.7**，且三种子方向一致（差 ≤1mm）；
   - `combo` vs `t1_seed888` 对比：确认软 WTA 叠加到 T1 上是否有额外收益（若 combo ≤ t1 即有效）。
3. 若组合版 ≥65.7（软 WTA 未叠加成功），则结论为"T1 单独即最优"，组合版不必保留。

---

## 8. 后续方向（本方案之后）

组合版达到 ~65.5 后，离 siMLPe（63.75）仍差约 1.8mm，且集中在长时点。**调参路线到此为止**，下一步两个主攻：
1. **老师双分支方案**（补全局速度信息，打长时漂移）；
2. **AMASS 预训练**（方案 6，唯一毫米级手段）。
