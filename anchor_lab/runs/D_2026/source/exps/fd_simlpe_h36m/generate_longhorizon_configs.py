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
