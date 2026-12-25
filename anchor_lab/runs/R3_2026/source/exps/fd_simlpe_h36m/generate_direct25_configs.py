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
