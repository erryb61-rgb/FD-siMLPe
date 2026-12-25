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
