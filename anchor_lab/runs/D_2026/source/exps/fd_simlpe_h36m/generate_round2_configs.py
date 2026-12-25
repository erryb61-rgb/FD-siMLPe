#!/usr/bin/env python
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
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

out_dir = ROOT / 'exps/fd_simlpe_h36m/configs'
out_dir.mkdir(exist_ok=True)
for name, over in VARIANTS:
    cfg = dict(BASE, **over, output_dir=f'runs/round2/{name}')
    (out_dir / f'{name}.json').write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
print('wrote', len(VARIANTS), 'configs')
