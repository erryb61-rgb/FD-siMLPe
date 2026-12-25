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
