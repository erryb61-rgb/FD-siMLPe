#!/usr/bin/env python
"""Print S11 (selection) and S5 (report only) of every run under a folder."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/next')
print(f"{'run':<34s}{'state':<11s}{'best_it':>8s}{'S11 mean':>10s}{'S5 mean':>9s}   S5 @ 80/160/320/400/560/720/880/1000")
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    def load(name):
        f = d/name
        return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None
    status, best, test = load('status.json'), load('best.json'), load('test.json')
    s5 = f"{sum(test['mpjpe_mm'])/8:9.3f}" if test else f"{'-':>9s}"
    pts = ' '.join(f'{v:.1f}' for v in test['mpjpe_mm']) if test else ''
    print(f"{d.name:<34s}{(status or {}).get('state', '?'):<11s}{(best or {}).get('iteration', 0):>8d}"
          f"{(best or {}).get('validation_mean_mm', float('nan')):>10.3f}{s5}   {pts}")
