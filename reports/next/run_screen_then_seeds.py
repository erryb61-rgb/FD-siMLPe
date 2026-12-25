"""Four screening runs, then two seeds selected exclusively by S11."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = 'runs/dual/dual_seed2026/config.json'
CONFIGS = ROOT/'exps/fd_simlpe_h36m/configs'


def call(args):
    subprocess.run([sys.executable, '-u', *args], cwd=ROOT, check=True)


if __name__ == '__main__':
    call(['exps/fd_simlpe_h36m/run_parallel.py','--queue',
          'exps/fd_simlpe_h36m/configs/next_screen_queue.json','--workers','4'])
    jobs = json.loads((CONFIGS/'next_screen_queue.json').read_text())
    scores = {}
    for job in jobs:
        folder = ROOT/job['output_dir']
        best = json.loads((folder/'best.json').read_text())
        scores[folder.name.removesuffix('_seed2026')] = best['validation_mean_mm']
    winner = min(scores, key=scores.get)
    selection = dict(criterion='minimum S11 validation_mean_mm; no S5 read',
                     winner=winner, s11_scores=scores, passes_53_6=scores[winner]<=53.6)
    (ROOT/'reports/next/selection.json').write_text(json.dumps(selection,indent=2))
    print('S11 SELECTION:',json.dumps(selection),flush=True)
    call(['exps/fd_simlpe_h36m/gen_next_configs.py','seeds','--from-config',BASE,
          '--name',winner,'--gpus','0'])
    call(['exps/fd_simlpe_h36m/run_parallel.py','--queue',
          'exps/fd_simlpe_h36m/configs/next_seeds_queue.json','--workers','2'])
    (ROOT/'reports/next/training_workflow_status.json').write_text(json.dumps({'state':'completed','winner':winner}))
