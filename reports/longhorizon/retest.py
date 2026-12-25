from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def run(seed):
    with (ROOT / f'reports/longhorizon/retest_{seed}.log').open('w') as log:
        return subprocess.run([sys.executable, '-u', 'exps/fd_simlpe_h36m/test.py',
            '--model-pth', f'runs/dual/dual_seed{seed}/model-iter-35000.pth',
            '--split', 'test', '--device', 'cuda:0', '--hypothesis-aggregate', 'median',
            '--rollout-bone-reproject', '--output', f'runs/longhorizon/s5_median_reproj_seed{seed}.json'],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        codes = list(pool.map(run, (304,2026,888)))
    print(codes)
    sys.exit(any(codes))
