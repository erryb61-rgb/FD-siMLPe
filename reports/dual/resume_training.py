import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def run(seed):
    folder = ROOT / f'runs/dual/dual_seed{seed}'
    with (ROOT / f'logs/dual_seed{seed}.log').open('a', encoding='utf-8') as log:
        log.write('\nRESUME FROM 30000 after process interruption\n')
        log.flush()
        rc = subprocess.run([sys.executable, '-u', 'exps/fd_simlpe_h36m/train.py',
            '--resume', str(folder / 'model-iter-30000.pth'), '--iterations', '35000',
            '--device', 'cuda:0'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            return seed, f'resume_failed_{rc}'
        best = json.loads((folder / 'best.json').read_text())
        rc = subprocess.run([sys.executable, '-u', 'exps/fd_simlpe_h36m/test.py',
            '--model-pth', str(folder / best['checkpoint']), '--split', 'test',
            '--device', 'cuda:0', '--output', str(folder / 'test.json')],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        return seed, 'ok' if rc == 0 else f'test_failed_{rc}'


if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run, seed) for seed in (304,2026,888)]
        results = {}
        for future in concurrent.futures.as_completed(futures):
            seed, state = future.result()
            results[seed] = state
            print(seed, state, flush=True)
            (ROOT / 'reports/dual/resume_results.json').write_text(json.dumps(results))
    sys.exit(any(state != 'ok' for state in results.values()))
