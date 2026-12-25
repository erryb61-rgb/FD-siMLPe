"""Keep the existing training child, recover its test, and run remaining jobs."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from exps.fd_simlpe_h36m.run_parallel import run_job


def recover_existing(job):
    directory = ROOT / job['output_dir']
    tag = directory.name
    if (directory / 'test.json').exists():
        return tag, 'ok'
    while not (directory / 'status.json').exists():
        time.sleep(20)
    status = json.loads((directory / 'status.json').read_text())
    if status.get('state') != 'completed':
        return tag, 'train_failed'
    best = json.loads((directory / 'best.json').read_text())
    with (ROOT / 'logs' / f'{tag}.log').open('a') as log:
        result = subprocess.run([sys.executable, '-u', 'exps/fd_simlpe_h36m/test.py',
            '--model-pth', str(directory / best['checkpoint']), '--split', 'test',
            '--device', 'cuda:0', '--output', str(directory / 'test.json')],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return tag, 'ok' if result.returncode == 0 else 'test_failed'


if __name__ == '__main__':
    jobs = json.loads((ROOT / 'exps/fd_simlpe_h36m/configs/round2_queue.json').read_text(encoding='utf-8-sig'))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        existing = [j for j in jobs if (ROOT / j['output_dir']).exists()]
        pending = [j for j in jobs if not (ROOT / j['output_dir']).exists()]
        futures = [pool.submit(recover_existing, j) for j in existing]
        futures += [pool.submit(run_job, job) for job in pending]
        for future in concurrent.futures.as_completed(futures):
            tag, state = future.result()
            results[tag] = state
            print(f'DONE {tag}: {state}', flush=True)
            (ROOT / 'reports/round2/parallel_results.json').write_text(json.dumps(results, indent=2))
    sys.exit(any(v != 'ok' for v in results.values()))
