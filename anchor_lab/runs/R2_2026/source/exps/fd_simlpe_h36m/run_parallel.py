#!/usr/bin/env python
"""并行训练+测试调度器：组内 train→读 best.json→test，组间 ThreadPool 并行。"""
import argparse, json, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable

def run_job(job):
    cfg = str(ROOT / job['config'])
    out = str(ROOT / job['output_dir'])
    gpu = job['gpu']
    tag = Path(job['output_dir']).name
    (ROOT / 'logs').mkdir(exist_ok=True)
    logf = (ROOT / 'logs' / f'{tag}.log').open('a', encoding='utf-8')
    t0 = time.time()
    train = subprocess.run(
        [PY, '-u', 'exps/fd_simlpe_h36m/train.py',
         '--config', cfg, '--output-dir', out, '--device', f'cuda:{gpu}'],
        cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    if train.returncode != 0:
        directory = Path(out)
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / 'status.json').exists():
            (directory / 'status.json').write_text(json.dumps({'state': 'failed', 'phase': 'train', 'returncode': train.returncode}), encoding='utf-8')
        logf.write(f'\n[{tag}] train failed rc={train.returncode}\n'); logf.close()
        return tag, 'train_failed'
    status = json.loads((ROOT / out / 'status.json').read_text())
    if status.get('state') != 'completed':
        logf.close(); return tag, f"state={status.get('state')}"
    best = json.loads((ROOT / out / 'best.json').read_text())
    ckpt = str(ROOT / out / best['checkpoint'])
    test = subprocess.run(
        [PY, '-u', 'exps/fd_simlpe_h36m/test.py',
         '--model-pth', ckpt, '--split', 'test', '--device', f'cuda:{gpu}',
         '--output', str(ROOT / out / 'test.json')],
        cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT)
    ok = test.returncode == 0
    if not ok:
        (Path(out) / 'status.json').write_text(json.dumps({'state': 'failed', 'phase': 'test', 'returncode': test.returncode}), encoding='utf-8')
    logf.write(f'\n[{tag}] {"ok" if ok else "test failed"} elapsed={time.time()-t0:.0f}s\n')
    logf.close()
    return tag, 'ok' if ok else 'test_failed'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', required=True)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    jobs = json.loads(Path(args.queue).read_text(encoding='utf-8'))
    for job in jobs:
        if (ROOT / job['output_dir']).exists():
            raise FileExistsError(f"Refusing to overwrite existing run: {job['output_dir']}")
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, j): Path(j['output_dir']).name for j in jobs}
        for f in as_completed(futs):
            try:
                tag, state = f.result()
            except Exception as exc:
                tag, state = futs[f], f'exception: {exc}'
                job = next(j for j in jobs if Path(j['output_dir']).name == tag)
                directory = ROOT / job['output_dir']
                directory.mkdir(parents=True, exist_ok=True)
                (directory / 'status.json').write_text(json.dumps({'state': 'failed', 'error': str(exc)}), encoding='utf-8')
            results[tag] = state
            print(f'DONE {tag}: {state}', flush=True)
    failed = {k: v for k, v in results.items() if v != 'ok'}
    print('SUMMARY:', json.dumps(results, ensure_ascii=False))
    if failed:
        print('FAILED:', json.dumps(failed, ensure_ascii=False)); sys.exit(1)

if __name__ == '__main__':
    main()
