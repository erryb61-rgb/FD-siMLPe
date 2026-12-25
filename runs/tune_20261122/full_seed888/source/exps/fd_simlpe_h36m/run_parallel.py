"""Explicit-device bounded parallel train -> S5 test, with durable job states."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2),encoding='utf-8')
    temp.replace(path)


def run_job(job, logs):
    tag = Path(job['output_dir']).name
    out = ROOT/job['output_dir']
    state = dict(tag=tag,state='starting',scheduler_pid=os.getpid())
    status_path = logs/f'{tag}.status.json'
    def command(args, phase, log):
        process = subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        state.update(state=phase,pid=process.pid,started=time.time())
        write(status_path,state)
        rc = process.wait()
        if rc:
            raise RuntimeError(f'{phase} exit code {rc}')
    try:
        if out.exists():
            raise FileExistsError(f'Output exists; do not overwrite: {out}')
        with (logs/f'{tag}.log').open('x',encoding='utf-8') as log:
            command(['exps/fd_simlpe_h36m/train.py','--config',job['config'],
                     '--output-dir',job['output_dir'],'--device',job['device']], 'training',log)
            if json.loads((out/'status.json').read_text())['state'] != 'completed':
                raise RuntimeError('Training did not complete')
            best = json.loads((out/'best.json').read_text())['checkpoint']
            command(['exps/fd_simlpe_h36m/test.py','--model-pth',str(out/best),
                     '--split','test','--device',job['device'],'--output',str(out/'test.json')], 'testing',log)
        state.update(state='completed',pid=None)
    except Exception as error:
        state.update(state='failed',error=repr(error),pid=None)
    write(status_path,state)
    return tag,state


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--queue',required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--logs',required=True)
    args=parser.parse_args()
    jobs=json.loads((ROOT/args.queue).read_text(encoding='utf-8'))
    if len({j['output_dir'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate outputs')
    logs=ROOT/args.logs
    logs.mkdir(parents=True,exist_ok=False)
    results={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_job,j,logs) for j in jobs]):
            tag,state=future.result();results[tag]=state
            write(logs/'summary.json',results)
            print(tag,state['state'],flush=True)
    return int(any(s['state']!='completed' for s in results.values()))


if __name__=='__main__':
    sys.exit(main())
