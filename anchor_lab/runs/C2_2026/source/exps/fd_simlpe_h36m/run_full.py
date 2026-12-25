"""Supervise the approved FULL H36M experiment, then test its S11-selected model."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def last_progress(path):
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size-65536))
        lines = stream.read().decode('utf-8', errors='replace').splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if 'iteration' in row and 'losses' in row:
            if not all(math.isfinite(v) for v in row['losses'].values()):
                raise FloatingPointError('Nonfinite training loss in progress log')
            return row
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Validate paths/config only, do not launch')
    args = parser.parse_args()
    config_path = ROOT/'exps/fd_simlpe_h36m/configs/full_seed888.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config['mode'] != 'full' or config['iterations'] != 35000:
        raise ValueError('This runner is restricted to the approved full/35000 experiment')
    output = (ROOT/config['output_dir']).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite or restart an existing run: {output}')
    if args.check:
        print(json.dumps(dict(mode=config['mode'],iterations=config['iterations'],output=str(output),
                              training_python=sys.executable,selection='S11 best mean of eight timepoints',test='S5')))
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent/(output.name+'.launch.lock')
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    state_path = output.parent/(output.name+'.supervisor.json')
    logs = ROOT/'runs/launch_logs'/('full_seed888_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    state = dict(state='starting',supervisor_pid=os.getpid(),training_pid=None,evaluation_pid=None,
                 output_dir=str(output),log_dir=str(logs),config=str(config_path))
    child = None
    def record(**changes):
        state.update(changes)
        state['updated_at'] = datetime.datetime.now().astimezone().isoformat()
        save(state_path,state)
    def execute(stage, command):
        nonlocal child
        with (logs/(stage+'_stdout.log')).open('x',encoding='utf-8') as stdout, (logs/(stage+'_stderr.log')).open('x',encoding='utf-8') as stderr:
            child = subprocess.Popen(command,cwd=str(ROOT),stdout=stdout,stderr=stderr,
                                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            record(state=stage,**{stage+'_pid':child.pid})
            while True:
                try:
                    code = child.wait(timeout=120)
                    break
                except subprocess.TimeoutExpired:
                    progress = last_progress(output/'train.jsonl')
                    checkpoints = [p.name for p in output.glob('model-iter-*.pth')]
                    record(last_progress=progress,checkpoints=checkpoints)
            if code:
                raise RuntimeError(f'{stage} exited with code {code}; see {stage}_stderr.log')
        child = None
    try:
        logs.mkdir(parents=True,exist_ok=False)
        record()
        execute('training',[sys.executable,'-u','exps/fd_simlpe_h36m/train.py','--config',str(config_path)])
        completed = json.loads((output/'status.json').read_text(encoding='utf-8'))
        if completed.get('state') != 'completed' or completed.get('iteration') != config['iterations']:
            raise RuntimeError('Training exited without confirmed target iteration completion')
        best = json.loads((output/'best.json').read_text(encoding='utf-8'))
        name = best['checkpoint']
        if Path(name).name != name or not (output/name).is_file():
            raise ValueError('Invalid validation-selected checkpoint')
        record(selected_checkpoint=name,selected_iteration=best['iteration'],
               last_progress=last_progress(output/'train.jsonl'))
        result_path = output/'test_best.json'
        execute('evaluation',[sys.executable,'-u','exps/fd_simlpe_h36m/test.py','--model-pth',str(output/name),
                              '--split','test','--output',str(result_path)])
        result = json.loads(result_path.read_text(encoding='utf-8'))
        metrics = result['mpjpe_mm']
        if len(metrics) != 8 or not all(math.isfinite(x) for x in metrics):
            raise ValueError('Evaluation did not produce eight finite values')
        record(state='completed',result_file=str(result_path),time_ms=result['time_ms'],mpjpe_mm=metrics)
        print('ALL DONE',flush=True)
        print(json.dumps(dict(time_ms=result['time_ms'],mpjpe_mm=metrics)),flush=True)
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        record(state='failed_or_stopped',error=repr(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
