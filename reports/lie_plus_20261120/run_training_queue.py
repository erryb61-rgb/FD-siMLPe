"""Serial formal training queue. Stops on failure; never evaluates S5."""
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/lie_plus_20261120/training'


def save(state):
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = OUT / 'queue_status.tmp'
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(OUT / 'queue_status.json')


def main():
    OUT.mkdir(exist_ok=False)
    variants = ['full', 'identity', 'matched_fc', 'lie', 'wide', 'kinematic',
                'grouped_only', 'frontend', 'interleaved', 'multihyp', 'baseline',
                'full_reg_0.0', 'full_reg_1e-07', 'full_reg_1e-05']
    # Two-seed screening first. Third seed remains a later selection decision.
    queue = [f'{name}_seed{seed}' for name in variants for seed in (304, 2026)]
    state = dict(state='starting', pid=os.getpid(), queue=queue, completed=[],
                 protocol='35000 updates; S11 only; no S5; seeds 304/2026')
    save(state)
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(map(str, [ROOT/'.runtime_fd', ROOT, ROOT/'lib']))
    env['PYTHONUNBUFFERED'] = '1'
    for name in queue:
        command = [sys.executable, '-u', 'exps/fd_simlpe_h36m/train.py', '--config',
                   f'exps/fd_simlpe_h36m/configs/lie_plus/{name}.json', '--device', 'cuda']
        state.update(state='running', current=name)
        with (OUT/f'{name}.stdout.log').open('x', encoding='utf-8') as stdout, \
             (OUT/f'{name}.stderr.log').open('x', encoding='utf-8') as stderr:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
            state['child_pid'] = child.pid
            save(state)
            code = child.wait()
        if code:
            state.update(state='failed', exit_code=code)
            save(state)
            return code
        state['completed'].append(name)
        save(state)
    state.update(state='screening_complete', current=None, child_pid=None)
    save(state)
    return 0


if __name__ == '__main__':
    sys.exit(main())
