"""Run the three prepared P1 trials sequentially and retain their status."""
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

suite = Path(__file__).resolve().parent
order = ['damping', 'potential', 'lie']
status = dict(pid=os.getpid(), order=order, completed=[])


def record(**fields):
    status.update(fields, updated=datetime.datetime.now().astimezone().isoformat())
    pending = suite / 'queue_status.tmp'
    pending.write_text(json.dumps(status, indent=2), encoding='utf-8')
    pending.replace(suite / 'queue_status.json')


if __name__ == '__main__':
    with (suite / 'queue_started.json').open('x') as log:
        json.dump(status, log)
    try:
        for mode in order:
            record(state='training', active=mode)
            subprocess.run([sys.executable, '-Bu', str(suite / 'run_trial.py'), mode],
                           cwd=suite, check=True)
            status['completed'].append(mode)
        record(state='completed', active=None)
    except BaseException as error:
        record(state='failed', error=repr(error))
        raise
