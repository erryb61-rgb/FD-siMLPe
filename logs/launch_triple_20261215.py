from pathlib import Path
import sys,subprocess,json,math,time,os
root=Path(__file__).resolve().parents[1]
os.chdir(root)
s=Path('runs/smoke/triple')
q=Path('exps/fd_simlpe_h36m/configs/triple_queue.json')
def read(f):return json.loads(f.read_text(encoding='utf-8'))
print('Waiting for 40-step smoke validation',flush=True)
for _ in range(1200):
    if (s/'status.json').exists():break
    time.sleep(2)
status=read(s/'status.json')
assert status['state']=='completed' and status['iteration']==40 and (s/'model-iter-40.pth').stat().st_size>0
v=read(s/'validation-40.json')
assert len(v['mpjpe_mm'])==8 and all(map(math.isfinite,v['mpjpe_mm'])) and sum(v['samples_per_action'])==3840
assert len(v['diagnostics']['gate_weights_by_frame'])==25
jobs=read(q)
assert [read(Path(j['config']))['seed'] for j in jobs]==[304,2026,888]
assert all(not Path(j['output_dir']).exists() for j in jobs)
print('Smoke passed, launching 3 workers',flush=True)
p=subprocess.Popen([sys.executable,'-u','exps/fd_simlpe_h36m/run_parallel.py','--queue',str(q),'--workers','3'])
Path('logs/triple_scheduler.pid').write_text(str(p.pid))
sys.exit(p.wait())
