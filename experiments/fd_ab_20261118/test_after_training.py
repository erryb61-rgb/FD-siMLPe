"""One-shot S5 evaluations, selected exclusively by completed S11 runs."""
import datetime, hashlib, json, os, subprocess, sys, time
from pathlib import Path
S=Path(__file__).resolve().parent
NAMES=('A_gcn_304','B_cnn_304')
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(v,indent=2),encoding='utf8');temp.replace(p)
def status(state,**kwargs):
    save(S/'s5_queue_status.json',dict(state=state,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**kwargs))
def main():
    # Wait for both training jobs to finish, avoiding a third GPU workload.
    while True:
        states={}
        for name in NAMES:
            p=S/name/'workspace/runs/train/status.json'
            states[name]=read(p) if p.exists() else {'state':'training'}
        if any(v['state']=='stopped_or_failed' for v in states.values()):
            raise RuntimeError(f'Training failed; no automatic test: {states}')
        if all(v['state']=='completed' and v['iteration']==35000 for v in states.values()): break
        status('waiting_for_both_trainings',training=states);time.sleep(30)
    rows=[]
    for name in NAMES:
        trial=S/name;ws=trial/'workspace';run=ws/'runs/train';out=trial/'s5_result.json'
        best=read(run/'best.json');checkpoint=run/best['checkpoint']
        for rel,digest in read(trial/'source_manifest.json').items():
            assert hashlib.sha256((ws/rel).read_bytes()).hexdigest()==digest,rel
        frozen=dict(selection='minimum S11 validation mean across training checkpoints',best=best,
                    checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        if not out.exists():
            save(trial/'s5_frozen_selection.json',frozen)
            cmd=[sys.executable,'-Bu','exps/fd_simlpe_h36m/test.py','--model-pth',str(checkpoint),'--split','test','--device','cuda','--output',str(out)]
            save(trial/'s5_command.json',dict(argv=cmd,cwd=str(ws)))
            status('testing',experiment=name)
            with (trial/'s5_stdout.log').open('a') as stdout,(trial/'s5_stderr.log').open('a') as stderr:
                subprocess.run(cmd,cwd=ws,stdout=stdout,stderr=stderr,check=True)
        result=read(out)
        assert result['split']=='test' and result['iteration']==best['iteration']
        rows.append(dict(experiment=name,selected_iteration=best['iteration'],s11_mm=best['validation_mean_mm'],s5_mm=sum(result['mpjpe_mm'])/8,mpjpe_mm=result['mpjpe_mm']))
    save(S/'s5_summary.json',rows)
    lines=['# A/B S5 results','', 'Checkpoints selected by S11 only. No S5-based checkpoint selection.','', '| Experiment | Best update | S11 mm | S5 mm |','|---|---:|---:|---:|']
    lines += [f"| {r['experiment']} | {r['selected_iteration']} | {r['s11_mm']:.6f} | {r['s5_mm']:.6f} |" for r in rows]
    lines += ['', 'Detailed per-action and per-horizon metrics: each trial/s5_result.json. Single seed 304; not a multi-seed superiority conclusion.']
    (S/'S5_test_report.md').write_text('\n'.join(lines),encoding='utf8')
    status('completed',results=rows)
if __name__=='__main__':
    try: main()
    except BaseException as e:
        status('failed',error=repr(e));raise
