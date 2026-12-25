"""Sequential isolated FD experiments. No automatic retry or test-driven selection."""
import json,math,hashlib,subprocess,sys,os,datetime
from pathlib import Path
SUITE=Path(__file__).resolve().parent
PLAN=json.loads((SUITE/'plan.json').read_text())
ORIGINAL=Path(PLAN['original_run']).parents[2]
state={'state':'starting','supervisor_pid':os.getpid(),'child_pid':None,'completed':[]}
child=None

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(p)
def record(**kwargs):
    state.update(kwargs);state['updated_at']=datetime.datetime.now().astimezone().isoformat();save(SUITE/'supervisor.json',state)
def audit_original():
    for relative,expected in read(SUITE/'original_hashes.json').items():
        if sha(ORIGINAL/relative)!=expected: raise RuntimeError('Original file changed: '+relative)
def audit_code(trial):
    root=Path(trial['workspace'])
    for rel,expected in read(root.parent/'code_manifest.json').items():
        if sha(root/rel)!=expected:raise RuntimeError('Trial source changed: '+str(root/rel))
def progress(output):
    path=output/'train.jsonl'
    if not path.exists():return None
    with path.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-65536));lines=f.read().decode('utf-8').splitlines()
    for line in reversed(lines):
        try: row=json.loads(line)
        except json.JSONDecodeError:continue
        if 'losses' in row:
            if not all(math.isfinite(v) for v in row['losses'].values()) or not math.isfinite(row['gradient_norm']):
                raise FloatingPointError('Nonfinite loss/gradient')
            return row
    return None

def execute(trial,stage,args):
    global child
    root=Path(trial['workspace']);output=Path(trial['output']);logs=root.parent/'logs';logs.mkdir(exist_ok=True)
    with (logs/(stage+'_stdout.log')).open('x',encoding='utf-8') as out,(logs/(stage+'_stderr.log')).open('x',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-u']+args,cwd=root,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        record(state=stage,trial=trial['name'],workspace=str(root),output_dir=str(output),child_pid=child.pid,command=args)
        while True:
            try:code=child.wait(timeout=120);break
            except subprocess.TimeoutExpired:record(last_progress=progress(output))
        if code:raise RuntimeError(f'{trial["name"]} {stage} exited {code}; see {logs}')
    child=None
    record(child_pid=None,last_progress=progress(output))

def main():
    lock=SUITE/'queue.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        audit_original()
        results=[]
        reference=read(SUITE/'reference_fd_validation.json');refmean=sum(reference['mpjpe_mm'])/8
        e2=read(SUITE/'reference_E2_validation.json');e2mean=sum(e2['mpjpe_mm'])/8
        for trial in PLAN['trials']:
            root=Path(trial['workspace']);output=Path(trial['output'])
            assert read(root.parent/'smoke.json')['status']=='passed'
            audit_code(trial)
            if trial['kind']=='continue':
                args=['exps/fd_simlpe_h36m/train.py','--resume',str(output/'model-iter-35000.pth'),'--iterations','50000','--data-root',PLAN['data_root']]
            else:args=['exps/fd_simlpe_h36m/train.py','--config',trial['config']]
            execute(trial,'training',args)
            status=read(output/'status.json')
            assert status['state']=='completed' and status['iteration']==trial['target']
            best=read(output/'best.json');checkpoint=output/best['checkpoint']
            assert checkpoint.parent==output and checkpoint.is_file()
            selected=read(output/f'validation-{best["iteration"]}.json')
            execute(trial,'evaluation',['exps/fd_simlpe_h36m/test.py','--model-pth',str(checkpoint),'--split','test','--output',str(output/'test_best.json')])
            result=read(output/'test_best.json')
            assert len(result['mpjpe_mm'])==8 and all(math.isfinite(x) for x in result['mpjpe_mm'])
            row=dict(trial=trial['name'],selected_iteration=best['iteration'],validation_mean_mm=best['validation_mean_mm'],validation_change_vs_full35k=best['validation_mean_mm']-refmean,validation_change_vs_E2=best['validation_mean_mm']-e2mean,validation_mpjpe_mm=selected['mpjpe_mm'],test_mpjpe_mm=result['mpjpe_mm'],result_file=str(output/'test_best.json'))
            results.append(row)
            save(SUITE/'comparison.json',dict(reference_fd35k_validation_mean_mm=refmean,reference_fd35k_test=read(SUITE/'reference_fd_test.json')['mpjpe_mm'],reference_E2_validation_mean_mm=e2mean,reference_E2_test=read(SUITE/'reference_E2_test.json')['mpjpe_mm'],time_ms=result['time_ms'],selection='validation only',trials=results))
            text=['Time(ms): '+', '.join(map(str,result['time_ms'])),'Reference full35k test(mm): '+', '.join(f'{x:.4f}' for x in read(SUITE/'reference_fd_test.json')['mpjpe_mm'])]
            text.append('Reference E2 test(mm): '+', '.join(f'{x:.4f}' for x in read(SUITE/'reference_E2_test.json')['mpjpe_mm']))
            for r in results:text.append(f'{r["trial"]} best_iter={r["selected_iteration"]} S11_mean={r["validation_mean_mm"]:.4f} test(mm): '+', '.join(f'{v:.4f}' for v in r['test_mpjpe_mm']))
            (SUITE/'comparison.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
            state['completed'].append(trial['name']);record()
            audit_code(trial);audit_original()
        winner=min(results,key=lambda r:r['validation_mean_mm'])
        record(state='completed',best_trial_by_validation=winner['trial'],improved_validation=winner['validation_mean_mm']<refmean,comparison=str(SUITE/'comparison.json'))
        print('ALL DONE',flush=True)
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        record(state='failed_or_stopped',error=repr(error),child_pid=None)
        raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
