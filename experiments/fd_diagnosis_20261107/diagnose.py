"""Frozen evaluation. Run with the project pdanet interpreter and .runtime_fd in PYTHONPATH."""
import csv
import hashlib
import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path[:0] = [str(root), str(root/'lib'), str(root/'exps/fd_simlpe_h36m')]
import torch
from torch.utils.data import DataLoader
from common import seed_all
from lib.datasets.fd_h36m import FDH36M, ACTIONS
from lib.geometry.skeleton import JOINTS
from lib.geometry.so3 import swing, tangent
from lib.models.fd_simlpe import FDSiMLPe
from lib.models.fd_dynamics import integrate, potential
from exps.fd_simlpe_h36m.evaluate import evaluate, FRAMES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = root/'experiments/fd_chain_20261103/trials/full_control35k/workspace/runs/full_control35k'
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
def save(name, data):
    (out/name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')

def table(name, columns, rows):
    with (out/name).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)

def loader(split):
    return DataLoader(FDH36M(root/'data', split, 50, 25), batch_size=64, num_workers=0)

@torch.no_grad()
def main():
    seed_all(888)
    torch.set_num_threads(4)
    val = loader('validation')
    checkpoint = run/read(run/'best.json')['checkpoint']
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = state['config']
    fd = FDSiMLPe(cfg).cuda().eval()
    fd.load_state_dict(state['model'])
    baseline = FDSiMLPe(dict(cfg, mode='baseline')).cuda().eval()
    scores = {}
    def load_legacy(path):
        weights = torch.load(path, map_location='cpu', weights_only=True)
        mapped = {k.replace('motion_transformer.transformer.', 'motion_mlp.mlps.'): v for k,v in weights.items()}
        assert len(mapped)==len(weights)==196
        baseline.backbone.load_state_dict(dict(mapped, dct=baseline.backbone.dct), strict=True)
    for path in sorted((root/'checkpoints').glob('h36m_model_*.pth')):
        if (out/(path.stem+'_S11.json')).exists():
            prior=read(out/(path.stem+'_S11.json'))
            assert prior['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            scores[path]=sum(prior['mpjpe_mm'])/8
            continue
        load_legacy(path)
        result = evaluate(baseline, val, 'cuda')
        scores[path] = sum(result['mpjpe_mm'])/8
        result.update(checkpoint=str(path.relative_to(root)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        save(path.stem+'_S11.json', result)
    best = min(scores,key=scores.get)
    load_legacy(best)
    if not (out/'legacy_selected_S5.json').exists():
        result = evaluate(baseline,loader('test'),'cuda')
        result.update(checkpoint=str(best.relative_to(root)), selected_by='minimum S11 mean over two available checkpoints')
        save('legacy_selected_S5.json',result)
    s=fd.skeleton
    p,c=zip(*s.edges)
    geo=[]; profiles=[]; refinements=[]; dynamics=[]
    # Dataset orders 256 windows per action; each batch has only one action.
    for history, target, actions in val:
        assert actions.unique().numel()==1
        action=ACTIONS[actions[0]]
        x=history[:,:,JOINTS].cuda(); target=target.cuda()
        gt=target[:,:,JOINTS]; enc=fd.encoder(x); ctx=enc['context']
        length=(x[:,:,c]-x[:,:,p]).norm(dim=-1)
        for method,L in [('median',ctx['lengths']),('last',length[:,-1])]:
            reconstructed=s.reconstruct(enc['u'],L,enc['roots'])
            err=(reconstructed-x).norm(dim=-1).mean((0,1))*1000
            geo.append((action,method,err.cpu(),(length-L[:,None]).abs().mean().item(),
                        int((length<=1e-7).sum()),int((~enc['omega_mask'][:,1:]).sum()),int(enc['edge_valid'].sum())))
        pred=fd(x); a=pred['aux']; u0=enc['u'][:,-1]; w0=enc['omega'][:,-1]
        states={1:a}
        for n in (2,4):
            states[n]=integrate(u0,w0,a['controls_raw'],a['damping'],a['kappa'],a['preferred_cos'],s.pairs,fd.dt,n,a['edge_valid'])
        roots=pred['xyz'][:,:,s.roots]
        for left,right in ((1,2),(2,4),(1,4)):
            l,r=states[left],states[right]
            xyz=s.reconstruct(r['u'],ctx['lengths'],roots)
            xl=s.reconstruct(l['u'],ctx['lengths'],roots)
            vals=[(xyz-xl).norm(dim=-1).mean((0,2))*1000,(l['u']-r['u']).norm(dim=-1).mean((0,2)),
                  (l['omega']-r['omega']).norm(dim=-1).mean((0,2)),l['energy_residual'].reshape(len(x),10,left).sum(-1).abs().mean(0),r['energy_residual'].reshape(len(x),10,right).sum(-1).abs().mean(0),(xyz-gt[:,:10]).norm(dim=-1).mean((0,2))*1000]
            refinements.append((left,right,torch.stack(vals,-1).cpu()))
        previous_truth=enc['u'][:,-1:]
        for start,steps in ((0,10),(10,10),(20,5)):
            if start:
                enc=fd.encoder(x,ctx)
                pred=fd(x,steps,ctx); a=pred['aux']
            xyz=pred['xyz']; ref=gt[:,start:start+steps]
            filled=target[:,start:start+steps].clone()
            filled[:,:,JOINTS]=xyz
            filled[:,:,[16,20,23,24,28,31]]=filled[:,:,[13,19,22,13,27,30]]
            official=(filled-target[:,start:start+steps]).norm(dim=-1).mean((0,2))*1000
            joint=(xyz-ref).norm(dim=-1).mean(0)*1000
            true_u=torch.nn.functional.normalize(ref[:,:,c]-ref[:,:,p],dim=-1)
            prev=torch.cat((previous_truth,true_u[:,:-1]),1)
            true_inc,ok=swing(prev,true_u)
            previous_truth=true_u[:,-1:]
            omega_err=(a['omega']-true_inc/fd.dt).norm(dim=-1)
            prev_u=torch.cat((enc['u'][:,-1:],a['u'][:,:-1]),1)
            prev_w=torch.cat((enc['omega'][:,-1:],a['omega'][:,:-1]),1)
            moments=[]
            for t in range(steps):
                _,grad=potential(prev_u[:,t],a['kappa'],a['preferred_cos'],s.pairs)
                moments.append(torch.linalg.cross(prev_u[:,t],grad).norm(dim=-1).mean())
            angle=torch.rad2deg(torch.atan2(torch.linalg.cross(a['u'],true_u).norm(dim=-1),(a['u']*true_u).sum(-1)))
            stats=[official,angle.mean((0,2)),(omega_err*ok).sum((0,2))/ok.sum((0,2)).clamp_min(1),joint[:,list(s.roots)].mean(1),joint[:,[JOINTS.index(i) for i in (5,10,21,22,29,30)]].mean(1),
                   (a['u'].norm(dim=-1)-1).abs().mean((0,2)),(a['u']*a['omega']).sum(-1).abs().mean((0,2)),((xyz[:,:,c]-xyz[:,:,p]).norm(dim=-1)-ctx['lengths'][:,None]).abs().mean((0,2))*1000,
                   a['controls_raw'].norm(dim=-1).mean((0,2)),a['projected_control'].mean(0),torch.stack(moments),(a['damping'][:,None]*prev_w.norm(dim=-1)).mean((0,2)),
                   a['damping_power'].mean(0),a['active_power'].mean(0),a['energy_residual'].abs().mean(0)]
            profiles.append((action,start,joint.cpu(),torch.stack(stats,-1).cpu()))
            dynamics.append(dict(action=action,block_start=start+1,d=a['damping'].mean().item(),kappa=a['kappa'].mean().item(),c=a['preferred_cos'].mean().item()))
            x=torch.cat((x[:,steps:],xyz),1)
    rows=[]; means={}
    for method in ('median','last'):
        for action in (*ACTIONS,'ALL'):
            group=[v for v in geo if v[1]==method and (action=='ALL' or v[0]==action)]
            e=torch.stack([v[2] for v in group]).mean(0)
            rows.append([action,method,float(e.mean()),sum(v[3] for v in group)/len(group),sum(v[4] for v in group),sum(v[5] for v in group),sum(v[6] for v in group),len(s.roots),*e.tolist()])
            if action=='ALL': means[method]=e
    table('geometry_reconstruction.csv',['action','template','history_recon_mpjpe_mm','length_abs_error_m','nearzero_observations','invalid_swing_increments','valid_window_edges','forest_roots',*[f'joint_{i}_mm' for i in JOINTS]],rows)
    for name,e in means.items(): plt.plot(JOINTS,e.tolist(),'o-',label=name)
    plt.xlabel('H36M joint index'); plt.ylabel('History reconstruction MPJPE (mm)'); plt.legend(); plt.tight_layout(); plt.savefig(out/'history_reconstruction.png'); plt.close()
    rows=[]
    for l,r in ((1,2),(2,4),(1,4)):
        values=torch.stack([v for a,b,v in refinements if (a,b)==(l,r)]).mean(0)
        rows.extend([l,r,i+1,*v] for i,v in enumerate(values.tolist()))
    table('frozen_integrator_substeps.csv',['from','to','frame','xyz_difference_mm','unit_vector_difference','omega_difference_rad_s','from_abs_energy_residual','to_abs_energy_residual','to_selected22_mpjpe_mm'],rows)
    rows=[]; curve=[]
    for action in (*ACTIONS,'ALL'):
        for start in (0,10,20):
            group=[v for v in profiles if v[1]==start and (action=='ALL' or action==v[0])]
            joints=torch.stack([v[2] for v in group]).mean(0); stats=torch.stack([v[3] for v in group]).mean(0)
            for i,(j,m) in enumerate(zip(joints.tolist(),stats.tolist())):
                rows.append([action,(start+i+1)*40,*m,*j])
                if action=='ALL': curve.append(m[0])
    table('per_time_per_joint.csv',['action','ms','legacy32_mm','direction_deg','omega_error_rad_s','root_mm','hand_foot_mm','unit_error','horizontal_error','length_error_mm','control_norm','projected_control','coupling_torque','damping_torque','damping_power','active_power','abs_energy_residual',*[f'joint_{i}_mm' for i in JOINTS]],rows)
    reference=read(run/'validation-35000.json')['mpjpe_mm']
    assert max(abs(curve[i]-r) for i,r in zip(FRAMES,reference))<0.001
    plt.plot(range(40,1001,40),curve); plt.scatter([(i+1)*40 for i in FRAMES],[curve[i] for i in FRAMES]); plt.xlabel('Time (ms)'); plt.ylabel('S11 legacy32 MPJPE (mm)'); plt.tight_layout(); plt.savefig(out/'s11_profile.png'); plt.close()
    save('frozen_metadata.json',dict(checkpoint=str(checkpoint.relative_to(root)),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),samples=len(val.dataset),aliases=s.aliases,roots=[JOINTS[i] for i in s.roots],parameter_statistics=dynamics))
    print('Completed S11 diagnostics and verified all eight saved validation values.',flush=True)

if __name__=='__main__': main()
