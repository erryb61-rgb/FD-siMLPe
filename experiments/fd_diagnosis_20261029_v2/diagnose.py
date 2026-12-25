import sys,json,pathlib,hashlib
workspace=pathlib.Path(sys.argv[1]); checkpoint_path=pathlib.Path(sys.argv[2]); output=pathlib.Path(sys.argv[3])
sys.path[:0]=[str(workspace),str(workspace/'lib'),str(workspace/'exps/fd_simlpe_h36m')]
import torch
from common import seed_all
from lib.models.fd_simlpe import FDSiMLPe,rollout
from lib.datasets.fd_h36m import FDH36M,ACTIONS
from lib.geometry.skeleton import JOINTS
from torch.utils.data import DataLoader
seed_all(888);torch.set_num_threads(2)
ckpt=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
model=FDSiMLPe(ckpt['config']).cuda().eval();model.load_state_dict(ckpt['model'],strict=True)
loader=DataLoader(FDH36M(r'D:\siMLPe1\data','validation',50,25),batch_size=32,num_workers=0)
s=model.skeleton; parents,children=zip(*s.edges); roots=list(s.roots)
owner={r:r for r in roots}
for p,c in s.edges:owner[c]=owner[p]
owner=[owner[j] for j in range(22)]
sums={};counts=torch.zeros(15,dtype=torch.float64);frames=[1,3,7,9,13,17,21,24]
def add(key,values,actions):
    value=values.double().cpu()
    if key not in sums:sums[key]=torch.zeros((15,)+tuple(value.shape[1:]),dtype=torch.float64)
    for a in actions.unique():sums[key][a]+=value[actions==a].sum(0)
def legacy(pred,target):
    filled=target.clone();filled[:,:,JOINTS]=pred
    filled[:,:,[16,20,23,24,28,31]]=filled[:,:,[13,19,22,13,27,30]]
    return (filled-target).norm(dim=-1).mean(-1)*1000
with torch.no_grad():
    for index,(history,target,actions) in enumerate(loader):
        x=history[:,:,JOINTS].cuda();target=target.cuda();gt=target[:,:,JOINTS]
        pred,_=rollout(model,x,25)
        if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite predictions')
        ctx=model.encoder(x)['context'];lengths=ctx['lengths'];mask=ctx['edge_valid']
        pb=pred[:,:,children]-pred[:,:,parents];gb=gt[:,:,children]-gt[:,:,parents]
        pu=torch.nn.functional.normalize(pb,dim=-1);gu=torch.nn.functional.normalize(gb,dim=-1)
        oracle_root=s.reconstruct(pu,lengths,gt[:,:,roots])
        oracle_direction=s.reconstruct(gu,lengths,pred[:,:,roots])
        oracle_both=s.reconstruct(gu,lengths,gt[:,:,roots])
        add('legacy32_mm',legacy(pred,target),actions)
        for name,v in [('pred',pred),('oracle_root',oracle_root),('oracle_direction',oracle_direction),('oracle_both',oracle_both)]:
            add(name+'_joint_mm',(v-gt).norm(dim=-1)*1000,actions)
        add('chain_relative_joint_mm',((pred-pred[:,:,owner])-(gt-gt[:,:,owner])).norm(dim=-1)*1000,actions)
        angle=torch.atan2(torch.linalg.cross(pu,gu,dim=-1).norm(dim=-1),(pu*gu).sum(-1))*180/torch.pi
        add('bone_direction_deg',angle*mask[:,None],actions)
        pv=torch.diff(torch.cat((x[:,-1:],pred),1),dim=1)/.04
        gv=torch.diff(torch.cat((x[:,-1:],gt),1),dim=1)/.04
        add('velocity_error_mm_s',(pv-gv).norm(dim=-1)*1000,actions)
        for a in actions.unique():counts[a]+=(actions==a).sum()
        if index%30==0:print('batch',index,flush=True)
assert counts.tolist()==[256]*15
means={k:v/counts.reshape((15,)+(1,)*(v.ndim-1)) for k,v in sums.items()}
avg={k:v.mean(0) for k,v in means.items()}
summary={}
for name in ['pred','oracle_root','oracle_direction','oracle_both']:
    summary[name+'_selected22_eight_time_mean_mm']=avg[name+'_joint_mm'][frames].mean().item()
summary['root_joint_eight_time_mean_mm']=avg['pred_joint_mm'][frames][:,roots].mean().item()
summary['nonroot_chain_relative_eight_time_mean_mm']=avg['chain_relative_joint_mm'][frames][:,[i for i in range(22) if i not in roots]].mean().item()
result=dict(split='S11 validation only',checkpoint=str(checkpoint_path),checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),iteration=ckpt['iteration'],samples_per_action=counts.tolist(),native_joint_indices=JOINTS,root_native_indices=[JOINTS[i] for i in roots],edge_native_indices=[(JOINTS[p],JOINTS[c]) for p,c in s.edges],frame_times_ms=list(range(40,1001,40)),time_ms=[80,160,320,400,560,720,880,1000],legacy32_mpjpe_mm=avg['legacy32_mm'][frames].tolist(),summary=summary,all_frames={k:v.tolist() for k,v in avg.items()},per_action={a:{k:v[i].tolist() for k,v in means.items()} for i,a in enumerate(ACTIONS)},note='Oracle substitutions use future ground truth ONLY after forward prediction for diagnosis; they are not deployable scores, and reductions are not additive. Velocity entries at frames 1,11,21 include prediction-block boundaries.')
assert not output.exists();output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps(summary),flush=True)
