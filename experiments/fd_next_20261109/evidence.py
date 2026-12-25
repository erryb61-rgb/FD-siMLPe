"""Check row-level export, summarize physical diagnostics and record source differences."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from paired import ROOT,SUITE,OUT,RUNS,read,sha,JOINTS
from summarize_a import chain,frames

def main():
    z=np.load(OUT/'sample_arrays.npz')
    rows=0;delta_sum=0.
    for block in pd.read_csv(OUT/'paired_per_joint.csv',chunksize=131072,usecols=['sample_id','joint_id','horizon_ms','error_fd_mm','error_lie_mm','fd_minus_lie_mm']):
        # CSV writes nine significant digits separately for each of the three values.
        rounding_bound=5.1e-9*(block.error_fd_mm.abs()+block.error_lie_mm.abs()+block.fd_minus_lie_mm.abs())+1e-12
        assert ((block.error_fd_mm-block.error_lie_mm-block.fd_minus_lie_mm).abs()<=rounding_bound).all()
        delta_sum+=block.fd_minus_lie_mm.sum();rows+=len(block)
    assert rows==3840*8*32
    mean=delta_sum/rows
    np.testing.assert_allclose(mean,pd.read_csv(OUT/'paired_per_time.csv').fd_minus_lie.mean(),atol=.00001)
    costs=[];grad=[]
    for mode,r in RUNS.items():
        val=read(r/'validation-35000.json')
        costs.append(dict(mode=mode,params=val['parameters'],latency_ms_sample=val['milliseconds_per_sample'],peak_eval_mb=val['peak_allocated_mb']))
    raw=z['fd_controls_raw'];omega=z['fd_omega'];drive=np.linalg.norm(raw,axis=-1)
    for key,v in [('raw_drive_norm',drive),('drive_frame_difference',np.linalg.norm(np.diff(raw,axis=1),axis=-1)),('omega_norm',np.linalg.norm(omega,axis=-1)),('omega_frame_difference',np.linalg.norm(np.diff(omega,axis=1),axis=-1)),('removed_over_raw_frame_bone_mean',z['fd_removed_control']/np.maximum(drive.mean(axis=-1),1e-9)),('lie_minimum_swing_speed',z['lie_swing_speed'])]+[(k,z['fd_'+k]) for k in ['energy','energy_residual','active_power','damping_power','horizontal']]:
        grad.append([key,v.mean(dtype=np.float64),*np.quantile(v,[0,.5,.95,.99,1])])
    pd.DataFrame(grad,columns=['quantity','mean','min','median','p95','p99','max']).to_csv(OUT/'A2_dynamics.csv',index=False)
    sub=[]
    for n in [1,2,4]:
        d=z[f'sub{n}_trajectory_delta_mm']
        for label in sorted(set(chain(j) for j in JOINTS)):
            v=d[:,:,[i for i,j in enumerate(JOINTS) if chain(j)==label]].mean((0,2))
            sub.extend([n,frame+1,label,x] for frame,x in enumerate(v))
    pd.DataFrame(sub,columns=['substeps','frame','chain','xyz_difference_from_previous_mm']).to_csv(OUT/'D1_by_chain.csv',index=False)
    cfg={k:read(r/'config.json') for k,r in RUNS.items()}
    combined=set(cfg['fd'])|set(cfg['lie'])
    pd.DataFrame([dict(field=k,fd=cfg['fd'].get(k),lie=cfg['lie'].get(k),same=cfg['fd'].get(k)==cfg['lie'].get(k)) for k in sorted(combined)]).to_csv(OUT/'configuration_audit.csv',index=False)
    sources={}
    for name,r in RUNS.items():sources[name]=read(r/'environment.json')['source_sha256']
    pd.DataFrame([dict(file=k,**{name:h.get(k) for name,h in sources.items()}) for k in sorted(set.union(*[set(h) for h in sources.values()]))]).to_csv(OUT/'archived_sources.csv',index=False)
    (OUT/'verification.json').write_text(json.dumps(dict(rows=rows,recomputed_delta_mm=mean,models=costs),indent=2))
if __name__=='__main__':main()
