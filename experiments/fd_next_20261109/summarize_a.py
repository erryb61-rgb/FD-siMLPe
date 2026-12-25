import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parent/'results'
joints=[2,3,4,5,7,8,9,10,12,13,14,15,17,18,19,21,22,25,26,27,29,30]
roots=[2,7,12,17,25]
edges=[(2,3),(7,8),(12,13),(17,18),(25,26),(3,4),(8,9),(13,14),(18,19),(26,27),(4,5),(9,10),(14,15),(19,21),(19,22),(27,29),(27,30)]
times=np.array([80,160,320,400,560,720,880,1000]); frames=times//40-1
mapping={16:13,20:19,23:22,24:13,28:27,31:30}
def chain(j):
    if j in [2,3,4,5]:return 'right_leg'
    if j in [7,8,9,10]:return 'left_leg'
    if j in [12,13,14,15]:return 'trunk'
    if j in [17,18,19,21,22]:return 'left_arm'
    if j in [25,26,27,29,30]:return 'right_arm'
    return 'unpredicted'

def main():
    z=np.load(out/'sample_arrays.npz')
    w=pd.read_csv(out/'windows.csv'); assert w.sample_id.is_unique and len(w)==3840
    manifest=json.loads((out.parent/'protocol_manifest.json').read_text())
    errs={m:z[m+'_err'][:,frames].astype('float64') for m in ['fd','lie']}
    delta=errs['fd']-errs['lie']; mean=delta.mean((1,2))
    w['history_speed_m_s']=z['history_speed']
    q=np.quantile(w.history_speed_m_s,[1/3,2/3])
    w['bucket']=np.select([w.history_speed_m_s<=q[0],w.history_speed_m_s<=q[1]],['low','middle'],default='high')
    w['fd_minus_lie_mm']=mean
    w.to_csv(out/'window_statistics.csv',index=False)
    def distribution(col,filename):
        t=w.groupby(col).fd_minus_lie_mm.agg(['count','mean','median',lambda a:a.quantile(.1),lambda a:a.quantile(.9)])
        t.columns=['windows','paired_mean_mm','median','p10','p90']; t['seed']=888
        t.to_csv(out/filename);return t.sort_values('paired_mean_mm')
    actions=distribution('action','paired_per_action.csv')
    buckets=distribution('bucket','paired_by_motion_bucket.csv')
    seg=np.where(times<=400,1,np.where(times<=800,2,3))
    t=pd.DataFrame(dict(ms=times,segment=seg,fd=errs['fd'].mean((0,2)),lie=errs['lie'].mean((0,2)),fd_minus_lie=delta.mean((0,2))))
    t.to_csv(out/'paired_per_time.csv',index=False)
    chains=[chain(mapping.get(j,j)) for j in range(32)]
    ch=pd.DataFrame([dict(chain=c,joints=chains.count(c),delta_mm=delta[:,:,np.array(chains)==c].mean(),contribution_mm=delta[:,:,np.array(chains)==c].sum(2).mean()/32) for c in sorted(set(chains))]).sort_values('contribution_mm',ascending=False)
    ch.to_csv(out/'paired_per_chain.csv',index=False)
    joint=pd.DataFrame({'joint':range(32),'chain':chains,'selected22':[j in joints for j in range(32)],'source_joint':[mapping.get(j,j) for j in range(32)],'delta_mm':delta.mean((0,1))})
    joint.to_csv(out/'joint_means.csv',index=False)
    # One shared truth plus two model-specific predictions per unique paired key.
    xyz={m:z[m+'_xyz'] for m in errs}; truth=z['gt'];valid=z['valid']
    bone_index={c:i for i,(p,c) in enumerate(edges)}
    bone_names={c:f'{p}-{c}' for p,c in edges}
    path=out/'paired_per_joint.csv'
    with path.open('w',newline='',encoding='utf8') as f:
        for j in range(32):
            src=mapping.get(j,j)
            batch=w.loc[w.index.repeat(8),['sample_id','subject','action','sequence_id','start_frame','bucket']].reset_index(drop=True)
            batch['joint_id']=j;batch['chain_id']=chains[j];batch['bone_id']=bone_names.get(src,'')
            batch['root_or_edge']=('root' if src in roots else 'edge' if src in joints else 'filled_gt')
            batch['valid_bone_mask']=valid[:,bone_index[src]].repeat(8) if src in bone_index else np.nan
            batch['seed']=888;batch['horizon_ms']=np.tile(times,len(w));batch['segment_id']=np.tile(seg,len(w))
            for m in ['gt','fd','lie']:
                a=truth[:,:,j] if m=='gt' or src not in joints else xyz[m][:,:,joints.index(src)]
                for i,axis in enumerate('xyz'):batch[m+'_'+axis+'_m']=a[:,:,i].ravel()
            batch['error_fd_mm']=errs['fd'][:,:,j].ravel();batch['error_lie_mm']=errs['lie'][:,:,j].ravel();batch['fd_minus_lie_mm']=delta[:,:,j].ravel()
            batch.to_csv(f,index=False,header=j==0,float_format='%.9g')
    # Stratify by action and resample the two whole sequences within each action.
    seq=pd.DataFrame({'action':w.action,'sequence':w.sequence_id,'early':delta[:,:4].mean((1,2))}).groupby(['action','sequence']).early.mean().to_numpy().reshape(15,2)
    rng=np.random.default_rng(888);draw=rng.integers(2,size=(10000,15,2))
    ci=np.quantile(seq[np.arange(15)[None,:,None],draw].mean((1,2)),[.025,.975])
    profiles=[]
    for m in errs:
        for i,ms in enumerate(times):
            idx=frames[i]
            profiles.append(dict(model=m,seed=888,checkpoint=manifest['checkpoints'][m],split='S11',horizon_ms=ms,num_windows=len(w),num_joints=32,mpjpe_mm=errs[m][:,i].mean(),root_mm=z[m+'_roots_mm'][:,idx].mean(),root_aligned_mm=z[m+'_aligned_mm'][:,idx].mean(),direction_angle_deg=z[m+'_angle_deg'][:,idx][valid].mean(),velocity_error_mm_s=z[m+'_vel'][:,idx].mean(),bone_length_error_mm=z[m+'_length_mm'][:,idx].mean()))
    pd.DataFrame(profiles).to_csv(out/'metrics_per_time.csv',index=False)
    # Agg plots; symmetric color scaling around equality.
    for label,values,labels in [('joint',delta.mean(0).T,np.arange(32)),('action',np.stack([delta[w.action==a].mean((0,2)) for a in sorted(w.action.unique())]),sorted(w.action.unique()))]:
        fig,ax=plt.subplots(figsize=(8,7));limit=np.abs(values).max()
        im=ax.imshow(values,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set_xticks(range(8),times);ax.set_yticks(range(len(labels)),labels,fontsize=7);ax.set_xlabel('Horizon (ms)');ax.set_ylabel(label);fig.colorbar(im,label='FD minus Lie (mm)');fig.tight_layout();fig.savefig(out/f'{label}_heatmap.png');plt.close(fig)
    ax=ch.plot.barh(x='chain',y='contribution_mm',legend=False);ax.set_xlabel('Contribution to legacy32 gap (mm)');plt.tight_layout();plt.savefig(out/'chain_contributions.png');plt.close()
    text=['# 阶段 A 配对诊断','',f'两个模型共享 {len(w)} 个 S11 窗口。保留重复抽样，编号含受试者、动作、源序列、25 Hz 起帧和重复序号。正式均值先平均32关节，再等权平均八个时点及窗口，每个动作256窗。正差值表示 Lie 误差较低。', '',
          f"完整 FD {t.fd.mean():.4f} mm，直接 Lie {t.lie.mean():.4f} mm，总差 {mean.mean():.4f} mm。分段差值按各段内的指定时点平均，分别为 "+'、'.join(f'{v:.3f}' for v in t.groupby('segment').fd_minus_lie.mean())+' mm。',
          f'第一段差值的动作分层、按源序列聚类 bootstrap 95% 区间 [{ci[0]:.3f}, {ci[1]:.3f}] mm（10000次）；每动作仅两条序列，此区间只描述本次 S11 抽样。','',
          '贡献最大的两条链（对正式均值的贡献）为 '+'、'.join(f'{r.chain} {r.contribution_mm:+.3f} mm' for r in ch.head(2).itertuples())+'。',
          f'15个动作中 {int((actions.paired_mean_mm>0).sum())} 个改善。最大改善 '+str(actions.index[-1])+f' {actions.iloc[-1,1]:+.3f} mm；最低 '+str(actions.index[0])+f' {actions.iloc[0,1]:+.3f} mm。',
          '仅依历史关节速度分桶，三分位切点 '+str(q.tolist())+' m/s。低、中、高组差值分别为 '+'、'.join(f"{buckets.loc[b,'paired_mean_mm']:.3f}" for b in ['low','middle','high'])+' mm。','',
          'joint_means.csv 标注22个预测关节和回填映射。骨链贡献按32关节权重计；几何误差、根对齐及速度见 metrics_per_time.csv。原始逐帧动力学、逐骨方向误差及第一段子步轨迹距离见 sample_arrays.npz，与 windows.csv 顺序一致。']
    (out/'A_findings.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':main()
