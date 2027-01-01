"""Rebuild the C2 long-horizon report from saved validation and S5 records."""
from c2_batch import runs, changes, read, config, base
from statistics import mean
from math import isclose

points = [80,160,320,400,560,1000]
paper = [9.6,21.7,46.3,57.3,75.7,109.4]
def values(r):
    assert r['protocol'].startswith('legacy32_fill') and len(r['per_action_mm'])==15
    assert r['time_ms']==[80,160,320,400,560,720,880,1000]
    for i,v in enumerate(r['mpjpe_mm']):
        assert isclose(v,mean(a[i] for a in r['per_action_mm'].values()),abs_tol=1e-8)
    return [r['mpjpe_mm'][r['time_ms'].index(t)] for t in points]
def fmt(v): return ' / '.join(f'{x:.4f}' for x in v)
def diff(v,b): return ' / '.join(f'{x-y:+.4f}' for x,y in zip(v+[mean(v[:4])],b+[mean(b[:4])]))
original = values(read(runs/'C2_2026/S5.json'))
lines = ['# C2 长时调参第一批','', '六组均为 seed 2026，目标 35000 步。S11 每 5000 步按 legacy32_fill 等动作平均，再取八时点平均最低的权重。S5 仅用于最终测试。', '',
'T1 对融合位置误差使用 1 + (t/10)²，t 从 1 到 10，按帧数求均值。速度、分支 WTA 不加权。C2 没有调制正则项。T3、T4 的 k_low 仅影响部分 R 组。T5 的 lambda_delta 需要 anchor_penalty，C2 未返回该项。三组仅作重复性对照。', '',
'T6 从初始权重开始，在第 1 次及以后每次优化器更新后做 EMA，衰减 0.999。原始权重单独按 S11 选优。', '',
'## S11 进度与验证均值（mm）','','|组别|配置变化|已记录步数|5k|10k|15k|20k|25k|30k|35k|最佳步数|最佳均值|','|---|---|---:|'+'---:|'*9]
results=[]
for name,change in changes.items():
    d=runs/name
    if (d/'config.json').exists(): assert read(d/'config.json')==config(name)
    log=d/'train.jsonl'
    rows=log.read_text().splitlines() if log.exists() else []
    step=read(d/'status.json')['iteration'] if (d/'status.json').exists() and read(d/'status.json')['state']=='completed' else (0 if not rows else __import__('json').loads(rows[-1])['iteration'])
    for suffix in (['','-raw'] if name=='C2T6' else ['']):
        scores={}; cells=[]
        for i in range(5000,35001,5000):
            p=d/f'validation{suffix}-{i}.json'
            if p.exists():
                r=read(p); values(r); scores[i]=sum(r['mpjpe_mm'])/8
            cells.append(f'{scores[i]:.5f}' if i in scores else '—')
        best=min(scores,key=scores.get) if scores else None
        label=name+suffix
        desc='原始权重' if suffix else '%s=%s'%next(iter(change.items()))
        lines.append('|'+ '|'.join([label,desc,str(step),*cells,str(best or '—'),f'{scores[best]:.6f}' if best else '—'])+'|')
        p=d/f'S5{suffix}.json'
        if p.exists():
            r=read(p); b=read(d/f'best{suffix}.json')
            assert len(scores)==7 and r['iteration']==b['iteration']==best and r['split']=='test'
            assert b['validation_mean_mm']==scores[best] and r['config']==config(name)
            if name=='C2T6': assert r['weights']==('model' if suffix else 'ema')
            results.append((label,values(r)))
tau=runs/'C2T2/tau-35000.json'
if tau.exists(): lines+=['','T2 第 35000 步学习到的 τ 为 '+', '.join(f'{k} = {v:.6f}' for k,v in read(tau).items())]
lines+=['','## S5 最终测试（mm）','','各列按 80 / 160 / 320 / 400 / 560 / 1000 ms 排列。差值为本组减参照，末项为前四平均差。按未舍入值判定各短时点增幅 ≤ 0.05 mm，长时分别 < 75.7 和 < 109.4 mm。','','|组别|六时点|前四平均|相对 C2|相对论文|80 / 160 / 560 / 1000 达标|','|---|---|---:|---|---|---|']
for label,v in [('原版 C2',original),('论文',paper),*results]:
    checks=[v[i]<=original[i]+.05 for i in (0,1)]+[v[4]<75.7,v[5]<109.4]
    lines.append(f'|{label}|{fmt(v)}|{mean(v[:4]):.4f}|{diff(v,original)}|{diff(v,paper)}|'+ ' / '.join('是' if x else '否' for x in checks)+'|')
lines+=['',f'已核验 {len(results)}/7 份 S5 结果（含 T6 原始权重）。原始文件见 `runs/C2T*/` 下的 config、validation、best 和 S5 JSON。']
(base/'C2_batch1.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
