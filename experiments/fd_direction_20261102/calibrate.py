exec((__import__('pathlib').Path(__file__).parent/'smoke.py').read_text().split('torch.cuda.reset_peak_memory_stats()')[0])
result=model(x)
loss,parts=fd_loss(result,y,cfg)
params=list(model.parameters())
base=loss-cfg['lambda_direction']*parts['direction']
def norm(value):
    gradients=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
    return sum(g.square().sum() for g in gradients if g is not None).sqrt().item()
a=norm(base); b=norm(cfg['lambda_direction']*parts['direction'])
assert a>0 and b>0 and all(torch.isfinite(v) for v in parts.values())
report={'losses':{k:v.item() for k,v in parts.items()},'base_gradient_norm':a,'weighted_direction_gradient_norm':b,'gradient_ratio':b/a,'lambda_direction':cfg['lambda_direction'],'selection':'fixed a priori 0.1; training S1 only; no optimizer updates'}
assert b/a < 1, 'Direction term dominates: review coefficient before training'
(trial/'calibration.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
