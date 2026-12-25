import copy,json,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import torch
C=Path(__file__).resolve().parent;W=C/"template"
sys.path[:0]=[str(W),str(W/"lib"),str(W/"exps/fd_simlpe_h36m")]
from common import seed_all
from lib.models.fd_simlpe import FDSiMLPe
from lib.losses.fd_losses import fd_loss
from exps.fd_simlpe_h36m.config import DEFAULT
from control_optimizer import build_optimizer
import train
torch.set_num_threads(2)
cfg=dict(DEFAULT,mode="full",device="cpu",num_layers=2,seed=304)
seed_all(304);a=FDSiMLPe(cfg);ra=torch.get_rng_state()
seed_all(304);b=FDSiMLPe(dict(cfg,split_output=True));rb=torch.get_rng_state()
assert torch.equal(ra,rb)
def canonical(m):
    state=m.state_dict()
    if "backbone.motion_fc_out.control.weight" in state:
        prefix="backbone.motion_fc_out."
        for part in ("weight","bias"):
            state[prefix+part]=torch.cat([state.pop(prefix+n+"."+part) for n in ("control","roots")])
    return state
for name,value in canonical(a).items():torch.testing.assert_close(value,canonical(b)[name],atol=0,rtol=0)
x=torch.randn(2,50,22,3)*.05
y=torch.randn(2,10,22,3)*.05
oa=build_optimizer(a,cfg);ob=build_optimizer(b,dict(cfg,split_output=True))
for i in range(3):
    for model,opt in ((a,oa),(b,ob)):
        opt.zero_grad();result=model(x);loss,_=fd_loss(result,y,cfg);loss.backward();opt.step()
    for name,value in canonical(a).items():torch.testing.assert_close(value,canonical(b)[name],atol=2e-7,rtol=1e-6)
    torch.testing.assert_close(a(x)["xyz"],b(x)["xyz"],atol=1e-6,rtol=1e-5)
class FakeData:
    def __init__(self,*args):pass
    def __len__(self):return 16
    def __getitem__(self,i):
        g=torch.Generator().manual_seed(i)
        x=torch.randn(50,22,3,generator=g)*.05
        if torch.rand(())>.5:x=x.flip(0)
        return x,x[-10:]+.01,0
with tempfile.TemporaryDirectory() as temp,patch.object(train,"FDH36M",FakeData),patch.object(train,"evaluate",return_value={"mpjpe_mm":[1.]*8}):
    c=dict(cfg,split_output=True,control_lr_multiplier=2.,batch_size=2,accumulation_steps=2,iterations=2,save_every=1,output_dir=str(Path(temp)/"continuous"))
    train.run(c)
    first=torch.load(Path(c["output_dir"])/"model-iter-2.pth",weights_only=False)
    c.update(iterations=1,output_dir=str(Path(temp)/"resumed"));train.run(c)
    path=str(Path(c["output_dir"])/"model-iter-1.pth")
    c["iterations"]=2;train.run(c,path)
    second=torch.load(Path(c["output_dir"])/"model-iter-2.pth",weights_only=False)
    def equal(a,b):
        if isinstance(a,torch.Tensor):assert torch.equal(a,b)
        elif isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:equal(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):equal(x,y)
        else:assert a==b
    equal(first["model"],second["model"]);equal(first["optimizer"],second["optimizer"]);equal(first["sampler"],second["sampler"])
    equal(first["rng"]["torch"],second["rng"]["torch"])
(C/"preflight.json").write_text(json.dumps(dict(passed=True,initial_state_exact=True,rng_exact=True,adam_three_updates_equivalent=True,full_multiplier2_resume_exact=True),indent=2))
print("PASS split initialization, RNG, Adam updates, and full-model resume")
