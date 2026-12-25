"""Build isolated control-row optimizer groups preserving original initial weights."""
from pathlib import Path
import shutil,difflib
C=Path(__file__).resolve().parent
S=C.parent
for folder in ("exps","lib","tests"):
    shutil.copytree(S/"template"/folder,C/"template"/folder,ignore=shutil.ignore_patterns("__pycache__"))
ws=C/"template"
p=ws/"lib/models/fd_simlpe.py"
old=p.read_text(encoding="utf-8-sig")
split='''
class SplitOutput(nn.Module):
    def __init__(self, original, control_rows):
        super().__init__()
        self.control = nn.Linear(original.in_features, control_rows)
        self.roots = nn.Linear(original.in_features, original.out_features-control_rows)
        with torch.no_grad():
            self.control.weight.copy_(original.weight[:control_rows])
            self.control.bias.copy_(original.bias[:control_rows])
            self.roots.weight.copy_(original.weight[control_rows:])
            self.roots.bias.copy_(original.bias[control_rows:])

    @property
    def weight(self):
        return torch.cat((self.control.weight, self.roots.weight))

    @property
    def bias(self):
        return torch.cat((self.control.bias, self.roots.bias))

    def forward(self, x):
        # Keep one GEMM to preserve original forward summation order.
        return F.linear(x, self.weight, self.bias)

'''
code=old.replace("class FDSiMLPe(nn.Module):",split+"class FDSiMLPe(nn.Module):")
anchor="    def forward(self, x_obs, horizon=None, observed_context=None):"
assert code.count(anchor)==1
code=code.replace(anchor,"""        if config.get('control_lr_multiplier', 1.) != 1. or config.get('split_output', False):
            with torch.random.fork_rng(devices=[]):
                self.backbone.motion_fc_out = SplitOutput(self.backbone.motion_fc_out, 3*self.k)

"""+anchor)
p.write_text(code,encoding="utf8")
p=ws/"exps/fd_simlpe_h36m/train.py"
code=p.read_text(encoding="utf-8-sig")
anchor="    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])"
code=code.replace(anchor,"""    from control_optimizer import build_optimizer
    optimizer = build_optimizer(model, config)""")
code=code.replace("group['lr'] = lr","group['lr'] = lr * group.get('lr_multiplier', 1.)")
p.write_text(code,encoding="utf8")
p=ws/"exps/fd_simlpe_h36m/diagnosis_stats.py"
code=p.read_text(encoding="utf-8-sig")
code=code.replace("model.backbone.motion_fc_out.weight.grad.norm().item()","output_gradient(model)")
code=code.replace("@torch.no_grad()",'''def output_gradient(model):
    layer = model.backbone.motion_fc_out
    if hasattr(layer, 'control'):
        return torch.sqrt(layer.control.weight.grad.square().sum()+layer.roots.weight.grad.square().sum()).item()
    return layer.weight.grad.norm().item()

@torch.no_grad()''')
p.write_text(code,encoding="utf8")
for rel in ("lib/models/fd_simlpe.py","exps/fd_simlpe_h36m/train.py","exps/fd_simlpe_h36m/diagnosis_stats.py"):
    a=(S/"template"/rel).read_text(encoding="utf-8-sig");b=(ws/rel).read_text(encoding="utf8")
    with (C/"changes.diff").open("a",encoding="utf8") as f:f.write("".join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile=rel,tofile=rel)))
