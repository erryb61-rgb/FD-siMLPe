"""Generate portable ablations and parameter audit; never starts training."""
from common import ROOT, write_json
from exps.fd_simlpe_h36m.config import DEFAULT
from lib.models.fd_simlpe import FDSiMLPe
import argparse
import platform
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='exps/fd_simlpe_h36m/configs/lie_plus')
    args = parser.parse_args()
    output = ROOT/args.output
    output.mkdir(parents=True, exist_ok=False)
    base = dict(DEFAULT, mode='lie_plus', hidden_dim=66, num_hypotheses=1,
                grouped_projection=False, gcn_layers=0, gcn_every=0, kinematic=False,
                lambda_diversity=0., wta_on_velocity=False)
    grouped = dict(grouped_projection=True, hidden_dim=200, c_hidden=11, c_per_edge=12)
    variants = dict(
        baseline=dict(mode='baseline'), lie=dict(mode='lie'), wide=dict(mode='lie',hidden_dim=200),
        kinematic=dict(kinematic=True),
        grouped_only=grouped,
        frontend=dict(grouped,gcn_layers=1),
        interleaved=dict(grouped,gcn_every=1),
        multihyp=dict(num_hypotheses=4),
        full=dict(grouped,gcn_layers=1,gcn_every=1,kinematic=True,num_hypotheses=4),
        identity=dict(grouped,gcn_layers=1,gcn_every=1,kinematic=True,num_hypotheses=4,identity_adjacency=True))
    full = dict(base,**variants['full'])
    target = sum(p.numel() for p in FDSiMLPe(full).parameters())
    # Nearest integer-width FC control, same four-head decoder and kinematics.
    def count(width):
        cfg = dict(base,hidden_dim=width,num_hypotheses=4,kinematic=True)
        return sum(p.numel() for p in FDSiMLPe(cfg).parameters())
    width = min(range(66,500),key=lambda w: abs(count(w)-target))
    variants['matched_fc'] = dict(hidden_dim=width,num_hypotheses=4,kinematic=True)
    for weight in (0.,1e-7,1e-5):
        variants['full_reg_'+str(weight)] = dict(variants['full'],lambda_control=weight,lambda_control_smooth=weight)
    audit = {}
    for name, changes in variants.items():
        for seed in (304,2026,888):
            cfg = dict(base,**changes); cfg.update(seed=seed,output_dir=f'runs/lie_plus/{name}_seed{seed}')
            write_json(output/f'{name}_seed{seed}.json',cfg)
        audit[name] = dict(parameters=sum(p.numel() for p in FDSiMLPe(cfg).parameters()), hidden_dim=cfg['hidden_dim'],status='not_trained')
    write_json(output/'parameter_audit.json',audit)
    write_json(output/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    print(audit)


if __name__ == '__main__':
    main()
