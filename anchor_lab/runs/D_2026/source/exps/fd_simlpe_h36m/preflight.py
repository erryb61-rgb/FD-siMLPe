"""Bounded validation, no optimizer updates or trained checkpoint creation."""
from common import ROOT, seed_all, write_json
from exps.fd_simlpe_h36m.config import DEFAULT, resolve_path
import argparse
import time
import platform
import torch
from lib.datasets.fd_h36m import FDH36M, annotation_dir, ACTIONS, SPLITS
from lib.geometry.motion_codec import GeometryMotionEncoder
from lib.geometry.skeleton import h36m_skeleton, JOINTS
from lib.models.fd_simlpe import FDSiMLPe, MODES, rollout
from lib.losses.fd_losses import fd_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data')
    p.add_argument('--output', default='runs/fd_checks/preflight.json')
    args = p.parse_args()
    seed_all(DEFAULT['seed'])
    torch.set_num_threads(2)
    data = annotation_dir(resolve_path(args.data_root))
    missing = [str(data/s/f'{a}_{i}.txt') for split in SPLITS.values() for s in split
               for a in ACTIONS for i in (1,2) if not (data/s/f'{a}_{i}.txt').is_file()]
    if missing:
        raise FileNotFoundError(missing)
    helper = object.__new__(FDH36M)
    sequence = helper._preprocess(str(data/'S1'/'walking_1.txt'))/1000
    windows = torch.stack([sequence[i:i+60, JOINTS] for i in range(32)])
    x, y = windows[:,:50], windows[:,50:]
    skeleton = h36m_skeleton()
    encoded = GeometryMotionEncoder(skeleton)(x)
    report = dict(status='preflight_only_not_trained', python=platform.python_version(), torch=torch.__version__,
                  actual_data_dir=str(data), required_files_verified=210, splits=SPLITS,
                  input_native_indices=JOINTS, forest_roots_native=[JOINTS[i] for i in skeleton.roots],
                  native_edges=[(JOINTS[p],JOINTS[c]) for p,c in skeleton.edges],
                  zero_offset_aliases=skeleton.aliases, K=len(skeleton.edges), R=len(skeleton.roots), E=len(skeleton.pairs),
                  history_reconstruction_mm=float(encoded['history_reconstruction_error']*1000),
                  invalid_edge_fraction=float(encoded['invalid_edge_fraction']),
                  ambiguous_increment_fraction=float(encoded['ambiguous_increment_fraction']),
                  feature_dim=encoded['features'].shape[-1], modes={}, devices={})
    for mode in MODES:
        model = FDSiMLPe(dict(DEFAULT,mode=mode))
        report['modes'][mode] = {'parameters':sum(p.numel() for p in model.parameters())}
    reference_state = FDSiMLPe(DEFAULT).state_dict()
    reference_output = None
    for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        cfg = dict(DEFAULT)
        model = FDSiMLPe(cfg).to(device)
        model.load_state_dict(reference_state)
        batch = 2 if device == 'cpu' else 32
        dx, dy = x[:batch].to(device), y[:batch].to(device)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        # Eight backward passes, NO optimizer.step(): validate actual accumulation memory.
        model.zero_grad(set_to_none=True)
        for _ in range(8):
            outputs = model(dx)
            loss, _ = fd_loss(outputs,dy,cfg)
            (loss/8).backward()
        if not all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):
            raise FloatingPointError('Preflight nonfinite parameter gradient')
        with torch.no_grad():
            pred, _ = rollout(model,dx,25)
        if device == 'cuda':
            torch.cuda.synchronize()
        head_grad = model.dynamics_head.net[-1].weight.grad
        k,e = model.k,len(skeleton.pairs)
        row = dict(batch_size=batch, accumulation_steps=8, output_shape=list(outputs['xyz'].shape),
                   rollout_shape=list(pred.shape), seconds=time.perf_counter()-start,
                   peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
                   initial_loss=float(loss.detach()), initial_damping=float(outputs['aux']['damping'].detach().mean()),
                   initial_kappa=float(outputs['aux']['kappa'].detach().mean()),
                   grad_norm_d=float(head_grad[:k].norm()),grad_norm_kappa=float(head_grad[k:k+e].norm()),
                   grad_norm_preferred=float(head_grad[k+e:].norm()),
                   grad_norm_control=float(model.backbone.motion_fc_out.weight.grad[:3*k].norm()),
                   unit_error=float(outputs['aux']['unit_error'].detach()),
                   horizontal_error=float(outputs['aux']['horizontal_error'].detach()))
        if device == 'cuda':
            row['gpu'] = torch.cuda.get_device_name(0)
            torch.testing.assert_close(outputs['xyz'][:2].detach().cpu(), reference_output, atol=2e-5, rtol=1e-4)
            row['cpu_gpu_max_abs_xyz_m'] = float((outputs['xyz'][:2].detach().cpu()-reference_output).abs().max())
        else:
            reference_output = outputs['xyz'].detach().clone()
        report['devices'][device] = row
        del outputs, loss, pred, model
    path = resolve_path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path,report)
    print(path.read_text(encoding='utf-8'),flush=True)


if __name__ == '__main__':
    main()
