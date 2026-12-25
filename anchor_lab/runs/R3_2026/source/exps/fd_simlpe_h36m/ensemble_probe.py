#!/usr/bin/env python
"""Prediction dump + horizon-wise stacking.
  predict: run ONE model (rollout 10+10+5 -> 25 frames) on S11/S5, optional left/right-mirror TTA.
  stack:   fit per-frame member weights on S11 only; --final applies frozen S11 weights to S5 once."""
from common import seed_all
from exps.fd_simlpe_h36m.config import DEFAULT, resolve_path, device_name
from lib.datasets.fd_h36m import FDH36M
from lib.geometry.skeleton import JOINTS
from lib.models.fd_simlpe import FDSiMLPe, rollout
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

FRAMES = (1, 3, 7, 9, 13, 17, 21, 24)
DUP_DST = [16, 20, 23, 24, 28, 31]
DUP_SRC = [13, 19, 22, 13, 27, 30]
TAG = {'validation': 'val', 'test': 'test'}


def mirror_perm():
    pairs = {2: 7, 3: 8, 4: 9, 5: 10, 17: 25, 18: 26, 19: 27, 21: 29, 22: 30}
    pairs.update({v: k for k, v in pairs.items()})
    index = {j: i for i, j in enumerate(JOINTS)}
    if not all(j in index for j in pairs):
        raise RuntimeError('JOINTS does not contain the expected left/right pairs; TTA unavailable')
    return [index[pairs.get(j, j)] for j in JOINTS]


def build(args):
    cfg, ckpt = dict(DEFAULT), None
    if args.model_pth:
        ckpt = torch.load(resolve_path(args.model_pth), map_location='cpu', weights_only=False)
        cfg.update(ckpt['config'])
    else:
        cfg['mode'] = 'baseline'
    seed_all(cfg['seed'])
    device = device_name(args.device)
    model = FDSiMLPe(cfg).to(device)
    if ckpt:
        model.load_state_dict(ckpt['model'], strict=True)
    else:
        state = torch.load(resolve_path(args.legacy_model_pth), map_location='cpu', weights_only=True)
        # Legacy checkpoints use the former name for the same 48 MLP blocks.
        state = {k.replace('motion_transformer.transformer.', 'motion_mlp.mlps.'): v for k,v in state.items()}
        model.backbone.load_state_dict(dict(state, dct=model.backbone.dct), strict=True)
    return cfg, model.eval(), device


@torch.no_grad()
def run_predict(args):
    cfg, model, device = build(args)
    dataset = FDH36M(resolve_path(cfg['data_root']), args.split, cfg['input_length'], 25)
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], num_workers=0)
    perm = mirror_perm() if args.tta_axis is not None else None
    plain, flipped, targets, actions = [], [], [], []
    for history, target, action in loader:
        h = history[:, :, JOINTS].to(device)
        plain.append(rollout(model, h, 25)[0].float().cpu())
        if perm is not None:
            axis = args.tta_axis
            x = h[:, :, perm].clone()
            c = x[..., axis].mean((1, 2), keepdim=True)
            x[..., axis] = 2*c - x[..., axis]
            y = rollout(model, x, 25)[0].clone()
            y[..., axis] = 2*c - y[..., axis]
            flipped.append(y[:, :, perm].float().cpu())
        targets.append(target.float())
        actions.append(action)
    out = dict(pred=torch.cat(plain).numpy(), target=torch.cat(targets).numpy(),
               actions=torch.cat(actions).numpy())
    if perm is not None:
        out['pred_flip'] = torch.cat(flipped).numpy()
    path = Path(args.out.replace('{split}', TAG[args.split]))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, **out)
    err = action_mean(legacy_error(torch.from_numpy(out['pred']), torch.from_numpy(out['target'])),
                      torch.from_numpy(out['actions']).long())
    print(f'saved {path}  plain 8-pt mean = {sum(float(err[i]) for i in FRAMES)/8:.3f} mm', flush=True)
    if perm is not None:
        err = action_mean(legacy_error(torch.from_numpy(out['pred_flip']), torch.from_numpy(out['target'])),
                          torch.from_numpy(out['actions']).long())
        print(f'   flipped-only 8-pt mean = {sum(float(err[i]) for i in FRAMES)/8:.3f} mm', flush=True)


def legacy_error(pred, target):
    filled = target.clone()
    filled[:, :, list(JOINTS)] = pred
    filled[:, :, DUP_DST] = filled[:, :, DUP_SRC]
    return (filled-target).norm(dim=-1).mean(-1)*1000


def action_mean(err, actions):
    return torch.stack([err[actions == a].mean(0) for a in range(15)]).mean(0)


def load_member(spec, tag):
    path, _, mode = spec.partition('#')
    d = np.load(path.replace('{split}', tag))
    pred = torch.from_numpy(d['pred'])
    if mode:
        if 'pred_flip' not in d.files:
            raise ValueError(f'{path} has no pred_flip')
        flip = torch.from_numpy(d['pred_flip'])
        pred = flip if mode == 'flip' else (pred+flip)/2
    return pred, torch.from_numpy(d['target']), torch.from_numpy(d['actions']).long()


def load_group(text, tag):
    name, _, specs = text.partition('=')
    preds, ref = [], None
    for spec in specs.split('+'):
        pred, target, actions = load_member(spec, tag)
        if ref is not None and not torch.equal(ref[0], target):
            raise ValueError('Members were evaluated on different windows')
        ref = (target, actions)
        preds.append(pred)
    return name, torch.stack(preds).mean(0), ref[0], ref[1]


def table(pred, target, actions):
    err = action_mean(legacy_error(pred, target), actions)
    pts = [float(err[i]) for i in FRAMES]
    return pts, sum(pts)/8


def line(name, pts, mean):
    return f'{name:<30s}' + ' '.join(f'{v:7.2f}' for v in pts) + f' | {mean:7.3f}'


def combine(members, w):
    return (w[None, :, :, None, None]*members).sum(1)


def fit(members, target, actions, degree, steps):
    m = members.shape[1]
    t = torch.linspace(-1, 1, 25)
    basis = torch.stack([t**k for k in range(degree+1)], 1)
    theta = torch.zeros(m, degree+1, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=0.05)
    for _ in range(steps):
        w = (theta @ basis.T).softmax(0)
        loss = action_mean(legacy_error(combine(members, w), target), actions).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (theta @ basis.T).softmax(0).detach()


def run_stack(args):
    groups = [load_group(g, 'val') for g in args.member]
    names = [g[0] for g in groups]
    members = torch.stack([g[1] for g in groups], 1)
    target, actions = groups[0][2], groups[0][3]
    print(f"{'S11 (validation)':<30s}" + ' '.join(f'{t:>7d}' for t in (80, 160, 320, 400, 560, 720, 880, 1000)) + ' |    mean')
    result = dict(members=names, frames_ms=[80, 160, 320, 400, 560, 720, 880, 1000])
    for i, name in enumerate(names):
        pts, mean = table(members[:, i], target, actions)
        print(line(name, pts, mean))
        result[f'single_{name}'] = dict(val=pts, val_mean=mean)
    pts, mean = table(members.mean(1), target, actions)
    print(line('uniform average', pts, mean))
    result['uniform'] = dict(val=pts, val_mean=mean)
    fitted = {}
    for degree in args.degrees:
        w = fit(members, target, actions, degree, args.steps)
        pts, mean = table(combine(members, w), target, actions)
        print(line(f'stacked (poly degree {degree})', pts, mean))
        fitted[degree] = w
        result[f'stack_deg{degree}'] = dict(weights=w.tolist(), val=pts, val_mean=mean)
    if args.final:
        print('\n=== FINAL: frozen S11 weights applied once to S5 ===', flush=True)
        test = [load_group(g, 'test') for g in args.member]
        if [g[0] for g in test] != names:
            raise ValueError('member order changed')
        tmembers = torch.stack([g[1] for g in test], 1)
        ttarget, tactions = test[0][2], test[0][3]
        for i, name in enumerate(names):
            pts, mean = table(tmembers[:, i], ttarget, tactions)
            print(line(name, pts, mean))
            result[f'single_{name}']['test'] = pts
            result[f'single_{name}']['test_mean'] = mean
        pts, mean = table(tmembers.mean(1), ttarget, tactions)
        print(line('uniform average', pts, mean))
        result['uniform'].update(test=pts, test_mean=mean)
        for degree, w in fitted.items():
            pts, mean = table(combine(tmembers, w), ttarget, tactions)
            print(line(f'stacked (poly degree {degree})', pts, mean))
            result[f'stack_deg{degree}'].update(test=pts, test_mean=mean)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('predict')
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument('--model-pth')
    g.add_argument('--legacy-model-pth')
    a.add_argument('--split', choices=['validation', 'test'], required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--device', default='auto')
    a.add_argument('--tta-axis', type=int, choices=[0, 1, 2])
    b = sub.add_parser('stack')
    b.add_argument('--member', action='append', required=True)
    b.add_argument('--degrees', type=int, nargs='+', default=[0, 3])
    b.add_argument('--steps', type=int, default=400)
    b.add_argument('--final', action='store_true')
    b.add_argument('--out')
    args = p.parse_args()
    run_predict(args) if args.cmd == 'predict' else run_stack(args)


if __name__ == '__main__':
    main()
