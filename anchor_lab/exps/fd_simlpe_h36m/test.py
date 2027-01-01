from common import seed_all, write_json
from exps.fd_simlpe_h36m.config import DEFAULT, resolve_path, device_name
from exps.fd_simlpe_h36m.evaluate import evaluate
import argparse
import torch
from torch.utils.data import DataLoader
from lib.datasets.fd_h36m import FDH36M
from lib.models.fd_simlpe import FDSiMLPe


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--model-pth')
    group.add_argument('--legacy-model-pth', help='Original pure-MLP 48-layer state_dict')
    group.add_argument('--constant', action='store_true')
    p.add_argument('--raw', action='store_true')
    p.add_argument('--data-root')
    p.add_argument('--bone-reproject', action='store_true')
    p.add_argument('--hypothesis-aggregate', choices=['mean','median'])
    p.add_argument('--rollout-bone-reproject', action='store_true')
    p.add_argument('--device', default='auto')
    p.add_argument('--split', choices=['validation','test'], default='test')
    p.add_argument('--output', required=True)
    p.add_argument('--aggregate', choices=['mean','median','best'], default='mean')
    args = p.parse_args()
    cfg = dict(DEFAULT)
    checkpoint = None
    if args.model_pth:
        checkpoint = torch.load(resolve_path(args.model_pth), map_location='cpu', weights_only=False)
        cfg.update(checkpoint['config'])
    else:
        cfg['mode'] = 'baseline' if args.legacy_model_pth else 'constant'
    if args.data_root:
        cfg['data_root'] = args.data_root
    seed_all(cfg['seed'])
    if args.bone_reproject:
        cfg['bone_reproject'] = True
    device = device_name(args.device)
    if args.hypothesis_aggregate:
        cfg['hypothesis_aggregate'] = args.hypothesis_aggregate
    if args.rollout_bone_reproject:
        cfg['rollout_bone_reproject'] = True
    model = FDSiMLPe(cfg).to(device)
    if checkpoint:
        key = 'ema' if 'ema_decay' in cfg and not args.raw else 'model'
        model.load_state_dict(checkpoint[key], strict=True)
    elif args.legacy_model_pth:
        state = torch.load(resolve_path(args.legacy_model_pth), map_location='cpu', weights_only=True)
        state = dict(state, dct=model.backbone.dct)
        model.backbone.load_state_dict(state, strict=True)
    dataset = FDH36M(resolve_path(cfg['data_root']), args.split, cfg['input_length'], 25)
    result = evaluate(model, DataLoader(dataset, batch_size=cfg['batch_size'], num_workers=0), device, aggregate=args.aggregate)
    result.update(config=cfg, split=args.split, checkpoint=args.model_pth or args.legacy_model_pth,
                  iteration=checkpoint['iteration'] if checkpoint else None)
    if checkpoint and 'ema_decay' in cfg:
        result['weights'] = key
    path = resolve_path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, result)
    text = 'Time(ms): '+', '.join(map(str,result['time_ms']))+'\nMPJPE(mm): '+', '.join(f'{v:.4f}' for v in result['mpjpe_mm'])
    path.with_suffix('.txt').write_text(text+'\n', encoding='utf-8')
    print(text, flush=True)


if __name__ == '__main__':
    main()
