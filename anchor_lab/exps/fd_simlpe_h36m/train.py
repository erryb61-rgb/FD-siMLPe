"""Run from project root. No work starts on import; main guard supports Windows."""
from common import ROOT, seed_all, write_json, rng_state, restore_rng
from exps.fd_simlpe_h36m.config import DEFAULT, resolve_path, device_name
from exps.fd_simlpe_h36m.evaluate import evaluate
import argparse
import json
import platform
import hashlib
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from lib.datasets.fd_h36m import FDH36M, ReplayBatchSampler
from lib.models.fd_simlpe import FDSiMLPe, MODES
from lib.losses.fd_losses import fd_loss


def training_forward(model, history, target, config, iteration):
    if not config.get('rollout_train', False):
        return model(history, horizon=config['output_length'])
    from lib.models.fd_simlpe import project_bone_lengths
    segments = config.get('train_segments', [10, 10, 5])
    if sum(segments) != target.shape[1] or any(n < 1 or n > config['output_length'] for n in segments):
        raise ValueError('Invalid train_segments/target length')
    p = min(1., iteration / max(1, config.get('scheduled_sampling_p_end', 30000)))
    predictions, segment_branches, gate_weights = [], [], []
    penalties, stats = [], {}
    context, offset = None, 0
    for length in segments:
        # Recompute segment activations in backward, preserving the full cross-block graph.
        from torch.utils.checkpoint import checkpoint
        result = checkpoint(model, history, horizon=length, observed_context=context, use_reentrant=False)
        context = result['context']
        pred = result['xyz']
        predictions.append(pred)
        if 'anchor_penalty' in result:
            penalties.append(result['anchor_penalty']*length)
        if config.get('anchor'):
            for key, value in result['aux'].items():
                stats[key] = stats.get(key, 0) + value.detach()*length
        segment_branches.append(result['branch_hypotheses'])
        if 'gate_weights' in result:
            gate_weights.append(result['gate_weights'])
        offset += length
        if offset < target.shape[1]:
            seg = pred if bool((torch.rand(1, device=history.device) < p).item()) else target[:, offset-length:offset]
            if config.get('rollout_bone_reproject', False):
                seg = project_bone_lengths(seg, model.skeleton, context['lengths'])
            history = torch.cat((history[:, length:], seg), 1)
    outputs = dict(xyz=torch.cat(predictions, 1), aux=result['aux'],
                   branch_hypotheses=tuple(torch.cat(b, 2) for b in zip(*segment_branches)),
                   context=context)
    if penalties:
        outputs['anchor_penalty'] = sum(penalties)/offset
    if stats:
        outputs['aux'] = {k:v/offset for k,v in stats.items()}
    if gate_weights:
        outputs['gate_weights'] = torch.cat(gate_weights, dim=0)
    else:
        outputs['fusion_weight'] = result['fusion_weight']
    return outputs


def lr_at(config, iteration):
    """'step' (default) or 'cosine_tail': constant until lr_drop, then cosine down to learning_rate_after."""
    import math
    if config.get('lr_schedule', 'step') == 'cosine_tail':
        if iteration <= config['lr_drop']:
            return config['learning_rate']
        frac = (iteration-config['lr_drop'])/max(config['iterations']-config['lr_drop'], 1)
        return config['learning_rate_after']+.5*(config['learning_rate']-config['learning_rate_after'])*(1+math.cos(math.pi*min(frac, 1.)))
    return config['learning_rate_after'] if iteration > config['lr_drop'] else config['learning_rate']


def run(config, resume=None):
    seed_all(config['seed'])
    device = device_name(config['device'])
    output = resolve_path(config['output_dir'])
    if resume is None:
        output.mkdir(parents=True, exist_ok=False)
    elif config['num_workers'] != 0:
        raise ValueError('Exact data-cursor resume requires num_workers=0')
    sources = list((ROOT/'lib'/'geometry').glob('*.py'))+list((ROOT/'lib'/'models').glob('fd*.py'))+list((ROOT/'lib'/'losses').glob('fd*.py'))+list(Path(__file__).parent.glob('*.py'))+[ROOT/'lib/datasets/fd_h36m.py', ROOT/'exps/baseline_h36m/mlp.py']
    sources += [ROOT/'lib/models/lie_plus.py', ROOT/'lib/models/hybrid.py', ROOT/'lib/gcn.py']
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if resume:
        previous = torch.load(resolve_path(resume), map_location='cpu', weights_only=False)
        if previous.get('source_sha256') != hashes:
            raise ValueError('Source changed since checkpoint; exact resume requires original source snapshot')
        if (output/f'model-iter-{config["iterations"]}.pth').exists():
            raise FileExistsError('Requested final checkpoint already exists')
        if config['iterations'] <= previous['iteration']:
            raise ValueError('Resume target must exceed saved iteration')
    write_json(output/'config.json', config)
    write_json(output/'environment.json', dict(python=platform.python_version(), torch=torch.__version__,
               cuda=torch.version.cuda, device=device, gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
               source_sha256=hashes))
    if resume is None:
        for p in sources:
            saved = output/'source'/p.relative_to(ROOT)
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(p.read_bytes())
    model = FDSiMLPe(config).to(device)
    ema = None
    raw_best = float('inf')
    if 'ema_decay' in config:
        from copy import deepcopy
        ema = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    train = FDH36M(resolve_path(config['data_root']), 'train', config['input_length'], config.get('train_target_length', config['output_length']), config['data_aug'])
    val = FDH36M(resolve_path(config['data_root']), 'validation', config['input_length'], 25)
    sampler = ReplayBatchSampler(len(train), config['batch_size'], config['seed'])
    start, best = 0, float('inf')
    if resume:
        checkpoint = torch.load(resolve_path(resume), map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        sampler.load_state_dict(checkpoint['sampler'])
        start, best = checkpoint['iteration'], checkpoint['best_validation']
        if ema is not None:
            ema.load_state_dict(checkpoint['ema'])
            raw_best = checkpoint['raw_best_validation']
        restore_rng(checkpoint['rng'])
    loader = DataLoader(train, batch_sampler=sampler, num_workers=config['num_workers'],
                        generator=torch.Generator().manual_seed(config['seed']+1), pin_memory=device.startswith('cuda'))
    val_loader = DataLoader(val, batch_size=config['batch_size'], num_workers=0)
    iterator = iter(loader)
    log = (output/'train.jsonl').open('a', encoding='utf-8')
    print(json.dumps(dict(status='START', config=config, parameters=sum(p.numel() for p in model.parameters()),
                          train_windows=len(train), validation_windows=len(val))), flush=True)
    accum, total_seconds = config['accumulation_steps'], time.perf_counter()
    try:
        for iteration in range(start+1, config['iterations']+1):
            model.train()
            if iteration <= config.get('warmup_steps', 0):
                lr = config['learning_rate'] * iteration / max(config.get('warmup_steps', 1), 1)
            else:
                lr = lr_at(config, iteration)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            totals = {}
            for _ in range(accum):
                history, target, _ = next(iterator)
                result = training_forward(model, history.to(device), target.to(device), config, iteration)
                loss, parts = fd_loss(result, target.to(device), config)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite loss at update {iteration}')
                (loss/accum).backward()
                for key, value in parts.items():
                    totals[key] = totals.get(key, 0.)+float(value.detach())/accum
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get('grad_clip', float('inf'))), error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                # Initialized at step zero. First update follows optimizer step 1.
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1-config['ema_decay'])
                    for dest, src in zip(ema.buffers(), model.buffers()):
                        dest.copy_(src)
            if iteration == 1 or iteration % config['print_every'] == 0:
                row = dict(iteration=iteration, lr=lr, losses=totals, gradient_norm=float(grad), elapsed_seconds=time.perf_counter()-total_seconds)
                log.write(json.dumps(row, allow_nan=False)+'\n')
                log.flush()
                print(json.dumps(row, allow_nan=False), flush=True)
            if iteration % config['save_every'] == 0 or iteration == config['iterations']:
                # Validation only, never select a model using S5 test errors.
                score = evaluate(ema if ema is not None else model, val_loader, device)
                if ema is not None:
                    state = rng_state()
                    raw = evaluate(model, val_loader, device)
                    restore_rng(state)
                    raw_metric = sum(raw['mpjpe_mm'])/8
                    raw_improved = raw_metric < raw_best
                    raw_best = min(raw_best, raw_metric)
                    write_json(output/f'validation-raw-{iteration}.json', raw)
                if config.get('anchor') == 'C2' and config.get('prior_decay_tau_init') == 3000:
                    write_json(output/f'tau-{iteration}.json', {k: p.detach().exp().item()
                               for k,p in model.named_parameters() if k.endswith('log_prior_tau')})
                write_json(output/f'validation-{iteration}.json', score)
                metric = sum(score['mpjpe_mm'])/8
                improved = metric < best
                best = min(best, metric)
                checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                                  iteration=iteration, best_validation=best, rng=rng_state(), sampler=sampler.state_dict(),
                                  source_sha256=hashes)
                if ema is not None:
                    checkpoint.update(ema=ema.state_dict(), raw_best_validation=raw_best)
                path = output/f'model-iter-{iteration}.pth'
                temp = path.with_suffix('.tmp')
                torch.save(checkpoint, temp)
                temp.replace(path)
                if ema is not None and raw_improved:
                    write_json(output/'best-raw.json', dict(checkpoint=path.name, iteration=iteration, validation_mean_mm=raw_best))
                if improved:
                    write_json(output/'best.json', dict(checkpoint=path.name, iteration=iteration, validation_mean_mm=best))
                print(f'SAVED {path.name} validation_mean_mm={metric:.5f}', flush=True)
        write_json(output/'status.json', dict(state='completed', iteration=config['iterations']))
    except BaseException as error:
        write_json(output/'status.json', dict(state='stopped_or_failed', error=repr(error)))
        raise
    finally:
        log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--mode', choices=MODES)
    for key in ('seed', 'iterations', 'batch_size', 'accumulation_steps', 'num_workers', 'output_length', 'substeps'):
        parser.add_argument('--'+key.replace('_','-'), type=int)
    for key in ('lambda_control', 'lambda_control_smooth'):
        parser.add_argument('--'+key.replace('_','-'), type=float)
    for key in ('data_root', 'device', 'output_dir'):
        parser.add_argument('--'+key.replace('_','-'))
    parser.add_argument('--resume')
    args = vars(parser.parse_args())
    config_file, resume = args.pop('config'), args.pop('resume')
    config = dict(DEFAULT)
    if resume:
        config.update(torch.load(resolve_path(resume), map_location='cpu', weights_only=False)['config'])
    if config_file:
        config.update(json.loads(resolve_path(config_file).read_text(encoding='utf-8')))
    config.update({k:v for k,v in args.items() if v is not None})
    if config['mode'] == 'constant':
        raise ValueError('constant has no learned parameters; evaluate it with test.py --constant')
    if any(config[k] < 1 for k in ('batch_size', 'accumulation_steps', 'iterations')) or config['output_length'] not in (10, 25):
        raise ValueError('Invalid training configuration')
    if resume:
        saved = torch.load(resolve_path(resume), map_location='cpu', weights_only=False)['config']
        allowed = {'device', 'data_root', 'iterations'}
        if any(config[k] != saved[k] for k in saved if k not in allowed):
            raise ValueError('Resume cannot silently change architecture or experiment settings')
    run(config, resume)


if __name__ == '__main__':
    main()
