#!/usr/bin/env python
"""Idempotent source patches. Run from project root: python next_plan_20261210/apply_patches.py
Every anchor must match exactly once, otherwise nothing is written for that file."""
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent

LR_FUNC = '''def lr_at(config, iteration):
    """'step' (default) or 'cosine_tail': constant until lr_drop, then cosine down to learning_rate_after."""
    import math
    if config.get('lr_schedule', 'step') == 'cosine_tail':
        if iteration <= config['lr_drop']:
            return config['learning_rate']
        frac = (iteration-config['lr_drop'])/max(config['iterations']-config['lr_drop'], 1)
        return config['learning_rate_after']+.5*(config['learning_rate']-config['learning_rate_after'])*(1+math.cos(math.pi*min(frac, 1.)))
    return config['learning_rate_after'] if iteration > config['lr_drop'] else config['learning_rate']


def run(config, resume=None):'''

PATCHES = {
    'lib/models/fd_simlpe.py': [(
        "        if config.get('dual_branch', False):\n"
        "            from lib.models.lie_plus import DualBranchLiePlus\n",
        "        if config.get('hybrid_xyz', False):\n"
        "            from lib.models.hybrid import HybridXYZ\n"
        "            self.dual = HybridXYZ(config, self.skeleton, dct_matrix(config['input_length']))\n"
        "            return\n"
        "        if config.get('dual_branch', False):\n"
        "            from lib.models.lie_plus import DualBranchLiePlus\n")],
    'lib/losses/fd_losses.py': [(
        "        total = xyz + config['lambda_velocity']*vel + config.get('lambda_branch_wta', .1)*branch_wta\n",
        "        total = xyz + config['lambda_velocity']*vel + config.get('lambda_branch_wta', .1)*branch_wta\n"
        "        if 'xyz_plain' in outputs:   # hybrid: keep both branches individually accurate\n"
        "            total = total + config.get('lambda_xyz_branch', .3)*(\n"
        "                (outputs['xyz_plain']-target).norm(dim=-1).mean()+(outputs['xyz_lie']-target).norm(dim=-1).mean())\n")],
    'exps/fd_simlpe_h36m/train.py': [
        ("def run(config, resume=None):", LR_FUNC),
        ("                lr = config['learning_rate_after'] if iteration > config['lr_drop'] else config['learning_rate']\n",
         "                lr = lr_at(config, iteration)\n"),
        ("    sources += [ROOT/'lib/models/lie_plus.py', ROOT/'lib/gcn.py']",
         "    sources += [ROOT/'lib/models/lie_plus.py', ROOT/'lib/models/hybrid.py', ROOT/'lib/gcn.py']")],
}


def main():
    shutil.copyfile(HERE/'hybrid.py', ROOT/'lib/models/hybrid.py')
    shutil.copyfile(HERE/'ensemble_probe.py', ROOT/'exps/fd_simlpe_h36m/ensemble_probe.py')
    shutil.copyfile(HERE/'gen_next_configs.py', ROOT/'exps/fd_simlpe_h36m/gen_next_configs.py')
    shutil.copyfile(HERE/'summarize_next.py', ROOT/'exps/fd_simlpe_h36m/summarize_next.py')
    ok = True
    for rel, edits in PATCHES.items():
        path = ROOT/rel
        raw = path.read_bytes().decode('utf-8')
        crlf = '\r\n' in raw
        text = raw.replace('\r\n', '\n')
        if ('lr_at(config' in text and rel.endswith('train.py')) or ('hybrid_xyz' in text) or ('xyz_plain' in text):
            print('already patched:', rel)
            continue
        for old, new in edits:
            if text.count(old) != 1:
                print(f'ANCHOR NOT UNIQUE/FOUND in {rel}: {old[:60]!r} (count={text.count(old)})')
                ok = False
                break
            text = text.replace(old, new)
        else:
            shutil.copyfile(path, str(path)+'.bak_20261210')
            path.write_bytes((text.replace('\n', '\r\n') if crlf else text).encode('utf-8'))
            print('patched:', rel)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
