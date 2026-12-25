import unittest
from unittest.mock import patch
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'exps/fd_simlpe_h36m'))
import torch
from test_fd_h36m import history
from exps.fd_simlpe_h36m.config import DEFAULT
from exps.fd_simlpe_h36m.train import training_forward
from lib.models.fd_simlpe import FDSiMLPe
from lib.losses.fd_losses import fd_loss


class LongHorizonTests(unittest.TestCase):
    def test_checkpoint_gradients_and_training_median_bypass(self):
        cfg=dict(DEFAULT, mode='lie_plus',dual_branch=True,hidden_dim=204,num_layers=2,
                 prior_decay_mode='learnable', rollout_train=True, train_segments=[10,10,5],
                 rollout_bone_reproject=True,long_horizon_alpha=1.,hypothesis_aggregate='median')
        m=FDSiMLPe(cfg)
        reference=copy.deepcopy(m)
        reference.dual.config['hypothesis_aggregate']='mean'
        x=history(); target=x[:,-25:]
        out=training_forward(m,x,target,cfg,30000)
        loss,_=fd_loss(out,target,cfg); loss.backward()
        with patch('torch.utils.checkpoint.checkpoint', side_effect=lambda f,*a,**kw: f(*a,**{k:v for k,v in kw.items() if k!='use_reentrant'})):
            expected=training_forward(reference,x,target,cfg,30000)
            other,_=fd_loss(expected,target,cfg); other.backward()
        torch.testing.assert_close(out['xyz'],expected['xyz'])
        for p,q in zip(m.parameters(),reference.parameters()):
            torch.testing.assert_close(p.grad,q.grad)
        per=(out['xyz']-target).norm(dim=-1).mean(-1)
        _,parts=fd_loss(out,target,cfg)
        weights=torch.tensor([1.]*10+[2.]*10+[3.]*5)
        torch.testing.assert_close(parts['xyz'],(per*weights).mean())
