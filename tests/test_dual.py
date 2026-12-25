import unittest
import torch
from test_fd_h36m import history
from exps.fd_simlpe_h36m.config import DEFAULT
from lib.models.fd_simlpe import FDSiMLPe, rollout
from lib.models.lie_plus import velocity_features
from lib.losses.fd_losses import fd_loss


class DualTests(unittest.TestCase):
    def test_dual_contract_and_gradients(self):
        cfg = dict(DEFAULT, mode='lie_plus', dual_branch=True, hidden_dim=204,
                   num_layers=2, prior_decay_mode='learnable', lambda_branch_wta=.1)
        model = FDSiMLPe(cfg)
        x = history()
        v = velocity_features(x)
        torch.testing.assert_close(v[:,0], torch.zeros_like(v[:,0]))
        torch.testing.assert_close(v[:,1:], (x[:,1:]-x[:,:-1]).flatten(2))
        out = model(x)
        self.assertEqual(out['xyz'].shape, (2,10,22,3))
        self.assertEqual(out['branch_hypotheses'][1].shape, (2,4,10,22,3))
        self.assertEqual(float(out['fusion_weight']), .5)
        loss, parts = fd_loss(out, x[:,-10:]+.01, cfg)
        torch.testing.assert_close(loss, parts['xyz']+parts['velocity']+.1*parts['branch_wta'])
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        p,c = zip(*model.skeleton.edges)
        lengths = (out['xyz'][:,:,c]-out['xyz'][:,:,p]).norm(dim=-1)
        torch.testing.assert_close(lengths, out['context']['lengths'][:,None].expand_as(lengths), atol=1e-6, rtol=1e-5)
        self.assertEqual(model.dual.b2.backbone.front[0].A.shape, (22,22))
        self.assertTrue(set(map(id,model.dual.b1.parameters())).isdisjoint(map(id,model.dual.b2.parameters())))
        with torch.no_grad():
            pred, aux = rollout(model,x,25)
        self.assertEqual(pred.shape, (2,25,22,3))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertIn('fusion_weight', aux[0])
