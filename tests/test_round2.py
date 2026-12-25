import unittest
import torch
from test_fd_h36m import history
from exps.fd_simlpe_h36m.config import DEFAULT
from lib.models.fd_simlpe import FDSiMLPe, project_bone_lengths
from lib.losses.fd_losses import fd_loss


class Round2Tests(unittest.TestCase):
    def test_switches_backward(self):
        x = history()
        for override in ({'gcn_every': 0}, {'gcn_every': 0, 'frontend_gcn': False},
                         {'prior_decay_mode': 'learnable'}, {'wta_mode': 'soft'},
                         {'num_hypotheses': 2}):
            with self.subTest(override=override):
                cfg = dict(DEFAULT, mode='lie_plus', hidden_dim=204, num_layers=2)
                cfg.update(override)
                model = FDSiMLPe(cfg)
                out = model(x)
                loss, _ = fd_loss(out, x[:, -10:] + .01, cfg)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())

    def test_projection_preserves_directions_and_roots(self):
        model = FDSiMLPe(dict(DEFAULT, mode='lie_plus', hidden_dim=204, num_layers=2))
        x = history()
        enc = model.encoder(x)
        projected = project_bone_lengths(x, model.skeleton, enc['context']['lengths'])
        after = model.encoder(projected, enc['context'])
        torch.testing.assert_close(after['features'], enc['features'], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(projected[:, :, model.skeleton.roots], x[:, :, model.skeleton.roots])


if __name__ == '__main__':
    unittest.main()
