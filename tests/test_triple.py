import unittest

import torch

from test_fd_h36m import history
from exps.fd_simlpe_h36m.config import DEFAULT
from exps.fd_simlpe_h36m.evaluate import evaluate
from lib.geometry.skeleton import JOINTS
from lib.losses.fd_losses import fd_loss
from lib.models.fd_simlpe import FDSiMLPe
from lib.models.lie_plus import acceleration_features, velocity_features


class TripleTests(unittest.TestCase):
    def test_acceleration_boundaries_and_causal_filter(self):
        time = torch.arange(8, dtype=torch.float32).reshape(1, -1, 1, 1)
        for smooth in (False, True):
            actual = acceleration_features(3 * time + 2, smooth=smooth)
            torch.testing.assert_close(actual, torch.zeros_like(actual))
        for smooth, expected in ((False, [0, 0, 6, 12, 18, 24, 30, 36]),
                                 (True, [0, 0, 6, 9, 15, 21, 27, 33])):
            actual = acceleration_features(time ** 3, smooth=smooth)
            torch.testing.assert_close(actual.flatten(), time.new_tensor(expected))

    def test_third_input_and_normalized_loss(self):
        torch.manual_seed(42)
        x = history()
        target = x[:, -10:] + .02
        for third_input, smooth in [('velocity', False), ('acceleration', False), ('acceleration', True)]:
            with self.subTest(third_input=third_input, smooth=smooth):
                cfg = dict(DEFAULT, mode='lie_plus', triple_branch=True, hidden_dim=204, num_layers=1,
                           prior_decay_mode='learnable', third_branch_input=third_input,
                           acceleration_smoothing=smooth, lambda_branch_wta=.1)
                model = FDSiMLPe(cfg)
                inputs = []
                def capture_input(module, args):
                    inputs.append(args[0]['velocity_features'])
                with model.dual.b3.backbone.register_forward_pre_hook(capture_input):
                    out = model(x)
                expected = velocity_features(x) if third_input == 'velocity' else acceleration_features(x, smooth=smooth)
                torch.testing.assert_close(inputs[0], expected)
                self.assertEqual([h.shape for h in out['branch_hypotheses']], [(2, 4, 10, 22, 3)] * 3)
                parents, children = zip(*model.skeleton.edges)
                lengths = (out['xyz'][:, :, children] - out['xyz'][:, :, parents]).norm(dim=-1)
                torch.testing.assert_close(lengths, out['context']['lengths'][:, None].expand_as(lengths))
                loss, parts = fd_loss(out, target, cfg)
                wta = [(h - target[:, None]).norm(dim=-1).mean((2, 3)).min(1).values.mean()
                       for h in out['branch_hypotheses']]
                torch.testing.assert_close(loss, parts['xyz'] + parts['velocity'] + .2 * torch.stack(wta).mean())
                self.assertTrue(all(v.ndim == 0 for v in parts.values()))
                loss.backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_report_matches_block_local_gate(self):
        cfg = dict(DEFAULT, mode='lie_plus', triple_branch=True, hidden_dim=204, num_layers=1,
                   third_branch_input='velocity')
        model = FDSiMLPe(cfg)
        with torch.no_grad():
            model.dual.gate_logits[:, 0] = torch.linspace(-1, 1, 10)
        xyz = torch.zeros(15, 50, 32, 3)
        xyz[:, :, JOINTS] = history(batch=15)
        result = evaluate(model, [(xyz, xyz[:, -25:], torch.arange(15))], 'cpu')
        diag = result['diagnostics']
        self.assertEqual(diag['gate_branch_order'], ['geometry', 'velocity', 'velocity_copy'])
        expected = model.dual.gate_logits.detach().softmax(dim=-1)
        torch.testing.assert_close(torch.tensor(diag['gate_weights_by_frame']), torch.cat((expected, expected, expected[:5])))
        self.assertEqual(len(result['mpjpe_mm']), 8)
