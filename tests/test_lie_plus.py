import copy
import io
import unittest
import torch
from test_fd_h36m import history
from exps.fd_simlpe_h36m.config import DEFAULT
from lib.models.fd_simlpe import FDSiMLPe, ControlSiMLPe, rollout
from lib.models.lie_plus import kinematic_rollout, MaskedGraph, edge_adjacency
from lib.losses.fd_losses import fd_loss


class LiePlusTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(304)
        self.cfg = dict(DEFAULT, mode='lie_plus', hidden_dim=200, c_hidden=11,
                        num_layers=2, num_hypotheses=4, gcn_every=1)
        self.x = history()

    def test_shapes_gradients_and_bone_lengths(self):
        model = FDSiMLPe(self.cfg)
        out = model(self.x)
        self.assertEqual(out['xyz_hypotheses'].shape, (2,4,10,22,3))
        torch.testing.assert_close(out['xyz'], out['xyz_hypotheses'].mean(1))
        loss, _ = fd_loss(out, self.x[:, -10:]+.01, self.cfg)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        heads = model.backbone.motion_fc_out.weight.grad.reshape(4,66,-1)
        self.assertTrue((heads.abs().sum((1,2)) > 0).all())
        parents, children = zip(*model.skeleton.edges)
        lengths = (out['xyz_hypotheses'][...,children,:]-out['xyz_hypotheses'][...,parents,:]).norm(dim=-1)
        torch.testing.assert_close(lengths, out['context']['lengths'][:,None,None].expand_as(lengths), atol=1e-6, rtol=1e-5)
        dot = (out['aux']['u_hypotheses']*out['aux']['omega_hypotheses']).sum(-1)
        self.assertLess(dot.abs().max().item(), 1e-5)

    def test_zero_control_great_circle_and_static(self):
        u = torch.tensor([[[1.,0,0]]], dtype=torch.double)
        w = torch.tensor([[[0.,0,2.]]], dtype=torch.double)
        controls = torch.zeros(1,25,1,3, dtype=torch.double)
        states, _ = kinematic_rollout(u,w,controls,.04)
        t = torch.arange(1,26, dtype=torch.double)*.08
        expected = torch.stack((t.cos(),t.sin(),t*0),-1)[None,:,None]
        torch.testing.assert_close(states,expected)
        states, _ = kinematic_rollout(u,w*0,controls,.04)
        torch.testing.assert_close(states,u[:,None].expand_as(states))

    def test_disabled_groups_and_mixers_equal_original(self):
        cfg = dict(self.cfg, grouped_projection=False, gcn_layers=0, gcn_every=0, num_hypotheses=1)
        model = FDSiMLPe(cfg)
        old = ControlSiMLPe(117,200,66,50,2)
        old.motion_fc_in.load_state_dict(model.backbone.motion_fc_in.state_dict())
        old.motion_fc_out.load_state_dict(model.backbone.motion_fc_out.state_dict())
        for a,b in zip(old.motion_mlp.mlps,model.backbone.blocks):
            a.load_state_dict(b.state_dict())
        enc = model.encoder(self.x)
        torch.testing.assert_close(old(enc['features'],10),model.backbone(enc,10),atol=0,rtol=0)

    def test_wta_routes_only_winner(self):
        model = FDSiMLPe(self.cfg)
        out = model(self.x)
        h = torch.stack([torch.full((2,10,22,3),float(i+1)) for i in range(4)],1).requires_grad_()
        out.update(xyz_hypotheses=h, xyz=h.mean(1))
        cfg = dict(self.cfg,lambda_velocity=0,lambda_control=0,lambda_control_smooth=0)
        loss,_ = fd_loss(out,torch.zeros(2,10,22,3),cfg)
        loss.backward()
        self.assertGreater(h.grad[:,0].abs().sum().item(),0)
        self.assertEqual(h.grad[:,1:].abs().sum().item(),0)

    def test_mask_and_no_future_leakage_rollout(self):
        model = FDSiMLPe(self.cfg).eval()
        enc = model.encoder(self.x)
        layer = MaskedGraph(6,edge_adjacency(model.skeleton))
        mask = enc['edge_valid'].clone(); mask[:,0] = False
        features = torch.randn(2,50,17,6)
        changed = features.clone(); changed[:,:,0] = 1e6
        torch.testing.assert_close(layer(features,mask),layer(changed,mask))
        a = model(self.x)
        fd_loss(a,torch.randn_like(a['xyz']),self.cfg)
        b = model(self.x)
        torch.testing.assert_close(a['xyz'],b['xyz'],atol=0,rtol=0)
        pred, aux = rollout(model,self.x,25)
        self.assertEqual(pred.shape,(2,25,22,3))
        self.assertEqual([x['u'].shape[1] for x in aux],[10,10,5])

    def test_optimizer_checkpoint_resume(self):
        model = FDSiMLPe(self.cfg)
        opt = torch.optim.Adam(model.parameters())
        def step(m,o):
            o.zero_grad(); fd_loss(m(self.x),self.x[:,-10:],self.cfg)[0].backward(); o.step()
        step(model,opt)
        buffer = io.BytesIO(); torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict()),buffer)
        buffer.seek(0); saved = torch.load(buffer,weights_only=False)
        other = FDSiMLPe(self.cfg); other.load_state_dict(saved['model'])
        opt2 = torch.optim.Adam(other.parameters()); opt2.load_state_dict(saved['optimizer'])
        step(model,opt); step(other,opt2)
        for a,b in zip(model.parameters(),other.parameters()):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_evaluation_variance_and_full_cpu(self):
        from exps.fd_simlpe_h36m.evaluate import evaluate
        from lib.geometry.skeleton import JOINTS
        model = FDSiMLPe(dict(self.cfg,num_layers=48))
        result = model(self.x)
        fd_loss(result,self.x[:,-10:],self.cfg)[0].backward()
        history32 = torch.zeros(15,50,32,3)
        history32[:,:,JOINTS] = self.x[:1].expand(15,-1,-1,-1)
        target32 = history32[:,-25:].clone()
        score = evaluate(model,[(history32,target32,torch.arange(15))],'cpu')
        self.assertEqual(len(score['hypothesis_variance_m2']),8)
        self.assertTrue(all(v >= 0 for v in score['hypothesis_variance_m2']))
        self.assertEqual(len(score['per_action_mm']),15)

    def test_zero_mixers_and_identity_parameter_count(self):
        model = FDSiMLPe(self.cfg)
        other = copy.deepcopy(model)
        for layer in model.backbone.mixers.values():
            torch.nn.init.zeros_(layer.W)
        other.backbone.mixers = torch.nn.ModuleDict()
        torch.testing.assert_close(model(self.x)['xyz'],other(self.x)['xyz'],atol=0,rtol=0)
        identity = FDSiMLPe(dict(self.cfg,identity_adjacency=True))
        self.assertEqual(sum(p.numel() for p in model.parameters()),sum(p.numel() for p in identity.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_full_depth_cuda(self):
        model = FDSiMLPe(dict(self.cfg,num_layers=48)).cuda()
        out = model(self.x.cuda())
        fd_loss(out,self.x[:,-10:].cuda(),self.cfg)[0].backward()
        self.assertEqual(len(model.backbone.mixers),48)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
