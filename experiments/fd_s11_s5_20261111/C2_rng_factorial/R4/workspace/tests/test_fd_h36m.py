"""Run: python -m unittest discover -s tests -p test_fd_h36m.py -v"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'lib'))
import unittest
import copy
import ast
import tempfile
from unittest.mock import patch
import torch
from torch import nn
from lib.geometry.so3 import exp_so3, log_so3, swing, tangent
from lib.geometry.skeleton import h36m_skeleton, JOINTS
from lib.geometry.motion_codec import GeometryMotionEncoder
from lib.models.fd_dynamics import potential, integrate
from lib.models.fd_simlpe import FDSiMLPe, MODES, rollout
from lib.losses.fd_losses import fd_loss
from lib.datasets.fd_h36m import ReplayBatchSampler, FDH36M
from lib.utils.misc import _some_variables, rotmat2xyz_torch
from exps.fd_simlpe_h36m.config import DEFAULT


def history(batch=2, frames=50, dtype=torch.float32):
    s = h36m_skeleton()
    initial = nn.functional.normalize(torch.randn(batch, len(s.edges), 3, dtype=dtype), dim=-1)
    velocity = tangent(torch.randn_like(initial)*.2, initial)
    controls = torch.zeros(batch, frames, len(s.edges), 3, dtype=dtype)
    zero_d = torch.zeros(batch, len(s.edges), dtype=dtype)
    zero_k = torch.zeros(batch, len(s.pairs), dtype=dtype)
    out = integrate(initial, velocity, controls, zero_d, zero_k, zero_k, s.pairs)
    lengths = torch.rand(batch, len(s.edges), dtype=dtype)*.3+.1
    roots = torch.randn(batch, 1, len(s.roots), 3, dtype=dtype).expand(-1, frames, -1, -1)
    return s.reconstruct(out['u'], lengths, roots)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_exp_log_and_gradients(self):
        v = (torch.randn(20, 3, dtype=torch.double)*.3).requires_grad_()
        r = exp_so3(v)
        torch.testing.assert_close(r.transpose(-1,-2)@r, torch.eye(3, dtype=torch.double).expand_as(r), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(torch.linalg.det(r), torch.ones(20, dtype=torch.double))
        recovered, valid = log_so3(r)
        self.assertTrue(valid.all())
        torch.testing.assert_close(v, recovered, atol=1e-10, rtol=1e-9)
        self.assertTrue(torch.autograd.gradcheck(exp_so3, (v,)))
        for scale in (0., 1e-9):
            tiny = torch.full((2,3), scale, dtype=torch.double, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(exp_so3, (tiny,)))
        near_pi = torch.tensor([[torch.pi-1e-7,0,0]], dtype=torch.double)
        _, ok = log_so3(exp_so3(near_pi))
        self.assertFalse(ok.item())

    def test_swing_boundary(self):
        a = torch.tensor([[1.,0,0],[1.,0,0],[0.,0,0],[1.,0,0]], requires_grad=True)
        b = torch.tensor([[0.,1,0],[-1.,0,0],[1.,0,0],[1.,1e-8,0]])
        v, mask = swing(a,b)
        self.assertEqual(mask.tolist(), [True,False,False,True])
        moved = (exp_so3(v)@a[...,None]).squeeze(-1)
        torch.testing.assert_close(moved[0], b[0], atol=1e-6, rtol=1e-6)
        v.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_native_mapping_and_codec(self):
        parents, offsets, _, _ = _some_variables()
        # Actual repository FK, not a self-generated forest alone.
        rotations = exp_so3(torch.randn(100,32,3)*.3)
        xyz = rotmat2xyz_torch(rotations)[:,JOINTS].reshape(2,50,22,3)/1000
        s = h36m_skeleton()
        self.assertEqual(len(s.edges)+len(s.roots), 22)
        self.assertEqual(len(set(s.pairs)),len(s.pairs))
        for original, parent in s.aliases:
            self.assertEqual(int(parents[original]),parent)
            self.assertEqual(float((offsets[original]**2).sum()),0.)
        encoded = GeometryMotionEncoder(s)(xyz)
        self.assertLess(float(encoded['history_reconstruction_error']),2e-6)
        self.assertFalse(encoded['omega_mask'][:,0].any())
        self.assertEqual(encoded['features'].shape,(2,50,6*len(s.edges)+3*len(s.roots)))
        zero = torch.zeros(2,50,22,3,requires_grad=True)
        code = GeometryMotionEncoder(s)(zero)
        code['features'].sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())
        self.assertEqual(float(code['invalid_edge_fraction']),1.)


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.s = h36m_skeleton()
        self.u = nn.functional.normalize(torch.randn(2,len(self.s.edges),3,dtype=torch.double),dim=-1)
        self.w = tangent(torch.randn_like(self.u)*.3,self.u)
        self.d = torch.full(self.u.shape[:2],.2,dtype=torch.double)
        self.k = torch.full((2,len(self.s.pairs)),.15,dtype=torch.double)
        self.c = torch.zeros_like(self.k)

    def test_potential_and_continuous_energy(self):
        u = self.u.clone().requires_grad_()
        v,g = potential(u,self.k,self.c,self.s.pairs)
        reference = torch.autograd.grad(v.sum(),u)[0]
        torch.testing.assert_close(g, reference)
        tau = torch.randn_like(u)
        udot = torch.linalg.cross(self.w,u,dim=-1)
        wdot = tangent(tau,u)-self.d[...,None]*self.w-torch.linalg.cross(u,g,dim=-1)
        derivative = (self.w*wdot+g*udot).sum((-2,-1))
        balance = (self.w*tau).sum((-2,-1))-(self.d*self.w.square().sum(-1)).sum(-1)
        torch.testing.assert_close(derivative,balance)

    def test_constant_static_and_damping(self):
        controls = torch.zeros(2,100,len(self.s.edges),3,dtype=torch.double)
        out = integrate(self.u,self.w,controls,self.d*0,self.k*0,self.c,self.s.pairs)
        exact = (exp_so3(4*self.w)@self.u[...,None]).squeeze(-1)
        torch.testing.assert_close(out['u'][:,-1],exact,atol=1e-10,rtol=1e-9)
        self.assertLess(float(out['unit_error']),1e-12)
        self.assertLess(float(out['horizontal_error']),1e-12)
        static = integrate(self.u,self.w*0,controls,self.d,self.k*0,self.c,self.s.pairs)
        torch.testing.assert_close(static['u'],self.u[:,None].expand_as(static['u']))
        damp = integrate(self.u,self.w,controls,self.d,self.k*0,self.c,self.s.pairs)
        torch.testing.assert_close(damp['omega'][:,-1],self.w*torch.exp(-4*self.d[...,None]))
        driven = integrate(self.u,self.w,self.w[:,None].expand_as(controls),self.d*0,self.k*0,self.c,self.s.pairs)
        self.assertTrue((driven['energy'][:,-1]>driven['energy'][:,0]).all())

    def test_refinement(self):
        controls = torch.ones(2,25,len(self.s.edges),3,dtype=torch.double)*.1
        outputs = [integrate(self.u,self.w,controls,self.d,self.k,self.c,self.s.pairs,substeps=s) for s in (1,2,4)]
        difference = [(outputs[i]['u']-outputs[i+1]['u']).norm() for i in (0,1)]
        self.assertLess(difference[1],difference[0])
        residual = [o['energy_residual'].abs().sum(1).mean() for o in outputs]
        self.assertLess(residual[1],residual[0])
        self.assertLess(residual[2],residual[1])


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.x = history()
        self.cfg = dict(DEFAULT, num_layers=2)

    def test_all_modes_shapes_finite_backward(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                cfg = dict(self.cfg,mode=mode)
                model = FDSiMLPe(cfg)
                result = model(self.x)
                self.assertEqual(result['xyz'].shape,(2,10,22,3))
                self.assertTrue(torch.isfinite(result['xyz']).all())
                if mode != 'constant':
                    loss,_ = fd_loss(result,self.x[:,-10:]+.01,cfg)
                    loss.backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                    if mode == 'full':
                        self.assertGreater(float(model.backbone.motion_fc_out.weight.grad.norm()),0.)
                        grad = model.dynamics_head.net[-1].weight.grad
                        k = model.k
                        e = len(model.skeleton.pairs)
                        for section in (grad[:k],grad[k:k+e],grad[k+e:]):
                            self.assertGreater(float(section.norm()),0.)
                if mode in ('free_control','damping'):
                    self.assertEqual(float(result['aux']['kappa'].abs().sum()),0.)
                if mode in ('free_control','potential'):
                    self.assertEqual(float(result['aux']['damping'].abs().sum()),0.)

    def test_rollout_context_no_label_leak(self):
        model = FDSiMLPe(self.cfg).eval()
        out = model(self.x)
        frozen = {k:v.clone() for k,v in out['context'].items()}
        future = torch.randn_like(out['xyz'])
        fd_loss(out,future,self.cfg)
        again = model(self.x)
        torch.testing.assert_close(again['xyz'],out['xyz'],rtol=0,atol=0)
        altered = self.x*1.02
        second = model(altered,observed_context=out['context'])
        for k in frozen:
            torch.testing.assert_close(second['context'][k],frozen[k],rtol=0,atol=0)
        pred,_ = rollout(model,self.x,25)
        self.assertEqual(pred.shape,(2,25,22,3))
        parents,children = zip(*model.skeleton.edges)
        lengths = (pred[:,:,children]-pred[:,:,parents]).norm(dim=-1)
        torch.testing.assert_close(lengths,frozen['lengths'][:,None].expand_as(lengths),atol=1e-6,rtol=1e-5)

    def test_baseline_matches_original(self):
        # Import original model with its original mlp dependency, no train/config side effects.
        sys.path.insert(0,str(ROOT/'exps/baseline_h36m'))
        from exps.baseline_h36m.model import siMLPe
        from easydict import EasyDict as E
        c = E(motion=E(dim=66,h36m_input_length_dct=50),motion_fc_in=E(temporal_fc=False),
              motion_fc_out=E(temporal_fc=False),motion_mlp=E(seq_len=50,hidden_dim=66,num_layers=2,
              with_normalization=True,spatial_fc_only=False,norm_axis='spatial'))
        original = siMLPe(c).eval()
        new = FDSiMLPe(dict(self.cfg,mode='baseline')).eval()
        state = dict(original.state_dict(),dct=new.backbone.dct)
        new.backbone.load_state_dict(state,strict=True)
        x = self.x.flatten(2)
        dct = new.backbone.dct
        expected = (dct.T@original(dct@x))[:,:10]+x[:,-1:]
        torch.testing.assert_close(new(self.x)['xyz'].flatten(2),expected,rtol=0,atol=0)

    def test_accumulation_equivalence(self):
        cfg = dict(self.cfg,mode='full')
        a = FDSiMLPe(cfg)
        b = copy.deepcopy(a)
        target = self.x[:,-10:]+.01
        fd_loss(a(self.x),target,cfg)[0].backward()
        for i in range(2):
            (fd_loss(b(self.x[i:i+1]),target[i:i+1],cfg)[0]/2).backward()
        for pa,pb in zip(a.parameters(),b.parameters()):
            if pa.grad is not None:
                torch.testing.assert_close(pa.grad,pb.grad,atol=2e-5,rtol=3e-4)

    def test_resume_batch_sampler(self):
        a = ReplayBatchSampler(33,8,88)
        it = iter(a)
        for _ in range(3):
            next(it)
        saved = a.state_dict()
        expected = [next(it) for _ in range(6)]
        b = ReplayBatchSampler(33,8,88)
        b.load_state_dict(saved)
        it2 = iter(b)
        self.assertEqual(expected,[next(it2) for _ in range(6)])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required by original test.py')
    def test_evaluation_matches_original_script(self):
        import numpy as np
        from easydict import EasyDict as E
        from torch.utils.data import DataLoader, TensorDataset
        from exps.fd_simlpe_h36m.evaluate import evaluate
        model = FDSiMLPe(dict(self.cfg,mode='baseline')).cuda().eval()
        x = torch.randn(15,50,32,3)*.1
        target = torch.randn(15,25,32,3)*.1
        loader = DataLoader(TensorDataset(x,target,torch.arange(15)),batch_size=5)
        result = evaluate(model,loader,'cuda')
        # Execute ORIGINAL scoring functions, without importing its CUDA/CLI side effects.
        tree = ast.parse((ROOT/'exps/baseline_h36m/test.py').read_text(encoding='utf-8'))
        funcs = ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
        cfg = E(motion=E(h36m_input_length=50,h36m_target_length_train=10,h36m_target_length=25),
                deriv_input=True,deriv_output=True)
        env = dict(np=np,torch=torch,config=cfg,dct_m=model.backbone.dct[None],idct_m=model.backbone.dct.T[None],
                   results_keys=['#2','#4','#8','#10','#14','#18','#22','#25'])
        exec(compile(funcs,'original_test_functions','exec'),env)
        class LegacyCore(nn.Module):
            def forward(self,x):
                core = model.backbone
                return core.motion_fc_out(core.motion_mlp(core.motion_fc_in(x).transpose(1,2)).transpose(1,2))
        original = env['test'](cfg,LegacyCore(),DataLoader(TensorDataset(x,target),batch_size=5))
        self.assertEqual([round(v,1) for v in result['mpjpe_mm']],list(original))

    def test_checkpoint_resume_matches_uninterrupted(self):
        # Two tiny synthetic updates ONLY, exercising checkpoint/Adam/RNG/cursor wiring.
        sys.path.insert(0,str(ROOT/'exps/fd_simlpe_h36m'))
        from exps.fd_simlpe_h36m import train
        class FakeData(torch.utils.data.Dataset):
            def __init__(self,*args):
                pass
            def __len__(self):
                return 16
            def __getitem__(self,i):
                x = torch.arange(50*66).float().reshape(50,22,3)*.0001+i*.001
                if torch.rand(()) > .5:
                    x = x.flip(0)
                return x,x[-10:]+.01,0
        with tempfile.TemporaryDirectory() as temp, patch.object(train,'FDH36M',FakeData), patch.object(train,'evaluate',return_value={'mpjpe_mm':[1.]*8}):
            cfg = dict(self.cfg,mode='baseline',num_layers=1,device='cpu',batch_size=2,accumulation_steps=2,
                       iterations=2,save_every=1,output_dir=str(Path(temp)/'continuous'))
            train.run(cfg)
            two = torch.load(Path(cfg['output_dir'])/'model-iter-2.pth',weights_only=False)
            cfg['output_dir'] = str(Path(temp)/'resumed')
            cfg['iterations'] = 1
            train.run(cfg)
            cfg['iterations'] = 2
            train.run(cfg,str(Path(cfg['output_dir'])/'model-iter-1.pth'))
            resumed = torch.load(Path(cfg['output_dir'])/'model-iter-2.pth',weights_only=False)
            for k in two['model']:
                torch.testing.assert_close(two['model'][k],resumed['model'][k],rtol=0,atol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
