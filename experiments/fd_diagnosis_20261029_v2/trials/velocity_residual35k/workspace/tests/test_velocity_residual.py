import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from lib.models.fd_dynamics import integrate_velocity_residual
from lib.geometry.so3 import exp_so3

class VelocityResidualTests(unittest.TestCase):
    def test_constant_velocity_and_stationary(self):
        u=torch.tensor([[[1.,0.,0.]]],dtype=torch.double)
        w=torch.tensor([[[0.,0.,1.]]],dtype=torch.double)
        delta=torch.zeros(1,25,1,3,dtype=torch.double)
        out=integrate_velocity_residual(u,w,delta)['u']
        angle=torch.arange(1,26,dtype=torch.double)*.04
        truth=torch.stack((angle.cos(),angle.sin(),angle*0),-1)[None,:,None]
        torch.testing.assert_close(out,truth,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(integrate_velocity_residual(u,w*0,delta)['u'],u[:,None].expand_as(out))

    def test_impulse_does_not_become_persistent_velocity(self):
        u=torch.tensor([[[1.,0.,0.]]],dtype=torch.double)
        w=torch.zeros_like(u);delta=torch.zeros(1,10,1,3,dtype=torch.double)
        delta[:,0,:,2]=1.
        out=integrate_velocity_residual(u,w,delta)['u']
        expected=(exp_so3(torch.tensor([[[0.,0.,.04]]],dtype=torch.double))@u[...,None]).squeeze(-1)
        torch.testing.assert_close(out,expected[:,None].expand_as(out),atol=1e-10,rtol=1e-10)

    def test_gradient_and_mask(self):
        u=torch.tensor([[[1.,0.,0.],[0.,0.,0.]]],dtype=torch.double)
        w=torch.tensor([[[0.,0.,.2],[0.,0.,0.]]],dtype=torch.double)
        mask=torch.tensor([[True,False]])
        delta=(torch.randn(1,3,2,3,dtype=torch.double)*.02).requires_grad_()
        fn=lambda r:integrate_velocity_residual(u,w,r,mask=mask)['u']
        self.assertTrue(torch.autograd.gradcheck(fn,(delta,)))
        self.assertEqual(float(fn(delta)[:,:,1].abs().max()),0.)

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
