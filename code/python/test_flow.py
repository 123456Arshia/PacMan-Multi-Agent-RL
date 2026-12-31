"""Unit and small simulation tests of the flow critic. No benchmark interaction."""
from math import exp
import unittest

import torch
from pursuit.gnn import GNNImitation, GNNJointQ
from flow_study.model import (velocity, integrate, matching_loss, FlowLearner, FlowQ,
                              bellman_samples, LOW, HIGH, GAMMA, BASE_SD, PARTICLES)


def fixture():
    x = torch.rand(5,16,43) + .05
    x[:, :2] = 0
    return x


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)

    def test_interpolation_and_boundary(self):
        grid = torch.linspace(LOW, HIGH, 8)
        coef = torch.cat([grid, grid + 1])[None,:]
        z = torch.tensor([[-2.,-.42,-.12,.028,.91,2.]])
        t = torch.linspace(0,1,z.numel())[None,:]
        torch.testing.assert_close(velocity(coef,z,t), z.clamp(LOW,HIGH)+t)
        torch.testing.assert_close(velocity(coef,z,.25), z.clamp(LOW,HIGH)+.25)

    def test_integrator_translation_and_nonconstant_field(self):
        base = torch.tensor([-.1,0.,.1])
        translation = torch.ones(2,3,16)*.3
        torch.testing.assert_close(integrate(translation,base), (base+.3).expand(2,3,3))
        linear = torch.linspace(LOW,HIGH,8).repeat(1,2)
        exact = base[None,:]*exp(1.)
        self.assertLess((integrate(linear,base,8)-exact).abs().max().item(),
                        (integrate(linear,base,2)-exact).abs().max().item())
        with self.assertRaises(ValueError):
            integrate(linear,base,0)

    def test_optimal_straight_velocity_and_detached_goal(self):
        source = torch.randn(4,16)*.2
        y = (source+.20).requires_grad_()
        t = torch.rand_like(source)
        c = torch.full((4,16),.20,requires_grad=True)
        loss = matching_loss(c,y,source,t)
        self.assertLess(loss.item(),1e-12)
        matching_loss(c+.1,y,source,t).backward()
        self.assertIsNone(y.grad)
        self.assertGreater(c.grad.norm().item(),0)

    def test_double_action_and_terminal(self):
        class Online:
            def __call__(self,x):
                scores = torch.ones(len(x),16,1)
                scores[:,0]=100  # illegal
                scores[:,2]=10
                return scores
        class Frozen:
            base = torch.tensor([-.1,.1])
            def coefficients(self,x):
                c = torch.ones(len(x),16,16)*.7
                c[:,2]=.2
                return c
        x=fixture()[:3]
        x[-1]=0.
        y=bellman_samples(Online(),Frozen(),x,torch.tensor([.1,.98,-.2]),
                          torch.tensor([False,False,True]))
        torch.testing.assert_close(y,torch.tensor([[.1+.1*GAMMA,.1+.3*GAMMA],[1.,1.],[-.2,-.2]]))
        with self.assertRaises(ValueError):
            bellman_samples(Online(),Frozen(),x,torch.zeros(3),torch.zeros(3,dtype=torch.bool))

    def test_initialization_ranking_and_capacity(self):
        teacher=GNNImitation()
        x=fixture()
        model=FlowQ(teacher)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         sum(p.numel() for p in GNNJointQ(16).parameters()))
        samples=model.distribution(x)
        scores=model(x)
        self.assertEqual(samples.shape,(5,16,PARTICLES))
        torch.testing.assert_close(samples.mean(-1,keepdim=True),scores)
        torch.testing.assert_close(scores[:,2:]-scores[:,2:3],.025*(teacher(x)[:,2:]-teacher(x)[:,2:3]))
        self.assertTrue(torch.equal(teacher(x)[:,2:].argmax(1),scores[:,2:].argmax(1)))
        torch.testing.assert_close(model.base.mean(),torch.tensor(0.))
        self.assertAlmostEqual(model.base.std().item(),BASE_SD,delta=.01)
        with self.assertRaises(ValueError):
            FlowLearner('gnn_flow',teacher)
        with self.assertRaises(ValueError):
            FlowLearner('gnn_warm_flow')

    def test_learning_and_frozen_target(self):
        x=fixture()
        alg=FlowLearner('gnn_warm_flow',GNNImitation())
        args=(x, torch.full((len(x),),3), x, torch.ones(len(x))*.45,
              torch.ones(len(x),dtype=torch.bool))
        before=alg.online.distribution(x).detach()
        self.assertGreater(alg.update(*args),0)
        torch.testing.assert_close(before,alg.target.distribution(x))
        after=alg.online.distribution(x).detach()
        self.assertFalse(torch.equal(before,after))
        self.assertGreater((after-before).std(-1).max().item(),1e-5)
        self.assertTrue(all(p.grad is None for p in alg.target.parameters()))
        alg.updates=99
        alg.update(*args)
        torch.testing.assert_close(alg.online.distribution(x),alg.target.distribution(x))


if __name__ == "__main__":
    unittest.main()
