"""Exercise all six isolated changes and frozen-teacher training on both devices."""
import unittest

import numpy as np
import torch
from pursuit.gnn import GNNImitation
from horizon_study.learner import components, Inference, OPTIONS, POLICIES


class LearnerTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(POLICIES), 12)
        self.assertEqual([k for k,v in OPTIONS.items() if len(v)==1], list(OPTIONS["full"]))
        self.assertEqual(set(OPTIONS["horizon_il"]), {"clock","mask","imitate"})
        self.assertEqual(set(OPTIONS["clock_il"]), {"clock","imitate"})

    def check_device(self, device):
        torch.manual_seed(42)
        teacher = GNNImitation()
        frozen = [p.detach().clone() for p in teacher.parameters()]
        x = torch.rand(6,16,43) + .1
        x[:, :2] = 0
        nxt = x.flip(0).clone()
        nxt[-1] = 0
        for name, flags in OPTIONS.items():
            agent, replay, _ = components(name, teacher, device, 16)
            self.assertEqual(replay.nstep, 5 if "nstep" in flags else 1)
            self.assertEqual(replay.priority, "priority" in flags)
            actor = Inference(agent.online, device)
            actor.remaining = 1
            z = actor.forecast(x)
            self.assertEqual(z.device.type, device)
            self.assertEqual(z.shape,(6,16,101))
            self.assertEqual(z[...,2:].count_nonzero().item()==0, "mask" in flags)
            self.assertTrue(torch.allclose(actor(x),actor(x,1)))
            replay.insert_block(x.numpy(),np.full(6,3),nxt.numpy(),np.zeros(6,dtype=int),
                                np.arange(6),np.arange(6)==5,np.arange(6)==5)
            agent.updates = 99
            loss = agent.update(replay,np.random.default_rng(5))
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(agent.verify_device(),device)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(
                agent.online.parameters(),agent.target.parameters())))
            self.assertEqual(agent.teacher is not None, "imitate" in flags)
            if agent.teacher is not None:
                for a,b in zip(agent.teacher.parameters(),frozen):
                    self.assertFalse(a.requires_grad)
                    self.assertIsNone(a.grad)
                    self.assertTrue(torch.equal(a.cpu(),b))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(teacher.parameters(), frozen)))

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_device("cuda")
