import unittest
import torch
from hybrid_study.learner import POLICIES, Agent, QR, FLOW, Inference
from pursuit.gnn import GNNImitation
from pursuit.rl import targets, quantile_loss
from flow_study.model import matching_loss, bellman_samples


def fixture():
    x = torch.rand(8,16,43) + .05
    x[:, :2] = 0
    nxt = x.flip(0).clone()
    nxt[-2:] = 0.
    return (x, torch.full((8,),3), nxt, torch.tensor([.1]*6 + [.6, -.4]),
            torch.tensor([False]*6 + [True, True]))


class Learners(unittest.TestCase):
    def check_device(self, device):
        torch.manual_seed(29)
        teacher = GNNImitation()
        data = fixture()
        for name in POLICIES:
            agent = Agent(name,teacher,device)
            before = [v.clone() for v in agent.target.parameters()]
            scores = Inference(agent.online,device)(data[0])[:,2:]
            self.assertTrue(torch.equal(scores.argmax(1),teacher(data[0])[:,2:].argmax(1)))
            self.assertTrue(agent.update(data).isfinite())
            self.assertEqual(agent.verify_device(),device)
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(agent.online.parameters(),before)))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(agent.target.parameters(),before)))
            agent.updates=99
            agent.update(data)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(agent.target.parameters(),agent.online.parameters())))

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_device("cuda")

    def test_control_losses(self):
        torch.manual_seed(72)
        teacher=GNNImitation()
        x,a,nxt,r,d = batch = fixture()
        for name in (QR,FLOW):
            agent = Agent(name,teacher,"cpu")
            q,t = agent.online, agent.target
            torch.manual_seed(12)
            if name == QR:
                expected = quantile_loss(q.distribution(x)[torch.arange(len(x)),a],
                                         targets(q,t,nxt,r,d))
            else:
                expected = matching_loss(q.coefficients(x)[torch.arange(len(x)),a],
                                         bellman_samples(q,t,nxt,r,d))
            torch.manual_seed(12)
            torch.testing.assert_close(expected,agent.objective(*batch))
