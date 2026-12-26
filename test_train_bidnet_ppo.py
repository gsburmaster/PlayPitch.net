"""Tests for train_bidnet_ppo.py. Run:
    python -m pytest test_train_bidnet_ppo.py
"""
import os
import tempfile
import unittest

import numpy as np
import torch

import train_bidnet_ppo as tb
from distill_bids import BidNet

CPU = torch.device("cpu")


class TestBidNetPPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.play_net = tb.load_play_net("agent_0_longtraining.onnx")
        cls.ref_net = tb.load_bid_net("agent_0_bid.onnx")

    def test_actor_critic_wraps_a_plain_bidnet(self):
        m = tb.BidNetActorCritic()
        x = torch.randn(5, 161)
        logits, val = m(x)
        self.assertEqual(tuple(logits.shape), (5, 24))
        self.assertEqual(tuple(val.shape), (5,))
        plain = BidNet(161)
        plain.load_state_dict(m.bid_net.state_dict())   # strict: identical keys/shapes
        torch.testing.assert_close(plain(x), logits)

    def test_loaders_keep_native_width_or_pad(self):
        self.assertIn(tb._width(self.ref_net), (141, 161))
        self.assertEqual(tb._width(tb.load_bid_net("agent_0_bid.onnx", 161)), 161)
        self.assertIn(tb._width(self.play_net), (141, 161))
        # Explicit 141 -> 161 padding check
        with tempfile.TemporaryDirectory() as d:
            pt = os.path.join(d, "b141.pt")
            torch.save(BidNet(141).state_dict(), pt)
            self.assertEqual(tb._width(tb.load_bid_net(pt)), 141)
            self.assertEqual(tb._width(tb.load_bid_net(pt, 161)), 161)

    def test_smdp_rewards_conserved_and_decisions_legal(self):
        col = tb.SMDPCollector(24, CPU, endgame_reset_prob=0.5, p_self=0.3, p_ref=0.3)
        model = tb.BidNetActorCritic().eval()
        self_net = tb.load_bid_net("agent_0_bid.onnx", 161)
        for _ in range(2):   # second rollout continues mid-game
            buf, last_val, last_done, rs = col.collect(
                model, 6, self.play_net, {tb.OPP_SELF: self_net, tb.OPP_REF: self.ref_net})
            # Every team-0 reward lands in exactly one SMDP decision
            self.assertEqual(rs["reward_unattributed"], 0.0)
            self.assertAlmostEqual(buf["rew"].sum().item(), rs["reward_total"], places=2)
            self.assertNotEqual(rs["reward_total"], 0.0)
            legal = buf["mask"].gather(2, buf["act"].unsqueeze(-1)).squeeze(-1)
            self.assertTrue((legal == 1.0).all())
            phase = buf["obs"][..., 89]
            self.assertTrue((phase != 2).all())                       # only BIDDING / CHOOSESUIT
            expected_teams = (torch.arange(24) % 2).unsqueeze(0).expand(6, -1)
            self.assertTrue(((buf["obs"][..., 87].long() % 2) == expected_teams).all())  # both teams
            self.assertTrue((last_val[last_done] == 0).all())
        adv, ret = tb.gae(buf, last_val, last_done, 0.99, 0.95)
        self.assertTrue(torch.isfinite(adv).all() and torch.isfinite(ret).all())

    def test_gae_respects_terminal_decisions(self):
        buf = {"rew": torch.tensor([[1.0], [2.0]]), "val": torch.tensor([[0.5], [0.5]]),
               "done": torch.tensor([[1.0], [0.0]])}
        adv, ret = tb.gae(buf, torch.tensor([10.0]), torch.tensor([False]), gamma=1.0, lam=1.0)
        # t=0 is terminal: return = its own reward only; t=1 bootstraps from 10
        torch.testing.assert_close(ret[:, 0], torch.tensor([1.0, 12.0]))

    def test_end_to_end_train_eval_and_opset13_export(self):
        import onnx
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as d:
            tb.main(["--num_envs", "16", "--rollout_decisions", "4", "--total_bid_steps", str(16 * 4 * 3),
                     "--distill_iters", "1", "--eval_every", "1000", "--eval_games", "4", "--epochs", "1",
                     "--minibatch", "32", "--device", "cpu", "--out_dir", d])
            pt, ox = os.path.join(d, "bid_net.pt"), os.path.join(d, "bid_net.onnx")
            m = onnx.load(ox)
            self.assertEqual(m.opset_import[0].version, 13)
            self.assertNotIn("LayerNormalization", {n.op_type for n in m.graph.node})
            self.assertEqual(m.graph.input[0].type.tensor_type.shape.dim[1].dim_value, 161)
            net = BidNet(161)
            net.load_state_dict(torch.load(pt))
            x = np.random.default_rng(0).normal(size=(4, 161)).astype(np.float32)
            got = ort.InferenceSession(ox).run(None, {"state": x})[0]
            np.testing.assert_allclose(got, net(torch.from_numpy(x)).detach().numpy(), rtol=1e-4, atol=1e-4)

    def test_evaluate_bidder_matrix_reports_all_opponents(self):
        calls = []

        class SpyRef(BidNet):
            def forward(self, obs):
                calls.append(obs.shape[0])
                return super().forward(obs)

        spy = SpyRef(tb._width(self.ref_net))
        spy.load_state_dict(self.ref_net.state_dict())
        res = tb.evaluate_bidder_matrix(self.ref_net, self.play_net, spy, CPU, games=4)
        self.assertGreater(len(calls), 0)   # the "reference" opponent really bids with ref_net
        self.assertEqual(len(res), 7)
        for row in res.values():
            for k in ("win_rate", "avg_margin", "overcall_vs_5_6", "bid_rate_0_0", "bid_rate_50_50"):
                self.assertTrue(np.isfinite(row[k]), k)


if __name__ == "__main__":
    unittest.main()
