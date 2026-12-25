"""Tests for distill_bids.py. Run:
    python -m unittest test_distill_bids
"""
import tempfile
import unittest

import numpy as np
import torch

from config_alphazero import AlphaZeroConfig
from train_alphazero import load_net_from
import distill_bids
from test_bid_search import first_legal_stub


class TestSoftTargets(unittest.TestCase):
    def test_illegal_get_zero_and_rows_sum_to_one(self):
        s = np.array([[np.nan, 1.0, 3.0, np.nan], [0.0, np.nan, np.nan, 0.0]], dtype=np.float32)
        pi = distill_bids.soft_targets(s, tau=1.0)
        np.testing.assert_allclose(pi.sum(axis=1), 1.0, rtol=1e-6)
        self.assertEqual(pi[0, 0], 0.0)
        self.assertGreater(pi[0, 2], pi[0, 1])
        np.testing.assert_allclose(pi[1, [0, 3]], 0.5)


class TestLabelAndTrain(unittest.TestCase):
    def test_labels_are_legal_and_only_bid_head_trains(self):
        rng = np.random.default_rng(0)
        recs = distill_bids.label_game(first_legal_stub, rng, n_rollouts=2, vs_rulebot=True)
        self.assertGreater(len(recs), 0)
        for obs, scores in recs:
            legal = obs[distill_bids.MASK_SLICE] > 0.5
            np.testing.assert_array_equal(~np.isnan(scores), legal)
        with tempfile.TemporaryDirectory() as d:
            np.savez(f"{d}/shard_0_0.npz", obs=np.stack([r[0] for r in recs]),
                     scores=np.stack([r[1] for r in recs]))
            distill_bids.train(d, tau=1.0, epochs=1)
            cfg = AlphaZeroConfig()
            before = load_net_from(cfg.arena_cand, cfg, torch.device("cpu")).state_dict()
            after = load_net_from(f"{d}/bid_distill.pt", cfg, torch.device("cpu")).state_dict()
        changed = {k for k in before if not torch.equal(before[k], after[k])}
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("bid_head.") for k in changed), changed)

    def test_bid_net_trains_and_exports(self):
        rng = np.random.default_rng(1)
        recs = distill_bids.label_game(first_legal_stub, rng, n_rollouts=2, vs_rulebot=False)
        with tempfile.TemporaryDirectory() as d:
            np.savez(f"{d}/shard_0_0.npz", obs=np.stack([r[0] for r in recs]),
                     scores=np.stack([r[1] for r in recs]))
            distill_bids.train_bid_net(d, epochs=1)
            net = distill_bids.BidNet()
            net.load_state_dict(torch.load(f"{d}/bid_net.pt"))
            import os
            self.assertGreater(os.path.getsize(f"{d}/bid_net.onnx"), 0)
        self.assertEqual(tuple(net(torch.zeros(3, 161)).shape), (3, 24))


def _real_bid_observations(n_games=40):
    """161-dim BIDDING / CHOOSESUIT observations from rule-bot games."""
    import rule_bot
    from pitch_env import PitchEnv, Phase
    from train import flatten_observation
    obs = []
    for g in range(n_games):
        env = PitchEnv(win_threshold=54)
        env.reset(seed=g)
        for _ in range(3000):
            if env.phase != Phase.PLAYING:
                obs.append(flatten_observation(env._get_observation()))
            _, _, done, _, _ = env.step(rule_bot.pick_action(env))
            if done:
                break
    return np.stack(obs).astype(np.float32)


class TestOnnxWeights(unittest.TestCase):
    def test_load_bidnet_from_onnx_matches_agent_0_bid(self):
        import os
        import onnxruntime as ort
        obs = _real_bid_observations()
        self.assertEqual(obs.shape[1], 161)
        sess = ort.InferenceSession("agent_0_bid.onnx")
        width = sess.get_inputs()[0].shape[-1]
        ref = sess.run(None, {"state": obs[:, :width]})[0]
        net_native = distill_bids.load_bidnet_from_onnx("agent_0_bid.onnx", target_input_dim=width)
        with torch.no_grad():
            l_native = net_native(torch.from_numpy(obs[:, :width])).numpy()
        np.testing.assert_allclose(l_native, ref, atol=1e-4)

        # Also test zero-padding a narrower (141 -> 161) exported BidNet
        with tempfile.TemporaryDirectory() as tmp:
            pt141, ox141 = os.path.join(tmp, "b141.pt"), os.path.join(tmp, "b141.onnx")
            torch.manual_seed(7)
            src = distill_bids.BidNet(141)
            torch.save(src.state_dict(), pt141)
            distill_bids.export_bid_net(pt141, ox141)
            net141 = distill_bids.load_bidnet_from_onnx(ox141, target_input_dim=141)
            net161 = distill_bids.load_bidnet_from_onnx(ox141, target_input_dim=161)
        sd141, sd161 = net141.state_dict(), net161.state_dict()
        torch.testing.assert_close(sd161["f.1.weight"][:, :141], sd141["f.1.weight"])
        torch.testing.assert_close(sd161["f.1.weight"][:, 141:], torch.zeros(512, 20))
        torch.testing.assert_close(sd161["f.0.weight"][141:], torch.ones(20))
        torch.testing.assert_close(sd161["f.0.bias"][141:], torch.zeros(20))
        for k in ("f.3.weight", "f.5.bias"):
            torch.testing.assert_close(sd161[k], sd141[k])

    def test_onnx_state_dict_play_model_parity(self):
        import onnxruntime as ort
        from train_ppo import PPOActorCritic
        sd = distill_bids.onnx_state_dict("agent_0_longtraining.onnx")
        width = sd["norm.weight"].shape[0]
        net = PPOActorCritic(input_dim=width, lstm_hidden=128, head_hidden=64,
                             multi_head=True, use_lstm=False)
        net.load_state_dict(sd)
        net.eval()
        obs = np.random.default_rng(0).normal(size=(32, 1, width)).astype(np.float32) * 5
        obs[:16, 0, 89] = 2.0   # half PLAYING (play head), half bid head
        obs[16:, 0, 89] = 0.0
        h = np.zeros((1, 32, 128), dtype=np.float32)
        ref = ort.InferenceSession("agent_0_longtraining.onnx").run(
            None, {"state": obs, "h_in": h, "c_in": h})
        with torch.no_grad():
            logits, values, _, _ = net(torch.from_numpy(obs), torch.from_numpy(h), torch.from_numpy(h))
        np.testing.assert_allclose(logits.numpy(), ref[0], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(values.numpy(), ref[1].reshape(values.shape), rtol=1e-4, atol=1e-4)

    def test_export_bid_net_infers_input_dim(self):
        import onnx, os
        for d in (141, 161):
            with tempfile.TemporaryDirectory() as tmp:
                pt, ox = os.path.join(tmp, "b.pt"), os.path.join(tmp, "b.onnx")
                torch.save(distill_bids.BidNet(d).state_dict(), pt)
                distill_bids.export_bid_net(pt, ox)
                m = onnx.load(ox)
                self.assertEqual(m.graph.input[0].type.tensor_type.shape.dim[1].dim_value, d)
                self.assertEqual(m.opset_import[0].version, 13)
                self.assertNotIn("LayerNormalization", {n.op_type for n in m.graph.node})


if __name__ == "__main__":
    unittest.main()
