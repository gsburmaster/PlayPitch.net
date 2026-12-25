"""Tests for bid_search.py (Monte Carlo bid / trump selection). Uses a stub
evaluator so they run without the neural net. Run:
    python -m unittest test_bid_search
"""
import unittest

import numpy as np

from pitch_env import PitchEnv, Phase
import bid_search
import is_mcts


def first_legal_stub(env):
    """Zero logits -> greedy plays the lowest legal action."""
    return np.zeros(is_mcts.NUM_ACTIONS, dtype=np.float32), 0.0


def env_at(phase, seed=0):
    env = PitchEnv(win_threshold=54)
    env.reset(seed=seed)
    for _ in range(50):
        if env.phase == phase:
            return env
        mask = env._get_action_mask()
        # bid 5 from the first seat so someone gets to choose a suit
        a = 11 if env.phase == Phase.BIDDING and mask[11] == 1 else int(np.flatnonzero(mask)[0])
        env.step(a)
    raise AssertionError(f"never reached {phase}")


def card_keys(env):
    return [[(c.suit, c.rank) for c in h] for h in env.hands]


class TestRollout(unittest.TestCase):
    def test_rollout_stops_at_round_end(self):
        env = env_at(Phase.CHOOSESUIT)
        sim = env.deep_copy()
        rounds = sim.number_of_rounds_played
        bid_search.rollout_round(sim, 19, sim.current_player % 2, first_legal_stub)
        self.assertEqual(sim.number_of_rounds_played, rounds + 1)
        self.assertEqual(sim.phase, Phase.BIDDING)


class TestChoose(unittest.TestCase):
    def test_choose_returns_legal_option_and_leaves_env_untouched(self):
        for phase in (Phase.BIDDING, Phase.CHOOSESUIT):
            env = env_at(phase)
            before = (card_keys(env), list(env.scores), env.current_player, env.phase)
            a = bid_search.choose(env, first_legal_stub, n_rollouts=4,
                                  rng=np.random.default_rng(0))
            self.assertEqual(env._get_action_mask()[a], 1)
            self.assertEqual(before, (card_keys(env), list(env.scores), env.current_player, env.phase))

    def test_reproducible_under_fixed_rng(self):
        env = env_at(Phase.CHOOSESUIT)
        a1 = bid_search.choose(env, first_legal_stub, n_rollouts=6, rng=np.random.default_rng(3))
        a2 = bid_search.choose(env, first_legal_stub, n_rollouts=6, rng=np.random.default_rng(3))
        self.assertEqual(a1, a2)

    def test_picks_the_suit_that_scores_best(self):
        # The stub plays identically whatever the trump, so the suit choice must be
        # the one whose rollouts score best; check against a brute-force tally.
        env = env_at(Phase.CHOOSESUIT, seed=5)
        team = env.current_player % 2
        rng = np.random.default_rng(1)
        picked = bid_search.choose(env, first_legal_stub, n_rollouts=8, rng=np.random.default_rng(1))
        totals = dict.fromkeys(range(19, 23), 0)
        for _ in range(8):
            world = bid_search.determinize(env, env.current_player,
                                           np.random.default_rng(rng.integers(2**63)))
            for a in totals:
                totals[a] += bid_search.rollout_round(world.deep_copy(), a, team, first_legal_stub)
        self.assertEqual(totals[picked], max(totals.values()))

    def test_robust_choice_maximises_worst_case(self):
        def overcaller(env):  # always the highest legal bid
            return int(np.flatnonzero(env._get_action_mask())[-1])
        bidders = (None, overcaller)
        env = env_at(Phase.BIDDING, seed=2)
        team = env.current_player % 2
        options = [int(a) for a in np.flatnonzero(env._get_action_mask())]
        picked = bid_search.choose(env, first_legal_stub, n_rollouts=6,
                                   rng=np.random.default_rng(4), opp_bidders=bidders)
        rng = np.random.default_rng(4)
        totals = {(a, m): 0 for a in options for m in range(2)}
        for _ in range(6):
            world = bid_search.determinize(env, env.current_player,
                                           np.random.default_rng(rng.integers(2**63)))
            for a in options:
                for m, b in enumerate(bidders):
                    totals[a, m] += bid_search.rollout_round(world.deep_copy(), a, team,
                                                             first_legal_stub, b)
        worst = {a: min(totals[a, 0], totals[a, 1]) for a in options}
        self.assertEqual(worst[picked], max(worst.values()))


class TestVectorizedBidSearch(unittest.TestCase):
    def test_option_scores_vectorized_exact_rollout_parity(self):
        """On identical deals, vectorized rollout produces the exact same round margins as bid_search.rollout_round."""
        import torch
        import rule_bot as rb
        from vectorized_env import VectorizedPitchEnv, PHASE_BIDDING, vectorized_rule_bot_actions

        class ZeroLogitNet(torch.nn.Module):
            lstm_hidden = 16
            def forward(self, obs, h, c):
                B, T, _ = obs.shape
                return torch.zeros(B, T, 24, device=obs.device), torch.zeros(B, T, device=obs.device), h, c

        net = ZeroLogitNet()
        dev = torch.device("cpu")

        for phase in (Phase.BIDDING, Phase.CHOOSESUIT):
            env = env_at(phase, seed=3)
            team = env.current_player % 2
            mask = env._get_action_mask()
            options = [int(a) for a in np.flatnonzero(mask)]

            # Exact single-world parity (no re-determinization) against bid_search.rollout_round
            for opp_mode, opp_fn in (("net", None), ("rulebot", rb.pick_action)):
                vec = VectorizedPitchEnv.from_pitch_env(env, len(options), dev)
                start_margin = vec.scores[:, team].float() - vec.scores[:, 1 - team].float()
                start_rounds = vec.num_rounds_played.clone()
                obs, _, dones = vec.step(torch.tensor(options, dtype=torch.long))
                for _ in range(400):
                    active = (~dones) & (vec.num_rounds_played == start_rounds)
                    if not active.any():
                        break
                    masks = (obs[:, 95:119] > 0.5).to(torch.int8)
                    is_opp_bid = (
                        active
                        & (opp_mode == "rulebot")
                        & (vec.phase == PHASE_BIDDING)
                        & ((vec.current_player.long() % 2) != team)
                    )
                    acts = masks.to(torch.int16).argmax(dim=1)  # matches ZeroLogitNet / first_legal_stub
                    if is_opp_bid.any():
                        acts = torch.where(is_opp_bid, vectorized_rule_bot_actions(vec, masks=masks), acts)
                    obs, _, dones = vec.step(acts, active_mask=active)
                vec_deltas = (vec.scores[:, team].float() - vec.scores[:, 1 - team].float() - start_margin).tolist()
                py_deltas = [
                    float(bid_search.rollout_round(env.deep_copy(), a, team, first_legal_stub, opp_fn))
                    for a in options
                ]
                self.assertEqual(vec_deltas, py_deltas, f"Mismatch phase={phase} opp={opp_mode}")

            # Smoke + untouched env check for option_scores_vectorized
            before = (card_keys(env), list(env.scores), env.current_player, env.phase)
            gen = torch.Generator(device=dev).manual_seed(123)
            scores = bid_search.option_scores_vectorized(env, net, dev, n_rollouts=8, generator=gen)
            self.assertEqual(sorted(scores.keys()), options)
            self.assertTrue(all(np.isfinite(v) for v in scores.values()))
            self.assertEqual(before, (card_keys(env), list(env.scores), env.current_player, env.phase))

        # Batch API across BIDDING + CHOOSESUIT simultaneously
        e_bid = env_at(Phase.BIDDING, seed=4)
        e_suit = env_at(Phase.CHOOSESUIT, seed=5)
        batch_res = bid_search.option_scores_batch_vectorized(
            [e_bid, e_suit], net, dev, n_rollouts=8, generator=torch.Generator(device=dev).manual_seed(99)
        )
        self.assertEqual(len(batch_res), 2)
        self.assertEqual(sorted(batch_res[0].keys()), [int(a) for a in np.flatnonzero(e_bid._get_action_mask())])
        self.assertEqual(sorted(batch_res[1].keys()), [int(a) for a in np.flatnonzero(e_suit._get_action_mask())])
        self.assertTrue(all(np.isfinite(v) for d in batch_res for v in d.values()))


if __name__ == "__main__":
    unittest.main()
