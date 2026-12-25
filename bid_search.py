"""Monte Carlo selection of bids and the trump suit.

The play search (is_mcts) only runs in the PLAYING phase, so bids and the trump
call came straight from the net. Here each legal option is scored by sampling
deals of the unseen cards and playing the round out with the net's greedy policy
for all four seats; the option with the best mean round margin (root team's
points minus the opponents') is chosen. Every option is rolled out on the same
deals (common random numbers), so the comparison isn't drowned by deal luck.

How the opponents bid after us decides what a bid is worth, and modelling them
with the net alone is exploitable: v11 overcalls a moon with a failing double
moon, so pure-net rollouts learn to bid hopeless moons as bait (5% vs the rule
bot). choose() therefore scores each option under several opponent-bidding
models and keeps its worst case.
"""
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from mcts import determinize
from pitch_env import PitchEnv, Phase
from vectorized_env import VectorizedPitchEnv, PHASE_BIDDING, vectorized_rule_bot_actions
import is_mcts

_ROUND_GUARD = 400


def _margin(env: PitchEnv, team: int) -> int:
    return env.scores[team] - env.scores[1 - team]


Bidder = Callable[[PitchEnv], int]


def rollout_round(sim: PitchEnv, first_action: int, team: int,
                  evaluate: is_mcts.Evaluator, opp_bid: Optional[Bidder] = None) -> int:
    """Play first_action, then the net's greedy moves for every seat until the round
    scores; if given, opp_bid makes the other team's bids instead. Returns the
    change in `team`'s game-score margin."""
    start = _margin(sim, team)
    rounds = sim.number_of_rounds_played
    _, _, done, _, _ = sim.step(first_action)
    guard = 0
    while not done and sim.number_of_rounds_played == rounds and guard < _ROUND_GUARD:
        guard += 1
        if opp_bid is not None and sim.phase == Phase.BIDDING and sim.current_player % 2 != team:
            a = opp_bid(sim)
        else:
            logits, _ = evaluate(sim)
            a = is_mcts._greedy_action(logits, sim._get_action_mask())
        _, _, done, _, _ = sim.step(a)
    return _margin(sim, team) - start


def option_scores(env: PitchEnv, evaluate: is_mcts.Evaluator, n_rollouts: int = 32,
                  rng: Optional[np.random.Generator] = None,
                  opp_bidders: Sequence[Optional[Bidder]] = (None,)) -> dict:
    """{legal bid / suit action: worst mean round margin over opp_bidders (None = the
    net)} for env.current_player (BIDDING or CHOOSESUIT phase)."""
    if rng is None:
        rng = np.random.default_rng()
    root = env.current_player
    mask = env._get_action_mask()
    options = [a for a in range(len(mask)) if mask[a] == 1]
    if len(options) == 1:
        return {options[0]: 0.0}
    totals = {(a, m): 0 for a in options for m in range(len(opp_bidders))}
    for _ in range(n_rollouts):
        world = determinize(env, root, np.random.default_rng(rng.integers(2**63)))
        for a in options:
            for m, opp_bid in enumerate(opp_bidders):
                totals[a, m] += rollout_round(world.deep_copy(), a, root % 2, evaluate, opp_bid)
    return {a: min(totals[a, m] for m in range(len(opp_bidders))) / n_rollouts
            for a in options}


def choose(env: PitchEnv, evaluate: is_mcts.Evaluator, n_rollouts: int = 32,
           rng: Optional[np.random.Generator] = None,
           opp_bidders: Sequence[Optional[Bidder]] = (None,)) -> int:
    """Best bid / trump suit for env.current_player: the option whose worst total over
    opp_bidders is highest."""
    scores = option_scores(env, evaluate, n_rollouts, rng, opp_bidders)
    return max(scores, key=scores.get)


@torch.no_grad()
def option_scores_vectorized(
    env: PitchEnv,
    net: torch.nn.Module,
    device: torch.device,
    n_rollouts: int = 128,
    opp_modes: Sequence[str] = ("net", "rulebot"),
    generator: Optional[torch.Generator] = None,
) -> dict:
    """GPU-batched equivalent of `option_scores()` using VectorizedPitchEnv.

    Samples `n_rollouts` determinized worlds in parallel on `device` (common
    random numbers across all legal options and opponent bidding models), then
    rolls out all `n_rollouts * len(options) * len(opp_modes)` games in a single
    batched tensor loop.

    opp_modes: sequence of "net" (net bids for opponents) or "rulebot"
               (vectorized_rule_bot_actions bids for opponents during BIDDING).
    """
    root = env.current_player
    team = root % 2
    mask = env._get_action_mask()
    options = [a for a in range(len(mask)) if mask[a] == 1]
    if len(options) == 1:
        return {options[0]: 0.0}

    K = len(options)
    M = len(opp_modes)
    R = n_rollouts
    KM = K * M
    B = R * KM

    # Sample R determinized worlds on device, then broadcast across K options × M opp models
    worlds = VectorizedPitchEnv.from_pitch_env(env, R, device, reward_mode="pitch_env")
    worlds.determinize_hidden_hands(root, generator=generator)
    vec = worlds.repeat_interleave(KM)

    # First actions: repeat [opt_0]*M + [opt_1]*M + ... across all R worlds
    opt_pattern = torch.tensor(options, dtype=torch.long, device=device).repeat_interleave(M)  # (KM,)
    first_actions = opt_pattern.repeat(R)  # (B,)

    rb_pattern = torch.tensor([m == "rulebot" for m in opp_modes], dtype=torch.bool, device=device).repeat(K)
    use_rb_opp = rb_pattern.repeat(R)  # (B,)

    start_margin = vec.scores[:, team].float() - vec.scores[:, 1 - team].float()
    start_rounds = vec.num_rounds_played.clone()

    obs, _, dones = vec.step(first_actions)
    hidden = getattr(net, "lstm_hidden", 128)
    zero_h = torch.zeros(1, B, hidden, device=device)
    zero_c = torch.zeros(1, B, hidden, device=device)

    net.eval()
    for _ in range(_ROUND_GUARD):
        active = (~dones) & (vec.num_rounds_played == start_rounds)
        if not active.any():
            break

        masks = (obs[:, 95:119] > 0.5).to(torch.int8)
        is_opp_bid = (
            active
            & use_rb_opp
            & (vec.phase == PHASE_BIDDING)
            & ((vec.current_player.long() % 2) != team)
        )
        is_net = active & ~is_opp_bid

        actions = torch.zeros(B, dtype=torch.long, device=device)
        if is_net.any():
            idx = torch.where(is_net)[0]
            n_idx = idx.numel()
            logits, _, _, _ = net(obs[idx].unsqueeze(1), zero_h[:, :n_idx], zero_c[:, :n_idx])
            m_bool = masks[idx] == 1
            actions[idx] = logits[:, 0].masked_fill(~m_bool, -1e9).argmax(dim=-1)
        if is_opp_bid.any():
            rb_act = vectorized_rule_bot_actions(vec, masks=masks)
            actions = torch.where(is_opp_bid, rb_act, actions)

        obs, _, dones = vec.step(actions, active_mask=active)

    end_margin = vec.scores[:, team].float() - vec.scores[:, 1 - team].float()
    deltas = (end_margin - start_margin).view(R, K, M)
    mean_km = deltas.mean(dim=0)               # (K, M)
    worst_k = mean_km.min(dim=1).values        # (K,)
    return {options[k]: float(worst_k[k].item()) for k in range(K)}


@torch.no_grad()
def option_scores_batch_vectorized(
    envs: Sequence[PitchEnv],
    net: torch.nn.Module,
    device: torch.device,
    n_rollouts: int = 128,
    opp_modes: Sequence[str] = ("net", "rulebot"),
    generator: Optional[torch.Generator] = None,
) -> list:
    """Pack multiple bid/suit decisions into a SINGLE GPU VectorizedPitchEnv batch.

    Amortizes CUDA kernel launch overhead across `len(envs)` games at once —
    typically 5-10x higher decisions/sec than calling `option_scores_vectorized`
    one decision at a time.
    """
    results: list = [None] * len(envs)
    M = len(opp_modes)
    R = n_rollouts

    vec_parts = []
    first_act_parts = []
    use_rb_parts = []
    team_parts = []
    slices = []  # (orig_idx, offset, B_i, options)
    offset = 0

    for idx_e, env in enumerate(envs):
        mask = env._get_action_mask()
        options = [a for a in range(len(mask)) if mask[a] == 1]
        if len(options) == 1:
            results[idx_e] = {options[0]: 0.0}
            continue
        K = len(options)
        KM = K * M
        B_i = R * KM
        root = env.current_player
        team = root % 2

        worlds = VectorizedPitchEnv.from_pitch_env(env, R, device, reward_mode="pitch_env")
        worlds.determinize_hidden_hands(root, generator=generator)
        vec_parts.append(worlds.repeat_interleave(KM))

        opt_pattern = torch.tensor(options, dtype=torch.long, device=device).repeat_interleave(M)
        first_act_parts.append(opt_pattern.repeat(R))

        rb_pattern = torch.tensor([m == "rulebot" for m in opp_modes], dtype=torch.bool, device=device).repeat(K)
        use_rb_parts.append(rb_pattern.repeat(R))
        team_parts.append(torch.full((B_i,), team, dtype=torch.long, device=device))

        slices.append((idx_e, offset, B_i, options))
        offset += B_i

    if not vec_parts:
        return results

    vec = VectorizedPitchEnv.concat(vec_parts)
    B = vec.N
    first_actions = torch.cat(first_act_parts, dim=0)
    use_rb_opp = torch.cat(use_rb_parts, dim=0)
    teams = torch.cat(team_parts, dim=0)
    other_teams = 1 - teams
    b_idx = torch.arange(B, device=device)

    start_margin = vec.scores[b_idx, teams].float() - vec.scores[b_idx, other_teams].float()
    start_rounds = vec.num_rounds_played.clone()

    obs, _, dones = vec.step(first_actions)
    hidden = getattr(net, "lstm_hidden", 128)
    zero_h = torch.zeros(1, B, hidden, device=device)
    zero_c = torch.zeros(1, B, hidden, device=device)

    net.eval()
    for _ in range(_ROUND_GUARD):
        active = (~dones) & (vec.num_rounds_played == start_rounds)
        if not active.any():
            break

        masks = (obs[:, 95:119] > 0.5).to(torch.int8)
        is_opp_bid = (
            active
            & use_rb_opp
            & (vec.phase == PHASE_BIDDING)
            & ((vec.current_player.long() % 2) != teams)
        )
        is_net = active & ~is_opp_bid

        actions = torch.zeros(B, dtype=torch.long, device=device)
        if is_net.any():
            idx = torch.where(is_net)[0]
            n_idx = idx.numel()
            logits, _, _, _ = net(obs[idx].unsqueeze(1), zero_h[:, :n_idx], zero_c[:, :n_idx])
            m_bool = masks[idx] == 1
            actions[idx] = logits[:, 0].masked_fill(~m_bool, -1e9).argmax(dim=-1)
        if is_opp_bid.any():
            rb_act = vectorized_rule_bot_actions(vec, masks=masks)
            actions = torch.where(is_opp_bid, rb_act, actions)

        obs, _, dones = vec.step(actions, active_mask=active)

    end_margin = vec.scores[b_idx, teams].float() - vec.scores[b_idx, other_teams].float()
    all_deltas = end_margin - start_margin

    for idx_e, off, B_i, options in slices:
        K = len(options)
        deltas = all_deltas[off:off + B_i].view(R, K, M)
        worst_k = deltas.mean(dim=0).min(dim=1).values
        results[idx_e] = {options[k]: float(worst_k[k].item()) for k in range(K)}
    return results
