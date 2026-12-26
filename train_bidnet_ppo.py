"""SMDP PPO fine-tuning of the BidNet (team 0's BIDDING + CHOOSESUIT decisions).

A frozen play model plays every team-0 PLAYING step (and team 1's on
`--t1_neural_play` of envs; the rest use rule-bot play). Team 1 bids from a league:
self-play snapshots, the frozen reference BidNet, and the six BID_PROFILE_*
heuristics, re-sampled per env whenever a game ends. All team-0 rewards between two
consecutive team-0 decisions are summed into the earlier decision (one SMDP step).

Frozen nets (reference BidNet, play model) keep their native input width and see
obs[:, :width], so a 141-dim agent_0_bid.onnx / agent_0_longtraining.onnx acts
exactly as in production. The trained net is that BidNet zero-padded to 161 inputs;
`--distill_iters` first pulls it back onto the reference (padding shifts LayerNorm
statistics), then `--kl_coef` keeps it anchored during PPO.

    python train_bidnet_ppo.py --warm_start_bid agent_0_bid.onnx \\
        --play_model agent_0_longtraining.onnx --num_envs 4096 --out_dir checkpoints_bidnet_ppo
"""
import argparse
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from distill_bids import BidNet, export_bid_net, onnx_state_dict, pad_bidnet_state_dict
from train_ppo import PPOActorCritic, _resolve_device
from vectorized_env import (
    OBS_DIM, PHASE_BIDDING, PHASE_PLAYING, NUM_BID_PROFILES, VectorizedPitchEnv,
    rotate_obs_team1_to_team0, vectorized_diverse_bot_actions,
)

MASK = slice(95, 119)
OPP_SELF, OPP_REF = NUM_BID_PROFILES, NUM_BID_PROFILES + 1   # opponent kinds beyond the 6 profiles


class BidNetActorCritic(nn.Module):
    """BidNet + a linear critic on its 256-dim penultimate features. `bid_net` stays a
    plain BidNet, so its state_dict goes straight to export_bid_net / AIPlayer.ts."""

    def __init__(self, input_dim: int = OBS_DIM):
        super().__init__()
        self.bid_net = BidNet(input_dim)
        self.critic = nn.Linear(256, 1)

    def forward(self, obs):
        feat = self.bid_net.f[:5](obs)
        return self.bid_net.f[5](feat), self.critic(feat).squeeze(-1)


def _state_dict(path: str) -> dict:
    if path.endswith(".onnx"):
        return onnx_state_dict(path)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd.get("model_state", sd)


def load_bid_net(path: str, input_dim: int = 0) -> BidNet:
    """BidNet from .onnx or .pt at its native width, or zero-padded to input_dim."""
    sd = pad_bidnet_state_dict(_state_dict(path), input_dim)
    net = BidNet(sd["f.0.weight"].shape[0])
    net.load_state_dict(sd)
    return net.eval()


def load_play_net(path: str) -> PPOActorCritic:
    """Feedforward PPOActorCritic from .onnx or .pt, dims inferred from the weights."""
    sd = _state_dict(path)
    assert "lstm.weight_ih_l0" not in sd, "feedforward play models only"
    net = PPOActorCritic(input_dim=sd["norm.weight"].shape[0], lstm_hidden=sd["proj.weight"].shape[0],
                         head_hidden=sd["critic.0.weight"].shape[0], multi_head="bid_head.0.weight" in sd,
                         use_lstm=False)
    net.load_state_dict(sd)
    return net.eval()


def _width(net) -> int:
    return net.f[0].normalized_shape[0] if isinstance(net, BidNet) else net.norm.normalized_shape[0]


@torch.no_grad()
def _greedy(net, obs, masks):
    x = obs[:, :_width(net)]
    logits = net(x) if isinstance(net, BidNet) else net(x.unsqueeze(1), None, None)[0][:, 0]
    return logits.masked_fill(masks == 0, -1e9).argmax(dim=-1)


def opponent_actions(env, obs, masks, need, opp_kind, t1_neural, play_net, bid_nets, agent_team=None):
    """Actions for the non-trained seats in `need`: agent's PLAYING and all opponent turns."""
    actions = torch.zeros(env.N, dtype=torch.long, device=env.device)
    cp_team = env.current_player.long() % 2
    is_opp = (cp_team != agent_team) if agent_team is not None else (cp_team == 1)
    playing = env.phase == PHASE_PLAYING
    use_play = need & playing & (~is_opp | t1_neural)
    heur = vectorized_diverse_bot_actions(env, opp_kind.clamp(max=NUM_BID_PROFILES - 1), masks)
    actions = torch.where(need, heur, actions)        # profile bids, rule-bot suit / card play
    if use_play.any():
        idx = torch.where(use_play)[0]
        actions[idx] = _greedy(play_net, obs[idx], masks[idx])
    for kind, net in bid_nets.items():
        use = need & is_opp & ~playing & (opp_kind == kind)
        if use.any():
            idx = torch.where(use)[0]
            obs_u = obs[idx]
            if kind == OPP_REF:
                is_odd = (cp_team[idx] == 1)
                if is_odd.any():
                    obs_u = torch.where(is_odd.unsqueeze(1), rotate_obs_team1_to_team0(obs_u), obs_u)
            actions[idx] = _greedy(net, obs_u, masks[idx])
    return actions


class SMDPCollector:
    def __init__(self, N, device, endgame_reset_prob=0.0, p_self=0.3, p_ref=0.15, t1_neural_play=0.7):
        self.N, self.device = N, device
        self.p_self, self.p_ref, self.p_neural = p_self, p_ref, t1_neural_play
        self.env = VectorizedPitchEnv(N, device, reward_mode="pitch_env", endgame_reset_prob=endgame_reset_prob)
        self.obs = self.env.reset_all()
        self.agent_team = (torch.arange(N, device=device) % 2).long()
        self.opp_kind = torch.zeros(N, dtype=torch.long, device=device)
        self.t1_neural = torch.zeros(N, dtype=torch.bool, device=device)
        self._resample(torch.ones(N, dtype=torch.bool, device=device))

    def _resample(self, m):
        u = torch.rand(self.N, device=self.device)
        kind = torch.where(u < self.p_self, OPP_SELF, torch.where(
            u < self.p_self + self.p_ref, OPP_REF,
            torch.randint(0, NUM_BID_PROFILES, (self.N,), device=self.device)))
        self.opp_kind = torch.where(m, kind, self.opp_kind)
        self.t1_neural = torch.where(m, torch.rand(self.N, device=self.device) < self.p_neural, self.t1_neural)

    @torch.no_grad()
    def collect(self, model, T, play_net, bid_nets, reward_scale=1.0):
        """T bid/suit decisions per env (half Team 0, half Team 1). Returns buffer dict,
        bootstrap values, bootstrap dones, and reward bookkeeping (total vs unattributed)."""
        env, N, dev = self.env, self.N, self.device
        buf = {k: torch.zeros(T, N, device=dev) for k in ("logp", "val", "rew", "done")}
        buf["obs"] = torch.zeros(T, N, self.obs.shape[1], device=dev)
        buf["act"] = torch.zeros(T, N, dtype=torch.long, device=dev)
        buf["mask"] = torch.zeros(T, N, 24, device=dev)
        count = torch.zeros(N, dtype=torch.long, device=dev)
        open_ = torch.zeros(N, dtype=torch.bool, device=dev)
        total = torch.zeros((), device=dev)
        lost = torch.zeros((), device=dev)
        obs = self.obs
        masks = (obs[:, MASK] > 0.5).to(torch.int8)
        while True:
            decision = ((env.current_player.long() % 2) == self.agent_team) & (env.phase != PHASE_PLAYING)
            active = ~((count >= T) & (decision | ~open_))
            if not active.any():
                break
            dec = active & decision
            actions = opponent_actions(env, obs, masks, active & ~dec, self.opp_kind, self.t1_neural,
                                       play_net, bid_nets, agent_team=self.agent_team)
            if dec.any():
                idx = torch.where(dec)[0]
                logits, val = model(obs[idx])
                dist = Categorical(logits=logits.masked_fill(masks[idx] == 0, -1e9))
                a = dist.sample()
                t = count[idx]
                buf["obs"][t, idx], buf["act"][t, idx], buf["mask"][t, idx] = obs[idx], a, masks[idx].float()
                buf["logp"][t, idx], buf["val"][t, idx] = dist.log_prob(a), val
                actions[idx] = a
                count[idx] += 1
                open_[idx] = True
            obs, r2, dones = env.step(actions, active_mask=active)
            r_agent = r2[env._game_idx, self.agent_team]
            r0 = torch.where(active, r_agent * reward_scale, torch.zeros_like(r_agent))
            total += r0.sum()
            lost += r0[~open_].sum()   # auction steps before a game's first decision: always 0
            idx = torch.where(open_ & active)[0]
            buf["rew"][count[idx] - 1, idx] += r0[idx]
            ended = active & dones
            if ended.any():
                idx = torch.where(ended & open_)[0]
                buf["done"][count[idx] - 1, idx] = 1.0
                open_ &= ~ended
                self._resample(ended)
                env.reset_done()
                obs, _ = env.get_observations()
            masks = (obs[:, MASK] > 0.5).to(torch.int8)
        self.obs = obs
        last_val = torch.where(open_, model(obs)[1], torch.zeros(N, device=dev))
        return buf, last_val, ~open_, {"reward_total": total.item(), "reward_unattributed": lost.item()}


def gae(buf, last_val, last_done, gamma, lam):
    """GAE over SMDP decisions; done[t] = decision t's game ended before the next one."""
    T = buf["rew"].shape[0]
    adv = torch.zeros_like(buf["rew"])
    nxt_val, run = last_val * (~last_done).float(), torch.zeros_like(last_val)
    for t in reversed(range(T)):
        nonterm = 1.0 - buf["done"][t]
        delta = buf["rew"][t] + gamma * nxt_val * nonterm - buf["val"][t]
        run = delta + gamma * lam * nonterm * run
        adv[t] = run
        nxt_val = buf["val"][t]
    return adv, adv + buf["val"]


def ppo_update(model, opt, buf, adv, ret, ref_net, args, distill_only=False):
    D = buf["obs"].shape[-1]
    obs, act, mask = buf["obs"].reshape(-1, D), buf["act"].reshape(-1), buf["mask"].reshape(-1, 24) > 0.5
    logp_old, adv, ret = buf["logp"].reshape(-1), adv.reshape(-1), ret.reshape(-1)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    with torch.no_grad():
        obs_ref = obs[:, :_width(ref_net)]
        is_odd = (obs_ref[:, 87].long() % 2) == 1
        if is_odd.any():
            obs_ref = torch.where(is_odd.unsqueeze(1), rotate_obs_team1_to_team0(obs_ref), obs_ref)
        ref_logp = F.log_softmax(ref_net(obs_ref).masked_fill(~mask, -1e9), dim=-1)
    stats = {}
    for _ in range(args.epochs):
        perm = torch.randperm(obs.shape[0], device=obs.device)
        for s in range(0, obs.shape[0], args.minibatch):
            mb = perm[s:s + args.minibatch]
            logits, val = model(obs[mb])
            logp_all = F.log_softmax(logits.masked_fill(~mask[mb], -1e9), dim=-1)
            kl_per = (ref_logp[mb].exp() * (ref_logp[mb] - logp_all)).sum(-1)
            v_loss = F.mse_loss(val, ret[mb])
            if distill_only:
                kl = kl_per.mean()
                loss = kl + args.vf_coef * v_loss
                pg, ent = torch.zeros(()), torch.zeros(())
            else:
                # Only anchor to ref_net outside near-54 endgames (prod BidNet under-bids near 54)
                non_eg = ((obs[mb, 159] == 0) & (obs[mb, 160] == 0)).float()
                kl = (kl_per * non_eg).sum() / non_eg.sum().clamp(min=1.0)
                ratio = (logp_all.gather(1, act[mb, None]).squeeze(1) - logp_old[mb]).exp()
                pg = -torch.min(ratio * adv[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[mb]).mean()
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + args.vf_coef * v_loss - args.ent_coef * ent + args.kl_coef * kl
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            stats = {"pg": pg.item(), "v": v_loss.item(), "kl_ref": kl.item(), "ent": ent.item()}
    return stats


@torch.no_grad()
def evaluate_bidder_matrix(cand, play_net, ref_net, device, games=512, threshold=54):
    """cand BidNet (team `g % 2`, so seats alternate) vs each heuristic profile and the
    reference BidNet; everyone plays cards with play_net. Per opponent: win rate,
    average final margin, overcall rate when facing a bid of 5 or 6, and the voluntary
    bid rate at 0-0 (fresh games) vs near 50-50 (endgame resets, both scores >= 40)."""
    cand_team = torch.arange(games, device=device) % 2
    names = ["normal", "passive", "aggro_1", "aggro_2", "maniac", "endgame_aggro", "reference"]
    out = {}
    for name, kind in zip(names, list(range(NUM_BID_PROFILES)) + [OPP_REF]):
        row = {}
        for eg in (0.0, 1.0):
            env = VectorizedPitchEnv(games, device, win_threshold=threshold, reward_mode="pitch_env",
                                     endgame_reset_prob=eg)
            obs = env.reset_all()
            prof = torch.full((games,), min(kind, NUM_BID_PROFILES - 1), dtype=torch.long, device=device)
            finished = torch.zeros(games, dtype=torch.bool, device=device)
            won = torch.zeros(games, dtype=torch.bool, device=device)
            margin = torch.zeros(games, device=device)
            n = {"oc": 0, "oc_bid": 0, "vol": 0, "vol_bid": 0}
            first_auction = torch.ones(games, dtype=torch.bool, device=device)
            while not finished.all():
                active = ~finished
                masks = (obs[:, MASK] > 0.5).to(torch.int8)
                is_cand = (env.current_player.long() % 2) == cand_team
                bidding = env.phase != PHASE_PLAYING
                actions = vectorized_diverse_bot_actions(env, prof, masks)
                for use, net in ((active & ~bidding, play_net), (active & bidding & is_cand, cand),
                                 (active & bidding & ~is_cand & (kind == OPP_REF), ref_net)):
                    if use.any():
                        idx = torch.where(use)[0]
                        actions[idx] = _greedy(net, obs[idx], masks[idx])
                vol = active & is_cand & (env.phase == PHASE_BIDDING) & (masks[:, 10] == 1)
                facing = vol & ((env.current_bid == 5) | (env.current_bid == 6))
                early = vol & first_auction
                n["oc"] += int(facing.sum()); n["oc_bid"] += int((facing & (actions >= 11)).sum())
                n["vol"] += int(early.sum()); n["vol_bid"] += int((early & (actions >= 11)).sum())
                obs, _, dones = env.step(actions, active_mask=active)
                first_auction &= env.num_rounds_played == 0
                new = active & dones
                if new.any():
                    t0 = env.team_won(0)
                    won = torch.where(new, torch.where(cand_team == 0, t0, env.team_won(1)), won)
                    m0 = (env.scores[:, 0] - env.scores[:, 1]).float()
                    margin = torch.where(new, torch.where(cand_team == 0, m0, -m0), margin)
                    finished |= new
            if eg == 0.0:
                row.update(win_rate=won.float().mean().item(), avg_margin=margin.mean().item(),
                           overcall_vs_5_6=n["oc_bid"] / max(n["oc"], 1), bid_rate_0_0=n["vol_bid"] / max(n["vol"], 1))
            else:
                row.update(eg_win_rate=won.float().mean().item(), bid_rate_50_50=n["vol_bid"] / max(n["vol"], 1))
        out[name] = row
        print(f"  [eval] vs {name:13s} " + " ".join(f"{k}={v:.3f}" for k, v in row.items()), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm_start_bid", default="agent_0_bid.onnx")
    ap.add_argument("--play_model", default="agent_0_longtraining.onnx")
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--rollout_decisions", type=int, default=16)
    ap.add_argument("--total_bid_steps", type=int, default=20_000_000)
    ap.add_argument("--endgame_reset_prob", type=float, default=0.25)
    ap.add_argument("--kl_coef", type=float, default=0.05)
    ap.add_argument("--distill_iters", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.003)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--reward_scale", type=float, default=0.1)
    ap.add_argument("--p_self", type=float, default=0.3)
    ap.add_argument("--p_ref", type=float, default=0.15)
    ap.add_argument("--t1_neural_play", type=float, default=0.7)
    ap.add_argument("--pool_every", type=int, default=20)
    ap.add_argument("--pool_size", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_games", type=int, default=512)
    ap.add_argument("--out_dir", default="checkpoints_bidnet_ppo")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = _resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    ref_net = load_bid_net(args.warm_start_bid).to(dev)
    play_net = load_play_net(args.play_model).to(dev)
    model = BidNetActorCritic(OBS_DIM).to(dev)
    model.bid_net.load_state_dict(load_bid_net(args.warm_start_bid, OBS_DIM).state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    pool = [{k: v.clone() for k, v in model.bid_net.state_dict().items()}]
    self_net = BidNet(OBS_DIM).to(dev).eval()
    col = SMDPCollector(args.num_envs, dev, args.endgame_reset_prob, args.p_self, args.p_ref, args.t1_neural_play)

    steps, it, best_score = 0, 0, -1.0
    while steps < args.total_bid_steps:
        self_net.load_state_dict(random.choice(pool))
        model.eval()
        buf, last_val, last_done, rs = col.collect(model, args.rollout_decisions, play_net,
                                                   {OPP_SELF: self_net, OPP_REF: ref_net}, args.reward_scale)
        adv, ret = gae(buf, last_val, last_done, args.gamma, args.lam)
        model.train()
        stats = ppo_update(model, opt, buf, adv, ret, ref_net, args, distill_only=it < args.distill_iters)
        steps += args.rollout_decisions * args.num_envs
        it += 1
        print(f"it={it} bid_steps={steps} rew/dec={buf['rew'].mean().item():.3f} "
              + " ".join(f"{k}={v:.4f}" for k, v in stats.items()), flush=True)
        if it == args.distill_iters:
            pool = [{k: v.clone() for k, v in model.bid_net.state_dict().items()}]
        elif it > args.distill_iters and it % args.pool_every == 0:
            pool = (pool + [{k: v.clone() for k, v in model.bid_net.state_dict().items()}])[-args.pool_size:]
        if it % args.eval_every == 0 or steps >= args.total_bid_steps:
            res = evaluate_bidder_matrix(model.bid_net.eval(), play_net, ref_net, dev, args.eval_games)
            pt = os.path.join(args.out_dir, "bid_net.pt")
            torch.save({k: v.cpu() for k, v in model.bid_net.state_dict().items()}, pt)
            export_bid_net(pt, os.path.join(args.out_dir, "bid_net.onnx"))
            score = sum(r["win_rate"] + r["eg_win_rate"] for r in res.values()) / (2 * len(res))
            if score > best_score:
                best_score = score
                best_pt = os.path.join(args.out_dir, "best_bid_net.pt")
                torch.save({k: v.cpu() for k, v in model.bid_net.state_dict().items()}, best_pt)
                export_bid_net(best_pt, os.path.join(args.out_dir, "best_bid_net.onnx"))
                print(f"  [BEST] mean_wr={score:.4f} -> saved best_bid_net.pt/.onnx", flush=True)


if __name__ == "__main__":
    main()
