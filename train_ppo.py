"""
PPO + LSTM Training Pipeline for Pitch

Trains a PPO actor-critic with LSTM memory against a deterministic rule bot.
Curriculum learning starts at threshold=5, gradually increasing to 54.

Quick start:
    python train_ppo.py
    python train_ppo.py --num_envs 4 --rollout_steps 32 --total_agent_steps 5000
    python train_ppo.py --device cuda --num_envs 64

Resume from checkpoint:
    python train_ppo.py --resume checkpoints_ppo/checkpoint_step100000.pt
"""
import copy
import math
import os
import sys
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Callable, Dict, List, Optional, Tuple

from config_ppo import PPOConfig
from pitch_env import PitchEnv
from train import PitchEnvWrapper, flatten_observation
from vectorized_env import (
    VectorizedPitchEnv, vectorized_rule_bot_actions, vectorized_diverse_bot_actions,
    NUM_BID_PROFILES, PHASE_PLAYING, rotate_obs_team1_to_team0,
)
import rule_bot as rb


def _resolve_device(device_str: str) -> torch.device:
    """Resolve 'auto' to best available device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def _zero_hidden(device: torch.device, hidden_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    h = torch.zeros(1, 1, hidden_size, device=device)
    c = torch.zeros(1, 1, hidden_size, device=device)
    return h, c


def _cosine_schedule(start: float, end: float, progress: float) -> float:
    """Cosine annealing from start to end as progress goes 0→1."""
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * min(progress, 1.0)))


class RunningMeanStd:
    """Tracks running mean/variance using Welford's online algorithm."""

    def __init__(self):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x) -> None:
        if torch.is_tensor(x):
            xf = x.detach().float()
            batch_mean = float(xf.mean().item())
            batch_var = float(xf.var(unbiased=False).item())
            batch_count = xf.numel()
        else:
            batch_mean = float(x.mean())
            batch_var = float(x.var())
            batch_count = x.size
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + delta**2 * self.count * batch_count / total
        self.var = m_2 / total
        self.mean = new_mean
        self.count = total

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var ** 0.5 + 1e-8)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean = d["mean"]
        self.var = d["var"]
        self.count = d["count"]


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class PPOActorCritic(nn.Module):
    """
    LayerNorm(129) → Linear(129, 128) → ReLU [projection]
      → LSTM(128, hidden=128)
      → bid_head:  Linear(128,64)→ReLU→Linear(64,24)  [BIDDING/CHOOSESUIT]
      → play_head: Linear(128,64)→ReLU→Linear(64,24)  [PLAYING]
      → Critic:    Linear(128,64)→ReLU→Linear(64,1)

    When multi_head=False, uses a single actor head (backward compatible).
    Phase routing: both heads run, output selected by phase_index in obs.
    """

    def __init__(self, input_dim: int = 161, output_dim: int = 24,
                 lstm_hidden: int = 128, head_hidden: int = 64,
                 multi_head: bool = True, phase_index: int = 89,
                 use_lstm: bool = True):
        super().__init__()
        self.lstm_hidden = lstm_hidden
        self.output_dim = output_dim
        self.multi_head = multi_head
        self.phase_index = phase_index
        self.use_lstm = use_lstm

        self.norm = nn.LayerNorm(input_dim)
        self.proj = nn.Linear(input_dim, lstm_hidden)
        if use_lstm:
            self.lstm = nn.LSTM(lstm_hidden, lstm_hidden, num_layers=1, batch_first=True)
        else:
            # Feedforward backbone — no recurrence, so train==serve (kills the
            # per-seat/shared LSTM mismatch). Hidden state becomes vestigial.
            self.mlp = nn.Sequential(
                nn.Linear(lstm_hidden, lstm_hidden), nn.ReLU(),
                nn.Linear(lstm_hidden, lstm_hidden), nn.ReLU(),
            )

        if multi_head:
            self.bid_head = nn.Sequential(
                nn.Linear(lstm_hidden, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, output_dim),
            )
            self.play_head = nn.Sequential(
                nn.Linear(lstm_hidden, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, output_dim),
            )
        else:
            self.actor = nn.Sequential(
                nn.Linear(lstm_hidden, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, output_dim),
            )

        self.critic = nn.Sequential(
            nn.Linear(lstm_hidden, head_hidden), nn.ReLU(),
            nn.Linear(head_hidden, 1),
        )

    def forward(
        self,
        obs: torch.Tensor,          # (B, T, input_dim)
        h: torch.Tensor,            # (1, B, lstm_hidden)
        c: torch.Tensor,            # (1, B, lstm_hidden)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns: logits (B,T,24), values (B,T), h_out (1,B,128), c_out (1,B,128)."""
        x = self.norm(obs)
        x = F.relu(self.proj(x))               # (B, T, lstm_hidden)
        if self.use_lstm:
            feat, (h_out, c_out) = self.lstm(x, (h, c))  # (B, T, lstm_hidden)
        else:
            feat = self.mlp(x)                 # (B, T, lstm_hidden)
            h_out, c_out = h, c                # vestigial hidden, passed through unchanged

        if self.multi_head:
            bid_logits = self.bid_head(feat)    # (B, T, 24)
            play_logits = self.play_head(feat)  # (B, T, 24)
            # Phase.PLAYING = 2; select play_head for playing, bid_head otherwise
            is_playing = (obs[:, :, self.phase_index] == 2).unsqueeze(-1)  # (B, T, 1)
            logits = torch.where(is_playing, play_logits, bid_logits)
        else:
            logits = self.actor(feat)

        values = self.critic(feat).squeeze(-1)  # (B, T)
        return logits, values, h_out, c_out

    @torch.no_grad()
    def act_single(
        self,
        obs_1d: np.ndarray,         # (129,)
        h: torch.Tensor,            # (1, 1, lstm_hidden)
        c: torch.Tensor,            # (1, 1, lstm_hidden)
        mask: Optional[np.ndarray] = None,  # (24,) int mask; 1=valid, 0=invalid
    ) -> Tuple[int, float, float, torch.Tensor, torch.Tensor]:
        """Single-step inference. Returns (action, log_prob, value, h_new, c_new)."""
        device = h.device
        obs_t = torch.from_numpy(obs_1d).float().unsqueeze(0).unsqueeze(0).to(device)  # (1,1,129)
        logits, values, h_out, c_out = self.forward(obs_t, h, c)
        logits_1d = logits[0, 0]   # (24,)
        if mask is not None:
            mask_t = torch.from_numpy(np.array(mask, dtype=np.float32)).bool().to(device)
            logits_1d = logits_1d.masked_fill(~mask_t, -1e8)
        dist = Categorical(logits=logits_1d)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        value = values[0, 0]
        return action.item(), log_prob.item(), value.item(), h_out, c_out

    @classmethod
    def from_single_head(cls, old_model: "PPOActorCritic",
                         phase_index: int = 89) -> "PPOActorCritic":
        """Create a multi-head model initialized from a single-head checkpoint."""
        new = cls(
            input_dim=old_model.norm.normalized_shape[0],
            output_dim=old_model.output_dim,
            lstm_hidden=old_model.lstm_hidden,
            head_hidden=old_model.actor[0].out_features,
            multi_head=True,
            phase_index=phase_index,
            use_lstm=old_model.use_lstm,
        )
        # Copy backbone + critic
        new.norm.load_state_dict(old_model.norm.state_dict())
        new.proj.load_state_dict(old_model.proj.state_dict())
        if old_model.use_lstm:
            new.lstm.load_state_dict(old_model.lstm.state_dict())
        else:
            new.mlp.load_state_dict(old_model.mlp.state_dict())
        new.critic.load_state_dict(old_model.critic.state_dict())
        # Both heads start as copies of the old single actor
        new.bid_head.load_state_dict(old_model.actor.state_dict())
        new.play_head.load_state_dict(old_model.actor.state_dict())
        return new


def expand_ppo_input_dim(state_dict: dict, new_input_dim: int) -> dict:
    """Zero-pad a narrower checkpoint (e.g. 141-dim) to `new_input_dim` inputs:
    LayerNorm weight -> 1, bias -> 0, first-Linear columns -> 0. The new features
    start with zero weight, but note LayerNorm statistics now span all inputs, so
    outputs are close to (not bit-identical with) the narrow model's."""
    out = dict(state_dict)
    for prefix in ("", "v_"):              # v_ = AZNet's separate value trunk
        w = out.get(f"{prefix}norm.weight")
        if w is None or w.shape[0] >= new_input_dim:
            continue
        pad = new_input_dim - w.shape[0]
        out[f"{prefix}norm.weight"] = torch.cat([w, w.new_ones(pad)])
        b = out[f"{prefix}norm.bias"]
        out[f"{prefix}norm.bias"] = torch.cat([b, b.new_zeros(pad)])
        pw = out[f"{prefix}proj.weight"]
        out[f"{prefix}proj.weight"] = torch.cat([pw, pw.new_zeros(pw.shape[0], pad)], dim=1)
    return out


# ---------------------------------------------------------------------------
# Behavioral Cloning Pretrain
# ---------------------------------------------------------------------------

def pretrain_behavioral_cloning(
    agent: "PPOActorCritic",
    config: "PPOConfig",
    device: torch.device,
) -> None:
    """
    Sequential BC: collect game trajectories, train LSTM on full sequences.
    Unlike i.i.d. BC, this teaches the LSTM to maintain useful hidden state
    by threading h/c across each game with truncated BPTT.
    """
    print(f"[BC] Collecting {config.bc_games} rule-bot self-play games as trajectories...")
    trajectories = []  # list of (obs_array, act_array, mask_array) per game

    for g in range(config.bc_games):
        env = PitchEnv(win_threshold=54)
        obs, _ = env.reset()
        # Per-seat collection: each seat gets its own trajectory
        seat_obs = {s: [] for s in range(4)}
        seat_acts = {s: [] for s in range(4)}
        seat_masks = {s: [] for s in range(4)}
        done = False
        while not done:
            cp = obs["current_player"]
            action = rb.pick_action(env)
            seat_obs[cp].append(flatten_observation(obs))
            seat_acts[cp].append(action)
            seat_masks[cp].append(obs["action_mask"].copy())
            obs, _, done, _, _ = env.step(action, obs)
        for s in range(4):
            if seat_obs[s]:
                trajectories.append((
                    np.stack(seat_obs[s]),     # (T_seat, 129)
                    np.array(seat_acts[s]),    # (T_seat,)
                    np.stack(seat_masks[s]),   # (T_seat, 24)
                ))
        if (g + 1) % 5000 == 0:
            print(f"  [BC] collected {g+1}/{config.bc_games} games...")

    total_samples = sum(t[0].shape[0] for t in trajectories)
    print(f"[BC] Collected {len(trajectories)} games, {total_samples} total steps. "
          f"Training {config.bc_epochs} epochs with sequential BPTT...")

    opt = torch.optim.Adam(agent.parameters(), lr=config.bc_lr)
    chunk_len = config.bc_bptt_chunk
    agent.train()

    for epoch in range(config.bc_epochs):
        perm = list(range(len(trajectories)))
        random.shuffle(perm)
        total_loss = 0.0
        total_correct = 0
        total_valid = 0
        n_batches = 0

        for batch_start in range(0, len(trajectories), config.bc_game_batch):
            batch_indices = perm[batch_start:batch_start + config.bc_game_batch]
            batch_trajs = [trajectories[i] for i in batch_indices]
            B = len(batch_trajs)

            max_len = max(t[0].shape[0] for t in batch_trajs)

            # Pad sequences to max_len
            obs_padded = np.zeros((B, max_len, config.input_dim), dtype=np.float32)
            act_padded = np.zeros((B, max_len), dtype=np.int64)
            mask_padded = np.zeros((B, max_len, config.output_dim), dtype=np.float32)
            valid_mask = np.zeros((B, max_len), dtype=np.float32)

            for i, (obs_arr, act_arr, mask_arr) in enumerate(batch_trajs):
                T_i = obs_arr.shape[0]
                obs_padded[i, :T_i] = obs_arr
                act_padded[i, :T_i] = act_arr
                mask_padded[i, :T_i] = mask_arr
                valid_mask[i, :T_i] = 1.0

            obs_t = torch.from_numpy(obs_padded).to(device)
            act_t = torch.from_numpy(act_padded).to(device)
            mask_t = torch.from_numpy(mask_padded).bool().to(device)
            valid_t = torch.from_numpy(valid_mask).to(device)

            # Start each game with h=0, c=0
            h = torch.zeros(1, B, config.lstm_hidden, device=device)
            c = torch.zeros(1, B, config.lstm_hidden, device=device)

            # Truncated BPTT: process in chunks
            for chunk_start in range(0, max_len, chunk_len):
                chunk_end = min(chunk_start + chunk_len, max_len)

                obs_chunk = obs_t[:, chunk_start:chunk_end]
                act_chunk = act_t[:, chunk_start:chunk_end]
                mask_chunk = mask_t[:, chunk_start:chunk_end]
                valid_chunk = valid_t[:, chunk_start:chunk_end]

                n_valid = valid_chunk.sum().item()
                if n_valid == 0:
                    h = h.detach()
                    c = c.detach()
                    continue

                logits, _, h, c = agent(obs_chunk, h, c)
                logits = logits.masked_fill(~mask_chunk, -1e8)

                BL = logits.shape[0] * logits.shape[1]
                logits_flat = logits.reshape(BL, -1)
                act_flat = act_chunk.reshape(BL)
                valid_flat = valid_chunk.reshape(BL)

                loss_per_sample = F.cross_entropy(logits_flat, act_flat, reduction='none')
                loss = (loss_per_sample * valid_flat).sum() / max(valid_flat.sum(), 1)

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()

                h = h.detach()
                c = c.detach()

                preds = logits_flat.argmax(dim=-1)
                valid_bool = valid_flat.bool()
                total_correct += ((preds == act_flat) & valid_bool).sum().item()
                total_valid += valid_bool.sum().item()
                total_loss += loss.item()
                n_batches += 1

        acc = total_correct / max(total_valid, 1)
        avg_loss = total_loss / max(n_batches, 1)
        print(f"  [BC epoch {epoch+1}/{config.bc_epochs}] loss={avg_loss:.4f} acc={acc:.3f}")

    print(f"[BC] Pretrain complete. Final accuracy: {acc:.3f}")


def pretrain_behavioral_cloning_vectorized(
    agent: "PPOActorCritic",
    config: "PPOConfig",
    device: torch.device,
) -> None:
    """GPU-vectorized behavioral cloning for feedforward models (`use_lstm=False`).

    Collects `config.bc_games` full 54-point rule-bot self-play games in parallel
    on `device` using VectorizedPitchEnv + vectorized_rule_bot_actions, then trains
    flat mini-batches on `device`. Falls back to sequential BC when `use_lstm=True`.
    """
    if config.use_lstm:
        pretrain_behavioral_cloning(agent, config, device)
        return

    t0 = time.time()
    n_envs = min(max(config.num_envs, 256), max(config.bc_games, 1))
    print(f"[BC-VEC] Collecting {config.bc_games} rule-bot self-play games "
          f"across {n_envs} vectorized envs on {device}...")

    env = VectorizedPitchEnv(n_envs, device, win_threshold=54, reward_mode="pitch_env")
    obs, masks = env.get_observations() if not env.done.all() else (env.reset_all(), None)
    if masks is None:
        masks = (obs[:, 95:119] > 0.5).to(torch.int8)

    obs_chunks: List[torch.Tensor] = []
    act_chunks: List[torch.Tensor] = []
    mask_chunks: List[torch.Tensor] = []
    games_done = 0

    while games_done < config.bc_games:
        actions = vectorized_rule_bot_actions(env, masks=masks)
        obs_chunks.append(obs.cpu())
        act_chunks.append(actions.cpu())
        mask_chunks.append((masks == 1).cpu())

        obs, _, dones = env.step(actions)
        if dones.any():
            games_done += int(dones.sum().item())
            env.reset_done()
            obs, masks = env.get_observations()
        else:
            masks = (obs[:, 95:119] > 0.5).to(torch.int8)

    obs_all = torch.cat(obs_chunks, dim=0)
    act_all = torch.cat(act_chunks, dim=0)
    mask_all = torch.cat(mask_chunks, dim=0)
    N_total = obs_all.shape[0]
    print(f"[BC-VEC] Collected {games_done} games ({N_total} samples) in {time.time() - t0:.1f}s. "
          f"Training {config.bc_epochs} epochs on {device}...")

    opt = torch.optim.Adam(agent.parameters(), lr=config.bc_lr)
    batch_size = max(config.bc_batch_size, 1024)
    obs_dev = obs_all.to(device)
    act_dev = act_all.to(device)
    mask_dev = mask_all.to(device)
    zero_h = torch.zeros(1, batch_size, config.lstm_hidden, device=device)
    zero_c = torch.zeros(1, batch_size, config.lstm_hidden, device=device)

    agent.train()
    acc = 0.0
    for epoch in range(config.bc_epochs):
        perm = torch.randperm(N_total, device=device)
        total_loss = 0.0
        total_correct = 0
        n_batches = 0
        for start in range(0, N_total, batch_size):
            idx = perm[start:start + batch_size]
            B = idx.numel()
            o = obs_dev[idx].unsqueeze(1)
            a = act_dev[idx]
            m = mask_dev[idx]
            h = zero_h[:, :B]
            c = zero_c[:, :B]

            logits, _, _, _ = agent(o, h, c)
            logits = logits[:, 0].masked_fill(~m, -1e8)
            loss = F.cross_entropy(logits, a)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()

            total_correct += int((logits.argmax(dim=-1) == a).sum().item())
            total_loss += loss.item()
            n_batches += 1

        acc = total_correct / max(N_total, 1)
        avg_loss = total_loss / max(n_batches, 1)
        print(f"  [BC-VEC epoch {epoch+1}/{config.bc_epochs}] loss={avg_loss:.4f} acc={acc:.3f}")

    print(f"[BC-VEC] Pretrain complete in {time.time() - t0:.1f}s. Final accuracy: {acc:.3f}")


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Stores T×N team-0 transitions for PPO update."""

    def __init__(
        self,
        T: int,
        N: int,
        input_dim: int,
        output_dim: int,
        lstm_hidden: int,
        device: torch.device = torch.device("cpu"),
    ):
        self.T = T
        self.N = N
        self.device = device
        self.obs       = torch.zeros(T, N, input_dim, device=device)
        self.actions   = torch.zeros(T, N, dtype=torch.int64, device=device)
        self.log_probs = torch.zeros(T, N, device=device)
        self.rewards   = torch.zeros(T, N, device=device)
        self.dones     = torch.zeros(T, N, dtype=torch.bool, device=device)
        self.values    = torch.zeros(T, N, device=device)
        self.masks     = torch.zeros(T, N, output_dim, device=device)
        # LSTM states at collection time (truncated BPTT initial states)
        self.h_starts  = torch.zeros(T, N, 1, lstm_hidden, device=device)
        self.c_starts  = torch.zeros(T, N, 1, lstm_hidden, device=device)

    def compute_gae(
        self,
        last_values,              # (N,) np.ndarray or torch.Tensor
        last_dones,               # (N,) bool np.ndarray or torch.Tensor
        gamma: float,
        lam: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns advantages (T,N) and returns (T,N) via GAE."""
        T, N = self.T, self.N
        dev = self.obs.device
        if torch.is_tensor(last_values):
            last_val_t = last_values.to(dev, dtype=torch.float32)
        else:
            last_val_t = torch.from_numpy(last_values).to(dev, dtype=torch.float32)
        if torch.is_tensor(last_dones):
            last_done_t = last_dones.to(dev, dtype=torch.float32)
        else:
            last_done_t = torch.from_numpy(last_dones.astype(np.float32)).to(dev)

        advantages = torch.zeros(T, N, device=dev)
        last_gae = torch.zeros(N, device=dev)

        for t in reversed(range(T)):
            if t == T - 1:
                next_non_terminal = 1.0 - last_done_t
                next_values = last_val_t
            else:
                next_non_terminal = 1.0 - self.dones[t].float()
                next_values = self.values[t + 1]

            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae = delta + gamma * lam * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values
        return advantages, returns


# ---------------------------------------------------------------------------
# Opponent Pool (for self-play)
# ---------------------------------------------------------------------------

class OpponentPool:
    """Maintains a pool of past agent checkpoints for league training."""

    def __init__(self, max_size: int = 20):
        self.checkpoints: List[str] = []
        self.max_size = max_size

    def add(self, path: str) -> None:
        self.checkpoints.append(path)
        if len(self.checkpoints) > self.max_size:
            self.checkpoints.pop(0)

    def sample(self) -> Optional[str]:
        if not self.checkpoints:
            return None
        return random.choice(self.checkpoints)

    def __len__(self) -> int:
        return len(self.checkpoints)


def load_opponent_net(
    path: str,
    config: PPOConfig,
    device: torch.device = torch.device("cpu"),
) -> PPOActorCritic:
    """Load a checkpoint into a fresh network on the given device (CPU by default)."""
    net = PPOActorCritic(
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        lstm_hidden=config.lstm_hidden,
        head_hidden=config.head_hidden,
        multi_head=config.multi_head,
        phase_index=config.phase_index,
        use_lstm=config.use_lstm,
    ).to(device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    ckpt["model_state"] = expand_ppo_input_dim(ckpt["model_state"], config.input_dim)
    # Handle single-head → multi-head upgrade
    saved_keys = set(ckpt["model_state"].keys())
    if "actor.0.weight" in saved_keys and config.multi_head:
        tmp = PPOActorCritic(
            input_dim=config.input_dim, output_dim=config.output_dim,
            lstm_hidden=config.lstm_hidden,
            head_hidden=ckpt["model_state"]["actor.0.weight"].shape[0],
            multi_head=False,
        )
        tmp.load_state_dict(ckpt["model_state"])
        upgraded = PPOActorCritic.from_single_head(tmp, config.phase_index)
        net.load_state_dict(upgraded.state_dict())
    else:
        net.load_state_dict(ckpt["model_state"])
    net.eval()
    return net


# ---------------------------------------------------------------------------
# Rollout Collector
# ---------------------------------------------------------------------------

class PitchRolloutCollector:
    """Manages N parallel PitchEnvWrapper instances and collects PPO rollouts."""

    def __init__(self, N: int, config: PPOConfig, device: torch.device):
        self.N = N
        self.config = config
        self.device = device
        self.envs: List[PitchEnvWrapper] = []
        self.obs: List[Optional[Dict]] = [None] * N
        # Per-env, per-SEAT LSTM hidden state (on CPU for storage)
        # Keys: seat index (0 or 2). Each seat gets independent hidden state,
        # matching production inference where each AI seat has its own state.
        self.h_seat: List[Dict[int, torch.Tensor]] = []
        self.c_seat: List[Dict[int, torch.Tensor]] = []
        # Per-env opponent LSTM hidden state (for neural opponents)
        self.opp_h: List[torch.Tensor] = []
        self.opp_c: List[torch.Tensor] = []

    def _zero_seat_hidden(self) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        """Create zero hidden states for both team-0 seats (0 and 2)."""
        H = self.config.lstm_hidden
        h = {0: torch.zeros(1, 1, H), 2: torch.zeros(1, 1, H)}
        c = {0: torch.zeros(1, 1, H), 2: torch.zeros(1, 1, H)}
        return h, c

    def _make_env(self, threshold: int) -> PitchEnvWrapper:
        return PitchEnvWrapper(PitchEnv(win_threshold=threshold), reward_scale=self.config.reward_scale)

    def reset_envs(self, threshold: int) -> None:
        self.envs = [self._make_env(threshold) for _ in range(self.N)]
        self.h_seat = []
        self.c_seat = []
        self.opp_h = []
        self.opp_c = []
        for i in range(self.N):
            self.obs[i], _ = self.envs[i].reset()
            h, c = self._zero_seat_hidden()
            self.h_seat.append(h)
            self.c_seat.append(c)
            self.opp_h.append(torch.zeros(1, 1, self.config.lstm_hidden))
            self.opp_c.append(torch.zeros(1, 1, self.config.lstm_hidden))

    def _reset_env_i(self, i: int, threshold: int) -> None:
        self.envs[i] = self._make_env(threshold)
        self.obs[i], _ = self.envs[i].reset()
        self.h_seat[i], self.c_seat[i] = self._zero_seat_hidden()
        self.opp_h[i] = torch.zeros(1, 1, self.config.lstm_hidden)
        self.opp_c[i] = torch.zeros(1, 1, self.config.lstm_hidden)

    def _advance_team1(self, i: int, accumulated_reward: np.ndarray,
                       threshold: int, noise: float,
                       opp_net: Optional[PPOActorCritic] = None) -> None:
        """Advance env i through all team-1 turns, accumulating (negated) rewards.
        If opp_net is provided, uses neural opponent; otherwise rule bot."""
        while self.obs[i]["current_player"] % 2 == 1:
            if opp_net is not None:
                # Neural opponent: greedy action with LSTM state
                obs_np = flatten_observation(self.obs[i])
                obs_t = torch.from_numpy(obs_np).float().unsqueeze(0).unsqueeze(0)
                mask_t = torch.from_numpy(
                    np.array(self.obs[i]["action_mask"], dtype=np.float32)
                ).bool()
                with torch.no_grad():
                    logits, _, h_new, c_new = opp_net(
                        obs_t, self.opp_h[i], self.opp_c[i])
                logits_1d = logits[0, 0].masked_fill(~mask_t, -1e8)
                action = logits_1d.argmax().item()
                self.opp_h[i] = h_new
                self.opp_c[i] = c_new
            elif noise > 0 and np.random.rand() < noise:
                mask = self.obs[i]["action_mask"]
                valid = np.where(mask)[0]
                action = int(np.random.choice(valid))
            else:
                action = rb.pick_action(self.envs[i].env)
            new_obs, reward, done, _, _ = self.envs[i].step(action, self.obs[i])
            accumulated_reward[i] -= reward
            if done:
                self._reset_env_i(i, threshold)
                accumulated_reward[i] = 0.0
            else:
                self.obs[i] = new_obs

    def collect(
        self,
        agent: PPOActorCritic,
        T: int,
        threshold: int,
        noise: float = 0.0,
        opp_net: Optional[PPOActorCritic] = None,
    ) -> Tuple["RolloutBuffer", np.ndarray, np.ndarray]:
        """
        Collect T team-0 steps per env.
        opp_net: if provided, used as team-1 opponent instead of rule bot.
        Returns (buffer, last_values (N,), last_dones (N,)).
        """
        cfg = self.config
        device = self.device

        buf = RolloutBuffer(T, self.N, cfg.input_dim, cfg.output_dim, cfg.lstm_hidden)
        step_count = np.zeros(self.N, dtype=np.int32)
        accumulated_reward = np.zeros(self.N, dtype=np.float32)

        agent.eval()

        while True:
            pending = [i for i in range(self.N) if step_count[i] < T]
            if not pending:
                break

            # Phase A: advance each pending env to the next team-0 turn
            for i in pending:
                self._advance_team1(i, accumulated_reward, threshold, noise, opp_net)

            # Phase B: batch inference for all pending envs at team-0 turn
            # (re-check pending; some envs may have been reset and need phase A again)
            ready = [i for i in pending
                     if self.obs[i] is not None and self.obs[i]["current_player"] % 2 == 0]
            if not ready:
                continue

            obs_np   = np.stack([flatten_observation(self.obs[i]) for i in ready])   # (B, 129)
            mask_np  = np.stack([self.obs[i]["action_mask"] for i in ready]).astype(np.float32)  # (B, 24)
            # Per-seat hidden states: look up the correct seat for each env
            seats    = [self.obs[i]["current_player"] for i in ready]
            h_batch  = torch.cat([self.h_seat[i][s] for i, s in zip(ready, seats)], dim=1).to(device)
            c_batch  = torch.cat([self.c_seat[i][s] for i, s in zip(ready, seats)], dim=1).to(device)

            obs_t   = torch.from_numpy(obs_np).float().unsqueeze(1).to(device)    # (B, 1, 129)
            mask_t  = torch.from_numpy(mask_np).bool().to(device)                 # (B, 24)

            with torch.no_grad():
                logits_raw, values_raw, h_out, c_out = agent(obs_t, h_batch, c_batch)

            logits_2d = logits_raw[:, 0, :]                              # (B, 24)
            logits_2d = logits_2d.masked_fill(~mask_t, -1e8)
            dist      = Categorical(logits=logits_2d)
            actions   = dist.sample()                                     # (B,)
            log_probs = dist.log_prob(actions)                            # (B,)
            values_1d = values_raw[:, 0]                                  # (B,)

            # Phase C: store and step
            for j, i in enumerate(ready):
                t = step_count[i]

                # Store LSTM state at this step (on CPU)
                h_i = h_batch[:, j:j+1, :].cpu()   # (1, 1, 128)
                c_i = c_batch[:, j:j+1, :].cpu()

                buf.obs[t, i]       = torch.from_numpy(obs_np[j]).float()
                buf.actions[t, i]   = actions[j]
                buf.log_probs[t, i] = log_probs[j]
                buf.values[t, i]    = values_1d[j]
                buf.masks[t, i]     = torch.from_numpy(mask_np[j])
                buf.h_starts[t, i]  = h_i[0]   # (1, 128)
                buf.c_starts[t, i]  = c_i[0]

                # Step env
                action    = actions[j].item()
                new_obs, reward, done, _, _ = self.envs[i].step(action, self.obs[i])

                # Reward = accumulated inter-step rewards + immediate team-0 reward
                buf.rewards[t, i]   = float(accumulated_reward[i]) + reward
                buf.dones[t, i] = bool(done)

                if done:
                    accumulated_reward[i] = 0.0
                    self._reset_env_i(i, threshold)
                    # h/c already reset in _reset_env_i
                else:
                    accumulated_reward[i] = 0.0  # start fresh for next step
                    self.obs[i] = new_obs
                    # Store back to the CORRECT seat's hidden state
                    seat = seats[j]
                    self.h_seat[i][seat] = h_out[:, j:j+1, :].detach().cpu()
                    self.c_seat[i][seat] = c_out[:, j:j+1, :].detach().cpu()

                step_count[i] += 1

        # Bootstrap values for GAE
        last_values = np.zeros(self.N, dtype=np.float32)
        last_dones  = np.zeros(self.N, dtype=bool)

        pending_for_val = []
        for i in range(self.N):
            if self.obs[i] is not None and self.obs[i]["current_player"] % 2 == 0:
                pending_for_val.append(i)
            else:
                last_dones[i] = True   # in opponent's turn or done — treat as terminal

        if pending_for_val:
            obs_np = np.stack([flatten_observation(self.obs[i]) for i in pending_for_val])
            val_seats = [self.obs[i]["current_player"] for i in pending_for_val]
            h_b = torch.cat([self.h_seat[i][s] for i, s in zip(pending_for_val, val_seats)], dim=1).to(device)
            c_b = torch.cat([self.c_seat[i][s] for i, s in zip(pending_for_val, val_seats)], dim=1).to(device)
            obs_t = torch.from_numpy(obs_np).float().unsqueeze(1).to(device)
            with torch.no_grad():
                _, vals, _, _ = agent(obs_t, h_b, c_b)
            for k, i in enumerate(pending_for_val):
                last_values[i] = vals[k, 0].item()

        return buf, last_values, last_dones


class VectorizedPitchRolloutCollector:
    """GPU-native rollout collector backed by VectorizedPitchEnv.

    Steps all N games simultaneously in pure tensor ops — zero per-env Python
    loops and zero GPU<->CPU transfers during rollout collection. Supports both
    vectorized rule-bot opponents (with optional noise) and GPU neural self-play
    / pool opponents, plus both feedforward and per-seat LSTM networks.
    """

    def __init__(self, N: int, config: PPOConfig, device: torch.device):
        self.N = N
        self.config = config
        self.device = device
        self.env: Optional[VectorizedPitchEnv] = None
        H = config.lstm_hidden
        self.h_seats = torch.zeros(N, 4, H, device=device)
        self.c_seats = torch.zeros(N, 4, H, device=device)
        # Train on both Team 0 (even envs) and Team 1 (odd envs) so models
        # master all 4 seats natively (no Team-1 performance drop in production).
        self.agent_team = (torch.arange(N, device=device) % 2).long()

    def reset_envs(self, threshold: int) -> None:
        self.env = VectorizedPitchEnv(
            self.N, self.device, win_threshold=threshold, reward_mode="pitch_env",
            endgame_reset_prob=self.config.endgame_reset_prob,
        )
        self.env.reset_all()
        self.h_seats.zero_()
        self.c_seats.zero_()
        # diverse_bidders: per-env team-1 bidding style, and whether team-1 card play
        # is neural (self-play/pool net, or the agent itself in rule-bot rollouts)
        self.bid_profiles = torch.randint(0, NUM_BID_PROFILES, (self.N,), dtype=torch.int8, device=self.device)
        self.neural_play = torch.rand(self.N, device=self.device) < 0.5

    def _resample_opponents(self, mask: torch.Tensor) -> None:
        n = self.N
        self.bid_profiles = torch.where(
            mask, torch.randint(0, NUM_BID_PROFILES, (n,), dtype=torch.int8, device=self.device), self.bid_profiles)
        self.neural_play = torch.where(mask, torch.rand(n, device=self.device) < 0.5, self.neural_play)

    def collect(
        self,
        agent: PPOActorCritic,
        T: int,
        threshold: int,
        noise: float = 0.0,
        opp_net: Optional[PPOActorCritic] = None,
        bid_net: Optional[nn.Module] = None,
    ) -> Tuple[RolloutBuffer, torch.Tensor, torch.Tensor]:
        """Collect T team-0 steps per env on `self.device`.

        When `bid_net` is given, frozen `bid_net` drives team-0 BIDDING/CHOOSESUIT
        (and neural team-1 BIDDING/CHOOSESUIT), so the buffer stores ONLY team-0
        PLAYING transitions and PPO co-trains card play + critic for `bid_net`'s auctions.
        """
        cfg = self.config
        device = self.device
        N = self.N

        if self.env is None or self.env.win_threshold != threshold:
            self.reset_envs(threshold)

        buf = RolloutBuffer(T, N, cfg.input_dim, cfg.output_dim, cfg.lstm_hidden, device=device)
        step_count = torch.zeros(N, dtype=torch.long, device=device)
        has_open_step = torch.zeros(N, dtype=torch.bool, device=device)
        pre_reward = torch.zeros(N, dtype=torch.float32, device=device)

        obs, masks = self.env.get_observations()
        agent.eval()
        if opp_net is not None:
            opp_net.eval()
        bid_width = bid_net.f[0].normalized_shape[0] if bid_net is not None else 0
        if bid_net is not None:
            bid_net.eval()

        reward_scale = cfg.reward_scale

        while True:
            cp = self.env.current_player.long()
            is_t0 = (cp % 2) == self.agent_team
            is_t1 = ~is_t0
            playing = self.env.phase == PHASE_PLAYING
            is_t0_train = is_t0 & (playing if bid_net is not None else torch.ones_like(is_t0))

            need_t0 = (step_count < T) & is_t0_train
            need_other = ((step_count < T) | has_open_step) & (~is_t0_train)
            need_t0_bid = need_other & is_t0
            need_t1 = need_other & is_t1
            active = need_t0 | need_other
            if not active.any():
                break

            actions = torch.zeros(N, dtype=torch.long, device=device)

            # Team-0 batched inference on device
            if need_t0.any():
                idx0 = torch.where(need_t0)[0]
                obs0 = obs[idx0].unsqueeze(1)            # (B0, 1, D)
                mask0 = masks[idx0] == 1                 # (B0, 24)
                s0 = cp[idx0]
                h0 = self.h_seats[idx0, s0].unsqueeze(0)  # (1, B0, H)
                c0 = self.c_seats[idx0, s0].unsqueeze(0)

                with torch.no_grad():
                    logits0, vals0, h0_out, c0_out = agent(obs0, h0, c0)

                logits0 = logits0[:, 0].masked_fill(~mask0, -1e8)
                dist0 = Categorical(logits=logits0)
                act0 = dist0.sample()
                lp0 = dist0.log_prob(act0)
                val0 = vals0[:, 0]

                t0 = step_count[idx0]
                buf.obs[t0, idx0] = obs[idx0]
                buf.actions[t0, idx0] = act0
                buf.log_probs[t0, idx0] = lp0
                buf.values[t0, idx0] = val0
                buf.masks[t0, idx0] = masks[idx0].float()
                if cfg.use_lstm:
                    buf.h_starts[t0, idx0, 0] = h0[0]
                    buf.c_starts[t0, idx0, 0] = c0[0]
                    self.h_seats[idx0, s0] = h0_out[0]
                    self.c_seats[idx0, s0] = c0_out[0]

                # Attach any pre-first-step reward accumulated during opening non-train turns
                buf.rewards[t0, idx0] += pre_reward[idx0]
                pre_reward[idx0] = 0.0

                actions[idx0] = act0
                step_count[idx0] += 1
                has_open_step[idx0] = True

            # Frozen BidNet actions for team-0 BIDDING/CHOOSESUIT (plus neural team-1 auctions)
            use_bid_net = need_t0_bid.clone()

            # Team-1 batched opponent on device (neural self-play/pool or GPU rule bot).
            # diverse_bidders: BIDDING/CHOOSESUIT from the env's bidding profile (rule-bot
            # suit choice); card play neural on neural_play envs, else rule bot / opp_net.
            if need_t1.any():
                if cfg.diverse_bidders:
                    if opp_net is not None:
                        use_div = need_t1 & ~playing & self.neural_play
                        use_net = need_t1 & ~use_div
                    else:
                        use_div = need_t1 & ~playing
                        use_net = need_t1 & playing & self.neural_play
                else:
                    use_div = torch.zeros_like(need_t1)
                    use_net = need_t1 if opp_net is not None else torch.zeros_like(need_t1)
                if bid_net is not None:
                    t1_bid_neural = use_net & ~playing
                    use_bid_net = use_bid_net | t1_bid_neural
                    use_net = use_net & playing
                use_rb = need_t1 & ~use_net & ~use_div & ~(use_bid_net & is_t1)
                net1 = opp_net if opp_net is not None else agent

                if use_net.any():
                    idx1 = torch.where(use_net)[0]
                    obs1 = obs[idx1].unsqueeze(1)
                    mask1 = masks[idx1] == 1
                    s1 = cp[idx1]
                    h1 = self.h_seats[idx1, s1].unsqueeze(0)
                    c1 = self.c_seats[idx1, s1].unsqueeze(0)
                    with torch.no_grad():
                        logits1, _, h1_out, c1_out = net1(obs1, h1, c1)
                    act1 = logits1[:, 0].masked_fill(~mask1, -1e8).argmax(dim=-1)
                    actions[idx1] = act1
                    if cfg.use_lstm:
                        self.h_seats[idx1, s1] = h1_out[0]
                        self.c_seats[idx1, s1] = c1_out[0]
                if use_rb.any():
                    rb_act = vectorized_rule_bot_actions(self.env, masks=masks, noise=noise)
                    actions = torch.where(use_rb, rb_act, actions)
                if use_div.any():
                    div_act = vectorized_diverse_bot_actions(self.env, self.bid_profiles, masks=masks)
                    actions = torch.where(use_div, div_act, actions)

            if bid_net is not None and use_bid_net.any():
                idx_b = torch.where(use_bid_net)[0]
                obs_b = obs[idx_b, :bid_width]
                is_odd_b = (cp[idx_b] % 2) == 1
                if is_odd_b.any():
                    obs_b = torch.where(is_odd_b.unsqueeze(1), rotate_obs_team1_to_team0(obs_b), obs_b)
                with torch.no_grad():
                    b_logits = bid_net(obs_b)
                actions[idx_b] = b_logits.masked_fill(~(masks[idx_b] == 1), -1e9).argmax(dim=-1)

            obs, rewards_2, dones = self.env.step(actions, active_mask=active)
            r0 = rewards_2[self.env._game_idx, self.agent_team] * reward_scale

            # Attribute reward to team-0's open step (or pre_reward if before first team-0 turn)
            open_active = active & has_open_step
            if open_active.any():
                idx_oa = torch.where(open_active)[0]
                buf.rewards[step_count[idx_oa] - 1, idx_oa] += r0[idx_oa]
            pre_active = active & ~has_open_step
            if pre_active.any():
                pre_reward = torch.where(pre_active, pre_reward + r0, pre_reward)

            stepped_done = active & dones
            if stepped_done.any():
                done_open = stepped_done & has_open_step
                if done_open.any():
                    idx_do = torch.where(done_open)[0]
                    buf.dones[step_count[idx_do] - 1, idx_do] = True
                has_open_step[stepped_done] = False
                pre_reward[stepped_done] = 0.0
                if cfg.use_lstm:
                    self.h_seats[stepped_done] = 0
                    self.c_seats[stepped_done] = 0
                self._resample_opponents(stepped_done)
                self.env.reset_done()
                obs, masks = self.env.get_observations()
            else:
                masks = (obs[:, 95:119] > 0.5).to(torch.int8)

        # Bootstrap values for non-terminal final states (all sitting at team-0 turn)
        last_dones = ~has_open_step
        last_values = torch.zeros(N, device=device)
        if has_open_step.any():
            idx_v = torch.where(has_open_step)[0]
            s_v = self.env.current_player[idx_v].long()
            with torch.no_grad():
                _, vals_v, _, _ = agent(
                    obs[idx_v].unsqueeze(1),
                    self.h_seats[idx_v, s_v].unsqueeze(0),
                    self.c_seats[idx_v, s_v].unsqueeze(0),
                )
            last_values[idx_v] = vals_v[:, 0]

        return buf, last_values, last_dones


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

class PPOTrainer:
    def __init__(
        self,
        network: PPOActorCritic,
        lr: float,
        clip_eps: float,
        value_coef: float,
        entropy_coef: float,
        max_grad_norm: float,
        device: torch.device,
    ):
        self.net          = network
        self.opt          = torch.optim.Adam(network.parameters(), lr=lr)
        self.clip_eps     = clip_eps
        self.value_coef   = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device        = device

    def update(
        self,
        buf: RolloutBuffer,
        advantages: torch.Tensor,   # (T, N)
        returns: torch.Tensor,      # (T, N)
        ppo_epochs: int,
        mini_batch_size: int,
        bptt_chunk: int = 16,
    ) -> Dict[str, float]:
        """
        Chunked BPTT update for PPO+LSTM.

        Splits T steps into non-overlapping chunks of `bptt_chunk` steps.
        Each chunk uses the stored h_starts at its first step as the LSTM
        initial state, giving proper multi-step BPTT within chunks while
        respecting game boundaries (h_starts reset at game ends during collection).

        If bptt_chunk <= 1, falls back to single-step (no BPTT).
        """
        T, N = buf.T, buf.N
        L = max(1, min(bptt_chunk, T))  # chunk length, capped to T
        if T % L != 0:
            L = T  # fall back to single chunk if not evenly divisible
        n_chunks = T // L

        # Pre-reshape data into (n_chunks, L, N, ...) for vectorized chunk gathering
        D = buf.obs.shape[-1]  # input_dim
        A = buf.masks.shape[-1]  # output_dim
        H = buf.h_starts.shape[-1]  # lstm_hidden

        obs_chunked      = buf.obs.view(n_chunks, L, N, D).to(self.device)
        act_chunked      = buf.actions.view(n_chunks, L, N).to(self.device)
        old_lp_chunked   = buf.log_probs.view(n_chunks, L, N).to(self.device)
        adv_chunked      = advantages.view(n_chunks, L, N).to(self.device)
        ret_chunked      = returns.view(n_chunks, L, N).to(self.device)
        old_vals_chunked = buf.values.view(n_chunks, L, N).to(self.device)
        mask_chunked     = buf.masks.view(n_chunks, L, N, A).bool().to(self.device)
        # LSTM initial states: use state at first step of each chunk
        h_chunked        = buf.h_starts.view(n_chunks, L, N, 1, H)[:, 0].to(self.device)  # (n_chunks, N, 1, H)
        c_chunked        = buf.c_starts.view(n_chunks, L, N, 1, H)[:, 0].to(self.device)

        # Normalise advantages globally
        adv_chunked = (adv_chunked - adv_chunked.mean()) / (adv_chunked.std() + 1e-8)

        total_chunks = N * n_chunks

        total_loss = torch.zeros((), device=self.device)
        total_pg   = torch.zeros((), device=self.device)
        total_val  = torch.zeros((), device=self.device)
        total_ent  = torch.zeros((), device=self.device)
        n_updates = 0

        # Save cloned weight backup for NaN recovery
        self._weight_backup = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        use_lstm = getattr(self.net, "use_lstm", True)
        self.net.train()

        if not use_lstm:
            # Fast feedforward path: flat (T*N, ...) batches with zero per-minibatch CUDA syncs
            TN = T * N
            obs_f    = obs_chunked.reshape(TN, D)
            act_f    = act_chunked.reshape(TN)
            old_lp_f = old_lp_chunked.reshape(TN)
            adv_f    = adv_chunked.reshape(TN)
            ret_f    = ret_chunked.reshape(TN)
            old_v_f  = old_vals_chunked.reshape(TN)
            mask_f   = mask_chunked.reshape(TN, A)
            zero_h   = torch.zeros(1, mini_batch_size, H, device=self.device)
            zero_c   = torch.zeros(1, mini_batch_size, H, device=self.device)

            for _ in range(ppo_epochs):
                perm = torch.randperm(TN, device=self.device)
                for mb_start in range(0, TN, mini_batch_size):
                    mb = perm[mb_start:mb_start + mini_batch_size]
                    B = mb.numel()
                    if B == 0:
                        continue
                    logits_raw, vals_raw, _, _ = self.net(
                        obs_f[mb].unsqueeze(1), zero_h[:, :B], zero_c[:, :B]
                    )
                    logits_masked = logits_raw[:, 0].clamp(-20, 20).masked_fill(~mask_f[mb], -1e8)
                    vals_flat = vals_raw[:, 0]

                    dist    = Categorical(logits=logits_masked)
                    new_lp  = dist.log_prob(act_f[mb])
                    entropy = dist.entropy()

                    ratio    = torch.exp(new_lp - old_lp_f[mb])
                    adv_mb   = adv_f[mb]
                    pg_loss  = torch.max(
                        -adv_mb * ratio,
                        -adv_mb * torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps),
                    ).mean()

                    ret_mb = ret_f[mb]
                    old_v  = old_v_f[mb]
                    vals_clipped = old_v + torch.clamp(vals_flat - old_v, -self.clip_eps, self.clip_eps)
                    val_loss = torch.max(F.mse_loss(vals_flat, ret_mb), F.mse_loss(vals_clipped, ret_mb))
                    ent_loss = entropy.mean()

                    loss = pg_loss + self.value_coef * val_loss - self.entropy_coef * ent_loss

                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                    self.opt.step()

                    total_loss += loss.detach()
                    total_pg   += pg_loss.detach()
                    total_val  += val_loss.detach()
                    total_ent  += ent_loss.detach()
                    n_updates  += 1

                if not torch.isfinite(total_loss) or any(torch.isnan(p).any() for p in self.net.parameters()):
                    print("  [WARN] Non-finite loss/weights detected, restoring backup")
                    self.net.load_state_dict(self._weight_backup)
                    total_loss.zero_(); total_pg.zero_(); total_val.zero_(); total_ent.zero_()
                    n_updates = 0
                    break
        else:
            chunks_per_mb = max(1, mini_batch_size // L)
            for _ in range(ppo_epochs):
                chunk_perm = torch.randperm(total_chunks, device=self.device)
                for mb_start in range(0, total_chunks, chunks_per_mb):
                    mb_idx = chunk_perm[mb_start:mb_start + chunks_per_mb]
                    B = mb_idx.numel()
                    if B == 0:
                        continue

                    chunk_ids = mb_idx // N
                    env_ids   = mb_idx % N

                    obs_mb    = obs_chunked[chunk_ids, :, env_ids]
                    act_mb    = act_chunked[chunk_ids, :, env_ids]
                    old_lp_mb = old_lp_chunked[chunk_ids, :, env_ids]
                    adv_mb    = adv_chunked[chunk_ids, :, env_ids]
                    ret_mb    = ret_chunked[chunk_ids, :, env_ids]
                    old_v_mb  = old_vals_chunked[chunk_ids, :, env_ids]
                    mask_mb   = mask_chunked[chunk_ids, :, env_ids]

                    h_mb = h_chunked[chunk_ids, env_ids].permute(1, 0, 2)
                    c_mb = c_chunked[chunk_ids, env_ids].permute(1, 0, 2)

                    logits_raw, vals_raw, _, _ = self.net(obs_mb, h_mb, c_mb)
                    logits_masked = logits_raw.clamp(-20, 20).masked_fill(~mask_mb, -1e8)

                    BL = B * L
                    logits_flat = logits_masked.reshape(BL, -1)
                    vals_flat   = vals_raw.reshape(BL)
                    act_flat    = act_mb.reshape(BL)
                    old_lp_flat = old_lp_mb.reshape(BL)
                    adv_flat    = adv_mb.reshape(BL)
                    ret_flat    = ret_mb.reshape(BL)
                    old_v_flat  = old_v_mb.reshape(BL)

                    dist    = Categorical(logits=logits_flat)
                    new_lp  = dist.log_prob(act_flat)
                    entropy = dist.entropy()

                    ratio    = torch.exp(new_lp - old_lp_flat)
                    pg_loss  = torch.max(
                        -adv_flat * ratio,
                        -adv_flat * torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps),
                    ).mean()

                    vals_clipped = old_v_flat + torch.clamp(vals_flat - old_v_flat, -self.clip_eps, self.clip_eps)
                    val_loss = torch.max(F.mse_loss(vals_flat, ret_flat), F.mse_loss(vals_clipped, ret_flat))
                    ent_loss = entropy.mean()

                    loss = pg_loss + self.value_coef * val_loss - self.entropy_coef * ent_loss

                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                    self.opt.step()

                    total_loss += loss.detach()
                    total_pg   += pg_loss.detach()
                    total_val  += val_loss.detach()
                    total_ent  += ent_loss.detach()
                    n_updates  += 1

                if not torch.isfinite(total_loss) or any(torch.isnan(p).any() for p in self.net.parameters()):
                    print("  [WARN] Non-finite loss/weights detected, restoring backup")
                    self.net.load_state_dict(self._weight_backup)
                    total_loss.zero_(); total_pg.zero_(); total_val.zero_(); total_ent.zero_()
                    n_updates = 0
                    break

        n = max(n_updates, 1)
        return {
            "loss":     float((total_loss / n).item()),
            "pg_loss":  float((total_pg   / n).item()),
            "val_loss": float((total_val  / n).item()),
            "entropy":  float((total_ent  / n).item()),
        }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_ppo_vs_rulebot(
    agent: PPOActorCritic,
    config: PPOConfig,
    num_games: int,
    threshold: int,
    device: torch.device,
    noise: float = 0.0,
) -> Dict[str, float]:
    """
    Serial evaluation: agent (team-0) vs rule bot (team-1).
    Uses greedy actions (argmax, not sampling) with LSTM state threaded through.
    noise: fraction of rule bot moves replaced with random (0=deterministic).
    Returns {"win_rate": float, "avg_margin": float}.
    """
    agent.eval()
    wins   = 0
    margin = 0.0

    for _ in range(num_games):
        env = PitchEnvWrapper(PitchEnv(win_threshold=threshold), reward_scale=config.reward_scale)
        obs, _ = env.reset()
        # Per-seat hidden states (matching production inference)
        h_seats = {0: _zero_hidden(device, config.lstm_hidden),
                   2: _zero_hidden(device, config.lstm_hidden)}
        done = False

        while not done:
            cp = obs["current_player"]
            if cp % 2 == 0:
                # Team-0: greedy LSTM action with per-seat hidden state
                h, c = h_seats[cp]
                obs_np = flatten_observation(obs)
                obs_t  = torch.from_numpy(obs_np).float().unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits, _, h_new, c_new = agent(obs_t, h, c)
                h_seats[cp] = (h_new, c_new)
                logits_1d = logits[0, 0]
                mask = torch.from_numpy(np.array(obs["action_mask"], dtype=np.float32)).bool().to(device)
                logits_1d = logits_1d.masked_fill(~mask, -1e8)
                action = logits_1d.argmax().item()
            else:
                # Team-1: rule bot (with optional noise)
                if noise > 0 and np.random.rand() < noise:
                    valid = np.where(obs["action_mask"])[0]
                    action = int(np.random.choice(valid))
                else:
                    action = rb.pick_action(env.env)

            obs, _, done, _, _ = env.step(action, obs)

        scores = env.env.scores
        wins   += 1 if env.env._team_won(0) else 0
        margin += scores[0] - scores[1]

    return {
        "win_rate":   wins / num_games,
        "avg_margin": margin / num_games,
    }


def _load_frozen_bid_net(path: str, device: torch.device) -> nn.Module:
    """Load a frozen BidNet (.onnx or .pt) at its native width for co-training."""
    from distill_bids import BidNet, onnx_state_dict
    if path.endswith(".onnx"):
        sd = onnx_state_dict(path)
    else:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        sd = raw.get("model_state", raw)
    net = BidNet(sd["f.0.weight"].shape[0])
    net.load_state_dict(sd)
    return net.to(device).eval()


def evaluate_ppo_vs_rulebot_vectorized(
    agent: PPOActorCritic,
    config: PPOConfig,
    num_games: int,
    threshold: int,
    device: torch.device,
    noise: float = 0.0,
    bid_net: Optional[nn.Module] = None,
) -> Dict[str, float]:
    """GPU-vectorized evaluation: `num_games` full games played in parallel on `device`.

    Team-0 uses greedy `agent` (and `bid_net` for BIDDING/CHOOSESUIT if provided);
    Team-1 uses `vectorized_rule_bot_actions` (exact parity with `rule_bot.py`).
    """
    agent.eval()
    bid_width = bid_net.f[0].normalized_shape[0] if bid_net is not None else 0
    if bid_net is not None:
        bid_net.eval()
    env = VectorizedPitchEnv(num_games, device, win_threshold=threshold, reward_mode="pitch_env")
    obs = env.reset_all()
    masks = (obs[:, 95:119] > 0.5).to(torch.int8)

    H = config.lstm_hidden
    h_seats = torch.zeros(num_games, 4, H, device=device)
    c_seats = torch.zeros(num_games, 4, H, device=device)

    finished = torch.zeros(num_games, dtype=torch.bool, device=device)
    wins = torch.zeros(num_games, dtype=torch.bool, device=device)
    margins = torch.zeros(num_games, dtype=torch.float32, device=device)
    agent_team = (torch.arange(num_games, device=device) % 2).long()

    while not finished.all():
        active = ~finished
        cp = env.current_player.long()
        need_t0 = active & ((cp % 2) == agent_team)
        need_t1 = active & ~need_t0

        actions = torch.zeros(num_games, dtype=torch.long, device=device)

        if need_t0.any():
            if bid_net is not None:
                t0_bid = need_t0 & (env.phase != PHASE_PLAYING)
                t0_play = need_t0 & (env.phase == PHASE_PLAYING)
                if t0_bid.any():
                    idx_b = torch.where(t0_bid)[0]
                    obs_b = obs[idx_b, :bid_width]
                    is_odd_b = (cp[idx_b] % 2) == 1
                    if is_odd_b.any():
                        obs_b = torch.where(is_odd_b.unsqueeze(1), rotate_obs_team1_to_team0(obs_b), obs_b)
                    with torch.no_grad():
                        bl = bid_net(obs_b)
                    actions[idx_b] = bl.masked_fill(~(masks[idx_b] == 1), -1e9).argmax(dim=-1)
            else:
                t0_play = need_t0

            if t0_play.any():
                idx0 = torch.where(t0_play)[0]
                s0 = cp[idx0]
                with torch.no_grad():
                    logits0, _, h0_out, c0_out = agent(
                        obs[idx0].unsqueeze(1),
                        h_seats[idx0, s0].unsqueeze(0),
                        c_seats[idx0, s0].unsqueeze(0),
                    )
                mask0 = masks[idx0] == 1
                actions[idx0] = logits0[:, 0].masked_fill(~mask0, -1e8).argmax(dim=-1)
                if config.use_lstm:
                    h_seats[idx0, s0] = h0_out[0]
                    c_seats[idx0, s0] = c0_out[0]

        if need_t1.any():
            rb_act = vectorized_rule_bot_actions(env, masks=masks, noise=noise)
            actions = torch.where(need_t1, rb_act, actions)

        obs, _, dones = env.step(actions, active_mask=active)
        newly_done = active & dones
        if newly_done.any():
            at = agent_team[newly_done]
            wins[newly_done] = torch.where(at == 0, env.team_won(0)[newly_done], env.team_won(1)[newly_done])
            s = env.scores[newly_done].float()
            margins[newly_done] = torch.where(at == 0, s[:, 0] - s[:, 1], s[:, 1] - s[:, 0])
            finished[newly_done] = True
        masks = (obs[:, 95:119] > 0.5).to(torch.int8)

    return {
        "win_rate": float(wins.float().mean().item()),
        "avg_margin": float(margins.mean().item()),
    }


# ---------------------------------------------------------------------------
# ONNX Export
# ---------------------------------------------------------------------------

def export_ppo_onnx(
    model: PPOActorCritic,
    path: str,
    device: torch.device,
    opset: int = 17,
) -> None:
    import inspect
    model.eval()
    dummy_obs = torch.zeros(1, 1, model.norm.normalized_shape[0], device=device)
    dummy_h   = torch.zeros(1, 1, model.lstm_hidden, device=device)
    dummy_c   = torch.zeros(1, 1, model.lstm_hidden, device=device)

    export_kwargs = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # PyTorch 2.6+ defaults to dynamo=True (opset 18 native LayerNormalization,
        # which fails to downgrade to opset 13 and breaks onnxruntime-node numerics).
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        (dummy_obs, dummy_h, dummy_c),
        path,
        input_names=["state", "h_in", "c_in"],
        output_names=["logits", "value", "h_out", "c_out"],
        dynamic_axes={
            "state":  {0: "batch"},
            "h_in":   {1: "batch"},
            "c_in":   {1: "batch"},
            "logits": {0: "batch"},
            "value":  {0: "batch"},
            "h_out":  {1: "batch"},
            "c_out":  {1: "batch"},
        },
        opset_version=opset,
        **export_kwargs,
    )
    print(f"Exported ONNX model to {path}")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str,
    agent: PPOActorCritic,
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    best_win_rate: float,
    curriculum_idx: int,
    config: PPOConfig,
    reward_normalizer: Optional["RunningMeanStd"] = None,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = {
        "total_steps":    total_steps,
        "best_win_rate":  best_win_rate,
        "curriculum_idx": curriculum_idx,
        "model_state":    agent.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config":         vars(config),
        "rng_numpy":      np.random.get_state(),
        "rng_torch":      torch.random.get_rng_state(),
    }
    if reward_normalizer is not None:
        data["reward_normalizer"] = reward_normalizer.state_dict()
    torch.save(data, path)
    print(f"  Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    agent: PPOActorCritic,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    reward_normalizer: Optional["RunningMeanStd"] = None,
) -> Tuple[int, float, int]:
    """Returns (total_steps, best_win_rate, curriculum_idx)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # Narrower-observation checkpoint (e.g. 141-dim) -> zero-pad inputs, fresh optimizer
    agent_dim = agent.norm.normalized_shape[0]
    upgraded = ckpt["model_state"]["norm.weight"].shape[0] < agent_dim
    if upgraded:
        ckpt["model_state"] = expand_ppo_input_dim(ckpt["model_state"], agent_dim)
        print(f"  Expanded checkpoint inputs to {agent_dim} dims (fresh optimizer)")
    # Handle loading single-head checkpoint into multi-head model
    saved_keys = set(ckpt["model_state"].keys())
    model_keys = set(agent.state_dict().keys())
    if "actor.0.weight" in saved_keys and "bid_head.0.weight" in model_keys:
        # Single-head checkpoint → multi-head model: use from_single_head
        tmp = PPOActorCritic(
            input_dim=agent.norm.normalized_shape[0],
            output_dim=agent.output_dim,
            lstm_hidden=agent.lstm_hidden,
            head_hidden=ckpt["model_state"]["actor.0.weight"].shape[0],
            multi_head=False,
        )
        tmp.load_state_dict(ckpt["model_state"])
        new_model = PPOActorCritic.from_single_head(tmp, agent.phase_index)
        agent.load_state_dict(new_model.state_dict())
        upgraded = True
        print("  Upgraded single-head checkpoint to multi-head model (fresh optimizer)")
    else:
        agent.load_state_dict(ckpt["model_state"])
    if not upgraded:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    np.random.set_state(ckpt["rng_numpy"])
    if "rng_torch" in ckpt:
        rng = ckpt["rng_torch"]
        if not isinstance(rng, torch.ByteTensor):
            rng = rng.cpu().byte() if hasattr(rng, 'cpu') else torch.ByteTensor(rng)
        torch.random.set_rng_state(rng)
    if reward_normalizer is not None and "reward_normalizer" in ckpt:
        reward_normalizer.load_state_dict(ckpt["reward_normalizer"])
    print(f"  Resumed from checkpoint: {path}")
    if upgraded:
        # Fresh fine-tuning phase: reset steps, keep best_win_rate for reference
        return 0, ckpt["best_win_rate"], ckpt["curriculum_idx"]
    return ckpt["total_steps"], ckpt["best_win_rate"], ckpt["curriculum_idx"]


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def train_ppo(config: PPOConfig) -> None:
    # Seed
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    device = _resolve_device(config.device)
    print(f"Device: {device}")

    # Network + trainer
    agent = PPOActorCritic(
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        lstm_hidden=config.lstm_hidden,
        head_hidden=config.head_hidden,
        multi_head=config.multi_head,
        phase_index=config.phase_index,
        use_lstm=config.use_lstm,
    ).to(device)

    trainer = PPOTrainer(
        network=agent,
        lr=config.lr,
        clip_eps=config.clip_eps,
        value_coef=config.value_coef,
        entropy_coef=config.entropy_coef,
        max_grad_norm=config.max_grad_norm,
        device=device,
    )

    reward_normalizer = RunningMeanStd()

    total_steps   = 0
    best_win_rate = 0.0
    curriculum_idx = 0
    threshold, noise, advance_wr = config.curriculum[curriculum_idx]

    # Resume
    if config.resume:
        total_steps, best_win_rate, curriculum_idx = load_checkpoint(
            config.resume, agent, trainer.opt, device, reward_normalizer
        )
        threshold, noise, advance_wr = config.curriculum[curriculum_idx]
        print(f"  Resumed at step {total_steps}, curriculum stage {curriculum_idx} "
              f"(threshold={threshold}, noise={noise})")

    # Behavioral cloning pretrain (skip if resuming or disabled)
    if not config.resume and not config.skip_bc:
        if config.vectorized:
            pretrain_behavioral_cloning_vectorized(agent, config, device)
        else:
            pretrain_behavioral_cloning(agent, config, device)

    # Collector + Evaluator
    bid_net = None
    if config.bid_model:
        assert config.vectorized, "--bid_model co-training requires --vectorized true"
        bid_net = _load_frozen_bid_net(config.bid_model, device)
        print(f"  Loaded frozen BidNet for play co-training: {config.bid_model}")

    if config.vectorized:
        collector = VectorizedPitchRolloutCollector(config.num_envs, config, device)
        eval_fn = lambda a, c, g, t, d, n=0.0: evaluate_ppo_vs_rulebot_vectorized(
            a, c, g, t, d, n, bid_net=bid_net
        )
    else:
        collector = PitchRolloutCollector(config.num_envs, config, device)
        eval_fn = evaluate_ppo_vs_rulebot
    collector.reset_envs(threshold)

    # ---------------------------------------------------------------
    # Value function warmup: train critic only, freeze actor
    # Without this, GAE advantages are random noise (untrained critic)
    # which degrades the good BC-pretrained actor policy.
    # ---------------------------------------------------------------
    if not config.resume and config.value_warmup_rollouts > 0:
        print(f"[VALUE WARMUP] Training critic for {config.value_warmup_rollouts} rollouts "
              f"(only critic trainable)...")
        # Freeze everything EXCEPT the critic head
        # (shared layers like LayerNorm, proj, LSTM must stay frozen to preserve BC features)
        frozen_params = []
        for name, p in agent.named_parameters():
            if not name.startswith("critic."):
                p.requires_grad = False
                frozen_params.append(p)

        value_opt = torch.optim.Adam(
            [p for p in agent.parameters() if p.requires_grad],
            lr=config.lr * 10,  # faster LR for value warmup
        )
        for warmup_i in range(config.value_warmup_rollouts):
            buf, last_vals, last_dones = collector.collect(
                agent, config.rollout_steps, threshold, noise, bid_net=bid_net
            )
            if config.normalize_rewards:
                reward_normalizer.update(buf.rewards)
                buf.rewards = reward_normalizer.normalize(buf.rewards)
            advantages, returns = buf.compute_gae(
                last_vals, last_dones, config.gamma, config.gae_lambda
            )
            # Train only the value function
            T, N = buf.T, buf.N
            B = T * N
            obs_flat = buf.obs.view(B, -1).to(device)
            ret_flat = returns.view(B).to(device)
            h_flat = buf.h_starts.view(B, 1, -1).to(device)
            c_flat = buf.c_starts.view(B, 1, -1).to(device)

            agent.train()
            for _ in range(config.ppo_epochs):
                idx = torch.randperm(B, device=device)
                for start in range(0, B, config.mini_batch_size):
                    mb = idx[start:start + config.mini_batch_size]
                    if mb.numel() == 0:
                        continue
                    obs_mb = obs_flat[mb].unsqueeze(1)
                    h_mb = h_flat[mb].permute(1, 0, 2)
                    c_mb = c_flat[mb].permute(1, 0, 2)
                    _, vals_mb, _, _ = agent(obs_mb, h_mb, c_mb)
                    val_loss = F.mse_loss(vals_mb[:, 0], ret_flat[mb])
                    value_opt.zero_grad()
                    val_loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)
                    value_opt.step()

            mean_ret = returns.mean().item()
            print(f"  [VALUE WARMUP {warmup_i+1}/{config.value_warmup_rollouts}] "
                  f"val_loss={val_loss.item():.4f} mean_return={mean_ret:.4f}")

        # Unfreeze all parameters
        for p in frozen_params:
            p.requires_grad = True
        print("[VALUE WARMUP] Done. All parameters unfrozen, starting PPO.")

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # TensorBoard (optional)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=os.path.join(config.checkpoint_dir, "tb"))
    except Exception:
        writer = None

    last_log_step   = total_steps
    last_eval_step  = total_steps
    last_ckpt_step  = total_steps

    # Initial eval to establish baseline after BC + value warmup
    if not config.resume:
        init_eval = eval_fn(agent, config, config.eval_games, 54, device)
        print(f"[BASELINE] WR={init_eval['win_rate']:.3f} | margin={init_eval['avg_margin']:.2f}")
        if writer:
            writer.add_scalar("eval/win_rate", init_eval["win_rate"], 0)
            writer.add_scalar("eval/avg_margin", init_eval["avg_margin"], 0)
        best_win_rate = init_eval["win_rate"]

    # Self-play setup
    opp_pool = OpponentPool(config.pool_size) if config.self_play else None
    opp_net_cache: Optional[PPOActorCritic] = None  # reuse between rollouts
    opp_net_path: Optional[str] = None
    opp_device = device if config.vectorized else torch.device("cpu")
    if config.self_play and config.resume and opp_pool is not None:
        opp_pool.add(config.resume)
        opp_net_path = config.resume
    last_pool_step = total_steps

    print(f"Starting PPO training | threshold={threshold} | noise={noise} | target_wr={advance_wr}"
          + (" | vectorized=True" if config.vectorized else "")
          + (f" | self_play=True" if config.self_play else ""))
    t_start = time.time()

    while total_steps < config.total_agent_steps:
        # -------------------------------------------------------------------
        # 1. Select opponent + collect rollout
        # -------------------------------------------------------------------
        rollout_opp_net = None
        opp_label = "rulebot"
        if config.self_play and opp_pool is not None:
            roll = random.random()
            if roll < config.self_play_ratio and opp_net_path:
                # Self-play: use latest checkpoint (cached)
                if opp_net_cache is None:
                    opp_net_cache = load_opponent_net(opp_net_path, config, device=opp_device)
                rollout_opp_net = opp_net_cache
                opp_label = "self"
            elif roll < config.self_play_ratio + config.pool_ratio:
                # Pool opponent
                pool_path = opp_pool.sample()
                if pool_path:
                    rollout_opp_net = load_opponent_net(pool_path, config, device=opp_device)
                    opp_label = "pool"
            # else: rule bot (rollout_opp_net stays None)

        if config.vectorized:
            buf, last_values, last_dones = collector.collect(
                agent, config.rollout_steps, threshold, noise, rollout_opp_net, bid_net=bid_net
            )
        else:
            buf, last_values, last_dones = collector.collect(
                agent, config.rollout_steps, threshold, noise, rollout_opp_net
            )
        steps_this_rollout = config.rollout_steps * config.num_envs
        total_steps += steps_this_rollout

        # -------------------------------------------------------------------
        # 2. Normalize rewards + Compute GAE
        # -------------------------------------------------------------------
        if config.normalize_rewards:
            reward_normalizer.update(buf.rewards)
            buf.rewards = reward_normalizer.normalize(buf.rewards)
        advantages, returns = buf.compute_gae(last_values, last_dones, config.gamma, config.gae_lambda)

        # -------------------------------------------------------------------
        # 2b. Entropy + LR schedules
        # -------------------------------------------------------------------
        progress = total_steps / config.total_agent_steps
        trainer.entropy_coef = _cosine_schedule(
            config.entropy_coef, config.entropy_coef_end, progress)
        new_lr = _cosine_schedule(config.lr, config.lr_end, progress)
        for pg in trainer.opt.param_groups:
            pg['lr'] = new_lr

        # -------------------------------------------------------------------
        # 3. PPO update
        # -------------------------------------------------------------------
        stats = trainer.update(buf, advantages, returns, config.ppo_epochs,
                               config.mini_batch_size, config.bptt_chunk)

        # -------------------------------------------------------------------
        # 4. Logging
        # -------------------------------------------------------------------
        if total_steps - last_log_step >= config.log_freq:
            last_log_step = total_steps
            elapsed = time.time() - t_start
            steps_per_s = total_steps / max(elapsed, 1)
            mean_rew = buf.rewards.mean().item()
            print(f"  step={total_steps:>8d} | thresh={threshold} n={noise:.2f} | "
                  f"loss={stats['loss']:.4f} | pg={stats['pg_loss']:.4f} | "
                  f"val={stats['val_loss']:.4f} | ent={stats['entropy']:.4f} | "
                  f"rew={mean_rew:.4f} | ent_c={trainer.entropy_coef:.4f} | "
                  f"lr={trainer.opt.param_groups[0]['lr']:.2e} | {steps_per_s:.0f} steps/s")
            if writer:
                for k, v in stats.items():
                    writer.add_scalar(f"train/{k}", v, total_steps)
                writer.add_scalar("train/curriculum_threshold", threshold, total_steps)
                writer.add_scalar("train/mean_reward", mean_rew, total_steps)
                writer.add_scalar("train/entropy_coef", trainer.entropy_coef, total_steps)
                writer.add_scalar("train/lr", trainer.opt.param_groups[0]['lr'], total_steps)

        # -------------------------------------------------------------------
        # 5. Evaluation
        # -------------------------------------------------------------------
        if total_steps - last_eval_step >= config.eval_freq:
            last_eval_step = total_steps
            eval_metrics = eval_fn(
                agent, config, config.eval_games, 54, device
            )
            wr = eval_metrics["win_rate"]
            print(f"  [EVAL step={total_steps}] WR={wr:.3f} | "
                  f"margin={eval_metrics['avg_margin']:.2f} | threshold={threshold}")
            if writer:
                writer.add_scalar("eval/win_rate",   wr,                     total_steps)
                writer.add_scalar("eval/avg_margin", eval_metrics["avg_margin"], total_steps)
                writer.add_scalar("eval/curriculum_threshold", threshold,      total_steps)

            if wr > best_win_rate:
                best_win_rate = wr
                best_path = os.path.join(config.checkpoint_dir, "best_model.pt")
                save_checkpoint(best_path, agent, trainer.opt,
                                total_steps, best_win_rate, curriculum_idx, config,
                                reward_normalizer)
                export_ppo_onnx(agent, config.onnx_output, device, config.onnx_opset)

            # -------------------------------------------------------------------
            # 6. Curriculum advancement
            # -------------------------------------------------------------------
            is_final = (curriculum_idx == len(config.curriculum) - 1)
            if not is_final:
                # Only run separate curriculum eval if settings differ from main eval
                if threshold == 54 and noise == 0.0:
                    curr_wr = wr  # reuse main eval result
                else:
                    curr_eval = eval_fn(
                        agent, config, config.eval_games, threshold, device, noise
                    )
                    curr_wr = curr_eval["win_rate"]
                print(f"  [CURRICULUM step={total_steps}] thresh={threshold} n={noise:.2f} "
                      f"WR={curr_wr:.3f} (need {advance_wr:.2f})")
                if writer:
                    writer.add_scalar("eval/curriculum_wr", curr_wr, total_steps)
                if curr_wr >= advance_wr:
                    curriculum_idx += 1
                    threshold, noise, advance_wr = config.curriculum[curriculum_idx]
                    print(f"  [CURRICULUM] Advanced! stage={curriculum_idx} "
                          f"threshold={threshold}, noise={noise}, target_wr={advance_wr}")
                    collector.reset_envs(threshold)
                    if writer:
                        writer.add_scalar("train/curriculum_threshold", threshold, total_steps)
                        writer.add_scalar("train/curriculum_noise", noise, total_steps)

        # -------------------------------------------------------------------
        # 7. Checkpoint
        # -------------------------------------------------------------------
        if total_steps - last_ckpt_step >= config.checkpoint_freq:
            last_ckpt_step = total_steps
            ckpt_path = os.path.join(
                config.checkpoint_dir, f"checkpoint_step{total_steps}.pt"
            )
            save_checkpoint(ckpt_path, agent, trainer.opt,
                            total_steps, best_win_rate, curriculum_idx, config,
                            reward_normalizer)

        # -------------------------------------------------------------------
        # 8. Self-play pool management
        # -------------------------------------------------------------------
        if config.self_play and opp_pool is not None:
            if total_steps - last_pool_step >= config.pool_add_freq:
                last_pool_step = total_steps
                pool_path = os.path.join(
                    config.checkpoint_dir, f"pool_step{total_steps}.pt"
                )
                save_checkpoint(pool_path, agent, trainer.opt,
                                total_steps, best_win_rate, curriculum_idx, config,
                                reward_normalizer)
                opp_pool.add(pool_path)
                opp_net_path = pool_path  # latest for self-play
                opp_net_cache = None      # invalidate cache to load new version
                print(f"  [POOL] Added checkpoint, pool size={len(opp_pool)}")

    # -------------------------------------------------------------------
    # Final ONNX export
    # -------------------------------------------------------------------
    export_ppo_onnx(agent, config.onnx_output, device, config.onnx_opset)
    final_ckpt = os.path.join(config.checkpoint_dir, "checkpoint_final.pt")
    save_checkpoint(final_ckpt, agent, trainer.opt,
                    total_steps, best_win_rate, curriculum_idx, config,
                    reward_normalizer)
    print("Training complete.")
    if writer:
        writer.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = PPOConfig.from_args()
    train_ppo(cfg)
