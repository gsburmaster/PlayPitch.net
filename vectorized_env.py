"""
GPU-native vectorized Pitch environment + vectorized rule bot.

Runs N games simultaneously using PyTorch tensors. All game state — including
discard-and-fill, observations (161-dim), and rule-bot opponents — lives on a
single device (CPU/MPS/CUDA) with zero GPU<->CPU syncs in the hot path.

Card encoding: suit * 16 + rank  (0 = empty slot)
  Hearts=0, Diamonds=1, Clubs=2, Spades=3, Joker suit=4
  Ranks 2-15 (J=12, Q=13, K=14, A=15), Joker rank=11
  So Joker = 4*16 + 11 = 75, empty = 0
"""

from typing import Optional, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Card encoding helpers
# ---------------------------------------------------------------------------

JOKER_CODE = 75  # 4 * 16 + 11
OBS_DIM = 161

# Pre-built template deck: 4 suits × (2-10, 12-15) + 2 jokers = 54 cards
# Matches PitchEnv._create_deck() order: Hearts 2-10,12-15, Diamonds ..., + jokers
_TEMPLATE_CARDS = []
for _suit in range(4):
    for _rank in range(2, 11):  # 2-10
        _TEMPLATE_CARDS.append(_suit * 16 + _rank)
    for _rank in range(12, 16):  # J,Q,K,A
        _TEMPLATE_CARDS.append(_suit * 16 + _rank)
_TEMPLATE_CARDS.extend([JOKER_CODE, JOKER_CODE])
TEMPLATE_DECK = torch.tensor(_TEMPLATE_CARDS, dtype=torch.int8)
assert len(TEMPLATE_DECK) == 54

# Deal indices: 9 rounds × 4 players popping from end of 54-card deck (53 down to 18)
_DEAL_INDICES = [53 - (r * 4 + p) for r in range(9) for p in range(4)]

# Points lookup: indexed by rank (0-15). Ranks with points: 2→1, 3→3, 10→1, 11(joker)→1, 12(J)→1, 15(A)→1
_POINTS_BY_RANK = [0] * 16
_POINTS_BY_RANK[2] = 1
_POINTS_BY_RANK[3] = 3
_POINTS_BY_RANK[10] = 1
_POINTS_BY_RANK[11] = 1   # joker
_POINTS_BY_RANK[12] = 1   # jack
_POINTS_BY_RANK[15] = 1   # ace
POINTS_TABLE = torch.tensor(_POINTS_BY_RANK, dtype=torch.int8)

# Phase constants
PHASE_BIDDING = 0
PHASE_CHOOSESUIT = 1
PHASE_PLAYING = 2

# Opponent bidding styles for vectorized_diverse_bot_actions
BID_PROFILE_NORMAL = 0         # exact rule_bot
BID_PROFILE_PASSIVE = 1        # needs 6 trump points, bids one under them
BID_PROFILE_AGGRO_1 = 2        # 4+ points, overcalls minimally up to points + 1
BID_PROFILE_AGGRO_2 = 3        # 3+ points, overcalls minimally up to points + 2
BID_PROFILE_MANIAC = 4         # overcalls minimally up to 7 (8 with 6+ points)
BID_PROFILE_ENDGAME_AGGRO = 5  # rule_bot until either team is within 10 of winning, then aggressive
NUM_BID_PROFILES = 6


def card_suit(c: torch.Tensor) -> torch.Tensor:
    """Extract suit from encoded card(s). Returns 0-4 (4=joker)."""
    return c.to(torch.int16) // 16


def card_rank(c: torch.Tensor) -> torch.Tensor:
    """Extract rank from encoded card(s). Returns 2-15 (11=joker)."""
    return c.to(torch.int16) % 16


def encode_card(suit: int, rank: int) -> int:
    """Encode a single (suit, rank) pair. Use suit=4 for joker."""
    return suit * 16 + rank


def encode_py_card(card) -> int:
    """Encode a pitch_env.Card into an int8 card code."""
    if card.suit is None:
        return JOKER_CODE
    return card.suit.value * 16 + card.rank


def _is_valid_cards(card_codes: torch.Tensor, trump: torch.Tensor) -> torch.Tensor:
    """Check if card_codes are valid plays under per-row trump suit.

    card_codes: (M, ...) int8 tensor
    trump:      (M,) int8/long tensor (0-3, or -1 for no trump)
    Returns: bool tensor of same shape as card_codes
    """
    suits = card_suit(card_codes)
    ranks = card_rank(card_codes)
    extra_dims = card_codes.dim() - 1
    t_view = trump.to(torch.int16).view(-1, *([1] * extra_dims))
    # Off-jack: Hearts(0)↔Diamonds(1), Clubs(2)↔Spades(3) → XOR with 1.
    # For trump == -1, (-1 ^ 1) == -2, which never matches any suit (0..4).
    oj_view = t_view ^ 1
    return (card_codes != 0) & (
        (suits == t_view)
        | (card_codes == JOKER_CODE)
        | ((ranks == 12) & (suits == oj_view))
    )


def _compact_last_dim(x: torch.Tensor, arange_k: torch.Tensor) -> torch.Tensor:
    """Shift non-zero entries in the last dim to the front, preserving relative order."""
    k = x.shape[-1]
    key = (x == 0).to(torch.int32) * (k + 1) + arange_k
    order = key.argsort(dim=-1)
    return x.gather(-1, order)


class VectorizedPitchEnv:
    """N simultaneous Pitch games as GPU/CPU PyTorch tensors."""

    def __init__(
        self,
        N: int,
        device: torch.device,
        win_threshold: int = 54,
        reward_mode: str = "vec",
        endgame_reset_prob: float = 0.0,
    ):
        """
        reward_mode:
          - "vec": original non-double-counted round-end adjustment + ±100 win bonus
          - "pitch_env": exact parity with PitchEnv._calculate_reward() (for PPO)
        endgame_reset_prob: fraction of game resets that start both teams at random
          scores in [win_threshold - 14, win_threshold - 1] (training only; 0 = normal)
        """
        self.N = N
        self.device = device
        self.win_threshold = win_threshold
        self.reward_mode = reward_mode
        self.endgame_reset_prob = endgame_reset_prob

        # Cached constant tensors on device (avoids per-step allocations)
        self.points_table = POINTS_TABLE.to(device)
        self.points_table_f = self.points_table.float()
        self._template_deck = TEMPLATE_DECK.to(device)
        self._deal_idx = torch.tensor(_DEAL_INDICES, dtype=torch.int64, device=device)
        self._game_idx = torch.arange(N, device=device)
        self._arange10 = torch.arange(10, device=device)
        self._arange54 = torch.arange(54, device=device)
        self._suits4 = torch.arange(4, device=device, dtype=torch.int16)
        self._seats4 = torch.arange(4, device=device)
        self._bid_actions = torch.arange(11, 18, device=device, dtype=torch.int16)

        # --- Card storage ---
        # hands[game, player, slot] = card code (0 = empty)
        self.hands = torch.zeros(N, 4, 10, dtype=torch.int8, device=device)
        # deck[game, position] = card code
        self.deck = torch.zeros(N, 54, dtype=torch.int8, device=device)
        # deck_top[game] = kept for compatibility
        self.deck_top = torch.zeros(N, dtype=torch.int32, device=device)

        # --- Current trick ---
        self.trick_cards = torch.zeros(N, 4, dtype=torch.int8, device=device)
        self.trick_players = torch.full((N, 4), -1, dtype=torch.int8, device=device)

        # --- Played cards history (for observations) ---
        self.played_cards = torch.zeros(N, 24, dtype=torch.int8, device=device)
        self.played_cards_idx = torch.zeros(N, dtype=torch.int32, device=device)

        # --- Scalar game state ---
        self.phase = torch.zeros(N, dtype=torch.int8, device=device)
        self.current_player = torch.zeros(N, dtype=torch.int8, device=device)
        self.dealer = torch.zeros(N, dtype=torch.int8, device=device)
        self.trump_suit = torch.full((N,), -1, dtype=torch.int8, device=device)
        self.current_bid = torch.zeros(N, dtype=torch.int8, device=device)
        self.current_high_bidder = torch.zeros(N, dtype=torch.int8, device=device)
        self.playing_iterator = torch.zeros(N, dtype=torch.int8, device=device)

        # --- Scores ---
        self.scores = torch.zeros(N, 2, dtype=torch.int16, device=device)
        self.round_scores = torch.zeros(N, 2, dtype=torch.int8, device=device)
        self.last_trick_points = torch.zeros(N, 2, dtype=torch.int8, device=device)
        self.scores_before = torch.zeros(N, 2, dtype=torch.int16, device=device)
        self._saved_round_scores = torch.zeros(N, 2, dtype=torch.int8, device=device)

        # --- Misc ---
        self.player_cards_taken = torch.full((N, 4), -1, dtype=torch.int8, device=device)
        self.num_rounds_played = torch.zeros(N, dtype=torch.int32, device=device)
        self.done = torch.ones(N, dtype=torch.bool, device=device)  # start as done → need reset
        self.trick_winner = torch.zeros(N, dtype=torch.int8, device=device)

        # --- Bid history (absolute seat order, matches PitchEnv) ---
        # current_round_bids: -1 = not yet acted, 0 = passed, 5..12 = bid
        self.current_round_bids = torch.full((N, 4), -1, dtype=torch.int8, device=device)
        self.seat_voluntary_bids = torch.zeros(N, 4, dtype=torch.int16, device=device)
        self.seat_bid_sum = torch.zeros(N, 4, dtype=torch.int16, device=device)
        self.seat_auctions_won = torch.zeros(N, 4, dtype=torch.int16, device=device)
        self.seat_sets = torch.zeros(N, 4, dtype=torch.int16, device=device)

    # ------------------------------------------------------------------
    # Construction / import from Python PitchEnv
    # ------------------------------------------------------------------

    @classmethod
    def from_pitch_env(
        cls,
        py_env,
        N: int,
        device: torch.device,
        reward_mode: str = "pitch_env",
    ) -> "VectorizedPitchEnv":
        """Create a VectorizedPitchEnv with all N slots initialized from a PitchEnv snapshot."""
        vec = cls(N, device, win_threshold=py_env.win_threshold, reward_mode=reward_mode)
        vec.load_from_pitch_env(py_env)
        return vec

    def load_from_pitch_env(self, py_env) -> None:
        """Broadcast a single PitchEnv's full state into all N slots."""
        self.done.fill_(bool(getattr(py_env, "game_over", False)))

        deck_cpu = torch.zeros(54, dtype=torch.int8)
        for i, card in enumerate(py_env.deck):
            deck_cpu[i] = encode_py_card(card)
        self.deck.copy_(deck_cpu.to(self.device).unsqueeze(0).expand(self.N, -1))
        self.deck_top.zero_()

        hands_cpu = torch.zeros(4, 10, dtype=torch.int8)
        for p in range(4):
            for s, card in enumerate(py_env.hands[p]):
                hands_cpu[p, s] = encode_py_card(card)
        self.hands.copy_(hands_cpu.to(self.device).unsqueeze(0).expand(self.N, -1, -1))

        tc_cpu = torch.zeros(4, dtype=torch.int8)
        tp_cpu = torch.full((4,), -1, dtype=torch.int8)
        for idx, (card, player) in enumerate(py_env.current_trick):
            tc_cpu[idx] = encode_py_card(card)
            tp_cpu[idx] = player
        self.trick_cards.copy_(tc_cpu.to(self.device).unsqueeze(0).expand(self.N, -1))
        self.trick_players.copy_(tp_cpu.to(self.device).unsqueeze(0).expand(self.N, -1))

        pc_cpu = torch.zeros(24, dtype=torch.int8)
        for idx, card in enumerate(py_env.played_cards):
            if idx < 24:
                pc_cpu[idx] = encode_py_card(card)
        self.played_cards.copy_(pc_cpu.to(self.device).unsqueeze(0).expand(self.N, -1))
        self.played_cards_idx.fill_(len(py_env.played_cards))

        self.phase.fill_(py_env.phase.value if hasattr(py_env.phase, "value") else int(py_env.phase))
        self.dealer.fill_(int(py_env.dealer))
        self.current_player.fill_(int(py_env.current_player))
        self.current_bid.fill_(int(py_env.current_bid))
        self.current_high_bidder.fill_(int(py_env.current_high_bidder))
        self.trump_suit.fill_(py_env.trump_suit.value if py_env.trump_suit is not None else -1)
        self.playing_iterator.fill_(int(py_env.playing_iterator))

        self.scores[:, 0].fill_(int(py_env.scores[0]))
        self.scores[:, 1].fill_(int(py_env.scores[1]))
        self.round_scores[:, 0].fill_(int(py_env.round_scores[0]))
        self.round_scores[:, 1].fill_(int(py_env.round_scores[1]))
        self.num_rounds_played.fill_(int(py_env.number_of_rounds_played))
        pct_cpu = torch.tensor(py_env.player_cards_taken, dtype=torch.int8, device=self.device)
        self.player_cards_taken.copy_(pct_cpu.unsqueeze(0).expand(self.N, -1))
        self.last_trick_points.zero_()
        self._saved_round_scores.zero_()
        self.trick_winner.fill_(int(py_env.trick_winner) if py_env.trick_winner is not None else 0)
        for attr in ("current_round_bids", "seat_voluntary_bids", "seat_bid_sum",
                     "seat_auctions_won", "seat_sets"):
            t = getattr(self, attr)
            t.copy_(torch.tensor(getattr(py_env, attr), dtype=t.dtype, device=self.device)
                    .unsqueeze(0).expand(self.N, -1))

    def determinize_hidden_hands(self, root_player: int, generator: Optional[torch.Generator] = None) -> None:
        """Re-deal all unseen cards across all N games in parallel on device.

        Preserves `root_player`'s hand, card counts of all other players, and
        the remaining deck length. Matches `mcts.determinize()` semantics for
        all N slots simultaneously.
        """
        # Collect unseen cards from the first game (all N share the same known/unseen pool)
        hands0 = self.hands[0]          # (4, 10)
        deck0 = self.deck[0]            # (54,)
        other_players = [p for p in range(4) if p != root_player]
        counts = [int((hands0[p] != 0).sum().item()) for p in other_players]
        deck_len = int((deck0 != 0).sum().item())

        pool_parts = [hands0[p, :c] for p, c in zip(other_players, counts) if c > 0]
        if deck_len > 0:
            pool_parts.append(deck0[deck0 != 0])
        if not pool_parts:
            return
        pool = torch.cat(pool_parts, dim=0)  # (P,)
        P = pool.numel()

        # Independent random permutation of `pool` for every game in [0, N)
        rand = torch.rand(self.N, P, device=self.device, generator=generator)
        perm = rand.argsort(dim=1)
        shuffled = pool.unsqueeze(0).expand(self.N, -1).gather(1, perm)  # (N, P)

        # Slice back into the other players' hands and deck
        offset = 0
        for p, c in zip(other_players, counts):
            self.hands[:, p, :] = 0
            if c > 0:
                self.hands[:, p, :c] = shuffled[:, offset:offset + c]
                offset += c
        self.deck.zero_()
        if deck_len > 0:
            self.deck[:, :deck_len] = shuffled[:, offset:offset + deck_len]

    def repeat_interleave(self, repeats: int) -> "VectorizedPitchEnv":
        """Return a new VectorizedPitchEnv of size (N * repeats) duplicating each game `repeats` times."""
        out = VectorizedPitchEnv(
            self.N * repeats, self.device,
            win_threshold=self.win_threshold,
            reward_mode=self.reward_mode,
            endgame_reset_prob=self.endgame_reset_prob,
        )
        for attr in (
            "hands", "deck", "deck_top",
            "trick_cards", "trick_players",
            "played_cards", "played_cards_idx",
            "phase", "current_player", "dealer", "trump_suit",
            "current_bid", "current_high_bidder", "playing_iterator",
            "scores", "round_scores", "last_trick_points",
            "scores_before", "_saved_round_scores",
            "player_cards_taken", "num_rounds_played",
            "done", "trick_winner",
            "current_round_bids", "seat_voluntary_bids", "seat_bid_sum",
            "seat_auctions_won", "seat_sets",
        ):
            setattr(out, attr, getattr(self, attr).repeat_interleave(repeats, dim=0).clone())
        return out

    @classmethod
    def concat(cls, envs) -> "VectorizedPitchEnv":
        """Concatenate a non-empty sequence of VectorizedPitchEnv instances along batch dim 0."""
        first = envs[0]
        total_n = sum(e.N for e in envs)
        out = cls(
            total_n, first.device,
            win_threshold=first.win_threshold,
            reward_mode=first.reward_mode,
            endgame_reset_prob=first.endgame_reset_prob,
        )
        for attr in (
            "hands", "deck", "deck_top",
            "trick_cards", "trick_players",
            "played_cards", "played_cards_idx",
            "phase", "current_player", "dealer", "trump_suit",
            "current_bid", "current_high_bidder", "playing_iterator",
            "scores", "round_scores", "last_trick_points",
            "scores_before", "_saved_round_scores",
            "player_cards_taken", "num_rounds_played",
            "done", "trick_winner",
            "current_round_bids", "seat_voluntary_bids", "seat_bid_sum",
            "seat_auctions_won", "seat_sets",
        ):
            setattr(out, attr, torch.cat([getattr(e, attr) for e in envs], dim=0))
        return out

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset_all(self) -> torch.Tensor:
        """Reset all N games. Returns initial observations (N, 161)."""
        mask = torch.ones(self.N, dtype=torch.bool, device=self.device)
        self._reset_games(mask)
        obs, _ = self.get_observations()
        return obs

    def reset_done(self) -> None:
        """Reset only games that are done."""
        done_mask = self.done.clone()
        if done_mask.any():
            self._reset_games(done_mask)

    def _reset_games(self, mask: torch.Tensor) -> None:
        """Reset games indicated by boolean mask."""
        n = int(mask.sum().item())
        if n == 0:
            return

        # Clear state
        self.hands[mask] = 0
        self.trick_cards[mask] = 0
        self.trick_players[mask] = -1
        self.played_cards[mask] = 0
        self.played_cards_idx[mask] = 0
        self.phase[mask] = PHASE_BIDDING
        self.trump_suit[mask] = -1
        self.current_bid[mask] = 0
        self.current_high_bidder[mask] = 0
        self.playing_iterator[mask] = 0
        self.round_scores[mask] = 0
        self.last_trick_points[mask] = 0
        self.scores_before[mask] = 0
        self._saved_round_scores[mask] = 0
        self.player_cards_taken[mask] = -1
        self.trick_winner[mask] = 0
        self.done[mask] = False

        # Scores, rounds and bid history persist across rounds but reset on game reset
        self.scores[mask] = 0
        self.num_rounds_played[mask] = 0
        self.current_round_bids[mask] = -1
        self.seat_voluntary_bids[mask] = 0
        self.seat_bid_sum[mask] = 0
        self.seat_auctions_won[mask] = 0
        self.seat_sets[mask] = 0

        if self.endgame_reset_prob > 0.0:
            # Tight endgame start: both scores in [t-14, t-1], so |s0 - s1| < t always
            t = self.win_threshold
            eg = torch.rand(n, 1, device=self.device) < self.endgame_reset_prob
            eg_scores = torch.randint(max(0, t - 14), t, (n, 2), device=self.device, dtype=torch.int16)
            self.scores[mask] = torch.where(eg, eg_scores, torch.zeros_like(eg_scores))

        # Random dealer for each game
        dealers = torch.randint(0, 4, (n,), device=self.device, dtype=torch.int8)
        self.dealer[mask] = dealers
        self.current_player[mask] = (dealers + 1) % 4

        # Create shuffled decks and deal
        self._create_and_shuffle_decks(mask, n=n)
        self._deal_cards(mask, n=n)

    def _reset_round(self, mask: torch.Tensor, increment_rounds: bool = True) -> None:
        """Reset for a new round (not a new game) — keeps scores, advances dealer."""
        n = int(mask.sum().item())
        if n == 0:
            return

        self.hands[mask] = 0
        self.trick_cards[mask] = 0
        self.trick_players[mask] = -1
        self.played_cards[mask] = 0
        self.played_cards_idx[mask] = 0
        self.phase[mask] = PHASE_BIDDING
        self.trump_suit[mask] = -1
        self.current_bid[mask] = 0
        self.current_high_bidder[mask] = 0
        self.playing_iterator[mask] = 0
        self.round_scores[mask] = 0
        self.last_trick_points[mask] = 0
        self.player_cards_taken[mask] = -1
        self.trick_winner[mask] = 0
        self.current_round_bids[mask] = -1

        # Advance dealer
        self.dealer[mask] = (self.dealer[mask] + 1) % 4
        self.current_player[mask] = (self.dealer[mask] + 1) % 4
        if increment_rounds:
            self.num_rounds_played[mask] += 1

        self._create_and_shuffle_decks(mask, n=n)
        self._deal_cards(mask, n=n)

    # ------------------------------------------------------------------
    # Deck creation and dealing
    # ------------------------------------------------------------------

    def _create_and_shuffle_decks(self, mask: torch.Tensor, n: Optional[int] = None) -> None:
        """Create and shuffle decks for masked games."""
        if n is None:
            n = int(mask.sum().item())
        if n == 0:
            return

        decks = self._template_deck.unsqueeze(0).expand(n, -1)
        shuffle_idx = torch.argsort(torch.rand(n, 54, device=self.device), dim=1)
        self.deck[mask] = decks.gather(1, shuffle_idx)
        self.deck_top[mask] = 0

    def _deal_cards(self, mask: torch.Tensor, n: Optional[int] = None) -> None:
        """Deal 9 cards to each player from their deck.

        Matches PitchEnv._deal_cards(): 9 rounds, each round deals to
        players 0,1,2,3 by popping from deck end (indices 53 down to 18).
        """
        if n is None:
            n = int(mask.sum().item())
        if n == 0:
            return

        dealt = self.deck[mask][:, self._deal_idx]          # (n, 36)
        dealt = dealt.reshape(n, 9, 4).permute(0, 2, 1)     # (n, 4, 9)

        self.hands[mask, :, :9] = dealt
        self.hands[mask, :, 9] = 0

        # Remaining live deck is indices 0..17; clear indices 18..53
        self.deck[mask, 18:] = 0
        self.deck_top[mask] = 0

    # ------------------------------------------------------------------
    # Card validity and points
    # ------------------------------------------------------------------

    def _is_valid_play(self, card_codes: torch.Tensor) -> torch.Tensor:
        """Check if cards are valid plays (trump, joker, or off-jack)."""
        return _is_valid_cards(card_codes, self.trump_suit)

    def _card_points_lookup(self, card_codes: torch.Tensor) -> torch.Tensor:
        """Look up points for encoded cards. Returns int8 tensor of same shape."""
        ranks = card_rank(card_codes).clamp(0, 15).long()
        pts = self.points_table[ranks]
        return pts * (card_codes != 0).to(torch.int8)

    # ------------------------------------------------------------------
    # Win condition helper
    # ------------------------------------------------------------------

    def team_won(self, team: int) -> torch.Tensor:
        """Boolean (N,) tensor matching PitchEnv._team_won(team)."""
        other = 1 - team
        bidder_team = (self.current_high_bidder.long() % 2)
        s_t = self.scores[:, team]
        s_o = self.scores[:, other]
        t = self.win_threshold
        return ((s_t - s_o) >= t) | ((s_t >= t) & (bidder_team == team))

    # ------------------------------------------------------------------
    # Action mask
    # ------------------------------------------------------------------

    def _get_action_mask(self) -> torch.Tensor:
        """Compute (N, 24) action mask for all games."""
        masks = torch.zeros(self.N, 24, dtype=torch.int8, device=self.device)
        one = torch.tensor(1, dtype=torch.int8, device=self.device)

        # --- Bidding phase ---
        bidding = self.phase == PHASE_BIDDING
        if bidding.any():
            cur_bid_mask = self.current_bid.to(torch.int16) + 6  # bid value as mask index
            can_pass = bidding & (
                (self.current_bid > 0) | (self.current_player != self.dealer)
            )
            masks[:, 10] = torch.where(can_pass, one, masks[:, 10])

            # Bids above current bid (actions 11-17) — vectorized across all 7 bid actions
            can_bid = bidding.unsqueeze(1) & (cur_bid_mask.unsqueeze(1) < self._bid_actions.unsqueeze(0))
            masks[:, 11:18] = torch.where(can_bid, one, masks[:, 11:18])

            # Double moon (action 18): dealer only when someone bid moon (bid=11 → mask=17)
            can_dbl = bidding & (self.current_player == self.dealer) & (cur_bid_mask == 17)
            masks[:, 18] = torch.where(can_dbl, one, masks[:, 18])

        # --- Choose suit phase ---
        choosing = (self.phase == PHASE_CHOOSESUIT) & (
            self.current_player == self.current_high_bidder
        )
        if choosing.any():
            masks[:, 19:23] = torch.where(
                choosing.unsqueeze(1), one, masks[:, 19:23]
            )

        # --- Playing phase ---
        playing = self.phase == PHASE_PLAYING
        if playing.any():
            cp = self.current_player.long()
            hand = self.hands[self._game_idx, cp]  # (N, 10)
            valid = self._is_valid_play(hand) & (hand != 0)
            any_valid = valid.any(dim=1)

            masks[:, :10] = torch.where(
                (playing & any_valid).unsqueeze(1),
                valid.to(torch.int8),
                masks[:, :10],
            )
            masks[:, 23] = torch.where(
                playing & ~any_valid, one, masks[:, 23]
            )

        return masks

    # ------------------------------------------------------------------
    # Observations (161-dim, exact parity with PitchEnv + flatten_observation)
    # ------------------------------------------------------------------

    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build (N, 161) float tensor matching flatten_observation() layout + (N, 24) int8 mask.

        Layout (matching PitchEnv._get_observation dict insertion order):
          hand:                    (10, 2) = 20  [0..19]
          played_cards:            (24, 2) = 48  [20..67]
          scores:                  (2,)    = 2   [68..69]
          round_scores:            (2,)    = 2   [70..71]
          current_trick:           (4, 3)  = 12  [72..83]
          scalars:                 (7,)    = 7   [84..90]
            current_bid(84), current_high_bidder(85), dealer(86), current_player(87),
            trump_suit(88), phase(89), number_of_rounds_played(90)
          player_cards_taken:      (4,)    = 4   [91..94]
          action_mask:             (24,)   = 24  [95..118]
          derived_features:        (10,)   = 10  [119..128]
          bid_features:            (12,)   = 12  [129..140]
          bid_history_features:    (16,)   = 16  [141..156]
          endgame_features:        (4,)    = 4   [157..160]
          Total: 161
        """
        game_idx = self._game_idx
        cp = self.current_player.long()

        # Hand: (N, 10, 2) → (N, 20)
        hand = self.hands[game_idx, cp]  # (N, 10)
        is_empty_hand = hand == 0
        h_suit_i = card_suit(hand)       # (N, 10) int16
        h_rank_i = card_rank(hand)       # (N, 10) int16
        hand_suit = torch.where(is_empty_hand, 0.0, h_suit_i.float())
        hand_rank = torch.where(is_empty_hand, 0.0, h_rank_i.float())
        hand_flat = torch.stack([hand_suit, hand_rank], dim=2).reshape(self.N, 20)

        # Played cards: (N, 24, 2) → (N, 48)
        pc = self.played_cards
        pc_empty = pc == 0
        pc_suit = torch.where(pc_empty, 0.0, card_suit(pc).float())
        pc_rank = torch.where(pc_empty, 0.0, card_rank(pc).float())
        pc_flat = torch.stack([pc_suit, pc_rank], dim=2).reshape(self.N, 48)

        # Scores & round scores
        scores_flat = self.scores.float()
        round_scores_flat = self.round_scores.float()

        # Current trick: (N, 4, 3) → (N, 12)
        tc = self.trick_cards
        tp = self.trick_players
        tc_empty = tc == 0
        tc_suit_i = card_suit(tc)
        tc_rank_i = card_rank(tc)
        tc_suit = torch.where(tc_empty, 0.0, tc_suit_i.float())
        tc_rank = torch.where(tc_empty, 0.0, tc_rank_i.float())
        tp_float = torch.where(tc_empty, 0.0, tp.float())
        trick_flat = torch.stack([tc_suit, tc_rank, tp_float], dim=2).reshape(self.N, 12)

        # Scalars (trump_suit: -1 → 4)
        trump_obs = torch.where(self.trump_suit < 0, torch.tensor(4, dtype=torch.int8, device=self.device), self.trump_suit)
        scalars = torch.stack([
            self.current_bid.float(),
            self.current_high_bidder.float(),
            self.dealer.float(),
            self.current_player.float(),
            trump_obs.float(),
            self.phase.float(),
            self.num_rounds_played.float(),
        ], dim=1)  # (N, 7)

        pct_flat = self.player_cards_taken.float()  # (N, 4)

        # Action mask: (N, 24)
        mask = self._get_action_mask()
        mask_flat = mask.float()

        # --- Derived features (10 floats, all [0, 1]) ---
        is_playing = (self.phase == PHASE_PLAYING).float()

        ts = self.trump_suit.to(torch.int16)  # (N,)
        # Off-jack suit: Hearts(0)↔Diamonds(1), Clubs(2)↔Spades(3) → XOR 1
        off_jack_suit = torch.where(ts >= 0, ts ^ 1, torch.full_like(ts, -2))

        ts_exp = ts.unsqueeze(1)
        oj_exp = off_jack_suit.unsqueeze(1)

        is_trump_card_b = (~is_empty_hand) & (
            (h_suit_i == ts_exp)
            | (h_rank_i == 11)
            | ((h_rank_i == 12) & (h_suit_i == oj_exp))
        )
        is_trump_card = is_trump_card_b.float()

        h_pts = self.points_table_f[h_rank_i.clamp(0, 15).long()]  # (N, 10)
        trump_count = is_trump_card.sum(dim=1)
        trump_pts = (is_trump_card * h_pts).sum(dim=1)

        feat0 = trump_count / 10.0
        feat1 = trump_pts / 7.0
        feat2 = (trump_count == 0).float()

        trump_ranks = torch.where(is_trump_card_b, h_rank_i.float(), 0.0)
        max_trump_rank = trump_ranks.max(dim=1).values
        feat3 = (max_trump_rank - 2.0).clamp(min=0.0) / 13.0

        # Trick winner for feat4 (can_win_trick) & feat5 (partner_winning)
        is_trump_trick = (~tc_empty) & (
            (tc_suit_i == ts_exp)
            | (tc_rank_i == 11)
            | ((tc_rank_i == 12) & (tc_suit_i == oj_exp))
        )
        is_jack_of_trump_trick = (tc_rank_i == 12) & (tc_suit_i == ts_exp)
        eff_rank = torch.where(is_trump_trick, tc_rank_i.float(), 0.0) + 0.5 * is_jack_of_trump_trick.float()
        winner_rank = eff_rank.max(dim=1).values
        trick_empty = tc_empty.all(dim=1)

        is_jack_of_trump_hand = (~is_empty_hand) & (h_rank_i == 12) & (h_suit_i == ts_exp)
        boosted_trump_ranks = trump_ranks + 0.5 * is_jack_of_trump_hand.float()
        can_beat = boosted_trump_ranks.max(dim=1).values > winner_rank
        feat4 = torch.where(trick_empty, torch.ones(self.N, device=self.device), can_beat.float())

        winner_slot = eff_rank.argmax(dim=1)
        winner_player = tp[game_idx, winner_slot]
        partner_winning = ((winner_player.long() % 2) == (cp % 2)).float()
        feat5 = torch.where(trick_empty, torch.zeros(self.N, device=self.device), partner_winning)

        # Always-valid derived features (6..9)
        feat6 = (self.current_high_bidder == self.current_player).float()
        my_team = (cp % 2).long()
        my_round_score = self.round_scores[game_idx, my_team].float()
        feat7 = (self.current_bid.float() - my_round_score).clamp(min=0.0) / 12.0
        hand_sizes = (self.hands != 0).sum(dim=2).float()
        feat8 = hand_sizes.max(dim=1).values / 9.0
        total_scored = self.round_scores.float().sum(dim=1)
        feat9 = 1.0 - total_scored.clamp(max=9.0) / 9.0

        derived = torch.stack([
            feat0, feat1, feat2, feat3, feat4, feat5,
            feat6, feat7, feat8, feat9,
        ], dim=1)  # (N, 10)
        derived[:, :6] *= is_playing.unsqueeze(1)

        # --- Bid features (12 floats = 4 candidate suits × [pts/10, cnt/9, hi_norm]) ---
        # Vectorized across all 4 suits simultaneously: (N, 4, 10)
        s_vals = self._suits4.view(1, 4, 1)            # 0, 1, 2, 3
        s_oj = s_vals ^ 1                              # 1, 0, 3, 2
        h_s_exp = h_suit_i.unsqueeze(1)                # (N, 1, 10)
        h_r_exp = h_rank_i.unsqueeze(1)                # (N, 1, 10)
        not_empty_exp = (~is_empty_hand).unsqueeze(1)  # (N, 1, 10)

        is_s_trump = not_empty_exp & (
            (h_s_exp == s_vals)
            | (h_r_exp == 11)
            | ((h_r_exp == 12) & (h_s_exp == s_oj))
        )  # (N, 4, 10)
        is_s_trump_f = is_s_trump.float()

        bf_pts = (is_s_trump_f * h_pts.unsqueeze(1)).sum(dim=2) / 10.0  # (N, 4)
        bf_cnt = is_s_trump_f.sum(dim=2) / 9.0                          # (N, 4)
        bf_hi = torch.where(is_s_trump, h_r_exp.float(), 0.0).max(dim=2).values
        bf_hi_norm = torch.where(bf_hi > 0.0, (bf_hi - 2.0) / 13.0, torch.zeros_like(bf_hi))
        bid_features = torch.stack([bf_pts, bf_cnt, bf_hi_norm], dim=2).reshape(self.N, 12)

        # --- Bid history (16 floats, seat-relative [me, LHO, partner, RHO]) ---
        rel = (cp.unsqueeze(1) + self._seats4.unsqueeze(0)) % 4  # (N, 4) absolute seats
        crb = self.current_round_bids.gather(1, rel).float()
        cur_bids = torch.where(crb < 0, torch.full_like(crb, -1.0), crb / 12.0)
        vb = self.seat_voluntary_bids.gather(1, rel).float()
        bid_rate = vb / (self.num_rounds_played.float().unsqueeze(1) + 1.0)
        mean_bid = self.seat_bid_sum.gather(1, rel).float() / (12.0 * vb.clamp(min=1.0))
        set_rate = self.seat_sets.gather(1, rel).float() / (self.seat_auctions_won.gather(1, rel).float() + 1.0)
        bid_history = torch.cat([
            cur_bids,
            torch.stack([bid_rate, mean_bid, set_rate], dim=2).reshape(self.N, 12),
        ], dim=1)

        # --- Endgame (4 floats, team-relative) ---
        t = float(self.win_threshold)
        my_s = self.scores.gather(1, my_team.unsqueeze(1)).squeeze(1).float()
        opp_s = self.scores.gather(1, (1 - my_team).unsqueeze(1)).squeeze(1).float()
        endgame = torch.stack([
            (t - my_s) / t,
            (t - opp_s) / t,
            (my_s - (t - 10.0)) / 10.0,
            (opp_s - (t - 10.0)) / 10.0,
        ], dim=1).clamp(0.0, 1.0)

        obs = torch.cat([
            hand_flat,           # 20  [0..19]
            pc_flat,             # 48  [20..67]
            scores_flat,         # 2   [68..69]
            round_scores_flat,   # 2   [70..71]
            trick_flat,          # 12  [72..83]
            scalars,             # 7   [84..90]
            pct_flat,            # 4   [91..94]
            mask_flat,           # 24  [95..118]
            derived,             # 10  [119..128]
            bid_features,        # 12  [129..140]
            bid_history,         # 16  [141..156]
            endgame,             # 4   [157..160]
        ], dim=1)  # (N, 161)
        return obs, mask

    # ------------------------------------------------------------------
    # Phase handlers
    # ------------------------------------------------------------------

    def _handle_bid(self, actions: torch.Tensor, phase_mask: Optional[torch.Tensor] = None) -> None:
        """Handle bidding for all games in bidding phase."""
        m = (self.phase == PHASE_BIDDING) if phase_mask is None else phase_mask
        if not m.any():
            return

        is_bid = m & (actions >= 11) & (actions <= 18)
        is_pass = m & (actions == 10)
        acting = (is_bid | is_pass).unsqueeze(1) & (self._seats4.unsqueeze(0) == self.current_player.long().unsqueeze(1))
        bid_val = torch.where(is_bid, (actions - 6).to(torch.int8), torch.zeros_like(self.current_bid))
        self.current_round_bids = torch.where(acting, bid_val.unsqueeze(1), self.current_round_bids)
        self.current_bid = torch.where(
            is_bid, (actions - 6).to(torch.int8), self.current_bid
        )
        self.current_high_bidder = torch.where(
            is_bid, self.current_player, self.current_high_bidder
        )

        at_dealer = m & (self.current_player == self.dealer)
        not_at_dealer = m & ~at_dealer

        self.phase = torch.where(
            at_dealer,
            torch.tensor(PHASE_CHOOSESUIT, dtype=torch.int8, device=self.device),
            self.phase,
        )
        self.current_player = torch.where(
            at_dealer, self.current_high_bidder, self.current_player
        )
        self.current_player = torch.where(
            not_at_dealer, ((self.current_player + 1) % 4).to(torch.int8), self.current_player
        )

    def _handle_choose_suit(self, actions: torch.Tensor, phase_mask: Optional[torch.Tensor] = None) -> None:
        """Handle suit choice for games in choose-suit phase."""
        base = (self.phase == PHASE_CHOOSESUIT) if phase_mask is None else phase_mask
        m = base & (self.current_player == self.current_high_bidder)
        if not m.any():
            return

        suit_chosen = m & (actions >= 19) & (actions <= 22)
        self.trump_suit = torch.where(
            suit_chosen, (actions - 19).to(torch.int8), self.trump_suit
        )
        self.phase = torch.where(
            suit_chosen,
            torch.tensor(PHASE_PLAYING, dtype=torch.int8, device=self.device),
            self.phase,
        )

        if suit_chosen.any():
            self._discard_and_fill(suit_chosen)

    def _handle_play(self, actions: torch.Tensor, phase_mask: Optional[torch.Tensor] = None) -> None:
        """Handle card play for games in playing phase."""
        base = (self.phase == PHASE_PLAYING) if phase_mask is None else phase_mask
        m = base & (actions >= 0) & (actions <= 9)
        if not m.any():
            return

        game_idx = self._game_idx[m]
        player_idx = self.current_player[m].long()
        slot_idx = actions[m].long()

        card = self.hands[game_idx, player_idx, slot_idx].clone()

        # Append to trick contiguously from slot 0 (matches Python list.append)
        trick_pos = (self.trick_cards[game_idx] != 0).sum(dim=1).long().clamp(max=3)
        self.trick_cards[game_idx, trick_pos] = card
        self.trick_players[game_idx, trick_pos] = self.current_player[m]

        # Remove played slot and shift remaining cards left
        M = game_idx.numel()
        arange10 = self._arange10.unsqueeze(0).expand(M, -1)
        gather_src = torch.where(
            arange10 >= slot_idx.unsqueeze(1), (arange10 + 1).clamp(max=9), arange10
        ).long()
        new_hands = self.hands[game_idx, player_idx].gather(1, gather_src)
        new_hands[:, -1] = 0
        self.hands[game_idx, player_idx] = new_hands

        # Track played cards
        pc_idx = self.played_cards_idx[m].long().clamp(max=23)
        self.played_cards[game_idx, pc_idx] = card
        self.played_cards_idx[m] += 1

    def _handle_no_valid_play(self, actions: torch.Tensor, phase_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Check if round should end after play / no-valid-play.

        Matches PitchEnv._handle_play() lines 339-341:
          if len(current_trick) == 0 and no_more_valid_plays_any_hand():
              _end_round(); return
        Returns boolean mask of games whose round ended here.
        """
        base = (self.phase == PHASE_PLAYING) if phase_mask is None else phase_mask
        m = base & ((actions == 23) | ((actions >= 0) & (actions <= 9)))
        round_ended = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if not m.any():
            return round_ended

        trick_is_empty = (self.trick_cards == 0).all(dim=1)
        candidates = m & trick_is_empty
        if not candidates.any():
            return round_ended

        all_valid = self._is_valid_play(self.hands) & (self.hands != 0)
        any_valid = all_valid.any(dim=2).any(dim=1)
        round_should_end = candidates & ~any_valid

        if round_should_end.any():
            self._end_round(round_should_end)
            round_ended = round_should_end
        return round_ended

    def _advance_after_play(self, actions: torch.Tensor, phase_mask: Optional[torch.Tensor] = None) -> None:
        """After playing a card (or no valid play), advance iterator or resolve trick."""
        base = (self.phase == PHASE_PLAYING) if phase_mask is None else phase_mask
        m = base & (((actions >= 0) & (actions <= 9)) | (actions == 23))
        if not m.any():
            return

        trick_complete = m & (self.playing_iterator == 3)
        trick_continues = m & (self.playing_iterator < 3)

        self.playing_iterator = torch.where(
            trick_continues,
            (self.playing_iterator + 1).to(torch.int8),
            self.playing_iterator,
        )
        self.current_player = torch.where(
            trick_continues,
            ((self.current_player + 1) % 4).to(torch.int8),
            self.current_player,
        )

        if trick_complete.any():
            trick_is_empty = (self.trick_cards == 0).all(dim=1)
            all_passed_empty = trick_complete & trick_is_empty
            resolve_mask = trick_complete & ~trick_is_empty

            if all_passed_empty.any():
                # Matches PitchEnv._handle_play() lines 343-346: all 4 passed with empty trick
                self._end_round(all_passed_empty)

            if resolve_mask.any():
                self._resolve_tricks(resolve_mask)
                tc_idx = self._game_idx[resolve_mask]
                winner_hands = self.hands[tc_idx, self.current_player[resolve_mask].long()]
                w_valid = _is_valid_cards(winner_hands, self.trump_suit[resolve_mask])
                no_valid = ~w_valid.any(dim=1)
                if no_valid.any():
                    skip_idx = tc_idx[no_valid]
                    self.current_player[skip_idx] = ((self.current_player[skip_idx] + 1) % 4).to(torch.int8)
                    self.playing_iterator[skip_idx] = 1

    # ------------------------------------------------------------------
    # Trick resolution
    # ------------------------------------------------------------------

    def _resolve_tricks(self, mask: torch.Tensor) -> None:
        """Resolve completed tricks for masked games."""
        if not mask.any():
            return

        g = self._game_idx[mask]
        cards = self.trick_cards[mask]       # (M, 4)
        players = self.trick_players[mask]   # (M, 4)

        suits = card_suit(cards)
        ranks = card_rank(cards)
        trump = self.trump_suit[mask].to(torch.int16).unsqueeze(1)

        is_trump = (suits == trump) | (cards == JOKER_CODE) | ((ranks == 12) & (suits == (trump ^ 1)))
        is_jack_of_trump = (ranks == 12) & (suits == trump)
        eff_rank = torch.where(is_trump, ranks.float(), 0.0) + 0.5 * is_jack_of_trump.float()

        winner_pos = eff_rank.argmax(dim=1)
        winner_player = players.gather(1, winner_pos.unsqueeze(1).long()).squeeze(1)

        points = self._card_points_lookup(cards)  # (M, 4)
        winning_team = (winner_player.long() % 2)

        # 2-of-trump scores for the team that played it, not the trick winner
        is_two = (ranks == 2) & (cards != 0)
        two_points = points * is_two.to(torch.int8)
        other_points = points * (~is_two).to(torch.int8)

        playing_team = (players.long() % 2)
        for t in range(2):
            team_two = (two_points * ((playing_team == t) & (players >= 0)).to(torch.int8)).sum(dim=1).to(torch.int8)
            self.round_scores[g, t] += team_two
            self.last_trick_points[g, t] = team_two

        total_other = other_points.sum(dim=1).to(torch.int8)
        for t in range(2):
            wins_t = winning_team == t
            self.round_scores[g[wins_t], t] += total_other[wins_t]
            self.last_trick_points[g[wins_t], t] += total_other[wins_t]

        self.trick_winner[mask] = winner_player.to(torch.int8)
        self.trick_cards[mask] = 0
        self.trick_players[mask] = -1
        self.playing_iterator[mask] = 0
        self.current_player[mask] = winner_player.to(torch.int8)

    # ------------------------------------------------------------------
    # Round end / scoring
    # ------------------------------------------------------------------

    def _end_round(self, mask: torch.Tensor) -> None:
        """End the round: evaluate bids, update scores, check win, start new round."""
        if not mask.any():
            return

        g = self._game_idx[mask]
        bid = self.current_bid[mask].long()
        bidder = self.current_high_bidder[mask]
        bidder_team = (bidder.long() % 2)
        other_team = 1 - bidder_team
        rs = self.round_scores[mask]  # (M, 2)

        bidder_rs = rs.gather(1, bidder_team.unsqueeze(1)).squeeze(1)
        other_rs = rs.gather(1, other_team.unsqueeze(1)).squeeze(1)

        normal = bid <= 10
        made_bid = normal & (bidder_rs >= bid)
        missed_bid = normal & (bidder_rs < bid)

        is_moon = bid == 11
        is_double_moon = bid == 12
        moon_made = (is_moon | is_double_moon) & (bidder_rs == 10)
        moon_missed = (is_moon | is_double_moon) & (bidder_rs != 10)

        bidder_delta = torch.zeros(g.numel(), dtype=torch.int16, device=self.device)
        bidder_delta = torch.where(made_bid, bidder_rs.to(torch.int16), bidder_delta)
        bidder_delta = torch.where(missed_bid, -bid.to(torch.int16), bidder_delta)
        bidder_delta = torch.where(moon_made & is_moon, torch.tensor(20, dtype=torch.int16, device=self.device), bidder_delta)
        bidder_delta = torch.where(moon_made & is_double_moon, torch.tensor(40, dtype=torch.int16, device=self.device), bidder_delta)
        bidder_delta = torch.where(moon_missed & is_moon, torch.tensor(-20, dtype=torch.int16, device=self.device), bidder_delta)
        bidder_delta = torch.where(moon_missed & is_double_moon, torch.tensor(-40, dtype=torch.int16, device=self.device), bidder_delta)

        for t in range(2):
            is_t = bidder_team == t
            self.scores[g[is_t], t] += bidder_delta[is_t]
            is_other = other_team == t
            self.scores[g[is_other], t] += other_rs[is_other].to(torch.int16)

        # Save round_scores before reset clears them (used by _calculate_rewards)
        self._saved_round_scores[mask] = self.round_scores[mask]

        self._update_bid_history(mask)

        # Match PitchEnv._end_round: increment round count BEFORE checking 50-round limit
        self.num_rounds_played[mask] += 1
        self._check_game_end(mask)

        still_playing = mask & ~self.done
        if still_playing.any():
            self._reset_round(still_playing, increment_rounds=False)

    def _update_bid_history(self, mask: torch.Tensor) -> None:
        """Fold this round's auction into the per-seat counters (PitchEnv._update_bid_history).
        Must run before the dealer advances. A dealer's forced 5 after three passes is
        neither a voluntary bid nor a counted auction win."""
        hb = self.current_high_bidder.long()
        bid = self.current_bid.to(torch.int16)
        team_rs = self.round_scores.gather(1, (hb % 2).unsqueeze(1)).squeeze(1).to(torch.int16)
        bid_made = torch.where(bid <= 10, team_rs >= bid, team_rs == 10)

        crb = self.current_round_bids.to(torch.int16)                         # (N, 4)
        is_dealer = self._seats4.unsqueeze(0) == self.dealer.long().unsqueeze(1)
        all_others_passed = ((crb == 0) | is_dealer).all(dim=1)               # (N,)
        forced_5 = is_dealer & (crb == 5) & all_others_passed.unsqueeze(1)
        voluntary = mask.unsqueeze(1) & (crb > 0) & ~forced_5
        self.seat_voluntary_bids += voluntary.to(torch.int16)
        self.seat_bid_sum += torch.where(voluntary, crb, torch.zeros_like(crb))

        hb_forced_5 = (hb == self.dealer.long()) & (bid == 5) & all_others_passed
        won = (mask & ~hb_forced_5).unsqueeze(1) & (self._seats4.unsqueeze(0) == hb.unsqueeze(1))
        self.seat_auctions_won += won.to(torch.int16)
        self.seat_sets += (won & ~bid_made.unsqueeze(1)).to(torch.int16)

    def _check_game_end(self, mask: torch.Tensor) -> None:
        """Check win conditions for masked games."""
        if not mask.any():
            return

        g = self._game_idx[mask]
        s = self.scores[mask]  # (M, 2)
        t = self.win_threshold
        bidder_team = (self.current_high_bidder[mask].long() % 2)

        too_many = self.num_rounds_played[mask] >= 50
        score_diff = (s[:, 0] - s[:, 1]).abs() >= t
        team0_wins = (s[:, 0] >= t) & (bidder_team == 0)
        team1_wins = (s[:, 1] >= t) & (bidder_team == 1)

        game_over = too_many | score_diff | team0_wins | team1_wins
        self.done[g[game_over]] = True

    # ------------------------------------------------------------------
    # Discard and fill — 100% GPU-vectorized (zero CPU sync!)
    # Matches PitchEnv._discard_and_fill() Phases 1, 1.5, 2, 3 bit-exactly
    # ------------------------------------------------------------------

    def _discard_and_fill(self, mask: torch.Tensor) -> None:
        """Discard non-trump, auto-burn >6, fill to 6 in dealer order, swap bidder/partner."""
        if not mask.any():
            return

        hands = self.hands[mask]                   # (M, 4, 10) int8
        deck = self.deck[mask]                     # (M, 54) int8
        trump = self.trump_suit[mask]              # (M,) int8
        dealer = self.dealer[mask].long()          # (M,)
        bidder = self.current_high_bidder[mask].long()  # (M,)
        cards_taken = self.player_cards_taken[mask]     # (M, 4) int8

        M = hands.shape[0]
        m_idx = torch.arange(M, device=self.device)
        arange10 = self._arange10
        arange54 = self._arange54

        # --- Phase 1: Discard non-playable cards and compact left ---
        valid = _is_valid_cards(hands, trump)
        hands = torch.where(valid, hands, torch.zeros_like(hands))
        hands = _compact_last_dim(hands, arange10.view(1, 1, 10))

        # --- Phase 1.5: Auto-burn excess cards if hand > 6 ---
        # Match PitchEnv: lowest rank non-pointer first, else lowest (points, rank),
        # tie-broken by earliest slot index. Max initial hand is 9 (or 10 in tests) -> 4 iters.
        slot_tie = arange10.view(1, 1, 10).to(torch.int32)
        big_score = torch.tensor(10_000_000, dtype=torch.int32, device=self.device)
        for _ in range(4):
            hand_len = (hands != 0).sum(dim=2)  # (M, 4)
            excess = hand_len > 6               # (M, 4)
            if not excess.any():
                break
            ranks = card_rank(hands).clamp(0, 15).to(torch.int32)
            pts = self.points_table[ranks.long()].to(torch.int32)
            # Non-pointers have pts==0 -> score < 1000; pointers have pts>=1 -> score >= 1000
            burn_score = torch.where(hands != 0, pts * 1000 + ranks * 20 + slot_tie, big_score)
            worst_slot = burn_score.argmin(dim=2)  # (M, 4)
            is_worst = (arange10.view(1, 1, 10) == worst_slot.unsqueeze(2)) & excess.unsqueeze(2)
            hands = torch.where(is_worst, torch.zeros_like(hands), hands)
            hands = _compact_last_dim(hands, arange10.view(1, 1, 10))

        # --- Phase 2: Fill each player to 6 cards from deck top (end of deck) in dealer order ---
        arange54_row = arange54.unsqueeze(0)  # (1, 54)
        neg1 = torch.tensor(-1, dtype=torch.int64, device=self.device)
        zero8 = torch.tensor(0, dtype=torch.int8, device=self.device)
        for pi in range(4):
            p = (dealer + pi) % 4  # (M,)
            for _ in range(6):
                p_hand = hands[m_idx, p]                       # (M, 10)
                n_cards = (p_hand != 0).sum(dim=1)             # (M,)
                if not (n_cards < 6).any():
                    break
                # Top of deck = highest index with non-zero card
                top_scores = torch.where(deck != 0, arange54_row, neg1)
                top_idx = top_scores.argmax(dim=1)             # (M,)
                top_card = deck[m_idx, top_idx]                # (M,)
                need = (n_cards < 6) & (top_card != 0)
                if not need.any():
                    break
                slot = n_cards.clamp(max=9)
                hands[m_idx, p, slot] = torch.where(need, top_card, hands[m_idx, p, slot])
                deck[m_idx, top_idx] = torch.where(need, zero8, top_card)
                cards_taken[m_idx, p] = cards_taken[m_idx, p] + need.to(torch.int8)

        # --- Phase 3: Bidder, then partner, swap invalid drawn cards for valid cards from deck ---
        # Forward search in deck (lowest index first), remove bad card (compact left) + append replacement.
        arange10_row = arange10.unsqueeze(0)  # (1, 10)
        inf10 = torch.tensor(100, dtype=torch.int64, device=self.device)
        inf54 = torch.tensor(100, dtype=torch.int64, device=self.device)
        for p in (bidder, (bidder + 2) % 4):
            for _ in range(6):
                p_hand = hands[m_idx, p]  # (M, 10)
                is_bad = (p_hand != 0) & (~_is_valid_cards(p_hand, trump))  # (M, 10)
                has_bad = is_bad.any(dim=1)
                if not has_bad.any():
                    break
                deck_valid = (deck != 0) & _is_valid_cards(deck, trump)     # (M, 54)
                has_rep = deck_valid.any(dim=1)
                do_swap = has_bad & has_rep
                if not do_swap.any():
                    break

                bad_slot = torch.where(is_bad, arange10_row, inf10).argmin(dim=1)       # (M,)
                rep_idx = torch.where(deck_valid, arange54_row, inf54).argmin(dim=1)    # (M,)
                rep_card = deck[m_idx, rep_idx]                                          # (M,)

                # Clear replacement from deck
                deck[m_idx, rep_idx] = torch.where(do_swap, zero8, rep_card)

                # Remove bad card from hand, compact left, append replacement at end
                is_bad_slot = (arange10_row == bad_slot.unsqueeze(1)) & do_swap.unsqueeze(1)
                p_hand = torch.where(is_bad_slot, zero8, p_hand)
                p_hand = _compact_last_dim(p_hand, arange10_row)
                append_slot = (p_hand != 0).sum(dim=1).clamp(max=9)
                p_hand[m_idx, append_slot] = torch.where(do_swap, rep_card, p_hand[m_idx, append_slot])
                hands[m_idx, p] = p_hand

        self.hands[mask] = hands
        self.deck[mask] = deck
        self.player_cards_taken[mask] = cards_taken

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------

    def _calculate_rewards(self, newly_done: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Calculate rewards for both teams. Returns (N, 2) float tensor."""
        rewards = torch.zeros(self.N, 2, device=self.device)

        trick_pts = self.last_trick_points.float()  # (N, 2)
        rewards[:, 0] = trick_pts[:, 0] - trick_pts[:, 1]
        rewards[:, 1] = trick_pts[:, 1] - trick_pts[:, 0]

        score_delta = (self.scores - self.scores_before).float()  # (N, 2)
        done_mask = self.done if newly_done is None else newly_done

        if self.reward_mode == "pitch_env":
            # Exact parity with PitchEnv._calculate_reward():
            # trick_pts + score_delta + game-end bonus ±(10 + min(|margin|/5, 10))
            rewards[:, 0] += score_delta[:, 0] - score_delta[:, 1]
            rewards[:, 1] += score_delta[:, 1] - score_delta[:, 0]

            if done_mask.any():
                s = self.scores[done_mask].float()
                margin0 = s[:, 0] - s[:, 1]
                bonus_mag = 10.0 + (margin0.abs() / 5.0).clamp(max=10.0)
                t0_won = self.team_won(0)[done_mask]
                t1_won = self.team_won(1)[done_mask]
                rewards[done_mask, 0] += torch.where(t0_won, bonus_mag, -bonus_mag)
                rewards[done_mask, 1] += torch.where(t1_won, bonus_mag, -bonus_mag)
        else:
            # Default "vec" mode: non-double-counted round-end adjustment + ±100 win bonus
            saved_rs = self._saved_round_scores.float()
            adjustment = score_delta - saved_rs
            rewards[:, 0] += adjustment[:, 0] - adjustment[:, 1]
            rewards[:, 1] += adjustment[:, 1] - adjustment[:, 0]

            if done_mask.any():
                t0_won = self.team_won(0)[done_mask]
                t1_won = self.team_won(1)[done_mask]
                # Tiebreak if neither hit threshold (e.g. 50-round cap): higher score wins
                neither = ~t0_won & ~t1_won
                s = self.scores[done_mask]
                t0_wins = t0_won | (neither & (s[:, 0] > s[:, 1]))
                bonus = torch.where(
                    t0_wins,
                    torch.tensor(100.0, device=self.device),
                    torch.tensor(-100.0, device=self.device),
                )
                rewards[done_mask, 0] += bonus
                rewards[done_mask, 1] -= bonus

        return rewards

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(
        self,
        actions: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step all N games with the given actions.

        actions:     (N,) int tensor of action indices
        active_mask: optional (N,) bool tensor — False freezes that game for this step
        Returns: (observations (N, 161), rewards (N, 2), dones (N,))
        """
        actions = actions.to(torch.int8)

        # Mask out done (and optionally frozen) games so they are complete no-ops
        active = ~self.done
        if active_mask is not None:
            active = active & active_mask
        actions = torch.where(active, actions, torch.tensor(-1, dtype=torch.int8, device=self.device))

        # Save scores for reward calculation
        self.scores_before = self.scores.clone()
        self.last_trick_points.zero_()
        self._saved_round_scores.zero_()

        # Snapshot original phase so no game runs two phase handlers in a single step
        orig_phase = self.phase.clone()
        bid_mask = active & (orig_phase == PHASE_BIDDING)
        suit_mask = active & (orig_phase == PHASE_CHOOSESUIT)
        play_mask = active & (orig_phase == PHASE_PLAYING)

        self._handle_bid(actions, bid_mask)
        self._handle_choose_suit(actions, suit_mask)
        self._handle_play(actions, play_mask)
        round_ended = self._handle_no_valid_play(actions, play_mask)
        self._advance_after_play(actions, play_mask & ~round_ended)

        # Game end is evaluated exclusively inside _end_round() (matching PitchEnv
        # and PitchEngine.ts) so a team already >= win_threshold cannot win
        # mid-auction on a pass or bid before playing out the hand.
        newly_done = self.done & active
        rewards = self._calculate_rewards(newly_done)
        obs, _ = self.get_observations()
        return obs, rewards, self.done.clone()


def rotate_obs_team1_to_team0(obs: torch.Tensor) -> torch.Tensor:
    """Rotate seat- and team-indexed observation fields by -1 mod 4 (swapping
    Team 1 <-> Team 0). Exact symmetry of Auction Pitch: maps any Team 1
    observation (seats 1/3) onto an equivalent canonical Team 0 observation
    (seats 0/2) while leaving seat-relative and team-relative features intact.
    Works for both 141-dim and 161-dim observations.
    """
    o = obs.clone()
    o[:, 68], o[:, 69] = obs[:, 69], obs[:, 68]
    o[:, 70], o[:, 71] = obs[:, 71], obs[:, 70]
    for k in (72, 75, 78, 81):
        non_empty = obs[:, k + 1] > 0
        o[:, k + 2] = torch.where(non_empty, (obs[:, k + 2] + 3) % 4, obs[:, k + 2])
    has_bid = obs[:, 84] > 0
    o[:, 85] = torch.where(has_bid, (obs[:, 85] + 3) % 4, obs[:, 85])
    o[:, 86] = (obs[:, 86] + 3) % 4
    o[:, 87] = (obs[:, 87] + 3) % 4
    o[:, 91:95] = obs[:, [92, 93, 94, 91]]
    return o


# ---------------------------------------------------------------------------
# GPU-Vectorized Rule Bot (100% parity with rule_bot.py)
# ---------------------------------------------------------------------------

def vectorized_rule_bot_actions(
    env: VectorizedPitchEnv,
    masks: Optional[torch.Tensor] = None,
    noise: float = 0.0,
) -> torch.Tensor:
    """Compute rule_bot.pick_action() for all N games in parallel on env.device.

    Matches rule_bot.py deterministically (when noise == 0.0) across all three
    phases: BIDDING, CHOOSESUIT, and PLAYING.
    If noise > 0, each game independently picks a uniform random legal action
    with probability `noise`.
    """
    if masks is None:
        masks = env._get_action_mask()

    N = env.N
    dev = env.device
    game_idx = env._game_idx
    cp = env.current_player.long()
    hand = env.hands[game_idx, cp]            # (N, 10) int8
    is_empty = hand == 0
    h_suit = card_suit(hand)                  # (N, 10) int16
    h_rank = card_rank(hand)                  # (N, 10) int16
    h_pts = env.points_table[h_rank.clamp(0, 15).long()].to(torch.int16)  # (N, 10)

    # Default fallback: first valid action (lowest index where mask == 1)
    actions = masks.to(torch.int16).argmax(dim=1)  # (N,) long

    # Per-suit trump point score for BIDDING and CHOOSESUIT: (N, 4)
    bidding = env.phase == PHASE_BIDDING
    choosing = env.phase == PHASE_CHOOSESUIT
    if (bidding | choosing).any():
        s_vals = env._suits4.view(1, 4, 1)
        s_oj = s_vals ^ 1
        is_s_trump = (~is_empty).unsqueeze(1) & (
            (h_suit.unsqueeze(1) == s_vals)
            | (h_rank.unsqueeze(1) == 11)
            | ((h_rank.unsqueeze(1) == 12) & (h_suit.unsqueeze(1) == s_oj))
        )
        suit_scores = (is_s_trump.to(torch.int16) * h_pts.unsqueeze(1)).sum(dim=2)  # (N, 4)

        if bidding.any():
            best_score = suit_scores.max(dim=1).values  # (N,) int16
            # Start with pass (10) where legal, else fallback
            bid_act = torch.where(masks[:, 10] == 1, torch.full((N,), 10, dtype=torch.long, device=dev), actions)

            # Non-forced bid: best_score >= 5 and best_score > current_bid
            wants_bid = (best_score >= 5) & (best_score > env.current_bid.to(torch.int16))
            desired = (best_score + 6).clamp(max=16).long()  # in [11, 16] when wants_bid
            desired_safe = desired.clamp(11, 16)
            desired_valid = masks[game_idx, desired_safe] == 1
            # Fallback to highest valid bid <= desired (actions 11..16)
            bid_range = torch.arange(11, 17, device=dev).unsqueeze(0)  # (1, 6)
            elig = (masks[:, 11:17] == 1) & (bid_range <= desired.unsqueeze(1))
            has_elig = elig.any(dim=1)
            best_elig = 11 + torch.where(elig, bid_range, torch.tensor(-1, device=dev)).argmax(dim=1)
            chosen_bid = torch.where(desired_valid, desired_safe, torch.where(has_elig, best_elig, bid_act))
            bid_act = torch.where(wants_bid, chosen_bid, bid_act)

            # Dealer forced bid when current_bid == 0 ALWAYS picks 11 (bid 5) — matches rule_bot.py:77-80
            forced = (env.current_player == env.dealer) & (env.current_bid == 0) & (masks[:, 11] == 1)
            bid_act = torch.where(forced, torch.full((N,), 11, dtype=torch.long, device=dev), bid_act)
            actions = torch.where(bidding, bid_act, actions)

        if choosing.any():
            # argmax breaks ties by lowest suit index (0=Hearts .. 3=Spades), matching rule_bot.py
            best_suit = suit_scores.argmax(dim=1)  # (N,)
            suit_act = 19 + best_suit
            suit_valid = masks[game_idx, suit_act] == 1
            # Fallback to first valid in 19..22
            fb_suit = 19 + masks[:, 19:23].to(torch.int16).argmax(dim=1)
            suit_act = torch.where(suit_valid, suit_act, fb_suit)
            actions = torch.where(choosing, suit_act, actions)

    # --- PLAYING ---
    playing = env.phase == PHASE_PLAYING
    if playing.any():
        play_valid = masks[:, :10] == 1       # (N, 10)
        any_play = play_valid.any(dim=1)      # (N,)
        ranks_i = h_rank.to(torch.int32)      # (N, 10)

        # Leading: highest rank among valid cards (tiebreak: lowest slot index)
        lead_scores = torch.where(play_valid, ranks_i, torch.tensor(-1, dtype=torch.int32, device=dev))
        lead_act = lead_scores.argmax(dim=1)

        # Following: find trick winner using rule_bot.py's exact key (is_valid, rank) — no jack tiebreak
        tc = env.trick_cards                  # (N, 4)
        tp = env.trick_players                # (N, 4)
        tc_empty = tc == 0
        trick_empty = tc_empty.all(dim=1)     # (N,)
        tc_valid = _is_valid_cards(tc, env.trump_suit)
        tc_ranks = card_rank(tc).to(torch.int32)
        # Non-empty valid gets 100 + rank; non-empty invalid gets rank; empty gets -1
        trick_key = torch.where(
            tc_empty,
            torch.tensor(-1, dtype=torch.int32, device=dev),
            torch.where(tc_valid, tc_ranks + 100, tc_ranks),
        )
        win_slot = trick_key.argmax(dim=1)
        win_player = tp[game_idx, win_slot]
        win_rank = tc_ranks[game_idx, win_slot]  # (N,) int32
        partner_winning = (~trick_empty) & (win_player >= 0) & ((win_player.long() % 2) == (cp % 2))

        big = torch.tensor(1000, dtype=torch.int32, device=dev)

        # Lowest-rank non-scoring valid card; fallback to lowest-rank valid card
        non_scorer_valid = play_valid & (h_pts == 0)
        has_non_scorer = non_scorer_valid.any(dim=1)
        min_non_scorer = torch.where(non_scorer_valid, ranks_i, big).argmin(dim=1)
        min_any_valid = torch.where(play_valid, ranks_i, big).argmin(dim=1)
        dump_act = torch.where(has_non_scorer, min_non_scorer, min_any_valid)

        # Opponent winning: lowest valid card with rank > winner_rank, else dump_act
        beating = play_valid & (ranks_i > win_rank.unsqueeze(1))
        has_beating = beating.any(dim=1)
        min_beating = torch.where(beating, ranks_i, big).argmin(dim=1)
        opp_win_act = torch.where(has_beating, min_beating, dump_act)

        follow_act = torch.where(partner_winning, dump_act, opp_win_act)
        card_act = torch.where(trick_empty, lead_act, follow_act)
        no_play_act = torch.full((N,), 23, dtype=torch.long, device=dev)
        play_act = torch.where(any_play, card_act, no_play_act)
        actions = torch.where(playing, play_act, actions)

    # Optional noise (replace with uniform random legal action)
    if noise > 0.0:
        noisy = torch.rand(N, device=dev) < noise
        if noisy.any():
            # Sample uniformly among masked-in actions using Gumbel/rand argmax
            rand_scores = torch.where(masks == 1, torch.rand(N, 24, device=dev), torch.tensor(-1.0, device=dev))
            rand_act = rand_scores.argmax(dim=1)
            actions = torch.where(noisy, rand_act, actions)

    return actions


# ---------------------------------------------------------------------------
# GPU-Vectorized diverse heuristic bidders (training opponents)
# ---------------------------------------------------------------------------

def _best_trump_score(env: VectorizedPitchEnv) -> torch.Tensor:
    """(N,) long: the current player's best trump-point total over the 4 suits
    (rule_bot._trump_score_for_suit maximized)."""
    cp = env.current_player.long()
    hand = env.hands[env._game_idx, cp]
    h_suit = card_suit(hand).unsqueeze(1)
    h_rank = card_rank(hand).unsqueeze(1)
    h_pts = env.points_table[card_rank(hand).clamp(0, 15).long()].long().unsqueeze(1)
    s_vals = env._suits4.view(1, 4, 1)
    is_s_trump = (hand != 0).unsqueeze(1) & (
        (h_suit == s_vals) | (h_rank == 11) | ((h_rank == 12) & (h_suit == (s_vals ^ 1)))
    )
    return (is_s_trump.long() * h_pts).sum(dim=2).max(dim=1).values


def vectorized_diverse_bot_actions(
    env: VectorizedPitchEnv,
    profiles: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rule bot with a per-game bidding style (BID_PROFILE_*).

    profiles: (N,) per game, or (N, 4) per absolute seat. Suit choice and card play
    are exactly vectorized_rule_bot_actions; so is bidding for BID_PROFILE_NORMAL and
    for BID_PROFILE_ENDGAME_AGGRO while both teams are below win_threshold - 10.
    "Overcall" styles bid max(5, current_bid + 1) whenever that is <= their target.
    """
    if masks is None:
        masks = env._get_action_mask()
    actions = vectorized_rule_bot_actions(env, masks=masks)

    prof = profiles.to(env.device).long()
    cp = env.current_player.long()
    if prof.dim() == 2:
        prof = prof.gather(1, cp.unsqueeze(1)).squeeze(1)

    best = _best_trump_score(env)
    cur = env.current_bid.long()
    endgame = (env.scores >= env.win_threshold - 10).any(dim=1)
    eg_aggro = (prof == BID_PROFILE_ENDGAME_AGGRO) & endgame
    none = torch.full_like(best, -1)

    # Overcall styles: target bid value (-1 = never bid)
    target = none
    target = torch.where((prof == BID_PROFILE_AGGRO_1) & (best >= 4), (best + 1).clamp(max=10), target)
    target = torch.where((prof == BID_PROFILE_AGGRO_2) & (best >= 3), (best + 2).clamp(max=10), target)
    target = torch.where(prof == BID_PROFILE_MANIAC, torch.where(best >= 6, 8, 7), target)
    eg_target = torch.maximum((best + 1).clamp(max=10), (best + 2).clamp(max=8))
    target = torch.where(eg_aggro & (best >= 4), eg_target, target)
    overcall = (cur + 1).clamp(min=5)
    is_overcall_style = ((prof == BID_PROFILE_AGGRO_1) | (prof == BID_PROFILE_AGGRO_2)
                         | (prof == BID_PROFILE_MANIAC) | eg_aggro)

    # Passive: with 6+ points, bid one under them (rule_bot style, only above current bid)
    passive_target = (best - 1).clamp(min=5)
    passive_bid = (prof == BID_PROFILE_PASSIVE) & (best >= 6) & (passive_target > cur)

    bid_act = torch.full_like(best, 10)
    bid_act = torch.where(is_overcall_style & (overcall <= target), overcall + 6, bid_act)
    bid_act = torch.where(passive_bid, passive_target + 6, bid_act)
    # Dealer may not pass when nobody has bid: forced 5
    bid_act = torch.where((bid_act == 10) & (masks[:, 10] == 0), torch.full_like(bid_act, 11), bid_act)

    override = (env.phase == PHASE_BIDDING) & (is_overcall_style | (prof == BID_PROFILE_PASSIVE))
    return torch.where(override, bid_act, actions)
