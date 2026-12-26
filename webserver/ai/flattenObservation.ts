import { PitchEngine } from "../game/PitchEngine.js";
import { Phase, cardPoints, OFF_JACK_MAP, Suit } from "../game/constants.js";
import type { Card } from "../game/constants.js";

/**
 * Port of train.py flatten_observation() + pitch_env._get_derived_features().
 * Builds the observation dict from the engine state for a given seat,
 * then flattens arrays and scalars in dict-insertion order into a Float32Array.
 *
 * Observation layout (129 floats):
 *   hand          (10,2) = 20   — current player's hand, suit(0-4)+rank
 *   played_cards  (24,2) = 48   — all cards played this round
 *   scores        (2,)   = 2    — team scores
 *   round_scores  (2,)   = 2    — round scores
 *   current_trick (4,3)  = 12   — (suit, rank, seatIndex) per trick card
 *   current_bid          = 1
 *   current_high_bidder  = 1
 *   dealer               = 1
 *   current_player       = 1
 *   trump_suit           = 1    — 0-3 or 4 if no trump
 *   phase                = 1
 *   number_of_rounds_played = 1
 *   player_cards_taken (4,) = 4
 *   action_mask       (24,) = 24
 *   derived_features  (10,) = 10
 *   bid_features      (12,) = 12   — per-suit hand strength (trump pts/count/high)  [129..140]
 *   bid_history_features (16,) = 16 — seat-relative [me, LHO, partner, RHO]:        [141..156]
 *                                     this round's bids (-1 not acted, 0 pass, bid/12),
 *                                     then per seat (bid rate, mean bid/12, set rate)
 *   endgame_features   (4,) = 4    — team-relative points-to-win and final-10 ramps [157..160]
 *   ─────────────────────────
 *   Total:                  161
 */
export function flattenObservation(engine: PitchEngine, seatIndex: number): Float32Array {
  const out = new Float32Array(161);
  let offset = 0;

  // helper to write a card (suit, rank) pair
  function writeCard(card: Card | null) {
    if (card) {
      out[offset++] = card.suit !== null ? card.suit : 4;
      out[offset++] = card.rank;
    } else {
      out[offset++] = 0;
      out[offset++] = 0;
    }
  }

  // hand — pad to 10 cards
  const hand = engine.hands[seatIndex];
  for (let i = 0; i < 10; i++) {
    writeCard(i < hand.length ? hand[i] : null);
  }

  // played_cards — pad to 24
  for (let i = 0; i < 24; i++) {
    writeCard(i < engine.playedCards.length ? engine.playedCards[i] : null);
  }

  // scores (2)
  out[offset++] = engine.scores[0];
  out[offset++] = engine.scores[1];

  // round_scores (2)
  out[offset++] = engine.roundScores[0];
  out[offset++] = engine.roundScores[1];

  // current_trick — pad to 4 entries, each (suit, rank, seatIndex)
  for (let i = 0; i < 4; i++) {
    if (i < engine.currentTrick.length) {
      const entry = engine.currentTrick[i];
      out[offset++] = entry.card.suit !== null ? entry.card.suit : 4;
      out[offset++] = entry.card.rank;
      out[offset++] = entry.seatIndex;
    } else {
      out[offset++] = 0;
      out[offset++] = 0;
      out[offset++] = 0;
    }
  }

  // scalars
  out[offset++] = engine.currentBid;
  out[offset++] = engine.currentHighBidder;
  out[offset++] = engine.dealer;
  out[offset++] = engine.currentPlayer;
  out[offset++] = engine.trumpSuit !== null ? engine.trumpSuit : 4;
  out[offset++] = engine.phase;
  out[offset++] = engine.numberOfRoundsPlayed;

  // player_cards_taken (4)
  for (let i = 0; i < 4; i++) {
    out[offset++] = engine.playerCardsTaken[i];
  }

  // action_mask (24)
  const mask = engine.getActionMask();
  for (let i = 0; i < 24; i++) {
    out[offset++] = mask[i];
  }

  // derived_features (10) — mirrors pitch_env._get_derived_features()
  const isPlaying = engine.phase === Phase.PLAYING;
  const cp = seatIndex;
  const myTeam = cp % 2;

  // Collect trump cards in hand
  const trumpCards: Card[] = isPlaying
    ? hand.filter((c) => engine.isValidPlay(c))
    : [];
  const trumpCount = trumpCards.length;

  // feat 0: trump_card_count
  out[offset++] = isPlaying ? trumpCount / 10.0 : 0.0;

  // feat 1: trump_point_count
  const trumpPts = trumpCards.reduce((sum, c) => sum + cardPoints(c), 0);
  out[offset++] = isPlaying ? trumpPts / 7.0 : 0.0;

  // feat 2: void_in_trump
  out[offset++] = isPlaying ? (trumpCount === 0 ? 1.0 : 0.0) : 0.0;

  // feat 3: highest_trump_rank
  if (isPlaying && trumpCount > 0) {
    const maxRank = Math.max(...trumpCards.map((c) => c.rank));
    out[offset++] = (maxRank - 2) / 13.0;
  } else {
    out[offset++] = 0.0;
  }

  // Find current trick winner (shared by feats 4 and 5).
  // Mirrors pitch_env._get_derived_features: order by (isValidPlay, rank,
  // isJackOfTrump) so the jack of trump outranks the equal-rank off-jack.
  const isJackOfTrump = (card: Card): boolean =>
    card.rank === 12 && card.suit !== null && card.suit === engine.trumpSuit;
  let trickWinnerEntry = isPlaying && engine.currentTrick.length > 0
    ? engine.currentTrick[0]
    : null;
  if (trickWinnerEntry) {
    for (let i = 1; i < engine.currentTrick.length; i++) {
      const challenger = engine.currentTrick[i];
      const cv = engine.isValidPlay(challenger.card) ? 1 : 0;
      const wv = engine.isValidPlay(trickWinnerEntry.card) ? 1 : 0;
      const challengerWins =
        cv !== wv
          ? cv > wv
          : challenger.card.rank !== trickWinnerEntry.card.rank
            ? challenger.card.rank > trickWinnerEntry.card.rank
            : (isJackOfTrump(challenger.card) ? 1 : 0) > (isJackOfTrump(trickWinnerEntry.card) ? 1 : 0);
      if (challengerWins) {
        trickWinnerEntry = challenger;
      }
    }
  }

  // feat 4: can_win_trick — a trump card outranks the winner, or the jack of
  // trump beats the off-jack currently winning.
  if (isPlaying) {
    if (!trickWinnerEntry) {
      out[offset++] = 1.0; // leading
    } else {
      const winner = trickWinnerEntry;
      const canBeat = trumpCards.some(
        (c) => c.rank > winner.card.rank ||
          (isJackOfTrump(c) && engine.isOffJack(winner.card)),
      );
      out[offset++] = canBeat ? 1.0 : 0.0;
    }
  } else {
    out[offset++] = 0.0;
  }

  // feat 5: partner_winning
  if (trickWinnerEntry) {
    out[offset++] = (trickWinnerEntry.seatIndex % 2 === myTeam) ? 1.0 : 0.0;
  } else {
    out[offset++] = 0.0;
  }

  // feat 6: am_high_bidder (always)
  out[offset++] = engine.currentHighBidder === cp ? 1.0 : 0.0;

  // feat 7: bid_deficit (always) — max bid is 12 (double moon)
  const myRoundScore = engine.roundScores[myTeam];
  out[offset++] = Math.max(0, engine.currentBid - myRoundScore) / 12.0;

  // feat 8: tricks_remaining (always) — max hand size is 9 at deal, 6 after fill
  const maxHandSize = Math.max(...engine.hands.map((h) => h.length));
  out[offset++] = maxHandSize / 9.0;

  // feat 9: point_cards_remaining (always)
  const totalScored = engine.roundScores[0] + engine.roundScores[1];
  out[offset++] = 1.0 - Math.min(totalScored, 9) / 9.0;

  // bid_features (12) — per-suit hand strength, mirrors pitch_env._get_bid_features().
  // For each suit: trump points / count / highest rank if that suit were trump.
  for (let s = 0; s < 4; s++) {
    const offJack = OFF_JACK_MAP[s as Suit];
    let pts = 0;
    let cnt = 0;
    let hi = 0;
    for (const c of hand) {
      const isTrump = c.suit === s || c.rank === 11 || (c.rank === 12 && c.suit === offJack);
      if (isTrump) {
        pts += cardPoints(c);
        cnt += 1;
        if (c.rank > hi) hi = c.rank;
      }
    }
    out[offset++] = pts / 10.0;
    out[offset++] = cnt / 9.0;
    out[offset++] = hi > 0 ? (hi - 2) / 13.0 : 0.0;
  }

  // bid_history_features (16) — mirrors pitch_env._get_bid_history_features()
  for (let k = 0; k < 4; k++) {
    const b = engine.currentRoundBids[(cp + k) % 4];
    out[offset++] = b < 0 ? -1.0 : b / 12.0;
  }
  for (let k = 0; k < 4; k++) {
    const s = (cp + k) % 4;
    const vb = engine.seatVoluntaryBids[s];
    out[offset++] = vb / (engine.numberOfRoundsPlayed + 1.0);
    out[offset++] = engine.seatBidSum[s] / (12.0 * Math.max(vb, 1));
    out[offset++] = engine.seatSets[s] / (engine.seatAuctionsWon[s] + 1.0);
  }

  // endgame_features (4) — mirrors pitch_env._get_endgame_features()
  const t = engine.winThreshold;
  const myS = engine.scores[myTeam];
  const oppS = engine.scores[1 - myTeam];
  const clamp01 = (x: number) => Math.min(Math.max(x, 0.0), 1.0);
  out[offset++] = clamp01((t - myS) / t);
  out[offset++] = clamp01((t - oppS) / t);
  out[offset++] = clamp01((myS - (t - 10.0)) / 10.0);
  out[offset++] = clamp01((oppS - (t - 10.0)) / 10.0);

  return out;
}

/**
 * Rotate seat- and team-indexed observation fields by -1 mod 4 (swapping Team 1
 * <-> Team 0). Exact symmetry of Auction Pitch (mirrors
 * vectorized_env.rotate_obs_team1_to_team0): maps any Team 1 observation
 * (seats 1/3) onto an equivalent canonical Team 0 observation (seats 0/2) so
 * models trained on Team 0 play all 4 seats at full strength.
 */
export function rotateObsTeam1ToTeam0(obs: Float32Array): Float32Array {
  const out = new Float32Array(obs);
  // Swap team scores [68,69] and round scores [70,71]
  out[68] = obs[69];
  out[69] = obs[68];
  out[70] = obs[71];
  out[71] = obs[70];
  // Rotate trick card seats at [74, 77, 80, 83] where card slot is non-empty (rank > 0)
  for (const k of [72, 75, 78, 81]) {
    if (obs[k + 1] > 0) {
      out[k + 2] = (obs[k + 2] + 3) % 4;
    }
  }
  // Rotate currentHighBidder (85) only when a bid has been placed (currentBid > 0)
  if (obs[84] > 0) {
    out[85] = (obs[85] + 3) % 4;
  }
  // Rotate dealer (86) and currentPlayer (87)
  out[86] = (obs[86] + 3) % 4;
  out[87] = (obs[87] + 3) % 4;
  // Rotate playerCardsTaken [91..94]: new seat s gets old seat (s + 1) % 4
  out[91] = obs[92];
  out[92] = obs[93];
  out[93] = obs[94];
  out[94] = obs[91];
  return out;
}
