"""
Self-play learning loop — continuous policy improvement through game experience.

How it works
------------
Each iteration:
  1. PLAY  — Generate N games using the CURRENT POLICY (heuristic + optional value net).
  2. LEARN — Extract (board_pattern_features, final_game_score) pairs from every
             decision point in each hand.  The target is the ACTUAL final royalty
             score of the complete hand, not the heuristic's intermediate estimate.
  3. IMPROVE — The improved value net is used as a re-ranker on top of the heuristic.
               Better-ranked actions → better games → better training data → repeat.

Why use final game score (not heuristic score)?
-----------------------------------------------
The old approach trained the value net to predict evaluate_board() — the heuristic's
own score. This is circular: the net can only generalise the heuristic, never exceed
it in quality.

The new approach records the ACTUAL royalty score (0 for fouls) earned by the full
hand. Every board state visited in that hand is labelled with this outcome:
    V(state_after_decision) = final_royalty_score_of_hand

For fouls we use an explicit training penalty of -6 (rather than the true royalty of 0)
to provide a stronger learning signal reflecting the true head-to-head cost of fouling.

This is standard Monte Carlo value estimation — the same principle used in AlphaGo
and AlphaZero. The high variance of individual hands averages out across many games,
and the signal is grounded in REAL game outcomes, so the value net can discover
patterns that the heuristic misses (or penalises incorrectly).

The key insight is that the NUMBER OF DISTINCT PATTERNS is tiny compared to the
number of distinct card configurations. 4c8c9cTc and 2c4c9cJc on the bottom are
essentially the same pattern — 4-card flush draw, no pair.  The 64-dim pattern
encoder (features.py) ensures these configurations map to similar feature vectors,
so the value net generalises across equivalent situations.

Usage
-----
    # First run: warm up with pure heuristic data, then blend in value net
    python scripts/selfplay_learn.py

    # Resume from existing checkpoint
    python scripts/selfplay_learn.py --resume

    # More games per iteration (slower but better data quality)
    python scripts/selfplay_learn.py --games 1000

    # Evaluate a saved checkpoint against heuristic baseline
    python scripts/selfplay_learn.py --eval-only --resume

Press Ctrl+C at any time to save the current checkpoint and exit cleanly.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.poker.cards import full_deck_ids
from backend.poker.features import encode_board_patterns
from backend.poker.initial5 import score_initial5_placement
from backend.poker.ofc_scoring import score_hand, score_vs
from backend.poker.simulate import (
    BoardState,
    LIMITS,
    _enumerate_initial5_actions,
    _final_score_from_state,
    _is_fantasy_land,
)
from backend.poker.fantasy_land import solve_fantasy_land
from backend.poker.cards import full_deck_ids as _full_deck_ids
from backend.poker.synergy import (
    DealAction,
    enumerate_deal_actions,
    _score_deal_action,
    _compute_marginals_for_deal,
    _stage_lambda,
)
from backend.poker.value_net import CKPT_PATH, ENCODE_DIM, BoardValueNet, AverageStrategyNet, encode_board

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    _TORCH = True
except ImportError:
    _TORCH = False


# ---------------------------------------------------------------------------
# Board state encoder
# ---------------------------------------------------------------------------

def encode_from_boardstate(
    state: BoardState,
    round_idx: int,
    *,
    opp_state: Optional["BoardState"] = None,
) -> np.ndarray:
    """Encode a board state using the pattern-based encoder.

    When opp_state is provided the opponent-aware features [128:160] are
    filled, enabling GTO-oriented training.
    """
    opp_top    = opp_state.top    if opp_state is not None else ()
    opp_middle = opp_state.middle if opp_state is not None else ()
    opp_bottom = opp_state.bottom if opp_state is not None else ()
    opp_discard = opp_state.discard if opp_state is not None else ()
    return encode_board_patterns(
        top=state.top,
        middle=state.middle,
        bottom=state.bottom,
        discard=state.discard,
        round_idx=round_idx,
        opp_top=opp_top,
        opp_middle=opp_middle,
        opp_bottom=opp_bottom,
        opp_discard=opp_discard,
    )


# ---------------------------------------------------------------------------
# Policy: heuristic-only (fast, used for warmup and fallback)
# ---------------------------------------------------------------------------

def _softmax_sample(
    candidates: List[Tuple],  # list of (action, score)
    rng: random.Random,
    temperature_fraction: float = 0.5,
    top_k: int = 6,
) -> Any:
    """
    Softmax-sample an action from the top-K candidates weighted by score.
    Higher-scored actions are more likely, but alternatives get explored.
    Returns the sampled action (first element of tuple).
    """
    pool = candidates[:top_k]
    if len(pool) == 1:
        return pool[0][0]
    scores = [float(s) for _, s in pool]
    s_min, s_max = min(scores), max(scores)
    spread = s_max - s_min
    temp = max(spread * temperature_fraction, 1e-6)
    weights = [math.exp((s - s_min) / temp) for s in scores]
    total_w = sum(weights)
    r = rng.random() * total_w
    cumulative = 0.0
    for (act, _), w in zip(pool, weights):
        cumulative += w
        if r <= cumulative:
            return act
    return pool[0][0]


def _heuristic_best_initial5(
    dealt5: Tuple[int, ...],
    explore_eps: float = 0.0,
    rng: Optional[random.Random] = None,
) -> DealAction:
    actions = _enumerate_initial5_actions(dealt5)
    scored = sorted(
        ((a, score_initial5_placement(dealt5, a)) for a in actions),
        key=lambda x: x[1], reverse=True,
    )
    if explore_eps > 0.0 and rng is not None and rng.random() < explore_eps:
        return _softmax_sample(scored, rng)
    return scored[0][0]


def _heuristic_best_action(
    state: BoardState,
    dealt3: Tuple[int, ...],
    explore_eps: float = 0.0,
    rng: Optional[random.Random] = None,
) -> DealAction:
    actions = list(enumerate_deal_actions(
        top=state.top, middle=state.middle, bottom=state.bottom,
        discard=state.discard, deal=dealt3, limits=LIMITS,
    ))
    if not actions:
        return DealAction()
    placed = len(state.top) + len(state.middle) + len(state.bottom)
    opp_lambda = _stage_lambda(placed)
    marginals = _compute_marginals_for_deal(
        top=state.top, middle=state.middle, bottom=state.bottom,
        deal=dealt3, limits=LIMITS,
    )
    scored = sorted(
        (
            (a, _score_deal_action(
                top_before=state.top, middle_before=state.middle, bottom_before=state.bottom,
                discard_before=state.discard, deal=dealt3, act=a,
                limits=LIMITS, opp_lambda=opp_lambda, marginals=marginals,
            ))
            for a in actions
        ),
        key=lambda x: x[1], reverse=True,
    )
    if explore_eps > 0.0 and rng is not None and rng.random() < explore_eps:
        return _softmax_sample(scored, rng)
    return scored[0][0]


# ---------------------------------------------------------------------------
# Exploration helper — flush-biased action for training diversity
# ---------------------------------------------------------------------------

def _max_suit_count(card_ids: Sequence[int]) -> int:
    """Return the count of the most common suit in a list of card IDs."""
    if not card_ids:
        return 0
    from backend.poker.synergy import card_id_to_card  # type: ignore
    counts: dict = {}
    for cid in card_ids:
        s = card_id_to_card(cid).suit
        counts[s] = counts.get(s, 0) + 1
    return max(counts.values())


def _flush_draw_score(state_after: BoardState) -> float:
    """
    Score how good the flush-draw situation is after an action.
    Higher = better flush draw potential in middle + bottom combined.
    Only rewards partial rows (not yet complete) since completed rows
    are already evaluated by the heuristic.
    """
    mid = state_after.middle
    bot = state_after.bottom
    score = 0.0
    if len(mid) < 5:
        ms = _max_suit_count(mid)
        slots = 5 - len(mid)
        if ms + slots >= 5:  # flush still possible
            score += ms * 1.5  # weight middle more (8 royalties vs 4)
    if len(bot) < 5:
        bs = _max_suit_count(bot)
        slots = 5 - len(bot)
        if bs + slots >= 5:  # flush still possible
            score += bs * 1.0
    return score


# ---------------------------------------------------------------------------
# Policy: value-net-assisted (re-ranks heuristic top-K)
# ---------------------------------------------------------------------------

def _vnet_best_initial5(
    dealt5: Tuple[int, ...],
    net: BoardValueNet,
    top_k: int = 9999,
    vnet_weight: float = 0.25,
    explore_eps: float = 0.0,
    epsilon_random: float = 0.0,
    rng: Optional[random.Random] = None,
) -> DealAction:
    """
    Score all ~232 placements with the heuristic, then value net re-ranks ALL of
    them using a blended score:
        combined = (1 - vnet_weight) * h_score_norm + vnet_weight * vnet_pred_norm

    top_k is kept for API compatibility but ignored — we always evaluate every
    candidate so the value net can override even the heuristic's worst-ranked pick.

    epsilon_random: probability of picking a completely random action regardless
    of scores; generates foul examples and extreme configurations for training.
    """
    actions = _enumerate_initial5_actions(dealt5)
    scored = sorted(
        ((a, score_initial5_placement(dealt5, a)) for a in actions),
        key=lambda x: x[1], reverse=True,
    )
    if not scored:
        return actions[0]

    # True epsilon-greedy: pick a random action to generate diverse training data.
    _rng = rng or random
    if epsilon_random > 0.0 and _rng.random() < epsilon_random:
        return _rng.choice(actions)

    h_scores = [s for _, s in scored]
    h_min, h_max = min(h_scores), max(h_scores)
    h_range = max(h_max - h_min, 1e-6)

    # Batch-encode all ~232 candidates and run a single forward pass.
    empty = BoardState()
    states_after = [empty.with_action(act) for act, _ in scored]
    vecs = np.array(
        [encode_from_boardstate(s, round_idx=0) for s in states_after],
        dtype=np.float32,
    )
    v_preds = list(net.predict_batch(vecs))

    v_min, v_max = min(v_preds), max(v_preds)
    v_range = max(v_max - v_min, 1e-6)

    combined_scored = []
    for (act, h_score), v_pred in zip(scored, v_preds):
        h_norm = (h_score - h_min) / h_range
        v_norm = (v_pred - v_min) / v_range
        combined = (1.0 - vnet_weight) * h_norm + vnet_weight * v_norm
        combined_scored.append((act, combined))

    combined_scored.sort(key=lambda x: x[1], reverse=True)

    # Softmax exploration: sample from all candidates weighted by blended score.
    if explore_eps > 0.0 and _rng.random() < explore_eps:
        scores = [s for _, s in combined_scored]
        s_min = min(scores)
        shifted = [max(0.0, s - s_min) for s in scores]
        temperature = max(0.1, (max(scores) - s_min) * 0.5)
        weights = [math.exp(s / temperature) for s in shifted]
        total_w = sum(weights)
        r = _rng.random() * total_w
        cumulative = 0.0
        for act, w in zip([a for a, _ in combined_scored], weights):
            cumulative += w
            if r <= cumulative:
                return act

    return combined_scored[0][0]


def _vnet_best_action(
    state: BoardState,
    dealt3: Tuple[int, ...],
    net: BoardValueNet,
    round_idx: int,
    top_k: int = 100,
    vnet_weight: float = 0.25,
    explore_eps: float = 0.0,
    epsilon_random: float = 0.0,
    rng: Optional[random.Random] = None,
) -> DealAction:
    """
    Heuristic pre-filters to top_k candidates (default 100), then the value net
    re-ranks them using a blended score.

    epsilon_random: probability of picking a completely random legal action to
    generate diverse training data including foul configurations.
    explore_eps: probability of softmax-sampling from the top-K heuristic
    candidates weighted by score, exploring suboptimal moves proportionally.
    """
    actions = list(enumerate_deal_actions(
        top=state.top, middle=state.middle, bottom=state.bottom,
        discard=state.discard, deal=dealt3, limits=LIMITS,
    ))
    if not actions:
        return DealAction()

    _rng = rng or random

    # True epsilon-greedy: pick a random action to generate diverse training data.
    if epsilon_random > 0.0 and _rng.random() < epsilon_random:
        return _rng.choice(actions)

    placed = len(state.top) + len(state.middle) + len(state.bottom)
    opp_lambda = _stage_lambda(placed)
    marginals = _compute_marginals_for_deal(
        top=state.top, middle=state.middle, bottom=state.bottom,
        deal=dealt3, limits=LIMITS,
    )

    scored = sorted(
        (
            (a, _score_deal_action(
                top_before=state.top, middle_before=state.middle, bottom_before=state.bottom,
                discard_before=state.discard, deal=dealt3, act=a,
                limits=LIMITS, opp_lambda=opp_lambda, marginals=marginals,
            ))
            for a in actions
        ),
        key=lambda x: x[1], reverse=True,
    )
    candidates = scored[:top_k]

    # Softmax temperature sampling: with probability explore_eps, sample
    # from the top-K candidates weighted by score rather than always picking #1.
    if explore_eps > 0.0 and _rng.random() < explore_eps:
        scores = [s for _, s in candidates]
        s_min = min(scores)
        shifted = [max(0.0, s - s_min) for s in scores]
        temperature = max(1.0, (max(scores) - s_min) * 0.5)
        weights = [math.exp(s / temperature) for s in shifted]
        total_w = sum(weights)
        r = _rng.random() * total_w
        cumulative = 0.0
        for (act, _), w in zip(candidates, weights):
            cumulative += w
            if r <= cumulative:
                return act
        return candidates[0][0]

    h_scores = [s for _, s in candidates]
    h_min, h_max = min(h_scores), max(h_scores)
    h_range = max(h_max - h_min, 1e-6)

    # Batch-encode all top_k candidates and run a single forward pass.
    next_round = min(4, round_idx + 1)
    vecs = np.array(
        [encode_from_boardstate(state.with_action(act), round_idx=next_round)
         for act, _ in candidates],
        dtype=np.float32,
    )
    v_preds = list(net.predict_batch(vecs))

    v_min, v_max = min(v_preds), max(v_preds)
    v_range = max(v_max - v_min, 1e-6)

    best_act = candidates[0][0]
    best_combined = float("-inf")
    for (act, h_score), v_pred in zip(candidates, v_preds):
        h_norm = (h_score - h_min) / h_range
        v_norm = (v_pred - v_min) / v_range
        combined = (1.0 - vnet_weight) * h_norm + vnet_weight * v_norm
        if combined > best_combined:
            best_combined = combined
            best_act = act

    return best_act


# ---------------------------------------------------------------------------
# Game runner — collects (state_vec, final_score) pairs
# ---------------------------------------------------------------------------

def play_one_hand(
    seed: int,
    hand_index: int,
    *,
    net: Optional[BoardValueNet] = None,
    vnet_top_k: int = 100,
    vnet_weight: float = 0.25,
    epsilon_random: float = 0.0,
) -> Tuple[BoardState, int, bool, List[Tuple[np.ndarray, float]]]:
    """
    Play one complete hand and return training data.

    Returns
    -------
    (final_state, final_score, fouled, training_pairs)

    training_pairs = list of (pattern_feature_vec, final_game_score) tuples.

    Round 0: value net evaluates ALL ~232 candidates (not just heuristic top-K).
    Rounds 1-4: heuristic pre-filters to vnet_top_k=100, value net re-ranks.
    epsilon_random: probability of picking a completely random action for
    training diversity; generates foul examples the greedy policy avoids.
    """
    rng = random.Random((seed + hand_index) & 0xFFFFFFFF)
    deck = list(full_deck_ids())
    rng.shuffle(deck)
    dealt5 = tuple(deck[:5])
    rounds = tuple(tuple(deck[5 + 3 * i: 5 + 3 * (i + 1)]) for i in range(4))

    state = BoardState()
    # Collect pattern vectors at each decision point; label them with final score at the end.
    state_vecs: List[np.ndarray] = []

    # Round 0: place initial 5 cards — value net sees ALL ~232 placements
    if net is not None:
        act = _vnet_best_initial5(dealt5, net, vnet_weight=vnet_weight,
                                  epsilon_random=epsilon_random)
    else:
        act = _heuristic_best_initial5(dealt5)
    state = state.with_action(act)
    state_vecs.append(encode_from_boardstate(state, round_idx=1))

    # Rounds 1–4: receive 3 cards, place 2, discard 1
    for i, dealt3 in enumerate(rounds, start=1):
        if net is not None:
            act = _vnet_best_action(state, dealt3, net, round_idx=i,
                                    top_k=vnet_top_k, vnet_weight=vnet_weight,
                                    epsilon_random=epsilon_random)
        else:
            act = _heuristic_best_action(state, dealt3)
        state = state.with_action(act)
        state_vecs.append(encode_from_boardstate(state, round_idx=min(4, i + 1)))

    # Get actual final game score (royalties sum; 0 for foul per correct rule)
    final_score_int, fouled, _ = _final_score_from_state(state)
    final_score = float(final_score_int)

    # Label every decision point with the actual final score
    training_pairs: List[Tuple[np.ndarray, float]] = [
        (vec, final_score) for vec in state_vecs
    ]

    return state, int(final_score_int), bool(fouled), training_pairs


# ---------------------------------------------------------------------------
# 1v1 game runner — proper head-to-head scoring
# ---------------------------------------------------------------------------

def _build_board(
    dealt5: Tuple[int, ...],
    rounds: Tuple[Tuple[int, ...], ...],
    *,
    net: Optional[BoardValueNet] = None,
    avg_net: Optional["AverageStrategyNet"] = None,
    nfsp_eta: float = 0.0,
    vnet_top_k: int = 100,
    vnet_weight: float = 0.25,
    explore_eps: float = 0.0,
    epsilon_random: float = 0.0,
    rng: Optional[random.Random] = None,
) -> Tuple[BoardState, List[Tuple[BoardState, int]]]:
    """
    Build a single board using the current policy.

    Returns (final_state, snapshots) where snapshots is a list of
    (board_state_after_decision, round_idx) tuples, one per decision point.
    Encoding is deferred so the caller can inject opponent context before
    converting to feature vectors (opponent-aware GTO encoding).

    Round 0: value net evaluates ALL ~232 candidates (vnet_top_k ignored for R0).
    Rounds 1-4: heuristic pre-filters to vnet_top_k, value net re-ranks.
    epsilon_random: probability of picking a completely random action (any round).

    NFSP mixing (nfsp_eta > 0):
        With probability nfsp_eta, use the avg_net (average strategy) instead of net
        (best-response) for this player's decisions. The average strategy converges
        toward Nash equilibrium as iterations grow, unlike the best-response which
        can cycle.  When avg_net is None or nfsp_eta == 0, this is ignored.
    """
    state = BoardState()
    snapshots: List[Tuple[BoardState, int]] = []

    _rng = rng or random
    use_avg = (avg_net is not None and nfsp_eta > 0.0
               and _rng.random() < nfsp_eta)
    policy_net = avg_net if use_avg else net

    if policy_net is not None:
        act = _vnet_best_initial5(dealt5, policy_net, vnet_weight=vnet_weight,
                                  explore_eps=explore_eps, epsilon_random=epsilon_random, rng=rng)
    else:
        act = _heuristic_best_initial5(dealt5, explore_eps=explore_eps, rng=rng)
    state = state.with_action(act)
    snapshots.append((state, 1))

    for i, dealt3 in enumerate(rounds, start=1):
        if policy_net is not None:
            act = _vnet_best_action(state, dealt3, policy_net, round_idx=i,
                                    top_k=vnet_top_k, vnet_weight=vnet_weight,
                                    explore_eps=explore_eps, epsilon_random=epsilon_random, rng=rng)
        else:
            act = _heuristic_best_action(state, dealt3, explore_eps=explore_eps, rng=rng)
        state = state.with_action(act)
        snapshots.append((state, min(4, i + 1)))

    return state, snapshots


def _encode_snapshots(
    snapshots: List[Tuple[BoardState, int]],
    opp_state: Optional[BoardState] = None,
) -> List[np.ndarray]:
    """Convert (BoardState, round_idx) snapshots to feature vectors.

    When opp_state is provided the GTO opponent features [128:160] are filled
    using the opponent's FINAL board. This is an approximation: the opponent's
    complete board is used as context for all of this player's decision points,
    which teaches the net "what does this position look like against an opponent
    who ended up with X board?" rather than the causal round-by-round view.
    """
    return [
        encode_from_boardstate(s, r_idx, opp_state=opp_state)
        for s, r_idx in snapshots
    ]


def _compute_1v1_net(p_score, b_score, vs: dict) -> Tuple[float, float]:
    """
    Compute net head-to-head units won/lost for each player this hand.

    Returns (p1_net, p2_net) where p1_net = -p2_net (zero-sum).

    Formula for neither-foul case:
        p1_net = (p1_rows + p1_scoop_bonus - p2_rows - p2_scoop_bonus)
                 + (p1_royalties - p2_royalties)

    Foul cases handled by score_vs():
        - both foul:  p1_net = p2_net = 0  (not -6!)
        - p1 fouls:   p1 gets 0 rows/scoop, p2 gets 6; p1 gets 0 royalties
        - p2 fouls:   vice-versa
    """
    p_foul = vs["detail"]["player_foul"]
    b_foul = vs["detail"]["bot_foul"]

    p1_roy = float(p_score.score) if not p_foul else 0.0
    p2_roy = float(b_score.score) if not b_foul else 0.0

    if p_foul and b_foul:
        return 0.0, 0.0

    p1_row_pts = float(vs["player"]["total"])
    p2_row_pts = float(vs["bot"]["total"])
    p1_net = (p1_row_pts - p2_row_pts) + (p1_roy - p2_roy)
    return p1_net, -p1_net


def play_one_game_1v1(
    seed: int,
    hand_index: int,
    *,
    net: Optional[BoardValueNet] = None,
    avg_net: Optional["AverageStrategyNet"] = None,
    nfsp_eta: float = 0.0,
    vnet_top_k: int = 100,
    vnet_weight: float = 0.25,
    explore_eps: float = 0.0,
    epsilon_random: float = 0.0,
    fl_bonus: float = 0.0,
) -> Tuple[
    Tuple[BoardState, bool, int, bool],  # p1: (state, fouled, solo_score, fl_achieved)
    Tuple[BoardState, bool, int, bool],  # p2: (state, fouled, solo_score, fl_achieved)
    List[Tuple[np.ndarray, float, float]],  # training pairs: (vec, target, weight)
    Tuple[float, float],                    # (p1_net, p2_net)
]:
    """
    Play one 1v1 game on identical cards.

    P1 = model under training: uses heuristic + value net (when available),
         explores softly to generate diverse training data.
         NFSP: with probability nfsp_eta, uses avg_net (average strategy) instead
         of net (best response). The average strategy converges to Nash over iterations.
    P2 = fixed heuristic baseline: pure greedy heuristic, no value net,
         no exploration. Serves as the stable reference to measure P1's growth.

    Both players receive the SAME cards so the only difference is placement
    strategy. P1 beating P2 is the primary measure of progress.
    """
    rng = random.Random((seed + hand_index) & 0xFFFFFFFF)
    deck = list(full_deck_ids())
    rng.shuffle(deck)

    shared_dealt5 = tuple(deck[0:5])
    shared_rounds = tuple(tuple(deck[5 + 3 * i: 8 + 3 * i]) for i in range(4))

    p1_rng = random.Random((seed + hand_index + 11111) & 0xFFFFFFFF)

    # P1: model under training — uses vnet (or avg_net with prob nfsp_eta).
    # Exploration ensures P1 doesn't always play identical boards to P2,
    # which would give zero training signal on shared cards.
    p1_state, p1_snaps = _build_board(
        shared_dealt5, shared_rounds,
        net=net, avg_net=avg_net, nfsp_eta=nfsp_eta,
        vnet_top_k=vnet_top_k, vnet_weight=vnet_weight,
        explore_eps=explore_eps, epsilon_random=epsilon_random, rng=p1_rng,
    )
    # P2: fixed heuristic baseline — always greedy, never uses the value net.
    # This is the bot P1 is trying to beat. It provides a stable reference point.
    p2_state, p2_snaps = _build_board(
        shared_dealt5, shared_rounds, net=None,
        explore_eps=0.0, epsilon_random=0.0, rng=None,
    )

    # Encode with opponent context (GTO: see both boards in feature vector).
    p1_vecs = _encode_snapshots(p1_snaps, opp_state=p2_state)
    p2_vecs = _encode_snapshots(p2_snaps, opp_state=p1_state)

    # Local aliases for backwards-compatibility with the rest of this function
    p1_dealt5, p1_rounds = shared_dealt5, shared_rounds
    p2_dealt5, p2_rounds = shared_dealt5, shared_rounds

    # Solo scoring (for foul detection and royalty stats)
    p1_score = score_hand(list(p1_state.top), list(p1_state.middle), list(p1_state.bottom))
    p2_score = score_hand(list(p2_state.top), list(p2_state.middle), list(p2_state.bottom))

    # Head-to-head scoring
    vs = score_vs(
        player_top=list(p1_state.top),
        player_middle=list(p1_state.middle),
        player_bottom=list(p1_state.bottom),
        bot_top=list(p2_state.top),
        bot_middle=list(p2_state.middle),
        bot_bottom=list(p2_state.bottom),
    )

    p1_net, p2_net = _compute_1v1_net(p1_score, p2_score, vs)

    # FL bonus: when a player achieves Fantasy Land (QQ+ or trips on top, no foul),
    # they earn an extra fl_bonus credit representing the expected value of the
    # next-hand FL play (13 cards, much higher royalties).
    p1_fl = fl_bonus if (not p1_score.foul and fl_bonus > 0 and _is_fantasy_land(list(p1_state.top))) else 0.0
    p2_fl = fl_bonus if (not p2_score.foul and fl_bonus > 0 and _is_fantasy_land(list(p2_state.top))) else 0.0

    # Training target: actual 1v1 net score (rows + scoop + royalty_delta vs opponent)
    # plus the FL bonus. This directly optimizes the quantity we care about — margin
    # over the specific opponent — rather than solo royalties, which can be maximized
    # without winning rows. p1_net already accounts for one-sided foul penalties
    # (the fouling player gets -6 from row/scoop loss, not just 0 royalties).
    # Scale: p1_net ranges roughly -15..+15 (rows+scoop: -6..+6, royalties: -15..+15).
    p1_target = p1_net + p1_fl
    p2_target = p2_net + p2_fl

    # Winner-weighting: upweight the player that found the better 1v1 placement (2x)
    # and downweight the loser (0.5x). Both foul = equal weight. Foul boards get
    # extra weight so the net internalises the penalty regardless of opponent outcome.
    if p1_target > p2_target + 1.0:
        p1_weight, p2_weight = 2.0, 0.5
    elif p2_target > p1_target + 1.0:
        p1_weight, p2_weight = 0.5, 2.0
    else:
        p1_weight = p2_weight = 1.0
    if p1_score.foul:
        p1_weight *= 1.5
    if p2_score.foul:
        p2_weight *= 1.5

    training_pairs: List[Tuple[np.ndarray, float, float]] = (
        [(vec, p1_target, p1_weight) for vec in p1_vecs] +
        [(vec, p2_target, p2_weight) for vec in p2_vecs]
    )

    p1_fl_achieved = bool(not p1_score.foul and _is_fantasy_land(list(p1_state.top)))
    p2_fl_achieved = bool(not p2_score.foul and _is_fantasy_land(list(p2_state.top)))

    # Simulate actual FL hands when FL is achieved.
    # Deal 14 cards, solve optimally, add FL board → FL royalties as training data.
    # This teaches the net what high-value FL boards look like and raises the FL
    # training signal beyond just the fl_bonus approximation.
    fl_extra_pairs: List[Tuple[np.ndarray, float]] = []
    used_card_ids = (
        set(p1_state.top) | set(p1_state.middle) | set(p1_state.bottom) | set(p1_state.discard) |
        set(p2_state.top) | set(p2_state.middle) | set(p2_state.bottom) | set(p2_state.discard)
    )
    remaining_deck = [c for c in _full_deck_ids() if c not in used_card_ids]

    # Deal FL cards — when both players achieved FL, give them the SAME 14 cards
    # so the training signal reflects placement quality, not card luck.
    fl_rng = random.Random((seed + hand_index + 7777) & 0xFFFFFFFF)
    fl_deck = remaining_deck[:]
    fl_rng.shuffle(fl_deck)
    shared_fl14 = fl_deck[:14] if len(fl_deck) >= 14 else []

    for achieved in [p1_fl_achieved, p2_fl_achieved]:
        if not achieved or len(shared_fl14) < 14:
            continue
        try:
            fl_sol = solve_fantasy_land(shared_fl14)
            fl_state_obj = BoardState(
                top=tuple(fl_sol.top),
                middle=tuple(fl_sol.middle),
                bottom=tuple(fl_sol.bottom),
                discard=(fl_sol.discard,),
            )
            fl_vec = encode_from_boardstate(fl_state_obj, round_idx=4)
            # FL boards are high-value positive examples — upweight them
            fl_extra_pairs.append((fl_vec, float(fl_sol.total_royalties), 2.0))
        except Exception:
            pass

    if fl_extra_pairs:
        training_pairs = training_pairs + fl_extra_pairs

    # p1_solo / p2_solo stored as actual royalties (0 for foul).
    # Win/loss determination in generate_batch uses p1_net (true head-to-head), not these.
    p1_info = (p1_state, bool(p1_score.foul), int(p1_score.score), bool(p1_fl_achieved))
    p2_info = (p2_state, bool(p2_score.foul), int(p2_score.score), bool(p2_fl_achieved))
    return p1_info, p2_info, training_pairs, (p1_net, p2_net)


# ---------------------------------------------------------------------------
# Multiprocessing worker infrastructure
# ---------------------------------------------------------------------------

# Module-level reference — populated by _init_worker in each spawned process.
_worker_net: Optional[BoardValueNet] = None


def _init_worker(net_bytes: bytes, score_mean: float, score_std: float) -> None:
    """
    Pool initializer: reconstruct the value net once per worker process.
    When net_bytes is empty the worker runs heuristic-only (net=None).
    """
    global _worker_net
    if not net_bytes:
        _worker_net = None
        return
    try:
        import torch as _torch
        buf = io.BytesIO(net_bytes)
        state = _torch.load(buf, map_location="cpu", weights_only=False)
        _worker_net = BoardValueNet()
        _worker_net.load_state_dict(state["state_dict"])
        _worker_net.score_mean = float(score_mean)
        _worker_net.score_std  = float(score_std)
        _worker_net.eval()
    except Exception:
        _worker_net = None


def _game_worker(args: tuple):
    """Worker function: play one 1v1 game. Called inside Pool.map()."""
    seed, hand_index, vnet_top_k, vnet_weight, explore_eps, epsilon_random, fl_bonus = args
    return play_one_game_1v1(
        seed, hand_index,
        net=_worker_net,
        vnet_top_k=vnet_top_k,
        vnet_weight=vnet_weight,
        explore_eps=explore_eps,
        epsilon_random=epsilon_random,
        fl_bonus=fl_bonus,
    )


def generate_batch(
    n_games: int,
    seed: int,
    *,
    net: Optional[BoardValueNet] = None,
    avg_net: Optional["AverageStrategyNet"] = None,
    nfsp_eta: float = 0.0,
    vnet_top_k: int = 100,
    vnet_weight: float = 0.25,
    explore_eps: float = 0.0,
    epsilon_random: float = 0.0,
    fl_bonus: float = 0.0,
    n_workers: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Generate n_games 1v1 games and collect (pattern_features, target, weight) triples.

    P1 = heuristic + value net (the model being trained).
         NFSP: with probability nfsp_eta, uses avg_net (average strategy) for P1.
    P2 = fixed greedy heuristic baseline.

    Stats are tracked separately per player so we can measure P1 improvement
    against the stable P2 baseline. Win rate is the headline metric.

    Returns (vecs, targets, weights, stats).
    """
    all_vecs: List[np.ndarray] = []
    all_targets: List[float] = []
    all_weights: List[float] = []

    # Per-player counters
    p1_fouls = p2_fouls = 0
    p1_score_sum = p2_score_sum = 0.0
    p1_royalty_sum = p2_royalty_sum = 0.0
    p1_nonfoul = p2_nonfoul = 0
    p1_fl = p2_fl = 0
    p1_wins = p2_wins = draws = 0
    net_magnitude_sum = 0.0
    p1_net_sum = p2_net_sum = 0.0

    # Build arg tuples for all games (used by both serial and parallel paths).
    game_args = [
        (seed, i, vnet_top_k, vnet_weight, explore_eps, epsilon_random, fl_bonus)
        for i in range(n_games)
    ]

    # Note: multiprocessing workers don't support avg_net (NFSP mixing) — they run
    # best-response only. NFSP mixing is only active in the single-worker path.
    # This is intentional: NFSP eta is typically small (0.10) so most games are
    # best-response anyway, and the workers serialise/deserialise only one net.
    if n_workers > 1 and n_games >= n_workers:
        # Serialize the current net state so each worker can reconstruct it.
        if net is not None and _TORCH:
            buf = io.BytesIO()
            import torch as _torch
            _torch.save({"state_dict": net.state_dict()}, buf)
            net_bytes = buf.getvalue()
            s_mean, s_std = float(net.score_mean), float(net.score_std)
        else:
            net_bytes, s_mean, s_std = b"", 0.0, 1.0

        with mp.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(net_bytes, s_mean, s_std),
        ) as pool:
            results = pool.map(_game_worker, game_args)
    else:
        results = [
            play_one_game_1v1(
                seed, i,
                net=net, avg_net=avg_net, nfsp_eta=nfsp_eta,
                vnet_top_k=vnet_top_k, vnet_weight=vnet_weight,
                explore_eps=explore_eps, epsilon_random=epsilon_random, fl_bonus=fl_bonus,
            )
            for i in range(n_games)
        ]

    for p1_info, p2_info, pairs, (p1_net, p2_net) in results:
        _, p1_fouled, p1_solo, p1_fl_achieved = p1_info
        _, p2_fouled, p2_solo, p2_fl_achieved = p2_info

        # P1 stats — foul earns 0 royalties (correct rule)
        p1_score_sum += float(p1_solo)  # p1_solo is 0 when fouled
        if p1_fouled:
            p1_fouls += 1
        else:
            p1_royalty_sum += float(p1_solo)
            p1_nonfoul += 1
        if p1_fl_achieved:
            p1_fl += 1

        # P2 stats — foul earns 0 royalties (correct rule)
        p2_score_sum += float(p2_solo)  # p2_solo is 0 when fouled
        if p2_fouled:
            p2_fouls += 1
        else:
            p2_royalty_sum += float(p2_solo)
            p2_nonfoul += 1
        if p2_fl_achieved:
            p2_fl += 1

        # Head-to-head result: use the true 1v1 net (score_vs rules).
        # p1_net > 0 → P1 wins more rows + royalties than P2.
        # Correctly handles one-sided fouls: fouler gets 0, winner gets 6 row pts.
        if p1_net > 0.5:
            p1_wins += 1
        elif p1_net < -0.5:
            p2_wins += 1
        else:
            draws += 1

        p1_net_sum += p1_net
        p2_net_sum += p2_net
        net_magnitude_sum += abs(p1_net)

        for vec, target, weight in pairs:
            all_vecs.append(vec)
            all_targets.append(target)
            all_weights.append(weight)

    stats = {
        "n_games": n_games,
        # P1 (model under training)
        "p1_foul_pct":    100.0 * p1_fouls / max(1, n_games),
        "p1_avg_score":   p1_score_sum / max(1, n_games),
        "p1_roy_nonfoul": p1_royalty_sum / max(1, p1_nonfoul),
        "p1_fl_pct":      100.0 * p1_fl / max(1, n_games),
        # P2 (fixed heuristic baseline)
        "p2_foul_pct":    100.0 * p2_fouls / max(1, n_games),
        "p2_avg_score":   p2_score_sum / max(1, n_games),
        "p2_roy_nonfoul": p2_royalty_sum / max(1, p2_nonfoul),
        "p2_fl_pct":      100.0 * p2_fl / max(1, n_games),
        # Head-to-head
        "p1_win_pct":  100.0 * p1_wins / max(1, n_games),
        "p2_win_pct":  100.0 * p2_wins / max(1, n_games),
        "draw_pct":    100.0 * draws   / max(1, n_games),
        "p1_total_net": p1_net_sum,
        "p2_total_net": p2_net_sum,
        # Legacy combined keys (used by eval-only path and baseline comparison)
        "avg_score":             (p1_score_sum + p2_score_sum) / max(1, 2 * n_games),
        "avg_royalties_nonfoul": (p1_royalty_sum + p2_royalty_sum) / max(1, p1_nonfoul + p2_nonfoul),
        "foul_pct":              100.0 * (p1_fouls + p2_fouls) / max(1, 2 * n_games),
        "fl_pct":                100.0 * (p1_fl + p2_fl) / max(1, 2 * n_games),
        "avg_net_magnitude":     net_magnitude_sum / max(1, n_games),
        "n_samples":             len(all_vecs),
    }
    return (
        np.array(all_vecs, dtype=np.float32),
        np.array(all_targets, dtype=np.float32),
        np.array(all_weights, dtype=np.float32),
        stats,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(
    net: BoardValueNet,
    optimizer: "optim.Optimizer",
    states: np.ndarray,
    scores: np.ndarray,
    score_mean: float,
    score_std: float,
    batch_size: int = 256,
    sample_weights: Optional[np.ndarray] = None,
) -> float:
    """One full pass over the data. Returns average weighted MSE loss."""
    scores_norm = (scores - score_mean) / (score_std + 1e-8)
    X = torch.from_numpy(states)
    y = torch.from_numpy(scores_norm)

    if sample_weights is not None:
        W = torch.from_numpy(sample_weights.astype(np.float32))
        dataset = TensorDataset(X, y, W)
    else:
        dataset = TensorDataset(X, y)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    net.train()
    total_loss = 0.0
    n_batches = 0

    if sample_weights is not None:
        for xb, yb, wb in loader:
            optimizer.zero_grad()
            pred = net(xb)
            raw_loss = (pred - yb) ** 2
            loss = (wb * raw_loss).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
    else:
        criterion = nn.MSELoss()
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = net(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

    net.eval()
    return total_loss / max(n_batches, 1)


def train_avg_strategy_epoch(
    avg_net: "AverageStrategyNet",
    optimizer: "optim.Optimizer",
    states: np.ndarray,
    br_scores: np.ndarray,
    score_mean: float,
    score_std: float,
    batch_size: int = 512,
) -> float:
    """
    One pass of NFSP supervised learning for the average strategy network.

    The average strategy network is trained to predict the best-response
    network's CHOSEN action value, averaged over all historical iterations.
    This is the key NFSP invariant: the average strategy converges to Nash
    as the number of iterations grows.

    Unlike the best-response training (which uses recent data only), the
    average strategy is trained on ALL accumulated historical data — the
    larger the buffer, the closer to the true time-average strategy.
    """
    scores_norm = (br_scores - score_mean) / (score_std + 1e-8)
    X = torch.from_numpy(states)
    y = torch.from_numpy(scores_norm.astype(np.float32))

    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
    criterion = nn.MSELoss()

    avg_net.train()
    total_loss = 0.0
    n_batches = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = avg_net(xb)
        loss = criterion(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(avg_net.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1

    avg_net.eval()
    return total_loss / max(n_batches, 1)


def evaluate_net(
    net: BoardValueNet,
    states: np.ndarray,
    scores: np.ndarray,
) -> dict:
    """Compute MAE and rank correlation on a held-out set."""
    X = torch.from_numpy(states)
    with torch.no_grad():
        raw = net(X).numpy()
    preds = raw * net.score_std + net.score_mean
    mae = float(np.mean(np.abs(preds - scores)))

    try:
        from scipy.stats import spearmanr
        corr, _ = spearmanr(preds, scores)
        corr_val = float(corr)
    except Exception:
        corr_val = float("nan")

    return {"mae": mae, "spearman_r": corr_val}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Continuous self-play learning loop — trains on REAL game outcomes."
    )
    ap.add_argument("--games", type=int, default=500,
                    help="Games to generate per iteration (default 500)")
    ap.add_argument("--iters", type=int, default=0,
                    help="Max iterations (0 = run until Ctrl+C)")
    ap.add_argument("--warmup", type=int, default=5,
                    help="Iterations of pure heuristic before blending in value net")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="Learning rate — 1e-4 suits the larger residual network (~1.8 M params)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=8,
                    help="Training epochs per iteration (8 for more weight updates with larger batch)")
    ap.add_argument("--keep-iters", type=int, default=5,
                    help="Keep data from last N iterations (5 = fresher buffer, avoids anchoring to early bad data)")
    ap.add_argument("--vnet-top-k", type=int, default=100,
                    help="Heuristic shortlist size for value-net re-ranking in Rounds 1-4 (Round 0 always evaluates all ~232)")
    ap.add_argument("--explore-eps", type=float, default=0.40,
                    help="P1 softmax-exploration rate during training (0.40=recommended). "
                         "P1 always explores at least 20%% even during warmup so boards differ from greedy P2.")
    ap.add_argument("--epsilon-random", type=float, default=0.05,
                    help="P1 true-random action probability (generates foul/edge-case examples for training; default 0.05)")
    ap.add_argument("--vnet-weight-max", type=float, default=0.50,
                    help="Maximum value-net blend weight (default 0.50; try 0.65-0.70 to push past plateau)")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from existing checkpoint (default: start fresh)")
    ap.add_argument("--resume-at-max", action="store_true",
                    help="When resuming, skip the weight ramp and start at --vnet-weight-max immediately")
    ap.add_argument("--fl-bonus", type=float, default=8.0,
                    help="Extra training-target bonus for achieving Fantasy Land (QQ+ or trips on top). "
                         "Represents expected future value of the FL hand. Default 8.0.")
    ap.add_argument("--eval-only", action="store_true",
                    help="Load checkpoint and run evaluation games, then exit")
    ap.add_argument("--ckpt", type=str, default=str(CKPT_PATH),
                    help="Checkpoint path")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel worker processes for game generation (default 1; "
                         "set to os.cpu_count() for maximum throughput). "
                         "Requires spawn-safe code — works on Windows and Linux.")
    ap.add_argument("--nfsp-eta", type=float, default=0.10,
                    help="NFSP mixing rate: probability of using average strategy network instead "
                         "of best-response for P1 decisions (0 = pure best-response, 0.10 default). "
                         "The average strategy converges toward Nash equilibrium over iterations. "
                         "Set to 0 to disable NFSP and use pure best-response training.")
    args = ap.parse_args()

    if not _TORCH:
        print("ERROR: PyTorch is required. Install with:  pip install torch")
        sys.exit(1)

    ckpt_path = Path(args.ckpt)
    best_ckpt_path = ckpt_path.with_name("value_net_best.pt")
    avg_ckpt_path = ckpt_path.with_name("avg_strategy_net.pt")
    meta_path = ckpt_path.with_suffix(".meta.json")

    _saved_vnet_iters = 0  # restored from sidecar on resume

    if args.resume and ckpt_path.exists():
        print(f"Resuming from {ckpt_path}")
        try:
            net = BoardValueNet.load(ckpt_path)
        except ValueError as dim_err:
            print(f"  [WARN]  {dim_err}")
            print("  Old checkpoint is incompatible with the new 160-dim encoder (GTO upgrade).")
            print("  Starting fresh with new architecture.")
            net = BoardValueNet()
            net.eval()
        optimizer = optim.Adam(net.parameters(), lr=args.lr)
        start_iter = 1
        # Confirm exactly what was loaded
        total_params     = sum(p.numel() for p in net.parameters())
        trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        file_kb          = ckpt_path.stat().st_size / 1024
        arch_str = "->".join(
            str(m.out_features) for m in net.modules()
            if hasattr(m, "out_features")
        )
        print(f"  Loaded: {ckpt_path.name}  ({file_kb:.1f} KB)")
        print(f"  Architecture: {net.in_features}->{arch_str}  |  params={total_params:,}  trainable={trainable_params:,}")
        print(f"  Normalisation: mean={net.score_mean:.3f}  std={net.score_std:.3f}")
        if meta_path.exists():
            try:
                _meta = json.loads(meta_path.read_text())
                _saved_vnet_iters = int(_meta.get("vnet_iters_active", 0))
                print(f"  Restored vnet_iters_active={_saved_vnet_iters} from sidecar (skipping warmup re-run)")
            except Exception:
                pass
    else:
        if args.resume:
            print(f"No checkpoint found at {ckpt_path} -- starting fresh.")
        else:
            print("Starting fresh (use --resume to continue from saved checkpoint).")
        net = BoardValueNet()
        net.eval()
        optimizer = optim.Adam(net.parameters(), lr=args.lr)
        start_iter = 1

    # ── Average strategy network (NFSP) ──────────────────────────────────────
    avg_net: Optional[AverageStrategyNet] = None
    avg_optimizer: Optional["optim.Optimizer"] = None
    if args.nfsp_eta > 0.0:
        if args.resume and avg_ckpt_path.exists():
            try:
                avg_net = AverageStrategyNet.load(avg_ckpt_path)
                print(f"  Loaded avg strategy net from {avg_ckpt_path.name}")
            except Exception as e:
                print(f"  [WARN] Could not load avg strategy net: {e}  Starting fresh.")
                avg_net = AverageStrategyNet()
                avg_net.eval()
        else:
            avg_net = AverageStrategyNet()
            avg_net.eval()
        avg_optimizer = optim.Adam(avg_net.parameters(), lr=args.lr * 2)
        print(f"  NFSP enabled: eta={args.nfsp_eta:.2f}  avg strategy net ready")
    else:
        print("  NFSP disabled (--nfsp-eta 0). Pure best-response training.")

    # ── Eval-only mode ────────────────────────────────────────────────────
    if args.eval_only:
        if not ckpt_path.exists():
            print("No checkpoint to evaluate.")
            sys.exit(1)
        print(f"\nEvaluating checkpoint: {ckpt_path}")
        print("Running 200 games: P1=vnet+heuristic  P2=heuristic (greedy)...")
        _, _, _w_v, stats_v = generate_batch(
            200, seed=9999, net=net, vnet_top_k=args.vnet_top_k, n_workers=args.workers)
        print(f"  P1 (vnet):  score={stats_v['p1_avg_score']:+.3f}  "
              f"foul={stats_v['p1_foul_pct']:.1f}%  "
              f"roy/nonfoul={stats_v['p1_roy_nonfoul']:.3f}  "
              f"fl={stats_v['p1_fl_pct']:.1f}%")
        print(f"  P2 (heur):  score={stats_v['p2_avg_score']:+.3f}  "
              f"foul={stats_v['p2_foul_pct']:.1f}%  "
              f"roy/nonfoul={stats_v['p2_roy_nonfoul']:.3f}  "
              f"fl={stats_v['p2_fl_pct']:.1f}%")
        print(f"  H2H:  P1 wins={stats_v['p1_win_pct']:.1f}%  "
              f"draws={stats_v['draw_pct']:.1f}%  "
              f"P2 wins={stats_v['p2_win_pct']:.1f}%")
        delta_score = stats_v["p1_avg_score"] - stats_v["p2_avg_score"]
        print(f"  P1 score advantage: {delta_score:+.3f} per board vs heuristic")
        return

    # ── Graceful shutdown ─────────────────────────────────────────────────
    _stop = False

    def _sigint(signum, frame):
        nonlocal _stop
        print("\n\nCtrl+C -- saving checkpoint and stopping after current iteration...")
        _stop = True

    signal.signal(signal.SIGINT, _sigint)

    # ── Baseline: run a quick 1v1 heuristic eval (skipped on resume) ─────
    _restored_bests = False
    if args.resume and meta_path.exists():
        try:
            _meta = json.loads(meta_path.read_text())
            best_h2h_per_game = float(_meta.get("best_h2h_per_game", 0.0))
            best_foul_pct     = float(_meta.get("best_foul_pct", 38.0))
            _restored_bests = True
            print(
                f"\nSkipping baseline (resuming). Restored bests: "
                f"H2H/game={best_h2h_per_game:+.2f}  foul={best_foul_pct:.1f}%\n"
            )
        except Exception:
            pass

    if not _restored_bests:
        print("\nRunning baseline (50 heuristic-vs-heuristic games) ...")
        _, _, _bw, baseline_stats = generate_batch(
            50, seed=42, net=None, fl_bonus=args.fl_bonus, n_workers=args.workers)
        print(
            f"  P1 (exploring): royalties={baseline_stats['p1_avg_score']:+.2f}/game  "
            f"foul={baseline_stats['p1_foul_pct']:.1f}%"
        )
        print(
            f"  P2 (greedy):    royalties={baseline_stats['p2_avg_score']:+.2f}/game  "
            f"foul={baseline_stats['p2_foul_pct']:.1f}%"
        )
        print(
            f"  H2H:  P1 wins={baseline_stats['p1_win_pct']:.1f}%  "
            f"draws={baseline_stats['draw_pct']:.1f}%  "
            f"P2 wins={baseline_stats['p2_win_pct']:.1f}%\n"
        )
        best_h2h_per_game = 0.0
        best_foul_pct     = baseline_stats["p1_foul_pct"]

    # ── Human feedback buffer ─────────────────────────────────────────────
    HUMAN_FB_PATH = ROOT / "runs" / "feedback" / "human_feedback_training.jsonl"
    human_fb_states: np.ndarray | None = None
    human_fb_scores: np.ndarray | None = None
    human_fb_weights: np.ndarray | None = None
    human_fb_mtime: float = 0.0

    def _reload_human_feedback() -> None:
        nonlocal human_fb_states, human_fb_scores, human_fb_weights, human_fb_mtime
        if not HUMAN_FB_PATH.exists():
            return
        mtime = HUMAN_FB_PATH.stat().st_mtime
        if mtime <= human_fb_mtime:
            return  # nothing new
        vecs, targets, wts = [], [], []
        try:
            for line in HUMAN_FB_PATH.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                fv = rec.get("feature_vec")
                tgt = rec.get("target")
                wt = rec.get("weight", 5.0)
                if fv is None or tgt is None:
                    continue
                arr = np.array(fv, dtype=np.float32)
                if arr.shape[0] != ENCODE_DIM:
                    continue  # skip records from old feature dimensions
                vecs.append(arr)
                targets.append(float(tgt))
                wts.append(float(wt))
        except Exception as e:
            print(f"  [WARN] Could not reload human feedback: {e}")
            return
        if vecs:
            human_fb_states  = np.stack(vecs)
            human_fb_scores  = np.array(targets, dtype=np.float32)
            human_fb_weights = np.array(wts, dtype=np.float32)
            human_fb_mtime   = mtime
            print(f"  [Human feedback] Loaded {len(vecs)} records from {HUMAN_FB_PATH.name}")

    _reload_human_feedback()

    # Rolling data buffer (best-response net)
    buf_states: List[np.ndarray] = []
    buf_scores: List[np.ndarray] = []
    main._buf_weights = []  # type: ignore[attr-defined]

    # Average strategy buffer (NFSP): grows indefinitely — all historical data.
    # This is the key NFSP invariant: the average strategy is trained on the full
    # time-average of all past best-response decisions, not just recent ones.
    avg_buf_states: List[np.ndarray] = []
    avg_buf_scores: List[np.ndarray] = []
    _avg_buf_max = 200_000  # cap at 200k samples to limit memory (~128 MB at 160 dims)

    iteration = start_iter - 1
    # When --resume-at-max is set, skip the weight warmup ramp by starting the
    # active-iter counter high enough to immediately hit the max weight.
    _ramp_step = 0.03
    _ramp_start = 0.05
    _weight_max = args.vnet_weight_max
    _skip_warmup = False  # set True when resuming past warmup so iteration check is bypassed
    if getattr(args, "resume_at_max", False) and args.resume:
        vnet_iters_active = int((_weight_max - _ramp_start) / _ramp_step) + 2
        _skip_warmup = True
        print(f"[resume-at-max] vnet_iters_active set to {vnet_iters_active} -> immediate w={_weight_max:.2f}")
    elif _saved_vnet_iters > 0:
        vnet_iters_active = _saved_vnet_iters
        _skip_warmup = True
        _cur_w = min(_weight_max, _ramp_start + _ramp_step * (vnet_iters_active - 1))
        print(f"[resume] vnet_iters_active={vnet_iters_active} -> starting at w={_cur_w:.2f}")
    else:
        vnet_iters_active = 0

    print("=" * 70)
    print("Self-play learning loop (real game scores as target) -- Ctrl+C to stop")
    print("=" * 70)

    while not _stop:
        iteration += 1
        if args.iters > 0 and iteration > args.iters:
            print(f"Reached max iterations ({args.iters}). Stopping.")
            break

        t0 = time.time()
        use_vnet = (_skip_warmup or iteration > args.warmup) and ckpt_path.exists()

        # Progressive blend weight: ramp from _ramp_start → _weight_max over the
        # first ((_weight_max - _ramp_start) / _ramp_step) active vnet iters.
        # Prevents a poorly-calibrated early net from dominating too quickly.
        if use_vnet:
            vnet_iters_active += 1
            vnet_weight = min(_weight_max, _ramp_start + _ramp_step * (vnet_iters_active - 1))
        else:
            vnet_weight = 0.0

        # P1 always explores a little so it builds different boards from P2 on the
        # same cards (otherwise warmup produces identical boards → zero training signal).
        p1_explore = args.explore_eps if use_vnet else max(args.explore_eps, 0.20)
        p1_rand    = args.epsilon_random if use_vnet else 0.0

        p1_label = (
            f"heuristic+vnet(R0=all, R1-4k={args.vnet_top_k}, w={vnet_weight:.2f}, "
            f"eps={p1_explore:.0%}, rand={p1_rand:.0%})"
            if use_vnet
            else f"heuristic(eps={p1_explore:.0%})"
        )
        print(f"\nIteration {iteration}")
        print(f"  P1: {p1_label}")
        print(f"  P2: heuristic (greedy, no vnet)")

        # ── PLAY ──────────────────────────────────────────────────────────
        game_seed = (args.seed * 1000 + iteration * 997) & 0xFFFFFFFF
        policy_net = net if use_vnet else None
        states, scores, weights, stats = generate_batch(
            args.games, game_seed, net=policy_net,
            avg_net=avg_net,
            nfsp_eta=args.nfsp_eta if use_vnet else 0.0,
            vnet_top_k=args.vnet_top_k, vnet_weight=vnet_weight,
            explore_eps=p1_explore,
            epsilon_random=p1_rand,
            fl_bonus=args.fl_bonus,
            n_workers=args.workers,
        )
        t_play = time.time() - t0

        # ── Per-player output ──────────────────────────────────────────────
        n = stats['n_games']
        p1_tot = stats['p1_total_net']
        p2_tot = stats['p2_total_net']
        p1_h2h_pg = p1_tot / max(1, n)
        p1_roy_pg = stats['p1_avg_score']
        p2_roy_pg = stats['p2_avg_score']
        h2h_adj_pg = p1_h2h_pg - p1_roy_pg + p2_roy_pg  # row-win bonus on top of royalties

        print(f"  Play: {n} games in {t_play:.1f}s  samples={stats['n_samples']}")
        print(f"  {'-'*52}")
        print(f"  {'':22s}  {'P1 (Model)':>12}  {'P2 (Heuristic)':>14}")
        print(f"  {'Points (royalties/game)':22s}  {p1_roy_pg:>+12.2f}  {p2_roy_pg:>+14.2f}")
        print(f"  {'H2H adjustment/game':22s}  {h2h_adj_pg:>+12.2f}  {-h2h_adj_pg:>+14.2f}")
        print(f"  {'-'*52}")
        print(f"  {'H2H net/game':22s}  {p1_h2h_pg:>+12.2f}  {-p1_h2h_pg:>+14.2f}")
        print(f"  {'H2H total pts':22s}  {p1_tot:>+12.0f}  {p2_tot:>+14.0f}")
        print(f"  {'-'*52}")
        print(f"  {'Foul %':22s}  {stats['p1_foul_pct']:>11.1f}%  {stats['p2_foul_pct']:>13.1f}%")
        if args.fl_bonus > 0:
            print(f"  {'FL %':22s}  {stats['p1_fl_pct']:>11.1f}%  {stats['p2_fl_pct']:>13.1f}%")
        print(f"  {'Win %':22s}  {stats['p1_win_pct']:>11.1f}%  {stats['p2_win_pct']:>13.1f}%  (draws {stats['draw_pct']:.1f}%)")

        # ── BUFFER ────────────────────────────────────────────────────────
        buf_states.append(states)
        buf_scores.append(scores)
        buf_weights: List[np.ndarray]
        if not hasattr(main, "_buf_weights"):
            main._buf_weights = []  # type: ignore[attr-defined]
        main._buf_weights.append(weights)  # type: ignore[attr-defined]
        if len(buf_states) > args.keep_iters:
            buf_states = buf_states[-args.keep_iters:]
            buf_scores = buf_scores[-args.keep_iters:]
            main._buf_weights = main._buf_weights[-args.keep_iters:]  # type: ignore[attr-defined]

        X = np.concatenate(buf_states, axis=0)
        y = np.concatenate(buf_scores, axis=0)
        W = np.concatenate(main._buf_weights, axis=0)  # type: ignore[attr-defined]

        # ── Inject human feedback (reload in case new ratings arrived) ────────
        _reload_human_feedback()
        if human_fb_states is not None and len(human_fb_states) > 0:
            X = np.concatenate([X, human_fb_states], axis=0)
            y = np.concatenate([y, human_fb_scores], axis=0)  # type: ignore[arg-type]
            W = np.concatenate([W, human_fb_weights], axis=0)  # type: ignore[arg-type]
            print(f"  [Human feedback] Injected {len(human_fb_states)} samples (5× weight)")

        # Update normalisation stats from ACTUAL game scores in the buffer.
        score_mean = float(np.mean(y))
        score_std  = float(np.std(y) + 1e-8)
        net.score_mean = score_mean
        net.score_std  = score_std

        # ── NFSP avg strategy buffer: accumulate ALL historical data ───────
        if avg_net is not None:
            avg_buf_states.append(states)
            avg_buf_scores.append(scores)
            # Cap buffer to avoid OOM on long runs
            total_avg_samples = sum(len(s) for s in avg_buf_states)
            while total_avg_samples > _avg_buf_max and len(avg_buf_states) > 1:
                removed = avg_buf_states.pop(0)
                avg_buf_scores.pop(0)
                total_avg_samples -= len(removed)

        # ── LEARN (best-response net) ──────────────────────────────────────
        t1 = time.time()
        total_loss = 0.0
        for ep in range(args.epochs):
            loss = train_epoch(net, optimizer, X, y, score_mean, score_std, args.batch, sample_weights=W)
            total_loss += loss
        avg_loss = total_loss / args.epochs
        t_train = time.time() - t1
        print(
            f"  Train BR: {len(X)} samples x {args.epochs} epochs in {t_train:.1f}s  "
            f"loss={avg_loss:.4f}  "
            f"score_mean={score_mean:.2f}  score_std={score_std:.2f}"
        )

        # ── LEARN (avg strategy net, NFSP) ────────────────────────────────
        if avg_net is not None and avg_optimizer is not None and len(avg_buf_states) > 0:
            Xa = np.concatenate(avg_buf_states, axis=0)
            ya = np.concatenate(avg_buf_scores, axis=0)
            avg_net.score_mean = float(np.mean(ya))
            avg_net.score_std  = float(np.std(ya) + 1e-8)
            t_avg0 = time.time()
            # Train for 2 epochs on the full avg buffer (lighter than BR to keep speed)
            avg_loss_val = 0.0
            for _ in range(2):
                avg_loss_val += train_avg_strategy_epoch(
                    avg_net, avg_optimizer, Xa, ya,
                    avg_net.score_mean, avg_net.score_std, batch_size=512,
                )
            avg_loss_val /= 2
            t_avg = time.time() - t_avg0
            print(
                f"  Train Avg: {len(Xa)} samples x 2 epochs in {t_avg:.1f}s  "
                f"loss={avg_loss_val:.4f}  (NFSP eta={args.nfsp_eta:.2f})"
            )

        # ── SAVE ──────────────────────────────────────────────────────────
        net.save(ckpt_path)
        if avg_net is not None:
            try:
                avg_net.save(avg_ckpt_path)
            except Exception:
                pass
        # Sidecar: persist training state so resume skips baseline + warmup
        meta_path.write_text(json.dumps({
            "vnet_iters_active": vnet_iters_active,
            "iteration": iteration,
            "best_h2h_per_game": best_h2h_per_game,
            "best_foul_pct": best_foul_pct,
        }))

        # ── REPORT ────────────────────────────────────────────────────────
        p1_foul      = stats["p1_foul_pct"]
        p1_h2h_pg    = stats["p1_total_net"] / max(1, stats["n_games"])
        foul_delta   = p1_foul - stats["p2_foul_pct"]

        new_h2h_best  = p1_h2h_pg > best_h2h_per_game + 0.05
        foul_marker   = " *** FOUL BEST ***" if p1_foul < best_foul_pct - 0.5 else ""

        if p1_h2h_pg > best_h2h_per_game:
            best_h2h_per_game = p1_h2h_pg
        if p1_foul < best_foul_pct:
            best_foul_pct = p1_foul

        # Always save latest to ckpt_path; save best separately when H2H improves
        h2h_marker = ""
        if new_h2h_best:
            net.save(best_ckpt_path)
            h2h_marker = f" *** NEW BEST *** (saved -> {best_ckpt_path.name})"

        elapsed = time.time() - t0
        markers = "".join(filter(None, [h2h_marker, foul_marker]))
        print(f"  {'-'*52}")
        print(f"  Foul edge: +{-foul_delta:.1f}pp{markers}")
        print(f"  Session best -> H2H/game={best_h2h_per_game:+.2f}  foul={best_foul_pct:.1f}%")
        print(f"  Iter {elapsed:.0f}s -- saved -> {ckpt_path.name}")

        if _stop:
            break

    print(f"\nDone. Best H2H/game this session: {best_h2h_per_game:+.2f}")
    print(f"Latest checkpoint:  {ckpt_path}")
    if best_ckpt_path.exists():
        print(f"Best checkpoint:    {best_ckpt_path}  (highest win% seen this session)")
    print(f"To resume:   python scripts/selfplay_learn.py --resume")
    print(f"To evaluate: python scripts/selfplay_learn.py --eval-only --resume")
    print(f"To use best: python scripts/selfplay_learn.py --resume --ckpt \"{best_ckpt_path}\"")


if __name__ == "__main__":
    mp.freeze_support()  # Required for multiprocessing on Windows (compiled executables)
    main()
