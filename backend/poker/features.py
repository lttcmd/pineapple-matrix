"""
Pattern-based board feature encoder for Pineapple OFC.

Instead of a 216-dim one-hot (card identity) this produces a compact vector
of STRATEGIC PATTERNS — flush draw quality, straight connectivity, hand class
progress, royalty potential, and cross-row ordering safety.

The key insight: two boards with identical strategic content but different
specific cards get the same (or very similar) feature vector.  4c8c9cTc on
the bottom is the same PATTERN as 4h8h9hTh — a 4-card flush draw.  The value
net only sees patterns, so it generalises across the space of all possible
hands rather than memorising individual card combinations.

Feature layout (FEATURE_DIM = 160):
  [0:9]     Top row (3-card, 9 features)
  [9:32]    Middle row (5-card, 23 features)
  [32:55]   Bottom row (5-card, 23 features)
  [55:64]   Cross-row safety + game context (9 features)
  [64:74]   Cross-row suit blocking (10 features)
  [74:83]   Cross-row rank blocking (9 features)
  [83:92]   Hand rank quality (9 features)
  [92:102]  Outs as deck probabilities (10 features)
  [102:107] Fantasy Land quality (5 features)
  [107:117] Board-level composite (10 features)
  [117:128] Additional per-row features (11 features)
  [128:160] Opponent-aware features (32 features) ← GTO extension
    [128:137] Opponent row fill + strength + royalty (3x3)
    [137:143] Row-by-row advantage indicators (6)
    [143:151] Head-to-head current metrics (8)
    [151:160] Opponent draw threats + relative progress (9)

All values are normalised to roughly [0, 1] so the network trains stably.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from backend.poker.cards import card_id_to_card, CARD_RANKS, CARD_SUITS
from backend.poker.eval5 import rank5_ids
from backend.poker.heuristic import (
    _class_rank_5,
    _max_class_possible_5,
    _realistic_class_cap_5,
)
from backend.poker.outs import (
    compute_row_outs,
    used_set,
    best_pair_outs,
    trips_outs,
)

# Fast rank/suit lookup — avoid repeated card_id_to_card() calls in hot loops.
# _RANKS[card_id] → rank (2-14),  _SUITS[card_id] → suit (0-3)
_RANKS: np.ndarray = np.array([2 + (i % 13) for i in range(52)], dtype=np.int32)
_SUITS: np.ndarray = np.array([i // 13 for i in range(52)], dtype=np.int32)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

FEATURE_DIM: int = 160  # 128 original/extended + 32 opponent-aware (GTO)


def encode_board_patterns(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int] = (),
    round_idx: int = 0,
    extra_dead: Sequence[int] = (),
    opp_top: Sequence[int] = (),
    opp_middle: Sequence[int] = (),
    opp_bottom: Sequence[int] = (),
    opp_discard: Sequence[int] = (),
) -> np.ndarray:
    """
    Encode a partial OFC board as a FEATURE_DIM-float pattern vector.

    Parameters
    ----------
    top, middle, bottom:
        Card IDs currently placed in each row.
    discard:
        Card IDs that have been discarded (used only to compute deck size).
    round_idx:
        0 = after initial 5-card placement, 1-4 = after each 3-card deal.
        Used as one context feature.
    extra_dead:
        Additional card IDs to treat as removed from the deck, e.g. the
        opponent's visible board cards in a 1v1 game.  These are subtracted
        from the live deck when computing flush/straight/pair outs, making
        the probability estimates accurate in a 1v1 context.
    opp_top, opp_middle, opp_bottom, opp_discard:
        Opponent's current board state (optional). When provided, fills the
        opponent-aware features at [128:160], enabling GTO-oriented training
        that compares against the actual opponent rather than maximising solo
        royalties in isolation. When omitted, those 32 features stay zero.

    Returns
    -------
    np.ndarray of shape (FEATURE_DIM,) with dtype float32.
    """
    out = np.zeros(FEATURE_DIM, dtype=np.float32)

    used = used_set(top=top, middle=middle, bottom=bottom, discard=discard)
    used = used | set(extra_dead)

    top_list    = list(top)
    middle_list = list(middle)
    bottom_list = list(bottom)

    # Compute outs ONCE per row and share them with both the per-row encoder and
    # the extended feature block (previously computed twice each, 4 calls total).
    mid_outs = compute_row_outs(
        row_ids=middle_list, used=used,
        slots_left=max(0, 5 - len(middle_list)), row_size=5,
    )
    bot_outs = compute_row_outs(
        row_ids=bottom_list, used=used,
        slots_left=max(0, 5 - len(bottom_list)), row_size=5,
    )

    # ── Original features [0:64] ──────────────────────────────────────────────
    _encode_top_row(out, 0, top_list, used)
    _encode_5_row(out, 9,  middle_list, used, row_name="middle", precomputed_outs=mid_outs)
    _encode_5_row(out, 32, bottom_list, used, row_name="bottom", precomputed_outs=bot_outs)
    _encode_crossrow(out, 55, top_list, middle_list, bottom_list,
                     used=used, round_idx=round_idx)

    # ── Extended features [64:128] ────────────────────────────────────────────
    cards_in_deck = max(1, 52 - len(used))
    _encode_extended(
        out, 64, top_list, middle_list, bottom_list,
        used=used, round_idx=round_idx,
        mid_outs=mid_outs, bot_outs=bot_outs,
        cards_in_deck=cards_in_deck,
    )

    # ── Opponent-aware features [128:160] (GTO extension) ────────────────────
    opp_top_list    = list(opp_top)
    opp_middle_list = list(opp_middle)
    opp_bottom_list = list(opp_bottom)
    if opp_top_list or opp_middle_list or opp_bottom_list:
        _encode_opponent(
            out, 128,
            my_top=top_list, my_middle=middle_list, my_bottom=bottom_list,
            opp_top=opp_top_list, opp_middle=opp_middle_list, opp_bottom=opp_bottom_list,
            opp_discard=list(opp_discard),
        )

    return out


# ---------------------------------------------------------------------------
# Per-row encoders (original, unchanged)
# ---------------------------------------------------------------------------

def _encode_top_row(
    out: np.ndarray,
    offset: int,
    top: list[int],
    used: set[int],
) -> None:
    """
    9 features for the 3-card top row (indices offset..offset+8).

    [0] fill_ratio            len(top) / 3
    [1] pair_rank_norm        best pair rank / 14  (0 if no pair)
    [2] has_trips             1 if trips present else 0
    [3] high_rank_norm        max rank in row / 14
    [4] royalty_actual        actual royalty / 22  (non-zero only when complete)
    [5] second_rank_norm      second-highest distinct rank / 14  (0 if < 2 cards)
    [6] suit1_norm            dominant suit count / 3
    [7] suit2_norm            2nd suit count / 3
    [8] suit3_norm            3rd suit count / 3
    """
    i = offset

    out[i] = len(top) / 3.0
    i += 1

    if not top:
        return

    ids = top  # already a list[int]
    ranks = _RANKS[ids]
    suits = _SUITS[ids]

    rc = np.bincount(ranks, minlength=15)
    max_count = int(rc.max())
    pair_mask = rc >= 2
    best_pair_rank = int(np.max(np.where(pair_mask)[0])) if pair_mask.any() else 0
    all_ranks_sorted = sorted(int(r) for r in set(ranks.tolist())) [::-1]

    out[i] = best_pair_rank / 14.0
    i += 1
    out[i] = 1.0 if max_count >= 3 else 0.0
    i += 1
    out[i] = (all_ranks_sorted[0] / 14.0) if all_ranks_sorted else 0.0
    i += 1

    if len(top) == 3:
        out[i] = _top_royalty_int(top) / 22.0
    i += 1

    out[i] = (all_ranks_sorted[1] / 14.0) if len(all_ranks_sorted) >= 2 else 0.0
    i += 1

    sc_arr = np.bincount(suits, minlength=4)
    suit_vals = sorted(sc_arr.tolist(), reverse=True)
    while len(suit_vals) < 3:
        suit_vals.append(0)
    out[i]     = suit_vals[0] / 3.0
    out[i + 1] = suit_vals[1] / 3.0
    out[i + 2] = suit_vals[2] / 3.0


def _encode_5_row(
    out: np.ndarray,
    offset: int,
    row: list[int],
    used: set[int],
    *,
    row_name: str = "bottom",
    precomputed_outs: object = None,
) -> None:
    """
    23 features for a 5-card row (middle or bottom).

    [0]  fill_ratio            len(row) / 5
    [1]  current_class_norm    _class_rank_5(hand) / 8
    [2]  flush_have_norm       cards of dominant suit / 5
    [3]  flush_outs_norm       flush.outs / 13
    [4]  flush_possible        1 if achievable else 0
    [5]  flush_needed_norm     remaining flush cards needed / 5
    [6]  straight_outs_norm    straight.best_outs / 16
    [7]  straight_missing_norm straight.missing / 5
    [8]  straight_open_ended   1 if missing rank is at an end
    [9]  trips_has_pair        1 if a pair exists
    [10] trips_has_trips       1 if trips exists
    [11] trips_outs_norm       trips.outs / 2
    [12] fh_outs_norm          full_house.outs / 20
    [13] fh_trips_to_fh        1 if path is trips→FH
    [14] fh_two_pair_to_fh     1 if path is two-pair→FH
    [15] quads_outs_norm       quads.outs / 1 (capped at 1)
    [16] royalty_norm          actual royalty / 30 when complete else 0
    [17] max_class_norm        _max_class_possible_5 / 8
    [18] realistic_class_norm  _realistic_class_cap_5 / 8
    [19] suit1_norm            dominant suit count / 5
    [20] suit2_norm            2nd suit count / 5
    [21] suit3_norm            3rd suit count / 5
    [22] suit4_norm            4th suit count / 5
    """
    i = offset
    slots_left = max(0, 5 - len(row))

    out[i] = len(row) / 5.0
    i += 1

    if not row:
        return

    if len(row) == 5:
        hc_str, hr = rank5_ids(row)
        current_class = _class_rank_5(hc_str)
    else:
        current_class = _realistic_class_cap_5(row, slots_left)

    out[i] = current_class / 8.0
    i += 1

    ro = precomputed_outs if precomputed_outs is not None else compute_row_outs(
        row_ids=row,
        used=used,
        slots_left=slots_left,
        row_size=5,
    )

    fl = ro.flush
    out[i]     = fl.have / 5.0
    out[i + 1] = min(fl.outs, 13) / 13.0
    out[i + 2] = 1.0 if fl.possible else 0.0
    out[i + 3] = fl.needed / 5.0
    i += 4

    st = ro.straight
    out[i]     = min(st.best_outs, 16) / 16.0
    out[i + 1] = len(st.missing_ranks) / 5.0
    if st.window and st.missing_ranks:
        ends = {int(st.window[0]), int(st.window[-1])}
        out[i + 2] = 1.0 if (set(int(m) for m in st.missing_ranks) & ends) else 0.0
    i += 3

    tr = ro.trips
    out[i]     = 1.0 if tr.has_pair else 0.0
    out[i + 1] = 1.0 if tr.has_trips else 0.0
    out[i + 2] = min(tr.outs, 2) / 2.0
    i += 3

    fh = ro.full_house
    out[i]     = min(fh.outs, 20) / 20.0
    out[i + 1] = 1.0 if fh.note == "trips_to_fh" else 0.0
    out[i + 2] = 1.0 if fh.note == "two_pair_to_fh" else 0.0
    i += 3

    out[i] = min(ro.quads.outs, 1) / 1.0
    i += 1

    if len(row) == 5:
        roy = _mid_bot_royalty_int(row, row_name)
        out[i] = roy / 30.0
    i += 1

    out[i]     = _max_class_possible_5(row, slots_left) / 8.0
    out[i + 1] = _realistic_class_cap_5(row, slots_left) / 8.0
    i += 2

    if row:
        sc_arr = np.bincount(_SUITS[row], minlength=4)
        suit_vals = sorted(sc_arr.tolist(), reverse=True)
    else:
        suit_vals = [0, 0, 0, 0]
    while len(suit_vals) < 4:
        suit_vals.append(0)
    out[i]     = suit_vals[0] / 5.0
    out[i + 1] = suit_vals[1] / 5.0
    out[i + 2] = suit_vals[2] / 5.0
    out[i + 3] = suit_vals[3] / 5.0


def _encode_crossrow(
    out: np.ndarray,
    offset: int,
    top: list[int],
    middle: list[int],
    bottom: list[int],
    *,
    used: set[int],
    round_idx: int,
) -> None:
    """
    9 cross-row and game-context features (indices offset..offset+8).

    [0] bot_vs_mid_class_margin   (bot_class - mid_class) / 8   (negative = foul risk)
    [1] ordering_safe             1 if bot>=mid and mid>=top else 0
    [2] bot_max_headroom          (bot_max_class - mid_class) / 8  (how much room bottom has)
    [3] bot_realistic_margin      (bot_realistic - mid_class) / 8
    [4] foul_inevitable           1 if bottom definitely cannot beat middle
    [5] fantasy_land_reachable    1 if QQ+ on top is still possible
    [6] total_placed_norm         total cards placed / 13
    [7] round_idx_norm            round_idx / 4
    [8] cards_in_deck_norm        cards remaining in deck / 52
    """
    i = offset

    mid_class = _current_class_5(middle)
    bot_class = _current_class_5(bottom)
    top_cat   = _top_cat(top)

    out[i] = (bot_class - mid_class) / 8.0
    i += 1

    top_approx_class = {0: 0, 1: 1, 2: 3}.get(top_cat, 0)
    ordering_safe = (bot_class >= mid_class) and (mid_class >= top_approx_class)
    out[i] = 1.0 if ordering_safe else 0.0
    i += 1

    bot_max  = _max_class_possible_5(bottom, max(0, 5 - len(bottom))) if bottom else 8
    out[i] = (bot_max - mid_class) / 8.0
    i += 1

    bot_real = _realistic_class_cap_5(bottom, max(0, 5 - len(bottom))) if bottom else 8
    out[i] = (bot_real - mid_class) / 8.0
    i += 1

    foul_inev = 0.0
    if len(middle) == 5 and len(bottom) < 5:
        hc_str, mid_hr = rank5_ids(middle)
        need_rank = _class_rank_5(hc_str)
        max_bot_rank = _max_class_possible_5(bottom, 5 - len(bottom)) if bottom else 8
        if max_bot_rank < need_rank:
            foul_inev = 1.0
    elif len(middle) == 5 and len(bottom) == 5:
        _, mid_hr = rank5_ids(middle)
        _, bot_hr = rank5_ids(bottom)
        if bot_hr.scalar <= mid_hr.scalar:
            foul_inev = 1.0
    out[i] = foul_inev
    i += 1

    out[i] = 1.0 if _fantasy_land_possible(top) else 0.0
    i += 1

    total_placed = len(top) + len(middle) + len(bottom)
    out[i] = total_placed / 13.0
    i += 1

    out[i] = max(0.0, min(1.0, int(round_idx) / 4.0))
    i += 1

    cards_in_deck = max(0, 52 - len(used))
    out[i] = cards_in_deck / 52.0


# ---------------------------------------------------------------------------
# Extended feature encoder — NEW features [64:128]
# ---------------------------------------------------------------------------

def _encode_extended(
    out: np.ndarray,
    offset: int,
    top: list[int],
    middle: list[int],
    bottom: list[int],
    *,
    used: set[int],
    round_idx: int,
    mid_outs: object,
    bot_outs: object,
    cards_in_deck: int,
) -> None:
    """
    64 extended features at positions [offset : offset+64].

    Layout within this block:
      [+0 :+10]  Cross-row suit blocking        (10) — who is blocking whose flush
      [+10:+19]  Cross-row rank blocking         (9) — who is eating whose pair ranks
      [+19:+28]  Hand rank quality               (9) — not just class, but rank strength
      [+28:+38]  Outs as deck-relative probs    (10) — draw%  not raw count
      [+38:+43]  Fantasy Land quality            (5) — locked/partial/rank
      [+43:+53]  Board-level composite          (10) — urgency, balance, royalty ceiling
      [+53:+64]  Additional per-row features    (11) — ace presence, diversity, etc.
    """
    i = offset
    deck = float(max(1, cards_in_deck))

    # ── A. Cross-row suit blocking [+0:+10] ──────────────────────────────────
    bot_suit = _dominant_suit(bottom)
    mid_suit = _dominant_suit(middle)
    top_suit = _dominant_suit(top)

    # Are rows chasing the same flush suit?
    out[i] = 1.0 if (bot_suit >= 0 and mid_suit >= 0 and bot_suit == mid_suit) else 0.0; i += 1
    out[i] = 1.0 if (top_suit >= 0 and mid_suit >= 0 and top_suit == mid_suit) else 0.0; i += 1
    out[i] = 1.0 if (top_suit >= 0 and bot_suit >= 0 and top_suit == bot_suit) else 0.0; i += 1

    # Cards of bottom's flush suit sitting in other rows (blocking bottom's flush)
    if bot_suit >= 0:
        out[i] = _suit_count_in_row(middle, bot_suit) / 5.0; i += 1
        out[i] = _suit_count_in_row(top, bot_suit) / 3.0; i += 1
        out[i] = (_suit_count_in_row(middle, bot_suit) + _suit_count_in_row(top, bot_suit)) / 8.0; i += 1
    else:
        i += 3

    # Cards of middle's flush suit sitting in other rows (blocking middle's flush)
    if mid_suit >= 0:
        out[i] = _suit_count_in_row(bottom, mid_suit) / 5.0; i += 1
        out[i] = _suit_count_in_row(top, mid_suit) / 3.0; i += 1
        out[i] = (_suit_count_in_row(bottom, mid_suit) + _suit_count_in_row(top, mid_suit)) / 8.0; i += 1
    else:
        i += 3

    # Severe competition: same suit AND both rows each need 2+ more cards
    severe = 0.0
    if bot_suit >= 0 and mid_suit >= 0 and bot_suit == mid_suit:
        bot_have = _suit_count_in_row(bottom, bot_suit)
        mid_have = _suit_count_in_row(middle, mid_suit)
        if (5 - bot_have) >= 2 and (5 - mid_have) >= 2:
            severe = 1.0
    out[i] = severe; i += 1

    # ── B. Cross-row rank blocking [+10:+19] ──────────────────────────────────
    top_pr = _row_best_pair_rank(top)
    mid_pr = _row_best_pair_rank(middle)
    bot_pr = _row_best_pair_rank(bottom)
    top_rs = _row_rank_set(top)
    mid_rs = _row_rank_set(middle)
    bot_rs = _row_rank_set(bottom)

    # Top's pair rank diluted into other rows
    out[i] = (_rank_count_in_row(middle, top_pr) / 5.0) if top_pr else 0.0; i += 1
    out[i] = (_rank_count_in_row(bottom, top_pr) / 5.0) if top_pr else 0.0; i += 1
    # Middle's pair rank diluted into other rows
    out[i] = (_rank_count_in_row(top, mid_pr) / 3.0) if mid_pr else 0.0; i += 1
    out[i] = (_rank_count_in_row(bottom, mid_pr) / 5.0) if mid_pr else 0.0; i += 1
    # Bottom's pair rank diluted into other rows
    out[i] = (_rank_count_in_row(top, bot_pr) / 3.0) if bot_pr else 0.0; i += 1
    out[i] = (_rank_count_in_row(middle, bot_pr) / 5.0) if bot_pr else 0.0; i += 1

    # Jaccard rank-set overlap between rows (how much ranks are shared = blocking)
    union_tm = len(top_rs | mid_rs)
    out[i] = len(top_rs & mid_rs) / max(1, union_tm); i += 1
    union_mb = len(mid_rs | bot_rs)
    out[i] = len(mid_rs & bot_rs) / max(1, union_mb); i += 1
    union_tb = len(top_rs | bot_rs)
    out[i] = len(top_rs & bot_rs) / max(1, union_tb); i += 1

    # ── C. Hand rank quality [+19:+28] ────────────────────────────────────────
    out[i] = mid_pr / 14.0; i += 1  # best pair rank in middle (AA=1.0, 22=0.14)
    out[i] = bot_pr / 14.0; i += 1  # best pair rank in bottom
    out[i] = _row_max_rank(middle) / 14.0; i += 1
    out[i] = _row_max_rank(bottom) / 14.0; i += 1

    # Top kicker: highest non-paired rank in top (unpaired high card)
    top_kicker = 0
    if top:
        rc_t = np.bincount(_RANKS[top], minlength=15)
        singles_mask = rc_t == 1
        singles = np.where(singles_mask)[0]
        top_kicker = int(singles.max()) if len(singles) else 0
    out[i] = top_kicker / 14.0; i += 1

    out[i] = _row_trips_rank(middle) / 14.0; i += 1
    out[i] = _row_trips_rank(bottom) / 14.0; i += 1
    out[i] = _row_second_rank(middle) / 14.0; i += 1
    out[i] = _row_second_rank(bottom) / 14.0; i += 1

    # ── D. Outs as deck-relative probabilities [+28:+38] ──────────────────────
    out[i] = min(bot_outs.flush.outs, deck) / deck; i += 1       # type: ignore[attr-defined]
    out[i] = min(mid_outs.flush.outs, deck) / deck; i += 1       # type: ignore[attr-defined]
    out[i] = min(bot_outs.straight.best_outs, deck) / deck; i += 1  # type: ignore[attr-defined]
    out[i] = min(mid_outs.straight.best_outs, deck) / deck; i += 1  # type: ignore[attr-defined]
    out[i] = min(bot_outs.trips.outs, deck) / deck; i += 1       # type: ignore[attr-defined]
    out[i] = min(mid_outs.trips.outs, deck) / deck; i += 1       # type: ignore[attr-defined]
    out[i] = min(bot_outs.full_house.outs, deck) / deck; i += 1  # type: ignore[attr-defined]
    out[i] = min(mid_outs.full_house.outs, deck) / deck; i += 1  # type: ignore[attr-defined]
    out[i] = min(bot_outs.quads.outs, deck) / deck; i += 1       # type: ignore[attr-defined]
    out[i] = min(mid_outs.quads.outs, deck) / deck; i += 1       # type: ignore[attr-defined]

    # ── E. Fantasy Land quality [+38:+43] ─────────────────────────────────────
    top_pr_val  = _row_best_pair_rank(top)
    top_tr_val  = _row_trips_rank(top)
    top_max_val = _row_max_rank(top)

    fl_pair_locked = (len(top) == 3 and top_pr_val >= 12 and top_tr_val == 0)
    out[i] = 1.0 if fl_pair_locked else 0.0; i += 1
    out[i] = (top_pr_val / 14.0) if top_pr_val >= 12 else 0.0; i += 1
    out[i] = 1.0 if (top_tr_val > 0) else 0.0; i += 1

    # One-away FL: top has 2 cards, a QQ+ pair is still makeable
    fl_one_away = 0.0
    if len(top) == 2:
        if top_pr_val >= 12:
            fl_one_away = 1.0        # pair of Q+ already — one card seals it
        elif bool((_RANKS[top] >= 12).any()):
            fl_one_away = 0.5        # high card present — can still pair it
    out[i] = fl_one_away; i += 1

    # Partial top with a Q+ card still available
    out[i] = (top_max_val / 14.0) if (len(top) < 3 and top_max_val >= 12) else 0.0; i += 1

    # ── F. Board-level composite [+43:+53] ────────────────────────────────────
    mid_class  = _current_class_5(middle)
    bot_class  = _current_class_5(bottom)
    top_cat    = _top_cat(top)
    top_approx = {0: 0, 1: 1, 2: 3}.get(top_cat, 0)

    # Foul gap: how far behind bottom/middle already are (positive = danger)
    out[i] = max(0.0, mid_class - bot_class) / 8.0; i += 1
    out[i] = max(0.0, top_approx - mid_class) / 8.0; i += 1

    # Active draws: rows with a non-trivial draw underway
    active = 0
    if top_pr_val > 0 or top_tr_val > 0:
        active += 1
    if getattr(mid_outs, "best_draw", "none") not in ("none", ""):
        active += 1
    if getattr(bot_outs, "best_draw", "none") not in ("none", ""):
        active += 1
    out[i] = active / 3.0; i += 1

    total_placed   = len(top) + len(middle) + len(bottom)
    slots_remaining = max(1, 13 - total_placed)

    # Urgency: late round with many slots still unfilled
    out[i] = (round_idx / 4.0) * (1.0 - total_placed / 13.0); i += 1

    # Draw richness: how many cards remain per empty slot
    out[i] = min(deck / slots_remaining, 5.0) / 5.0; i += 1

    # Late-game foul risk (ordering already violated × round progress)
    ordering_unsafe = 1.0 if (bot_class < mid_class or mid_class < top_approx) else 0.0
    out[i] = ordering_unsafe * min(1.0, round_idx / 3.0); i += 1

    # Row fill imbalance: high = one row is far ahead of others
    fills  = [len(top) / 3.0, len(middle) / 5.0, len(bottom) / 5.0]
    mean_f = sum(fills) / 3.0
    var_f  = sum((f - mean_f) ** 2 for f in fills) / 3.0
    out[i] = min(1.0, var_f * 4.0); i += 1

    out[i] = slots_remaining / 13.0; i += 1

    # Top sacrifice: high unpaired card in top (that card is "wasted" there)
    top_sacrifice = 0.0
    if top and top_pr_val == 0 and top_tr_val == 0 and top_max_val >= 12:
        top_sacrifice = (top_max_val - 11) / 3.0   # Q=0.33, K=0.67, A=1.0
    out[i] = top_sacrifice; i += 1

    # Double conflict: same flush suit AND same pair rank in mid+bot (worst case blocking)
    double_conflict = 0.0
    if (bot_suit >= 0 and mid_suit >= 0 and bot_suit == mid_suit
            and mid_pr > 0 and bot_pr > 0 and mid_pr == bot_pr):
        double_conflict = 1.0
    out[i] = double_conflict; i += 1

    # ── G. Additional per-row features [+53:+64] ──────────────────────────────
    used_list = list(used)

    # Top pair/trips outs as probabilities (key for knowing if FL setup is viable)
    top_pa = best_pair_outs(row_ids=top, used=used_list)
    top_tr_obj = trips_outs(row_ids=top, used=used_list)
    out[i] = min(top_pa, deck) / deck; i += 1
    out[i] = min(top_tr_obj.outs, deck) / deck; i += 1

    # Rank diversity per row (low = concentrated ranks = more pairs/trips potential)
    out[i] = (len(_row_rank_set(middle)) / len(middle)) if middle else 0.0; i += 1
    out[i] = (len(_row_rank_set(bottom)) / len(bottom)) if bottom else 0.0; i += 1
    out[i] = (len(_row_rank_set(top)) / len(top)) if top else 0.0; i += 1

    # Both flush AND straight dead (row is stuck with pair draws only)
    mid_blocked = ("flush_impossible" in getattr(mid_outs, "impossible", [])
                   and "straight_impossible" in getattr(mid_outs, "impossible", []))
    bot_blocked = ("flush_impossible" in getattr(bot_outs, "impossible", [])
                   and "straight_impossible" in getattr(bot_outs, "impossible", []))
    out[i] = 1.0 if mid_blocked else 0.0; i += 1
    out[i] = 1.0 if bot_blocked else 0.0; i += 1

    # Ace presence per row (aces are flexible — royalty anchor + kicker + FL setup)
    out[i] = 1.0 if (top    and bool((_RANKS[top]    == 14).any())) else 0.0; i += 1
    out[i] = 1.0 if (middle and bool((_RANKS[middle] == 14).any())) else 0.0; i += 1
    out[i] = 1.0 if (bottom and bool((_RANKS[bottom] == 14).any())) else 0.0; i += 1

    # Top single high: exactly 1 card in top, and it's Q/K/A — strong FL seed
    top_single_high = 0.0
    if len(top) == 1 and top_pr_val == 0:
        r1 = int(_RANKS[top[0]])
        if r1 >= 12:
            top_single_high = (r1 - 11) / 3.0    # Q=0.33, K=0.67, A=1.0
    out[i] = top_single_high; i += 1

    # Final check: i should equal offset + 64 = 128
    assert i == offset + 64, f"Extended encoder wrote {i - offset} features, expected 64"


# ---------------------------------------------------------------------------
# Extended encoder helper utilities
# ---------------------------------------------------------------------------

def _dominant_suit(row_ids: list[int]) -> int:
    """Return the most common suit index (0–3) in a row, or -1 if empty."""
    if not row_ids:
        return -1
    sc = np.bincount(_SUITS[row_ids], minlength=4)
    return int(sc.argmax())


def _suit_count_in_row(row_ids: list[int], suit: int) -> int:
    """Count cards of a given suit (0–3) in a row."""
    if not row_ids:
        return 0
    return int(np.sum(_SUITS[row_ids] == suit))


def _rank_count_in_row(row_ids: list[int], rank: int) -> int:
    """Count cards of a given rank (2–14) in a row."""
    if not row_ids:
        return 0
    return int(np.sum(_RANKS[row_ids] == rank))


def _row_best_pair_rank(row_ids: list[int]) -> int:
    """Highest rank with ≥ 2 copies in a row (0 if none)."""
    if not row_ids:
        return 0
    rc = np.bincount(_RANKS[row_ids], minlength=15)
    pairs = np.where(rc >= 2)[0]
    return int(pairs.max()) if len(pairs) else 0


def _row_trips_rank(row_ids: list[int]) -> int:
    """Rank with ≥ 3 copies in a row (0 if none)."""
    if not row_ids:
        return 0
    rc = np.bincount(_RANKS[row_ids], minlength=15)
    trips = np.where(rc >= 3)[0]
    return int(trips[0]) if len(trips) else 0


def _row_max_rank(row_ids: list[int]) -> int:
    """Highest rank in a row (0 if empty)."""
    if not row_ids:
        return 0
    return int(_RANKS[row_ids].max())


def _row_second_rank(row_ids: list[int]) -> int:
    """Second distinct highest rank in a row (0 if fewer than 2 distinct ranks)."""
    if not row_ids:
        return 0
    distinct = sorted(set(_RANKS[row_ids].tolist()), reverse=True)
    return distinct[1] if len(distinct) >= 2 else 0


def _row_rank_set(row_ids: list[int]) -> set[int]:
    """Set of distinct ranks present in a row."""
    if not row_ids:
        return set()
    return set(_RANKS[row_ids].tolist())


# ---------------------------------------------------------------------------
# Small helper utilities (inlined to avoid extra imports)
# ---------------------------------------------------------------------------

def _top_royalty_int(top: list[int]) -> int:
    """Return actual top-row royalty (0 if not complete)."""
    if len(top) != 3:
        return 0
    ranks = sorted(_RANKS[top].tolist(), reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        return 10 + (r1 - 2)  # 222->10 ... AAA->22
    if r1 == r2:
        return {7: 2, 8: 3, 9: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9}.get(r1, 0)
    return 0


def _mid_bot_royalty_int(row: list[int], row_name: str) -> int:
    """Return actual middle or bottom royalty (0 if not complete or < royalty threshold)."""
    if len(row) != 5:
        return 0
    hc_str, _ = rank5_ids(row)
    if row_name == "middle":
        return {"trips": 2, "straight": 4, "flush": 8, "full_house": 12,
                "quads": 20, "straight_flush": 30}.get(hc_str, 0)
    else:
        return {"straight": 2, "flush": 4, "full_house": 6,
                "quads": 10, "straight_flush": 15}.get(hc_str, 0)


def _current_class_5(row: list[int]) -> int:
    """0-8 class rank for a (possibly partial) 5-card row."""
    if not row:
        return 0
    slots_left = max(0, 5 - len(row))
    if len(row) == 5:
        hc_str, _ = rank5_ids(row)
        return _class_rank_5(hc_str)
    return _realistic_class_cap_5(row, slots_left)


def _top_cat(top: list[int]) -> int:
    """0=high_card, 1=pair, 2=trips for the 3-card top row."""
    if not top:
        return 0
    rc = np.bincount(_RANKS[top], minlength=15)
    mx = int(rc.max())
    if mx >= 3:
        return 2
    if mx >= 2:
        return 1
    return 0


def _fantasy_land_possible(top: list[int]) -> bool:
    """
    True if QQ+ pair or trips is still achievable on the top row.
    Fantasy land is triggered by QQ+ on top (or trips).
    """
    if not top:
        return True
    ranks_arr = _RANKS[top]
    rc = np.bincount(ranks_arr, minlength=15)
    mx = int(rc.max())
    if len(top) == 3:
        return mx >= 3 or _top_royalty_int(top) >= 7
    # partial top
    if mx >= 3:
        return True
    if mx >= 2:
        pair_ranks = np.where(rc >= 2)[0]
        if any(r >= 12 for r in pair_ranks):
            return True
    has_high = bool((ranks_arr >= 12).any())
    return has_high and len(top) < 3


# Expose _encode_5_row with the right name for external callers
def _encode_5_row_middle(out: np.ndarray, offset: int, middle: list[int], used: set[int]) -> None:
    _encode_5_row(out, offset, middle, used, row_name="middle")


def _encode_5_row_bottom(out: np.ndarray, offset: int, bottom: list[int], used: set[int]) -> None:
    _encode_5_row(out, offset, bottom, used, row_name="bottom")


# ---------------------------------------------------------------------------
# Opponent-aware feature encoder (GTO extension, features [128:160])
# ---------------------------------------------------------------------------

def _encode_opponent(
    out: np.ndarray,
    offset: int,
    *,
    my_top: list[int],
    my_middle: list[int],
    my_bottom: list[int],
    opp_top: list[int],
    opp_middle: list[int],
    opp_bottom: list[int],
    opp_discard: list[int],
) -> None:
    """
    32 opponent-aware features for GTO training (indices offset..offset+31).

    [128:137] Opponent row fill + strength + royalty (3 rows x 3 features)
      [128] opp_top_fill            len(opp_top) / 3
      [129] opp_top_cat_norm        top hand category / 2 (0=high, 0.5=pair, 1=trips)
      [130] opp_top_royalty_norm    top royalty / 22
      [131] opp_mid_fill            len(opp_mid) / 5
      [132] opp_mid_class_norm      middle class (0-8) / 8
      [133] opp_mid_royalty_norm    middle royalty / 30
      [134] opp_bot_fill            len(opp_bot) / 5
      [135] opp_bot_class_norm      bottom class (0-8) / 8
      [136] opp_bot_royalty_norm    bottom royalty / 15

    [137:143] Row-by-row advantage indicators (6 features)
      [137] top_advantage           1=I lead, 0.5=partial/tied, 0=behind
      [138] mid_advantage           1=I lead, 0.5=partial/tied, 0=behind
      [139] bot_advantage           1=I lead, 0.5=partial/tied, 0=behind
      [140] top_both_complete       1 if both top rows are full
      [141] mid_both_complete       1 if both middle rows are full
      [142] bot_both_complete       1 if both bottom rows are full

    [143:151] Head-to-head current metrics (8 features)
      [143] row_wins_norm           rows I'm currently winning / 3
      [144] royalty_delta_norm      (my_royalty - opp_royalty) / 30, shifted [0,1]
      [145] opp_foul_risk           1 if opponent is in a risky cross-row configuration
      [146] scoop_current           1 if I'm currently winning all available rows
      [147] opp_present             1 (always 1 when this function is called)
      [148] opp_royalty_total_norm  opp total royalties / 30
      [149] net_row_advantage_norm  (rows_i_win - rows_opp_wins) / 3, shifted [0,1]
      [150] opp_top_fl_potential    1 if opponent can still achieve Fantasy Land

    [151:160] Opponent draw threats + relative progress (9 features)
      [151] opp_mid_flush_threat    1 if opponent has 3+ cards of same suit in middle
      [152] opp_bot_flush_threat    1 if opponent has 3+ cards of same suit in bottom
      [153] opp_mid_straight_threat 1 if opponent has 3 connected ranks in middle
      [154] opp_bot_straight_threat 1 if opponent has 3 connected ranks in bottom
      [155] opp_mid_trips_threat    1 if opponent has a pair in middle (trips path)
      [156] opp_bot_trips_threat    1 if opponent has a pair in bottom (FH/quads path)
      [157] opp_discard_count_norm  len(opp_discard) / 4
      [158] relative_progress       (my_placed / 13) - (opp_placed / 13), shifted [0,1]
      [159] opp_mid_has_royalty     1 if opponent's complete middle row earns royalties
    """
    i = offset

    # ── [128:137] Opponent row fill + strength + royalty ──────────────────────
    out[i] = len(opp_top) / 3.0; i += 1
    opp_top_cat = _top_cat(opp_top)
    out[i] = opp_top_cat / 2.0; i += 1
    out[i] = _top_royalty_int(opp_top) / 22.0; i += 1

    out[i] = len(opp_middle) / 5.0; i += 1
    opp_mid_cls = _current_class_5(opp_middle)
    out[i] = opp_mid_cls / 8.0; i += 1
    out[i] = _mid_bot_royalty_int(opp_middle, "middle") / 30.0; i += 1

    out[i] = len(opp_bottom) / 5.0; i += 1
    opp_bot_cls = _current_class_5(opp_bottom)
    out[i] = opp_bot_cls / 8.0; i += 1
    opp_bot_roy = _mid_bot_royalty_int(opp_bottom, "bottom")
    out[i] = opp_bot_roy / 15.0; i += 1

    # ── [137:143] Row-by-row advantage indicators ─────────────────────────────
    def _top_scalar(top: list[int]) -> float:
        if not top:
            return 0.0
        cat = _top_cat(top)
        ranks = sorted(_RANKS[top].tolist(), reverse=True)
        r1 = ranks[0]
        if cat == 2:  # trips
            return 3 * 15**5 + r1 * 15**4
        if cat == 1:  # pair — pair rank x 15^4 + kicker
            rc = np.bincount(_RANKS[top], minlength=15)
            pair_r = int(np.max(np.where(rc >= 2)[0]))
            kicker = max((r for r in ranks if r != pair_r), default=0)
            return 1 * 15**5 + pair_r * 15**4 + kicker * 15**3
        # high card
        val = sum(ranks[j] * 15**(4 - j) for j in range(min(len(ranks), 5)))
        return float(val)

    my_top_scalar   = _top_scalar(my_top)
    opp_top_scalar  = _top_scalar(opp_top)
    my_mid_cls  = _current_class_5(my_middle)
    my_bot_cls  = _current_class_5(my_bottom)

    def _advantage(my_cls, opp_cls, my_complete: bool, opp_complete: bool) -> float:
        if not my_complete or not opp_complete:
            if my_cls > opp_cls:
                return 0.75
            if opp_cls > my_cls:
                return 0.25
            return 0.5
        return 1.0 if my_cls > opp_cls else (0.0 if opp_cls > my_cls else 0.5)

    top_my_complete  = len(my_top)  == 3
    top_opp_complete = len(opp_top) == 3
    if top_my_complete and top_opp_complete:
        out[i] = 1.0 if my_top_scalar > opp_top_scalar else (0.0 if opp_top_scalar > my_top_scalar else 0.5)
    else:
        out[i] = _advantage(my_top_scalar / 1e7, opp_top_scalar / 1e7, top_my_complete, top_opp_complete)
    i += 1

    out[i] = _advantage(my_mid_cls, opp_mid_cls, len(my_middle) == 5, len(opp_middle) == 5); i += 1
    out[i] = _advantage(my_bot_cls, opp_bot_cls, len(my_bottom) == 5, len(opp_bottom) == 5); i += 1

    out[i] = 1.0 if (top_my_complete and top_opp_complete) else 0.0; i += 1
    out[i] = 1.0 if (len(my_middle) == 5 and len(opp_middle) == 5) else 0.0; i += 1
    out[i] = 1.0 if (len(my_bottom) == 5 and len(opp_bottom) == 5) else 0.0; i += 1

    # ── [143:151] Head-to-head current metrics ────────────────────────────────
    top_adv = out[offset + 9]   # re-use computed value (top_advantage at [137])
    mid_adv = out[offset + 10]  # mid_advantage at [138]
    bot_adv = out[offset + 11]  # bot_advantage at [139]

    rows_winning = (1.0 if top_adv > 0.5 else 0.0) + \
                   (1.0 if mid_adv > 0.5 else 0.0) + \
                   (1.0 if bot_adv > 0.5 else 0.0)
    rows_losing  = (1.0 if top_adv < 0.5 else 0.0) + \
                   (1.0 if mid_adv < 0.5 else 0.0) + \
                   (1.0 if bot_adv < 0.5 else 0.0)
    out[i] = rows_winning / 3.0; i += 1

    my_total_roy  = float(_top_royalty_int(my_top) + _mid_bot_royalty_int(my_middle, "middle") + _mid_bot_royalty_int(my_bottom, "bottom"))
    opp_total_roy = float(_top_royalty_int(opp_top) + _mid_bot_royalty_int(opp_middle, "middle") + opp_bot_roy)
    roy_delta = (my_total_roy - opp_total_roy) / 30.0
    out[i] = max(0.0, min(1.0, 0.5 + roy_delta)); i += 1

    # Opponent foul risk: order violated if opp's partial rows already look cross-ordered
    opp_foul_risk = 0.0
    if opp_mid_cls > 0 and opp_bot_cls > 0 and opp_bot_cls < opp_mid_cls:
        opp_foul_risk = 1.0
    if opp_top_cat > 0 and opp_mid_cls > 0 and opp_mid_cls < opp_top_cat * 2:
        opp_foul_risk = max(opp_foul_risk, 0.5)
    out[i] = opp_foul_risk; i += 1

    out[i] = 1.0 if rows_winning == 3.0 else 0.0; i += 1  # scoop_current
    out[i] = 1.0; i += 1  # opp_present (always 1 in this function)
    out[i] = min(1.0, opp_total_roy / 30.0); i += 1  # clipped: SF mid+bot = 45 pts

    net_row_norm = 0.5 + (rows_winning - rows_losing) / 6.0
    out[i] = max(0.0, min(1.0, net_row_norm)); i += 1

    out[i] = 1.0 if _fantasy_land_possible(opp_top) else 0.0; i += 1

    # ── [151:160] Opponent draw threats + relative progress ───────────────────
    def _flush_threat(row: list[int], threshold: int = 3) -> float:
        if len(row) < threshold:
            return 0.0
        sc = np.bincount(_SUITS[row], minlength=4)
        return 1.0 if sc.max() >= threshold else 0.0

    def _straight_threat(row: list[int], threshold: int = 3) -> float:
        if len(row) < threshold:
            return 0.0
        ranks = sorted(set(_RANKS[row].tolist()))
        for j in range(len(ranks) - threshold + 1):
            span = ranks[j + threshold - 1] - ranks[j]
            if span <= 4:
                return 1.0
        return 0.0

    out[i] = _flush_threat(opp_middle);    i += 1
    out[i] = _flush_threat(opp_bottom);    i += 1
    out[i] = _straight_threat(opp_middle); i += 1
    out[i] = _straight_threat(opp_bottom); i += 1

    # Pair threats (trips/FH paths)
    def _has_pair(row: list[int]) -> float:
        if not row:
            return 0.0
        rc = np.bincount(_RANKS[row], minlength=15)
        return 1.0 if rc.max() >= 2 else 0.0

    out[i] = _has_pair(opp_middle); i += 1
    out[i] = _has_pair(opp_bottom); i += 1

    out[i] = len(opp_discard) / 4.0; i += 1

    my_placed  = len(my_top) + len(my_middle) + len(my_bottom)
    opp_placed = len(opp_top) + len(opp_middle) + len(opp_bottom)
    rel_prog = 0.5 + (my_placed - opp_placed) / 26.0
    out[i] = max(0.0, min(1.0, rel_prog)); i += 1

    # 1 if opp's complete middle row earns any royalty
    opp_mid_has_roy = 1.0 if (len(opp_middle) == 5 and _mid_bot_royalty_int(opp_middle, "middle") > 0) else 0.0
    out[i] = opp_mid_has_roy; i += 1

    assert i == offset + 32, f"Opponent encoder wrote {i - offset} features, expected 32"
