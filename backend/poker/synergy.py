from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Literal, Iterable
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from backend.poker.cards import card_id_to_card, remaining_deck_ids
from backend.poker.eval5 import eval5_ids, rank5_ids
from backend.poker.heuristic import _class_rank_5, _expected_royalty_top, _fl_future_ev, _max_class_possible_5, evaluate_board, lookahead_target_score
from backend.poker.ofc_scoring import score_hand

# ---------------------------------------------------------------------------
# Value net — lazy-loaded re-ranker (blends pattern predictions with heuristic)
# ---------------------------------------------------------------------------
# These are module-level so the checkpoint is loaded once and cached.
_VALUE_NET_CACHE: Optional[object] = None   # BoardValueNet or None
_VNET_WEIGHT: float = 0.55                  # How much to blend vnet vs heuristic
_VNET_TOP_K: int = 100                      # Re-rank top-K heuristic candidates (Rounds 1-4)


def _load_value_net_cached() -> Optional[object]:
    """
    Load and cache the value net from disk if the checkpoint exists.
    Returns None silently if PyTorch is not installed or no checkpoint found.
    """
    global _VALUE_NET_CACHE
    if _VALUE_NET_CACHE is not None:
        return _VALUE_NET_CACHE
    try:
        from backend.poker.value_net import BoardValueNet  # type: ignore
        if BoardValueNet.exists():
            _VALUE_NET_CACHE = BoardValueNet.load()
            return _VALUE_NET_CACHE
    except Exception:
        pass
    return None


def vnet_rerank(
    candidates: List[Tuple[Any, float]],
    *,
    board_getter: Callable[[Any], Tuple[List[int], List[int], List[int], List[int]]],
    round_idx: int,
    weight: float = _VNET_WEIGHT,
    extra_dead: Sequence[int] = (),
    opponent_top: Sequence[int] = (),
    opponent_middle: Sequence[int] = (),
    opponent_bottom: Sequence[int] = (),
) -> List[Tuple[Any, float]]:
    """
    Re-rank a list of (action, heuristic_score) candidates using the value net.

    Parameters
    ----------
    candidates : list of (action, heuristic_score) tuples, sorted best→worst
    board_getter : callable that maps an action to (top, middle, bottom, discard)
        card-id lists representing the board state AFTER applying that action.
    round_idx : game round index (0-4)
    weight : fraction given to value-net score in the blend (default _VNET_WEIGHT)
    extra_dead : additional card IDs to treat as removed from the deck,
        e.g. opponent's visible board cards in a 1v1 game.
    opponent_top, opponent_middle, opponent_bottom : opponent's current placed
        cards, used to fill the GTO opponent-aware features [128:160].

    Returns
    -------
    List of (action, heuristic_score) tuples re-sorted by blended score.
    If the value net is unavailable, returns candidates unchanged.

    Notes
    -----
    The returned list preserves original heuristic scores so that downstream
    callers (e.g. rollout foul-rate filter) still see meaningful spreads.
    """
    _vnet = _load_value_net_cached()
    if _vnet is None or not candidates:
        return candidates

    h_vals = [s for _, s in candidates]
    h_min, h_max = min(h_vals), max(h_vals)
    h_rng = max(h_max - h_min, 1e-6)

    h_score_map: Dict[Any, float] = {act: s for act, s in candidates}

    # Batch-encode all candidates, then run a single forward pass.
    from backend.poker.features import encode_board_patterns
    boards = [board_getter(act) for act, _ in candidates]
    vecs = np.array(
        [
            encode_board_patterns(
                top=t, middle=m, bottom=b, discard=d,
                round_idx=round_idx, extra_dead=extra_dead,
                opp_top=opponent_top,
                opp_middle=opponent_middle,
                opp_bottom=opponent_bottom,
            )
            for t, m, b, d in boards
        ],
        dtype=np.float32,
    )
    try:
        v_preds_arr = _vnet.predict_batch(vecs)  # type: ignore[attr-defined]
        v_preds: List[float] = [float(x) for x in v_preds_arr]
    except (AttributeError, Exception):
        # Fallback to sequential inference if predict_batch is unavailable.
        v_preds = []
        for t, m, b, d in boards:
            try:
                vp = float(_vnet.predict_board(  # type: ignore[attr-defined]
                    top=t, middle=m, bottom=b, discard=d,
                    round_idx=round_idx, extra_dead=extra_dead,
                ))
            except Exception:
                vp = 0.0
            v_preds.append(vp)

    v_min, v_max = min(v_preds), max(v_preds)
    v_rng = max(v_max - v_min, 1e-6)

    blended: List[Tuple[Any, float]] = []
    for (act, h_score), vp in zip(candidates, v_preds):
        h_norm = (h_score - h_min) / h_rng
        v_norm = (vp - v_min) / v_rng
        combined = (1.0 - weight) * h_norm + weight * v_norm
        blended.append((act, combined))

    blended.sort(key=lambda x: x[1], reverse=True)

    # Return with original heuristic scores so downstream callers see real spreads.
    return [(act, h_score_map[act]) for act, _ in blended]


class Weights(BaseModel):
    w_pair: float = 0.8
    w_trips: float = 1.2
    w_straight: float = 1.0
    w_flush: float = 1.0
    w_fullhouse: float = 2.0
    w_quads: float = 3.0
    w_gap_penalty: float = 0.25
    # Tie-break / kicker strength (A-high > K-high, higher flushes/straights, etc).
    # This helps produce a best->worst ordering that matches poker intuition.
    w_kicker: float = 0.35


class HeatmapRequest(BaseModel):
    selected: List[int] = Field(default_factory=list, min_length=0, max_length=5)
    n: int = Field(default=1000, ge=100, le=20000)
    weights: Optional[Weights] = None


class HeatmapTripleRequest(BaseModel):
    top: List[int] = Field(default_factory=list, min_length=0, max_length=3)
    middle: List[int] = Field(default_factory=list, min_length=0, max_length=5)
    bottom: List[int] = Field(default_factory=list, min_length=0, max_length=5)
    discard: List[int] = Field(default_factory=list, min_length=0, max_length=52)
    deal: List[int] = Field(default_factory=list, min_length=0, max_length=3)
    n: int = Field(default=1000, ge=100, le=20000)
    weights: Optional[Weights] = None
    # Optional rollout knobs for deal-mode decisions (used by /autoplace; may be used by /heatmap3 later)
    rollout_n: int = Field(default=30, ge=0, le=200, description="If >0, run N rollouts for risky deal decisions.")
    rollout_top_k: int = Field(default=12, ge=1, le=60, description="If rollout_n>0, run rollouts only on top-K heuristic actions.")
    foul_lambda: float = Field(default=5.0, ge=0.0, le=50.0, description="Utility = E[final_score] - lambda * foul_rate.")
    strict_late_dead: bool = Field(default=False, description="If true, make fouls catastrophic in late game (R3/R4) during rollouts.")
    dead_lambda: float = Field(default=60.0, ge=0.0, le=500.0, description="Extra foul penalty applied in late game when strict_late_dead is enabled.")


class Breakdown(BaseModel):
    disabled: bool
    score: Optional[float]
    gap_penalty: Optional[float]
    probs: Optional[Dict[str, float]]


class HeatmapResponse(BaseModel):
    values: Dict[str, Optional[float]]
    breakdown: Dict[str, Breakdown]


class HeatmapTripleResponse(BaseModel):
    top: HeatmapResponse
    middle: HeatmapResponse
    bottom: HeatmapResponse
    discard: HeatmapResponse
    foul_locked: bool = False


def _inevitable_foul_now(top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> bool:
    """
    Conservative "100% destined to foul" detection.
    We only return True when we can prove ordering can no longer be satisfied.
    """
    # Already fouled (when comparable rows are complete)
    if len(middle) == 5 and len(bottom) == 5:
        _mc, mhr = rank5_ids(middle)
        _bc, bhr = rank5_ids(bottom)
        if bhr.scalar <= mhr.scalar:
            return True

    # Inevitable foul: middle is locked in, bottom isn't full yet, and even the best-possible
    # bottom hand *class* cannot reach middle's hand class.
    if len(middle) == 5 and len(bottom) < 5:
        mid_class, _ = rank5_ids(middle)
        need_rank = _class_rank_5(mid_class)
        max_bot_rank = _max_class_possible_5(bottom, 5 - len(bottom))
        if max_bot_rank < need_rank:
            return True

    return False


def _top_lock_penalty(
    *,
    top_before: Sequence[int],
    middle_before: Sequence[int],
    bottom_before: Sequence[int],
    new_top: Sequence[int],
    new_middle: Sequence[int],
    placed_to_top: int,
) -> float:
    """
    Policy bias for deal-mode selection:
    - HEAVILY penalize creating a pair/trips on Top when Middle can't beat it.
    - Avoid completing Top early as a weak high-card when Middle still needs building.
    - Avoid placing TWO cards to Top in a single 3-card deal.

    This is separate from evaluate_board() because evaluate_board() can't see "how many cards
    were added to top this deal" or detect when a pair is being CREATED vs already existed.
    """
    pen = 0.0

    # Compute rank counts for old and new Top
    ranks_before: dict[int, int] = {}
    for cid in top_before:
        r = card_id_to_card(cid).rank
        ranks_before[r] = ranks_before.get(r, 0) + 1

    ranks_after: dict[int, int] = {}
    for cid in new_top:
        r = card_id_to_card(cid).rank
        ranks_after[r] = ranks_after.get(r, 0) + 1

    top_had_pair = (max(ranks_before.values()) if ranks_before else 0) >= 2
    top_has_pair = (max(ranks_after.values()) if ranks_after else 0) >= 2
    top_has_trips = (max(ranks_after.values()) if ranks_after else 0) >= 3
    pair_created = top_has_pair and not top_had_pair

    # Middle support check
    mid_ranks: dict[int, int] = {}
    for cid in middle_before:
        r = card_id_to_card(cid).rank
        mid_ranks[r] = mid_ranks.get(r, 0) + 1
    mid_has_pair = (max(mid_ranks.values()) if mid_ranks else 0) >= 2
    mid_pair_rank = max((r for r, c in mid_ranks.items() if c >= 2), default=0) if mid_has_pair else 0

    mid_suits: dict[int, int] = {}
    for cid in middle_before:
        s = card_id_to_card(cid).suit
        mid_suits[s] = mid_suits.get(s, 0) + 1
    mid_flush_draw = (max(mid_suits.values()) if mid_suits else 0) >= 3

    mid_uniq = sorted(set(mid_ranks.keys()))
    mid_straighty = len(mid_uniq) >= 3 and (mid_uniq[-1] - mid_uniq[0]) <= 4 if mid_uniq else False

    mid_supported = mid_has_pair or mid_flush_draw or (len(middle_before) >= 3 and mid_straighty) or (len(middle_before) >= 4)

    # Get Top's new pair rank if it has one
    top_pair_rank = max((r for r, c in ranks_after.items() if c >= 2), default=0) if top_has_pair else 0

    # =========================================================================
    # CRITICAL: Penalize CREATING a pair/trips on Top when Middle can't beat it
    # =========================================================================
    if pair_created or top_has_trips:
        mid_can_beat = mid_pair_rank >= top_pair_rank
        # Q/K/A pairs are Fantasy Land candidates — royalty EV justifies much lighter penalties
        fl_grade = top_pair_rank >= 12

        if top_has_trips:
            # Creating trips on Top is almost always catastrophic
            if not mid_supported:
                pen += 100.0
            elif len(middle_before) <= 2:
                pen += 70.0
            elif len(middle_before) == 3:
                pen += 50.0
            else:
                pen += 25.0
        elif pair_created and not mid_can_beat:
            if fl_grade:
                # FL-grade pair (Q/K/A): royalty EV of 7-9 pts justifies the structural risk.
                # evaluate_board already penalises; _top_lock_penalty should be minimal.
                if not mid_supported:
                    pen += 18.0   # was 80
                elif len(middle_before) <= 2:
                    pen += 10.0   # was 60
                elif len(middle_before) == 3:
                    pen += 4.0    # was 40 — FL EV overcomes this with ease
                else:
                    pen += 1.5    # was 15
            else:
                # Non-FL pair: keep original conservatism (foul-prevention)
                if not mid_supported:
                    pen += 80.0
                elif len(middle_before) <= 2:
                    pen += 60.0
                elif len(middle_before) == 3:
                    pen += 40.0
                else:
                    pen += 15.0

    # =========================================================================
    # Penalize placing 2 cards to Top in one deal (blocks flexibility)
    # =========================================================================
    if placed_to_top >= 2:
        if len(middle_before) <= 2:
            pen += 15.0
        elif len(middle_before) == 3:
            pen += 8.0
        else:
            pen += 3.0

    # =========================================================================
    # Original: penalize locking Top as high-card early
    # =========================================================================
    if len(new_top) == 3 and len(top_before) < 3:
        top_pairish = top_has_pair or top_has_trips

        total_before = int(len(top_before) + len(middle_before) + len(bottom_before))
        early = total_before <= 9

        if early and (not top_pairish) and len(middle_before) < 5:
            if total_before <= 5:
                base = 2.5
            elif total_before <= 7:
                base = 1.5
            else:
                base = 0.8

            if len(middle_before) <= 2:
                pen += base
            elif len(middle_before) == 3:
                pen += 0.6 * base
            elif len(middle_before) == 4:
                pen += 0.3 * base

    # Intentional no-ops for future tuning
    _ = bottom_before
    _ = new_middle

    return float(pen)


def _stage_name_from_placed(placed_total: int) -> str:
    if placed_total <= 7:
        return "early"
    if placed_total <= 9:
        return "mid"
    return "late"


def _top_opening_penalty(*, top_before: Sequence[int], placed_to_top: int, card_ids_to_top: Sequence[int], placed_total_before: int) -> float:
    """
    Prefer leaving Top empty early unless the first Top card is a face card (J/Q/K/A) or we're forced.
    This is a policy preference (not a rule) to preserve flexibility and reduce later ordering pressure.
    """
    if len(top_before) != 0:
        return 0.0
    if placed_to_top <= 0:
        return 0.0
    if not card_ids_to_top:
        return 0.0
    stage = _stage_name_from_placed(int(placed_total_before))
    pen = 0.0
    for cid in card_ids_to_top:
        r = card_id_to_card(cid).rank
        if r < 11:  # not J/Q/K/A
            if stage == "early":
                pen += 3.5
            elif stage == "mid":
                pen += 2.0
            else:
                pen += 0.8
    return float(pen)


def _bottom_junk_fill_penalty(
    *,
    bottom_before: Sequence[int],
    placed_to_bottom: Sequence[int],
    placed_total_before: int,
) -> float:
    """
    When Bottom already has a pair (or stronger) and still has room, avoid spending slots on
    non-improving 'junk' cards that don't advance:
      - pairing/trips/boat potential (rank matches existing bottom)
      - flush plan (matches a meaningful bottom suit cluster)
      - straight plan (extends a tight rank span)
    """
    if not placed_to_bottom:
        return 0.0
    bot_slots_left = 5 - len(bottom_before)
    if bot_slots_left <= 0:
        return 0.0

    br = _rank_counts(bottom_before)
    has_pairish = (max(br.values()) if br else 0) >= 2
    # This rule mainly matters when we already have value and still need slots for completion.
    if not has_pairish:
        return 0.0
    if bot_slots_left <= 1:
        return 0.0

    bs = _suit_counts(bottom_before)
    suit_max = max(bs.values()) if bs else 0
    # straighty: 3+ uniq within span <=4
    uniq = sorted({card_id_to_card(c).rank for c in bottom_before})
    straighty = len(uniq) >= 3 and (uniq[-1] - uniq[0]) <= 4 if uniq else False

    stage = _stage_name_from_placed(int(placed_total_before))
    base = 0.0
    if stage == "early":
        base = 1.3
    elif stage == "mid":
        base = 2.0
    else:
        base = 3.0

    pen = 0.0
    for cid in placed_to_bottom:
        c = card_id_to_card(cid)
        advances_pair = br.get(c.rank, 0) >= 1
        advances_flush = (suit_max >= 2 and (c.suit in bs))
        advances_straight = False
        if straighty and uniq:
            # treat cards within 2 ranks of span as extenders
            if (c.rank >= (uniq[0] - 2)) and (c.rank <= (uniq[-1] + 2)):
                advances_straight = True

        if not (advances_pair or advances_flush or advances_straight):
            pen += base

    return float(pen)


def _score_deal_action(
    *,
    top_before: Sequence[int],
    middle_before: Sequence[int],
    bottom_before: Sequence[int],
    discard_before: Sequence[int],
    deal: Sequence[int],
    act: "DealAction",
    limits: Dict[str, int],
    opp_lambda: float,
    marginals: Dict[str, Dict[int, float]],
    opponent_cards: Sequence[int] = (),
) -> float:
    """
    Shared action scoring for both /autoplace and deal-mode /heatmap3.
    This is the single source of truth for:
      - evaluate_board
      - discard penalties
      - top-lock penalties
      - top opening discipline
      - bottom junk-fill discipline
      - opportunity cost coupling
      - bottom rescue gating
    """
    # Apply action
    new_top = list(top_before) + list(act.place_top)
    new_mid = list(middle_before) + list(act.place_middle)
    new_bot = list(bottom_before) + list(act.place_bottom)
    new_discard = list(discard_before)
    if act.discard_card is not None:
        new_discard.append(int(act.discard_card))

    score = float(evaluate_board(new_top, new_mid, new_bot))

    # Lookahead: for each partial row, add E[royalty] = P(hit target hand) × royalty.
    # Weight 0.75 — giving strong signal for flush/straight/FL draws.
    # lookahead_target_score now includes _fl_future_ev for the top row.
    _LOOKAHEAD_W = 0.75
    # Opponent cards are dead — they cannot appear in our draws. Include them in
    # all lookahead dead_ids so outs are not overestimated.
    _all_dead_after = list(new_discard) + list(opponent_cards)
    _all_dead_before = list(discard_before) + list(opponent_cards)

    ev_after = lookahead_target_score(new_top, new_mid, new_bot, _all_dead_after)
    score += _LOOKAHEAD_W * ev_after

    # Cross-row EV blocking penalty: penalise actions that reduce expected draw
    # value in rows they don't directly fill. Example: placing the last heart of
    # a suit in middle while bottom has a 4-flush draw kills that flush EV.
    # ev_before is the same for all candidates in a round so this is cheap.
    ev_before = lookahead_target_score(
        list(top_before), list(middle_before), list(bottom_before), _all_dead_before
    )
    blocked_ev = ev_before - ev_after
    if blocked_ev > 0.0:
        score -= 0.7 * blocked_ev

    # Fantasy Land EV bonus — still applied directly here at weight 1.0 for the
    # COMPLETE top row case (when top is full, lookahead returns 0 for it).
    if new_top and len(new_top) == 3:
        _fl_known = set(new_top) | set(new_mid) | set(new_bot) | set(new_discard)
        score += _fl_future_ev(new_top, _fl_known)

    # Discard penalty (aligned)
    if act.discard_card is not None:
        score -= float(_discard_penalty(int(act.discard_card), new_top, new_mid, new_bot))

    placed_total_before = int(len(top_before) + len(middle_before) + len(bottom_before))

    # Top-specific penalties
    score -= float(
        _top_lock_penalty(
            top_before=top_before,
            middle_before=middle_before,
            bottom_before=bottom_before,
            new_top=new_top,
            new_middle=new_mid,
            placed_to_top=len(act.place_top),
        )
    )
    score -= float(
        _top_opening_penalty(
            top_before=top_before,
            placed_to_top=len(act.place_top),
            card_ids_to_top=list(act.place_top),
            placed_total_before=placed_total_before,
        )
    )

    # Bottom junk-fill penalty
    score -= float(
        _bottom_junk_fill_penalty(
            bottom_before=bottom_before,
            placed_to_bottom=list(act.place_bottom),
            placed_total_before=placed_total_before,
        )
    )

    # Opportunity cost coupling
    def opp_penalty(card_id: int, row_name: str) -> float:
        chosen = marginals.get(row_name, {}).get(card_id)
        if chosen is None:
            return 0.0
        other_rows = [r for r in ("top", "middle", "bottom") if r != row_name]
        other_vals = [marginals.get(r, {}).get(card_id) for r in other_rows]
        other_max = max((v for v in other_vals if v is not None), default=None)
        if other_max is None:
            return 0.0
        return max(0.0, other_max - chosen)

    opp_cost = 0.0
    for cid in act.place_top:
        opp_cost += opp_penalty(cid, "top")
    for cid in act.place_middle:
        opp_cost += opp_penalty(cid, "middle")
    for cid in act.place_bottom:
        opp_cost += opp_penalty(cid, "bottom")
    score -= float(opp_lambda) * float(opp_cost)

    # Late-stage Bottom rescue gating
    stage_late = placed_total_before >= 10  # R3/R4 proxy
    bot_slots_left_before = 5 - len(bottom_before)
    if stage_late and bot_slots_left_before <= 2:
        br_before = _rank_counts(bottom_before)
        bs_before = _suit_counts(bottom_before)
        bot_has_pair_before = (max(br_before.values()) if br_before else 0) >= 2
        bot_flushy_before = (max(bs_before.values()) if bs_before else 0) >= 3
        uniqb = sorted({card_id_to_card(c).rank for c in bottom_before})
        bot_straighty_before = len(uniqb) >= 3 and (uniqb[-1] - uniqb[0]) <= 4 if uniqb else False
        bot_dead = (not bot_has_pair_before) and (not bot_flushy_before) and (not bot_straighty_before)

        br_after = _rank_counts(new_bot)
        bs_after = _suit_counts(new_bot)
        bot_has_pair_after = (max(br_after.values()) if br_after else 0) >= 2
        bot_flushy_after = (max(bs_after.values()) if bs_after else 0) >= 3
        uniqb2 = sorted({card_id_to_card(c).rank for c in new_bot})
        bot_straighty_after = len(uniqb2) >= 3 and (uniqb2[-1] - uniqb2[0]) <= 4 if uniqb2 else False
        bot_improved = (bot_has_pair_after and not bot_has_pair_before) or (bot_flushy_after and not bot_flushy_before) or (bot_straighty_after and not bot_straighty_before)

        mr_before = _rank_counts(middle_before)
        mr_after = _rank_counts(new_mid)
        mid_best_before = max(mr_before.values()) if mr_before else 0
        mid_best_after = max(mr_after.values()) if mr_after else 0
        mid_pair_up = mid_best_after > mid_best_before

        if bot_dead and mid_pair_up and (not bot_improved):
            score -= 25.0

    # Intentional no-ops for potential future use
    _ = deal
    _ = limits
    _ = new_discard

    return float(score)


class AutoPlaceRequest(BaseModel):
    top: List[int] = Field(default_factory=list, min_length=0, max_length=3)
    middle: List[int] = Field(default_factory=list, min_length=0, max_length=5)
    bottom: List[int] = Field(default_factory=list, min_length=0, max_length=5)
    discard: List[int] = Field(default_factory=list, min_length=0, max_length=52)
    deal: List[int] = Field(..., min_length=3, max_length=3)
    rollout_n: int = Field(default=30, ge=0, le=200, description="If >0, run N rollouts for risky decisions (top-K only).")
    rollout_top_k: int = Field(default=12, ge=1, le=60, description="If rollout_n>0, run rollouts only on top-K heuristic actions.")
    foul_lambda: float = Field(default=5.0, ge=0.0, le=50.0, description="Utility = E[final_score] - lambda * foul_rate.")
    strict_late_dead: bool = Field(default=False, description="If true, make fouls catastrophic in late game (R3/R4) during rollouts.")
    dead_lambda: float = Field(default=60.0, ge=0.0, le=500.0, description="Extra foul penalty applied in late game when strict_late_dead is enabled.")
    rollout_seed: int = Field(default=0, ge=0, description="Seed offset added to rollout RNG — use different values per bot to get different stochastic estimates.")
    opponent_cards: List[int] = Field(default_factory=list, description="Opponent's visible board cards (top+middle+bottom). These are dead cards that cannot appear in our draws.")


def _deals_remaining_from_board(top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> int:
    """
    After initial 5, each remaining deal places 2 cards (and discards 1) until 13 cards are placed.
    We infer remaining deals from number of placed cards.
    """
    placed = int(len(top) + len(middle) + len(bottom))
    remaining_to_place = 13 - placed
    if remaining_to_place <= 0:
        return 0
    # Should be even in valid states; use ceil just in case.
    return int((remaining_to_place + 1) // 2)


def _apply_action_to_state(
    *,
    top: List[int],
    middle: List[int],
    bottom: List[int],
    discard: List[int],
    act: "DealAction",
) -> Tuple[List[int], List[int], List[int], List[int]]:
    nt = list(top) + list(act.place_top)
    nm = list(middle) + list(act.place_middle)
    nb = list(bottom) + list(act.place_bottom)
    nd = list(discard)
    if act.discard_card is not None:
        nd.append(int(act.discard_card))
    return nt, nm, nb, nd


def _final_score(top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> Tuple[int, bool]:
    """Returns (royalty_score, is_foul). Foul score is 0 (not -6)."""
    b = score_hand(top, middle, bottom)
    return int(b.score), bool(b.foul)


def _stage_lambda(placed_total: int) -> float:
    """
    Round proxy:
      <=7 cards placed (R0/R1) : early, higher opp-cost
      <=9 cards placed (R2)    : mid
      else (R3/R4)             : late
    """
    if placed_total <= 7:
        return 0.7
    if placed_total <= 9:
        return 0.4
    return 0.2


def _compute_marginals_for_deal(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    deal: Sequence[int],
    limits: Dict[str, int],
) -> Dict[str, Dict[int, float]]:
    """
    Marginal value of placing each deal card into each row:
    marginal[row][cid] = eval(board with cid in row) - eval(board)
    """
    base = float(evaluate_board(list(top), list(middle), list(bottom)))
    marginals = {"top": {}, "middle": {}, "bottom": {}}

    def add_if(row_name: str, cid: int) -> None:
        if row_name == "top":
            if len(top) >= limits["top"]:
                return
            val = float(evaluate_board(list(top) + [cid], list(middle), list(bottom)))
        elif row_name == "middle":
            if len(middle) >= limits["middle"]:
                return
            val = float(evaluate_board(list(top), list(middle) + [cid], list(bottom)))
        else:
            if len(bottom) >= limits["bottom"]:
                return
            val = float(evaluate_board(list(top), list(middle), list(bottom) + [cid]))
        marginals[row_name][cid] = val - base

    for c in deal:
        add_if("top", c)
        add_if("middle", c)
        add_if("bottom", c)

    return marginals
def _rollout_utility_for_action(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    act: "DealAction",
    limits: Dict[str, int],
    n_rollouts: int,
    foul_lambda: float,
    rollout_seed_offset: int = 0,
    opponent_cards: Sequence[int] = (),
) -> Tuple[float, float, float]:
    """
    Returns (utility, foul_rate, exp_score) by rolling out to end of hand with the baseline heuristic policy.
    We sample future deals from the remaining deck (minus used/known cards and opponent's visible cards).
    """
    if n_rollouts <= 0:
        raise ValueError("n_rollouts must be > 0")

    # Apply current action first
    t0, m0, b0, d0 = _apply_action_to_state(top=list(top), middle=list(middle), bottom=list(bottom), discard=list(discard), act=act)
    deals_rem = _deals_remaining_from_board(t0, m0, b0)
    if deals_rem <= 0:
        exp_score, is_foul_now = _final_score(t0, m0, b0)
        exp = float(exp_score)
        foul_rate = 1.0 if is_foul_now else 0.0
        util = exp - float(foul_lambda) * float(foul_rate)
        return float(util), float(foul_rate), float(exp)

    # Opponent's visible cards are dead — they cannot be dealt to us in future rounds.
    used0 = set(t0) | set(m0) | set(b0) | set(d0) | set(opponent_cards)
    rng = random.Random(_stable_seed(tuple(sorted(used0)), n_rollouts) + rollout_seed_offset)

    foul_n = 0
    score_sum = 0.0

    for _ in range(n_rollouts):
        cur_t = list(t0)
        cur_m = list(m0)
        cur_b = list(b0)
        cur_d = list(d0)
        # play out remaining deals
        for _j in range(deals_rem):
            # IMPORTANT: sample from the CURRENT remaining deck so we don't re-draw already-used cards.
            used_now = set(cur_t) | set(cur_m) | set(cur_b) | set(cur_d)
            deck_now = remaining_deck_ids(used_now)
            deal3 = rng.sample(deck_now, 3)
            acts = enumerate_deal_actions(
                top=cur_t, middle=cur_m, bottom=cur_b, discard=cur_d, deal=deal3, limits=limits
            )
            best = acts[0]
            best_s = float("-inf")
            # Determine how many deals remain after this one (for lookahead gating)
            _deals_so_far = _j + 1
            _deals_after_this = deals_rem - _deals_so_far
            for a in acts:
                nt, nm, nb, nd = _apply_action_to_state(top=cur_t, middle=cur_m, bottom=cur_b, discard=cur_d, act=a)
                s = evaluate_board(nt, nm, nb)
                if a.discard_card is not None:
                    s -= _discard_penalty(a.discard_card, nt, nm, nb)
                s -= _top_lock_penalty(
                    top_before=cur_t,
                    middle_before=cur_m,
                    bottom_before=cur_b,
                    new_top=nt,
                    new_middle=nm,
                    placed_to_top=len(a.place_top),
                )
                # Outs-aware lookahead: use lookahead_target_score (which calls outs.py
                # for each partial row using the live deck) instead of coarse proxies.
                # Skip on the very last deal — all rows are nearly full so it returns ~0
                # anyway, and skipping saves the outs calculation on a busy final step.
                # lookahead_target_score includes _fl_future_ev for the top row via Fix 1.
                if _deals_after_this >= 1:
                    s += 0.55 * lookahead_target_score(nt, nm, nb, dead_ids=list(nd))
                elif len(nt) == 3:
                    # Last deal: only apply FL future EV for a complete top row
                    _roll_known = set(nt) | set(nm) | set(nb) | set(nd)
                    s += _fl_future_ev(nt, _roll_known)
                if s > best_s:
                    best_s = float(s)
                    best = a
            cur_t, cur_m, cur_b, cur_d = _apply_action_to_state(top=cur_t, middle=cur_m, bottom=cur_b, discard=cur_d, act=best)

        # Final board score
        sfinal, sfinal_foul = _final_score(cur_t, cur_m, cur_b)
        score_sum += float(sfinal)
        if sfinal_foul:
            foul_n += 1

    foul_rate = float(foul_n) / float(n_rollouts)
    exp_score = score_sum / float(n_rollouts)
    util = exp_score - float(foul_lambda) * foul_rate
    return float(util), float(foul_rate), float(exp_score)


class AutoPlaceResponse(BaseModel):
    place_top: List[int]
    place_middle: List[int]
    place_bottom: List[int]
    discard_card: Optional[int]
    score: float


@dataclass(frozen=True, slots=True)
class DealAction:
    """
    A single Pineapple action for a (possibly partially resolved) 3-card deal:
    - place_* contain ONLY the newly placed cards from this deal
    - discard_card is the card discarded from this deal (or None if already discarded)
    """
    place_top: Tuple[int, ...] = ()
    place_middle: Tuple[int, ...] = ()
    place_bottom: Tuple[int, ...] = ()
    discard_card: Optional[int] = None

    def as_response(self, score: float) -> AutoPlaceResponse:
        return AutoPlaceResponse(
            place_top=list(self.place_top),
            place_middle=list(self.place_middle),
            place_bottom=list(self.place_bottom),
            discard_card=self.discard_card,
            score=float(score),
        )


def _rank_counts(ids: Iterable[int]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for x in ids:
        r = card_id_to_card(x).rank
        d[r] = d.get(r, 0) + 1
    return d


def _suit_counts(ids: Iterable[int]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for x in ids:
        s = card_id_to_card(x).suit
        d[s] = d.get(s, 0) + 1
    return d


def _discard_penalty(discard_cid: int, top: List[int], middle: List[int], bottom: List[int]) -> float:
    """
    Penalize discarding cards that strongly support an existing plan
    (pairs in-progress, obvious flush draws, completing a second pair on bottom).
    """
    c = card_id_to_card(discard_cid)
    pen = 0.0

    top_r = _rank_counts(top)
    if len(top) < 3 and top_r.get(c.rank, 0) >= 1:
        pen += 1.0

    mid_r = _rank_counts(middle)
    if len(middle) < 5 and mid_r.get(c.rank, 0) >= 1:
        pen += 0.6

    bot_r = _rank_counts(bottom)
    if len(bottom) < 5 and bot_r.get(c.rank, 0) >= 1:
        pen += 0.6

    # -------------------------------------------------------------------------
    # Bottom catch-up protection (late-game foul driver):
    # - Don't discard cards that pair Bottom (pair-maker).
    # - Don't discard Bottom's flush suit when Bottom is already 3+ suited.
    # These penalties ramp up when Bottom has few slots left or is structurally behind.
    # -------------------------------------------------------------------------
    bot_slots_left = 5 - len(bottom)
    mid_slots_left = 5 - len(middle)

    bot_has_pair = (max(bot_r.values()) if bot_r else 0) >= 2
    mid_r = _rank_counts(middle)
    mid_has_pair = (max(mid_r.values()) if mid_r else 0) >= 2

    bot_s = _suit_counts(bottom)
    bot_suit_max = max(bot_s.values()) if bot_s else 0

    # crude "bottom behind / needs rescue" signal
    bottom_needs_rescue = (not bot_has_pair) and (mid_has_pair or (len(middle) >= 4) or (mid_slots_left <= 1))

    # Pair-maker: discarding a rank already present on bottom removes a direct pairing out.
    if bot_slots_left >= 1 and bot_r.get(c.rank, 0) >= 1:
        if bot_slots_left <= 2:
            pen += 6.0  # late: keep pair-makers
        elif bottom_needs_rescue:
            pen += 3.0

    # Bottom flush continuation: if bottom is 3+ suited and still has room, do not discard that suit.
    if bot_slots_left >= 1 and bot_suit_max >= 3 and (c.suit in bot_s):
        if bot_slots_left <= 2:
            pen += 7.0
        else:
            pen += 3.5

    if len(bottom) < 5:
        has_pair_already = (max(bot_r.values()) if bot_r else 0) >= 2
        would_make_second_pair = has_pair_already and bot_r.get(c.rank, 0) == 1
        if would_make_second_pair:
            pen += 1.2

    # Flush-draw value (only for 5-card rows)
    mid_s = _suit_counts(middle)
    if len(middle) < 5:
        m = max(mid_s.values()) if mid_s else 0
        if m >= 2 and (m + (5 - len(middle))) >= 5 and c.suit in mid_s:
            pen += 0.35 * float(mid_s[c.suit])

    bot_s = _suit_counts(bottom)
    if len(bottom) < 5:
        m = max(bot_s.values()) if bot_s else 0
        if m >= 2 and (m + (5 - len(bottom))) >= 5 and c.suit in bot_s:
            pen += 0.55 * float(bot_s[c.suit])
        if bot_s.get(c.suit, 0) >= 3 and (5 - len(bottom)) >= 2:
            pen += 1.75

    pen += 0.03 * (c.rank / 14.0)
    return pen


def _resolve_deal_state(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    deal: Sequence[int],
    limits: Dict[str, int],
) -> Tuple[List[int], int, int]:
    """
    Returns (remaining_deal_cards, place_needed, discard_needed) for a 3-card deal.
    Allows overlap between deal and board/discard: overlap means the card is already resolved.
    """
    deal_cards = list(deal)
    deal_set = set(deal_cards)
    used_board = set(top) | set(middle) | set(bottom) | set(discard)

    placed_from_deal = (set(top) | set(middle) | set(bottom)) & deal_set
    discarded_from_deal = set(discard) & deal_set

    remaining = [c for c in deal_cards if c not in used_board]
    place_needed = max(0, 2 - len(placed_from_deal))
    discard_needed = max(0, 1 - len(discarded_from_deal))

    # Clamp in case user has odd overlap; downstream will handle mismatch gracefully.
    place_needed = min(place_needed, max(0, limits["top"] - len(top)) + max(0, limits["middle"] - len(middle)) + max(0, limits["bottom"] - len(bottom)))
    discard_needed = min(discard_needed, len(remaining))
    return remaining, place_needed, discard_needed


def enumerate_deal_actions(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    deal: Sequence[int],
    limits: Dict[str, int],
) -> List[DealAction]:
    """
    Enumerate all legal actions for the CURRENT state of a 3-card deal.
    Returns actions as (new placements + discard) for only the unresolved deal cards.
    """
    remaining, place_needed, discard_needed = _resolve_deal_state(
        top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, limits=limits
    )
    if place_needed == 0 and discard_needed == 0:
        return [DealAction()]

    if len(remaining) != place_needed + discard_needed:
        # Best effort: no legal action enumeration for inconsistent state
        return [DealAction()]

    actions: List[DealAction] = []

    discard_choices = [()] if discard_needed == 0 else list(combinations(remaining, discard_needed))
    for disc_tuple in discard_choices:
        disc_set = set(disc_tuple)
        to_place = [c for c in remaining if c not in disc_set]

        for rows in product(("top", "middle", "bottom"), repeat=len(to_place)):
            add = {"top": 0, "middle": 0, "bottom": 0}
            for r in rows:
                add[r] += 1
            if len(top) + add["top"] > limits["top"]:
                continue
            if len(middle) + add["middle"] > limits["middle"]:
                continue
            if len(bottom) + add["bottom"] > limits["bottom"]:
                continue

            pt: List[int] = []
            pm: List[int] = []
            pb: List[int] = []
            for c, r in zip(to_place, rows):
                if r == "top":
                    pt.append(c)
                elif r == "middle":
                    pm.append(c)
                else:
                    pb.append(c)

            discard_card = (list(disc_tuple)[0] if disc_tuple else None)
            actions.append(
                DealAction(place_top=tuple(pt), place_middle=tuple(pm), place_bottom=tuple(pb), discard_card=discard_card)
            )

    return actions


def _stable_seed(card_ids: Sequence[int], n: int) -> int:
    # Deterministic seed based on inputs (avoid Python's randomized hash).
    seed = 2166136261  # FNV-ish
    for cid in card_ids:
        seed = (seed ^ (cid + 1)) * 16777619
        seed &= 0xFFFFFFFF
    seed = (seed ^ (n & 0xFFFFFFFF)) * 16777619
    seed &= 0xFFFFFFFF
    return seed


def _gap_penalty(card_ids: Sequence[int]) -> float:
    ranks = sorted({card_id_to_card(cid).rank for cid in card_ids})
    if len(ranks) <= 1:
        return 0.0
    span = ranks[-1] - ranks[0]
    ideal_span = len(ranks) - 1  # perfect connectedness
    extra = max(0, span - ideal_span)
    return extra / 12.0  # roughly 0..1


def _class_to_feature_probs(class_probs: Dict[str, float]) -> Dict[str, float]:
    # Derived “potential” features from final-hand-class probabilities.
    p_pair = (
        class_probs.get("pair", 0.0)
        + class_probs.get("two_pair", 0.0)
        + class_probs.get("trips", 0.0)
        + class_probs.get("full_house", 0.0)
        + class_probs.get("quads", 0.0)
    )
    p_trips = class_probs.get("trips", 0.0) + class_probs.get("full_house", 0.0)
    p_straight = class_probs.get("straight", 0.0) + class_probs.get("straight_flush", 0.0)
    p_flush = class_probs.get("flush", 0.0) + class_probs.get("straight_flush", 0.0)
    p_fullhouse = class_probs.get("full_house", 0.0)
    p_quads = class_probs.get("quads", 0.0)
    return {
        "pair": p_pair,
        "trips": p_trips,
        "straight": p_straight,
        "flush": p_flush,
        "fullhouse": p_fullhouse,
        "quads": p_quads,
    }


StatsCacheKey = Tuple[Tuple[int, ...], Tuple[int, ...], int]
_STATS_CACHE: Dict[StatsCacheKey, Dict[str, float]] = {}

_TB_MAX = (14 * (15**4)) + (14 * (15**3)) + (14 * (15**2)) + (14 * 15) + 14


def _estimate_stats_for_base(base_ids: Sequence[int], excluded_ids: Sequence[int], n: int) -> Dict[str, float]:
    base_key = tuple(sorted(base_ids))
    excluded_key = tuple(sorted(set(excluded_ids) - set(base_key)))
    cache_key: StatsCacheKey = (base_key, excluded_key, n)
    cached = _STATS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    need = 5 - len(base_key)
    if need < 0:
        raise ValueError("selected + candidate cannot exceed 5 cards")

    class_counts: Dict[str, int] = {
        "high_card": 0,
        "pair": 0,
        "two_pair": 0,
        "trips": 0,
        "straight": 0,
        "flush": 0,
        "full_house": 0,
        "quads": 0,
        "straight_flush": 0,
    }
    tb_sum = 0.0

    if need == 0:
        hand_class, hr = rank5_ids(base_key)
        class_counts[hand_class] += 1
        tb_sum += float(hr.tb_scalar)
        probs = {k: (1.0 if v == 1 else 0.0) for k, v in class_counts.items()}
        stats = {**probs, "tb_norm": float(tb_sum / _TB_MAX)}
        _STATS_CACHE[cache_key] = stats
        return stats

    excluded_all = tuple(sorted(set(base_key).union(excluded_key)))
    deck = remaining_deck_ids(excluded_all)
    rng = random.Random(_stable_seed(excluded_all, n))

    for _ in range(n):
        draw = rng.sample(deck, need)
        hand = list(base_key) + draw
        hand_class, hr = rank5_ids(hand)
        class_counts[hand_class] += 1
        tb_sum += float(hr.tb_scalar)

    inv = 1.0 / float(n)
    probs = {k: v * inv for k, v in class_counts.items()}
    stats = {**probs, "tb_norm": float((tb_sum * inv) / _TB_MAX)}
    _STATS_CACHE[cache_key] = stats
    return stats


def compute_heatmap(req: HeatmapRequest, *, excluded_ids: Optional[Sequence[int]] = None) -> HeatmapResponse:
    selected = list(req.selected)
    if len(selected) != len(set(selected)):
        raise ValueError("selected must contain unique card ids")
    for cid in selected:
        if not (0 <= cid <= 51):
            raise ValueError(f"selected card id out of range: {cid}")

    selected_set = set(selected)
    excluded_set = set(excluded_ids or [])
    # Don't treat the local selected cards as excluded; they are already accounted for.
    excluded_set -= selected_set
    weights = req.weights or Weights()

    values: Dict[str, Optional[float]] = {}
    breakdown: Dict[str, Breakdown] = {}
    raw_scores: Dict[int, float] = {}

    for cid in range(52):
        key = str(cid)
        if cid in selected_set:
            values[key] = None
            breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
        elif cid in excluded_set:
            values[key] = None
            breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
        else:
            base = selected + [cid]
            stats = _estimate_stats_for_base(base, excluded_set, req.n)
            class_probs = {k: v for k, v in stats.items() if k != "tb_norm"}
            feat_probs = _class_to_feature_probs(class_probs)
            gap = _gap_penalty(base)
            tb_norm = float(stats.get("tb_norm", 0.0))

            raw_score = (
                weights.w_pair * feat_probs["pair"]
                + weights.w_trips * feat_probs["trips"]
                + weights.w_straight * feat_probs["straight"]
                + weights.w_flush * feat_probs["flush"]
                + weights.w_fullhouse * feat_probs["fullhouse"]
                + weights.w_quads * feat_probs["quads"]
                - weights.w_gap_penalty * gap
                + weights.w_kicker * tb_norm
            )

            raw_scores[cid] = float(raw_score)
            breakdown[key] = Breakdown(
                disabled=False,
                score=float(raw_score),
                gap_penalty=float(gap),
                probs={
                    **feat_probs,
                    "raw_score": float(raw_score),
                    "tb_norm": float(tb_norm),
                    **{f"class_{k}": float(v) for k, v in class_probs.items()},
                },
            )

    # Convert to a more intuitive “+EV” score around 0.00 by mean-centering
    # across all non-selected candidate cards for this request.
    if raw_scores:
        mean_raw = sum(raw_scores.values()) / float(len(raw_scores))
    else:
        mean_raw = 0.0

    ev_scores: Dict[int, float] = {}
    for cid in range(52):
        key = str(cid)
        if cid in selected_set or cid in excluded_set:
            values[key] = None
            continue
        ev = raw_scores[cid] - mean_raw
        ev_scores[cid] = float(ev)
        # Keep tooltip/diagnostics consistent with displayed score.
        b = breakdown[key]
        breakdown[key] = Breakdown(
            disabled=b.disabled,
            score=float(ev),
            gap_penalty=b.gap_penalty,
            probs=b.probs,
        )

    # Normalize to [0, 1] for display/ranking: 0 = worst, 1 = best (per request).
    if ev_scores:
        min_ev = min(ev_scores.values())
        max_ev = max(ev_scores.values())
        denom = max_ev - min_ev
    else:
        min_ev = 0.0
        denom = 0.0

    for cid in range(52):
        key = str(cid)
        if cid in selected_set or cid in excluded_set:
            values[key] = None
            continue
        ev = ev_scores[cid]
        if denom == 0.0:
            norm = 0.5
        else:
            norm = (ev - min_ev) / denom
        values[key] = float(norm)
        b = breakdown[key]
        # Surface both the normalized score (for UI) and the raw/EV for debugging.
        probs = dict(b.probs or {})
        probs["ev_score"] = float(ev)
        probs["norm_score"] = float(norm)
        breakdown[key] = Breakdown(
            disabled=b.disabled,
            score=float(norm),
            gap_penalty=b.gap_penalty,
            probs=probs,
        )

    return HeatmapResponse(values=values, breakdown=breakdown)


def compute_heatmap_triple(req: HeatmapTripleRequest) -> HeatmapTripleResponse:
    # Validate: board/discard must be unique; deal must be unique.
    # NOTE: we intentionally allow overlap between deal and board/discard because a user
    # may place/discard a dealt card while keeping the deal list intact until the round resolves.
    board_ids = list(req.top) + list(req.middle) + list(req.bottom) + list(req.discard)
    if len(board_ids) != len(set(board_ids)):
        raise ValueError("top/middle/bottom/discard selections must be globally unique")
    if len(req.deal) != len(set(req.deal)):
        raise ValueError("deal cards must be unique")
    for cid in board_ids + list(req.deal):
        if not (0 <= cid <= 51):
            raise ValueError(f"selected card id out of range: {cid}")

    used = set(board_ids)

    limits = {"top": 3, "middle": 5, "bottom": 5}

    foul_locked = _inevitable_foul_now(req.top, req.middle, req.bottom)

    if foul_locked:
        def foul_row(selected: List[int]) -> HeatmapResponse:
            selected_set = set(selected)
            excluded_set = used - selected_set
            values: Dict[str, Optional[float]] = {}
            breakdown: Dict[str, Breakdown] = {}
            for cid in range(52):
                key = str(cid)
                disabled = (cid in selected_set) or (cid in excluded_set)
                values[key] = None if disabled else 0.0
                breakdown[key] = Breakdown(
                    disabled=bool(disabled),
                    score=None if disabled else 0.0,
                    gap_penalty=None,
                    probs=None if disabled else {"foul_locked": 1.0},
                )
            return HeatmapResponse(values=values, breakdown=breakdown)

        return HeatmapTripleResponse(
            top=foul_row(list(req.top)),
            middle=foul_row(list(req.middle)),
            bottom=foul_row(list(req.bottom)),
            discard=foul_row(list(req.discard)),
            foul_locked=True,
        )

    def score_board(top: List[int], middle: List[int], bottom: List[int]) -> float:
        return evaluate_board(top, middle, bottom)

    def normalize(raw: Dict[int, float]) -> Dict[int, float]:
        if not raw:
            return {}
        vals = list(raw.values())
        mn, mx = min(vals), max(vals)
        denom = mx - mn
        normed = {}
        for k, v in raw.items():
            if denom == 0:
                normed[k] = 0.5
            else:
                normed[k] = (v - mn) / denom
        return normed

    # If a deal is active (3 cards), score combined actions so rows don't fight.
    if len(req.deal) == 3:
        deal_cards = list(req.deal)
        deal_set = set(deal_cards)
        used_board = set(board_ids)
        placed_from_deal = set(req.top).union(req.middle).union(req.bottom).intersection(deal_set)
        discarded_from_deal = set(req.discard).intersection(deal_set)
        remaining_deal = [c for c in deal_cards if c not in used_board]
        place_needed = max(0, 2 - len(placed_from_deal))
        discard_needed = max(0, 1 - len(discarded_from_deal))
        placed_total = len(req.top) + len(req.middle) + len(req.bottom)
        opp_lambda = _stage_lambda(placed_total)
        marginals = _compute_marginals_for_deal(
            top=req.top, middle=req.middle, bottom=req.bottom, deal=req.deal, limits=limits
        )

        def opp_penalty(card_id: int, row_name: str) -> float:
            chosen = marginals.get(row_name, {}).get(card_id)
            if chosen is None:
                return 0.0
            other_rows = [r for r in ("top", "middle", "bottom") if r != row_name]
            other_vals = [marginals.get(r, {}).get(card_id) for r in other_rows]
            other_max = max((v for v in other_vals if v is not None), default=None)
            if other_max is None:
                return 0.0
            return max(0.0, other_max - chosen)

        def discard_penalty(discard_cid: int, top: List[int], middle: List[int], bottom: List[int]) -> float:
            # IMPORTANT: keep deal-mode heatmap discard penalties aligned with /autoplace.
            return float(_discard_penalty(discard_cid, top, middle, bottom))

        def best_action_with_forced(card_id: int, target_row: str) -> float:
            if card_id not in deal_set:
                return float("-inf")
            if card_id not in remaining_deal:
                return float("-inf")
            if place_needed <= 0:
                return float("-inf")
            # capacity check for forced card
            if len(req.__getattribute__(target_row)) >= limits[target_row]:
                return float("-inf")
            others = [c for c in remaining_deal if c != card_id]
            best = float("-inf")
            # After forcing this placement, finish remaining action for this deal.
            # Remaining requirements after placing forced:
            pn = place_needed - 1
            dn = discard_needed
            # Enumerate discard choices if needed
            discard_choices = [None] if dn == 0 else others[:]  # type: ignore[list-item]
            for disc in discard_choices:
                rem_after_disc = [c for c in others if c != disc] if disc is not None else list(others)
                # place remaining pn cards (0 or 1) into any rows
                if pn == 0:
                    new_top = list(req.top)
                    new_mid = list(req.middle)
                    new_bot = list(req.bottom)
                    if target_row == "top":
                        new_top.append(card_id)
                    elif target_row == "middle":
                        new_mid.append(card_id)
                    else:
                        new_bot.append(card_id)
                    act = DealAction(
                        place_top=(card_id,) if target_row == "top" else (),
                        place_middle=(card_id,) if target_row == "middle" else (),
                        place_bottom=(card_id,) if target_row == "bottom" else (),
                        discard_card=disc,
                    )
                    s = _score_deal_action(
                        top_before=req.top,
                        middle_before=req.middle,
                        bottom_before=req.bottom,
                        discard_before=req.discard,
                        deal=req.deal,
                        act=act,
                        limits=limits,
                        opp_lambda=float(opp_lambda),
                        marginals=marginals,
                    )
                    best = max(best, float(s))
                    continue

                if pn == 1:
                    for keep in rem_after_disc:
                        for row_keep in ("top", "middle", "bottom"):
                            add = {"top": 0, "middle": 0, "bottom": 0}
                            add[target_row] += 1
                            add[row_keep] += 1
                            if len(req.top) + add["top"] > limits["top"]:
                                continue
                            if len(req.middle) + add["middle"] > limits["middle"]:
                                continue
                            if len(req.bottom) + add["bottom"] > limits["bottom"]:
                                continue
                            new_top = list(req.top)
                            new_mid = list(req.middle)
                            new_bot = list(req.bottom)
                            if target_row == "top":
                                new_top.append(card_id)
                            elif target_row == "middle":
                                new_mid.append(card_id)
                            else:
                                new_bot.append(card_id)
                            if row_keep == "top":
                                new_top.append(keep)
                            elif row_keep == "middle":
                                new_mid.append(keep)
                            else:
                                new_bot.append(keep)
                            act = DealAction(
                                place_top=tuple([c for c, r in ((card_id, target_row), (keep, row_keep)) if r == "top"]),
                                place_middle=tuple([c for c, r in ((card_id, target_row), (keep, row_keep)) if r == "middle"]),
                                place_bottom=tuple([c for c, r in ((card_id, target_row), (keep, row_keep)) if r == "bottom"]),
                                discard_card=disc,
                            )
                            s = _score_deal_action(
                                top_before=req.top,
                                middle_before=req.middle,
                                bottom_before=req.bottom,
                                discard_before=req.discard,
                                deal=req.deal,
                                act=act,
                                limits=limits,
                                opp_lambda=float(opp_lambda),
                                marginals=marginals,
                            )
                            best = max(best, float(s))
            return best

        def best_action_with_discard(card_id: int) -> float:
            if card_id not in deal_set:
                return float("-inf")
            if card_id not in remaining_deal:
                return float("-inf")
            if discard_needed <= 0:
                return float("-inf")
            others = [c for c in remaining_deal if c != card_id]
            best = float("-inf")
            # After discarding card_id, place remaining cards if needed.
            pn = place_needed
            if pn == 0:
                s = score_board(list(req.top), list(req.middle), list(req.bottom)) - discard_penalty(card_id, list(req.top), list(req.middle), list(req.bottom))
                s -= opp_lambda * opp_penalty(card_id, "discard")
                return s
            if pn == 1:
                keep_cards = others[:]
                for keep in keep_cards:
                    for row_keep in ("top", "middle", "bottom"):
                        add = {"top": 0, "middle": 0, "bottom": 0}
                        add[row_keep] += 1
                        if len(req.top) + add["top"] > limits["top"]:
                            continue
                        if len(req.middle) + add["middle"] > limits["middle"]:
                            continue
                        if len(req.bottom) + add["bottom"] > limits["bottom"]:
                            continue
                        new_top = list(req.top)
                        new_mid = list(req.middle)
                        new_bot = list(req.bottom)
                        if row_keep == "top":
                            new_top.append(keep)
                        elif row_keep == "middle":
                            new_mid.append(keep)
                        else:
                            new_bot.append(keep)
                        act = DealAction(
                            place_top=(keep,) if row_keep == "top" else (),
                            place_middle=(keep,) if row_keep == "middle" else (),
                            place_bottom=(keep,) if row_keep == "bottom" else (),
                            discard_card=card_id,
                        )
                        s = _score_deal_action(
                            top_before=req.top,
                            middle_before=req.middle,
                            bottom_before=req.bottom,
                            discard_before=req.discard,
                            deal=req.deal,
                            act=act,
                            limits=limits,
                            opp_lambda=float(opp_lambda),
                            marginals=marginals,
                        )
                        best = max(best, float(s))
                return best
            # pn == 2
            if len(others) < 2:
                return float("-inf")
            for r1 in ("top", "middle", "bottom"):
                for r2 in ("top", "middle", "bottom"):
                    add = {"top": 0, "middle": 0, "bottom": 0}
                    add[r1] += 1
                    add[r2] += 1
                    if len(req.top) + add["top"] > limits["top"]:
                        continue
                    if len(req.middle) + add["middle"] > limits["middle"]:
                        continue
                    if len(req.bottom) + add["bottom"] > limits["bottom"]:
                        continue
                    new_top = list(req.top)
                    new_mid = list(req.middle)
                    new_bot = list(req.bottom)
                    if r1 == "top":
                        new_top.append(others[0])
                    elif r1 == "middle":
                        new_mid.append(others[0])
                    else:
                        new_bot.append(others[0])
                    if r2 == "top":
                        new_top.append(others[1])
                    elif r2 == "middle":
                        new_mid.append(others[1])
                    else:
                        new_bot.append(others[1])
                    act = DealAction(
                        place_top=tuple([c for c, r in ((others[0], r1), (others[1], r2)) if r == "top"]),
                        place_middle=tuple([c for c, r in ((others[0], r1), (others[1], r2)) if r == "middle"]),
                        place_bottom=tuple([c for c, r in ((others[0], r1), (others[1], r2)) if r == "bottom"]),
                        discard_card=card_id,
                    )
                    s = _score_deal_action(
                        top_before=req.top,
                        middle_before=req.middle,
                        bottom_before=req.bottom,
                        discard_before=req.discard,
                        deal=req.deal,
                        act=act,
                        limits=limits,
                        opp_lambda=float(opp_lambda),
                        marginals=marginals,
                    )
                    best = max(best, float(s))
            return best

        def build_for_row(row_name: str, current: List[int]) -> HeatmapResponse:
            raw: Dict[int, float] = {}
            values: Dict[str, Optional[float]] = {}
            breakdown: Dict[str, Breakdown] = {}
            for cid in range(52):
                key = str(cid)
                if cid in used and cid not in deal_set:
                    values[key] = None
                    breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                    continue
                if cid not in deal_set:
                    # hide non-dealt cards during deal suggestions
                    values[key] = None
                    breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                    continue
                # already placed/discarded deal cards are not candidates
                if cid in used_board:
                    values[key] = None
                    breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                    continue
                if len(current) >= limits[row_name]:
                    values[key] = None
                    breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                    continue
                score = best_action_with_forced(cid, row_name)
                raw[cid] = score
            normed = normalize(raw)
            for cid in range(52):
                key = str(cid)
                if key in values:
                    continue
                values[key] = normed.get(cid)
                breakdown[key] = Breakdown(disabled=False, score=values[key], gap_penalty=None, probs={"raw_score": raw[cid]})
            return HeatmapResponse(values=values, breakdown=breakdown)

        def build_discard() -> HeatmapResponse:
            raw: Dict[int, float] = {}
            values: Dict[str, Optional[float]] = {}
            breakdown: Dict[str, Breakdown] = {}
            for cid in range(52):
                key = str(cid)
                if cid not in deal_set:
                    values[key] = None
                    breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                    continue
                if cid in used_board:
                    values[key] = None
                    breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                    continue
                score = best_action_with_discard(cid)
                raw[cid] = score
            normed = normalize(raw)
            for cid in range(52):
                key = str(cid)
                if key in values:
                    continue
                values[key] = normed.get(cid)
                breakdown[key] = Breakdown(disabled=False, score=values[key], gap_penalty=None, probs={"raw_score": raw[cid]})
            return HeatmapResponse(values=values, breakdown=breakdown)

        top = build_for_row("top", req.top)
        middle = build_for_row("middle", req.middle)
        bottom = build_for_row("bottom", req.bottom)
        discard_resp = build_discard()
        return HeatmapTripleResponse(top=top, middle=middle, bottom=bottom, discard=discard_resp)

    def compute_row(
        row_name: Literal["top", "middle", "bottom"],
        row_cards: List[int],
        other_rows: Tuple[List[int], List[int]],
        excluded: set[int],
    ) -> HeatmapResponse:
        """
        Build a heatmap for a single row by scoring the *entire board* after
        hypothetically adding each candidate card to this row, while respecting
        globally-used/excluded cards.
        """
        raw: Dict[int, float] = {}
        values: Dict[str, Optional[float]] = {}
        breakdown: Dict[str, Breakdown] = {}

        row_set = set(row_cards)
        is_full = len(row_cards) >= limits[row_name]

        for cid in range(52):
            key = str(cid)
            if cid in row_set or cid in excluded or is_full:
                values[key] = None
                breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
                continue

            if row_name == "top":
                new_top = list(row_cards) + [cid]
                new_mid = list(other_rows[0])
                new_bot = list(other_rows[1])
            elif row_name == "middle":
                new_top = list(other_rows[0])
                new_mid = list(row_cards) + [cid]
                new_bot = list(other_rows[1])
            else:
                new_top = list(other_rows[0])
                new_mid = list(other_rows[1])
                new_bot = list(row_cards) + [cid]

            score = score_board(new_top, new_mid, new_bot)
            raw[cid] = score

        normed = normalize(raw)
        for cid, score in raw.items():
            key = str(cid)
            values[key] = normed.get(cid)
            breakdown[key] = Breakdown(
                disabled=False,
                score=values[key],
                gap_penalty=None,
                probs={"raw_score": float(score)},
            )

        return HeatmapResponse(values=values, breakdown=breakdown)

    # Row exclusions: used minus that row
    excl_top = used - set(req.top)
    excl_mid = used - set(req.middle)
    excl_bot = used - set(req.bottom)

    top = compute_row("top", req.top, (req.middle, req.bottom), excl_top)
    middle = compute_row("middle", req.middle, (req.top, req.bottom), excl_mid)
    bottom = compute_row("bottom", req.bottom, (req.top, req.middle), excl_bot)

    # Discard heatmap: score board with candidate added to discard (only if not used)
    raw_discard: Dict[int, float] = {}
    disc_values: Dict[str, Optional[float]] = {}
    disc_breakdown: Dict[str, Breakdown] = {}
    disc_set = set(req.discard)
    for cid in range(52):
        key = str(cid)
        if cid in used:
            disc_values[key] = None
            disc_breakdown[key] = Breakdown(disabled=True, score=None, gap_penalty=None, probs=None)
            continue
        # Simple discard heuristic: prefer discarding lower-impact cards; penalize high ranks
        rank = card_id_to_card(cid).rank
        raw_discard[cid] = -float(rank)

    norm_discard = normalize(raw_discard)
    for cid in range(52):
        key = str(cid)
        if key in disc_values:
            continue
        disc_values[key] = norm_discard.get(cid)
        disc_breakdown[key] = Breakdown(
            disabled=False, score=disc_values[key], gap_penalty=None, probs={"raw_score": raw_discard[cid]}
        )

    discard_resp = HeatmapResponse(values=disc_values, breakdown=disc_breakdown)

    return HeatmapTripleResponse(top=top, middle=middle, bottom=bottom, discard=discard_resp)


def compute_auto_place(req: AutoPlaceRequest) -> AutoPlaceResponse:
    # Validate: board/discard must be unique; deal must be unique.
    # Allow overlap between deal and board/discard (user may have already placed/discarded a dealt card).
    board_ids = list(req.top) + list(req.middle) + list(req.bottom) + list(req.discard)
    if len(board_ids) != len(set(board_ids)):
        raise ValueError("cards must be unique across top/middle/bottom/discard")
    if len(req.deal) != len(set(req.deal)):
        raise ValueError("deal cards must be unique")
    for cid in board_ids + list(req.deal):
        if not (0 <= cid <= 51):
            raise ValueError(f"card id out of range: {cid}")

    # If no active deal (not 3 cards), just return current score; nothing to place.
    if len(req.deal) != 3:
        return DealAction().as_response(evaluate_board(req.top, req.middle, req.bottom))

    limits = {"top": 3, "middle": 5, "bottom": 5}
    remaining, place_needed, discard_needed = _resolve_deal_state(
        top=req.top, middle=req.middle, bottom=req.bottom, discard=req.discard, deal=req.deal, limits=limits
    )

    # If this deal is already resolved, just report current score.
    if place_needed == 0 and discard_needed == 0:
        return DealAction().as_response(evaluate_board(req.top, req.middle, req.bottom))

    # Safety: if remaining count doesn't match required actions, fall back gracefully.
    if len(remaining) != place_needed + discard_needed:
        # Best effort: recommend nothing.
        return DealAction().as_response(evaluate_board(req.top, req.middle, req.bottom))

    placed_total = len(req.top) + len(req.middle) + len(req.bottom)
    opp_lambda = _stage_lambda(placed_total)
    marginals = _compute_marginals_for_deal(
        top=req.top, middle=req.middle, bottom=req.bottom, deal=req.deal, limits=limits
    )

    # Pass 1: base heuristic score for all actions.
    scored_actions: List[Tuple[DealAction, float]] = []
    for act in enumerate_deal_actions(
        top=req.top,
        middle=req.middle,
        bottom=req.bottom,
        discard=req.discard,
        deal=req.deal,
        limits=limits,
    ):
        score = _score_deal_action(
            top_before=req.top,
            middle_before=req.middle,
            bottom_before=req.bottom,
            discard_before=req.discard,
            deal=req.deal,
            act=act,
            limits=limits,
            opp_lambda=float(opp_lambda),
            marginals=marginals,
            opponent_cards=list(getattr(req, "opponent_cards", [])),
        )
        scored_actions.append((act, float(score)))

    scored_actions.sort(key=lambda x: x[1], reverse=True)

    # Pass 1.5: value net re-ranking on top-_VNET_TOP_K heuristic candidates.
    # The value net was trained on ACTUAL game outcomes (not the heuristic's own score),
    # so it can discover patterns the heuristic misses.  Blended score:
    #   combined = (1 - w) * h_norm + w * v_norm
    vnet_k = min(_VNET_TOP_K, len(scored_actions))
    if vnet_k > 0:
        # round_idx: approximate from total cards placed
        _round_idx = max(1, min(4, placed_total // 3 + 1))
        _opp_dead = list(getattr(req, "opponent_cards", []))

        def _r14_board_getter(act: DealAction) -> Tuple[List[int], List[int], List[int], List[int]]:
            return (
                list(req.top) + list(act.place_top),
                list(req.middle) + list(act.place_middle),
                list(req.bottom) + list(act.place_bottom),
                list(req.discard) + ([act.discard_card] if act.discard_card is not None else []),
            )

        # Split opponent_cards back into top/middle/bottom for GTO features.
        # opponent_cards is a flat list of all placed cards; we don't have row info
        # here, so pass as extra_dead only (opponent-aware features stay zero until
        # the API is extended to pass structured opponent board).
        reranked_top = vnet_rerank(
            scored_actions[:vnet_k],
            board_getter=_r14_board_getter,
            round_idx=_round_idx,
            extra_dead=_opp_dead,
        )
        scored_actions = reranked_top + scored_actions[vnet_k:]

    # Pass 2: optional rollouts — used as a foul-rate filter, not a score replacement.
    # The heuristic still ranks all actions. Rollouts veto candidates with a high foul
    # rate, and we pick the best heuristic-ranked action that passes the foul filter.
    best_action = scored_actions[0][0] if scored_actions else DealAction()

    if req.rollout_n > 0 and scored_actions:
        top_k = max(1, min(int(req.rollout_top_k), len(scored_actions)))
        cand = scored_actions[:top_k]

        placed_total_now = len(req.top) + len(req.middle) + len(req.bottom)
        late = placed_total_now >= 10
        foul_lambda_eff = float(req.foul_lambda)
        if bool(getattr(req, "strict_late_dead", False)) and late:
            foul_lambda_eff += float(getattr(req, "dead_lambda", 0.0))

        # Foul-rate veto threshold: tighten in late game where fouls are catastrophic.
        foul_veto = 0.22 if late else 0.28

        rollout_data: List[Tuple[DealAction, float, float]] = []  # (act, h_score, foul_rate)
        for act, base_s in cand:
            _, foul_rate, _ = _rollout_utility_for_action(
                top=req.top,
                middle=req.middle,
                bottom=req.bottom,
                discard=req.discard,
                act=act,
                limits=limits,
                n_rollouts=int(req.rollout_n),
                foul_lambda=float(foul_lambda_eff),
                rollout_seed_offset=int(getattr(req, "rollout_seed", 0)),
                opponent_cards=list(getattr(req, "opponent_cards", [])),
            )
            rollout_data.append((act, float(base_s), float(foul_rate)))

        # cand is already sorted best→worst by heuristic score.
        # Pick the first candidate whose rollout foul rate is acceptable.
        chosen = None
        for act, h_score, foul_rate in rollout_data:
            if foul_rate <= foul_veto:
                chosen = act
                break

        if chosen is None:
            # Every option looks foul-prone; minimise foul rate (damage control).
            chosen = min(rollout_data, key=lambda x: x[2])[0]

        best_action = chosen

    # Minimal per-deal JSONL log so we can inspect misplays hand-by-hand.
    # This is best-effort and will not crash the server on IO errors.
    def _log_decision() -> None:
        log_path = Path("runs/user_sessions.jsonl")
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "top": list(req.top),
                "middle": list(req.middle),
                "bottom": list(req.bottom),
                "discard": list(req.discard),
                "deal": list(req.deal),
                "action": {
                    "place_top": list(best_action.place_top),
                    "place_middle": list(best_action.place_middle),
                    "place_bottom": list(best_action.place_bottom),
                    "discard": best_action.discard_card,
                },
                "base_score": best_score,
                "rollout_n": int(req.rollout_n),
                "rollout_top_k": int(req.rollout_top_k),
                "foul_lambda": float(req.foul_lambda),
                "strict_late_dead": bool(getattr(req, "strict_late_dead", False)),
                "dead_lambda": float(getattr(req, "dead_lambda", 0.0)),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        except Exception:
            pass

    best_score = scored_actions[0][1] if scored_actions else 0.0
    _log_decision()

    return best_action.as_response(float(best_score))

