from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card, full_deck_ids
from backend.poker.eval5 import rank5_ids
from backend.poker.heuristic import _class_rank_5, _max_class_possible_5, evaluate_board
from backend.poker.initial5 import score_initial5_placement
from backend.poker.ofc_scoring import score_hand
from backend.poker.synergy import (
    DealAction,
    enumerate_deal_actions,
    _discard_penalty,
    _rank_counts,
    _suit_counts,
    AutoPlaceRequest,
    compute_auto_place,
    vnet_rerank,
)


LIMITS = {"top": 3, "middle": 5, "bottom": 5}


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    rollout_n: int
    rollout_top_k: int
    foul_lambda: float
    strict_late_dead: bool
    dead_lambda: float

    def to_autoplace_req(self, *, state: "BoardState", dealt3: Sequence[int]) -> AutoPlaceRequest:
        return AutoPlaceRequest(
            top=list(state.top),
            middle=list(state.middle),
            bottom=list(state.bottom),
            discard=list(state.discard),
            deal=list(dealt3),
            rollout_n=int(self.rollout_n),
            rollout_top_k=int(self.rollout_top_k),
            foul_lambda=float(self.foul_lambda),
            strict_late_dead=bool(self.strict_late_dead),
            dead_lambda=float(self.dead_lambda),
        )

@dataclass(frozen=True, slots=True)
class Initial5PlacementResult:
    dealt5: Tuple[int, ...]
    chosen: DealAction
    n_rollouts: int
    exp_score: float
    foul_rate: float
    utility: float
    foul_lambda: float
    top5: List[Dict[str, float]]


def choose_initial5_with_rollouts(
    dealt5: Sequence[int],
    *,
    n_rollouts: int,
    seed: int,
    foul_lambda: float = 0.0,
    rollout_top_k: int = 12,
) -> Initial5PlacementResult:
    """
    Round 0 helper: given 5 dealt cards, evaluate ALL 232 legal placements.
    Each candidate is evaluated with rollouts to the end of the hand (4 more rounds).
    """
    if len(dealt5) != 5:
        raise ValueError("dealt5 must have exactly 5 cards")
    if len(set(dealt5)) != 5:
        raise ValueError("dealt5 cards must be unique")

    state0 = BoardState()
    actions = _enumerate_initial5_actions(dealt5)

    # Remaining deck = full deck minus dealt5 (future deals are sampled from this).
    deck = full_deck_ids()
    used = set(dealt5)
    remaining = [c for c in deck if c not in used]

    # Fast pass: rank all 232 placements by specialized Round-0 heuristic.
    # Keep heuristic scores — they remain the primary ranking signal.
    scored_h = sorted(((a, score_initial5_placement(dealt5, a)) for a in actions), key=lambda x: x[1], reverse=True)
    cand = scored_h[: max(1, min(int(rollout_top_k), len(scored_h)))]  # (act, h_score)

    # Rollouts measure foul rate for each candidate but do NOT replace the heuristic ranking.
    # The heuristic winner is used unless rollouts flag it as too foul-prone, in which
    # case we fall back to the best heuristic-ranked option with an acceptable foul rate.
    FOUL_VETO = 0.28  # veto any placement that fouls more than 28% of simulated hands

    rng = random.Random(seed & 0xFFFFFFFF)
    rollout_data: List[Tuple[DealAction, float, float, float]] = []  # (act, h_score, foul_rate, exp_score)
    for act, h_score in cand:
        util, foul_rate, exp_score = _rollout_eval_action(
            state_before=state0,
            act=act,
            remaining_deck=remaining,
            rounds_remaining=4,
            rng=rng,
            n_rollouts=n_rollouts,
            foul_lambda=foul_lambda,
            cfg_after=PolicyConfig(
                rollout_n=0,
                rollout_top_k=8,
                foul_lambda=8.0,
                strict_late_dead=False,
                dead_lambda=60.0,
            ),
        )
        rollout_data.append((act, float(h_score), float(foul_rate), float(exp_score)))

    # cand is sorted best→worst by heuristic score.
    # Pick the first candidate whose rollout foul rate is acceptable.
    best_act = rollout_data[0][0]
    best_foul = rollout_data[0][2]
    best_exp = rollout_data[0][3]

    for act, h_score, foul_rate, exp_score in rollout_data:
        if foul_rate <= FOUL_VETO:
            best_act = act
            best_foul = foul_rate
            best_exp = exp_score
            break
    else:
        # All options look foul-prone; pick the one with the lowest foul rate.
        best_act, _, best_foul, best_exp = min(rollout_data, key=lambda x: x[2])

    top5 = []
    for act, h_score, foul, exp in rollout_data[:5]:
        top5.append({"h_score": float(h_score), "foul_rate": float(foul), "exp_score": float(exp)})

    return Initial5PlacementResult(
        dealt5=tuple(dealt5),
        chosen=best_act,
        n_rollouts=int(n_rollouts),
        exp_score=float(best_exp),
        foul_rate=float(best_foul),
        utility=float(best_exp - foul_lambda * best_foul),
        foul_lambda=float(foul_lambda),
        top5=top5,
    )


def choose_initial5_fast(dealt5: Sequence[int]) -> DealAction:
    """
    Round 0 fast mode: score all ~232 placements by heuristic, then apply
    the value net to the full ranked list and return the vnet-best choice.
    Falls back to pure heuristic if no checkpoint is loaded.
    """
    if len(dealt5) != 5:
        raise ValueError("dealt5 must have exactly 5 cards")
    actions = _enumerate_initial5_actions(dealt5)
    scored = sorted(
        ((a, score_initial5_placement(dealt5, a)) for a in actions),
        key=lambda x: x[1], reverse=True,
    )

    def _r0_board_getter(act: DealAction) -> Tuple[List[int], List[int], List[int], List[int]]:
        return (
            list(act.place_top),
            list(act.place_middle),
            list(act.place_bottom),
            [] if act.discard_card is None else [act.discard_card],
        )

    reranked = vnet_rerank(scored, board_getter=_r0_board_getter, round_idx=0)
    return reranked[0][0]


@dataclass(frozen=True, slots=True)
class BoardState:
    top: Tuple[int, ...] = ()
    middle: Tuple[int, ...] = ()
    bottom: Tuple[int, ...] = ()
    discard: Tuple[int, ...] = ()

    def with_action(self, act: DealAction) -> "BoardState":
        new_discard = list(self.discard)
        if act.discard_card is not None:
            new_discard.append(act.discard_card)
        return BoardState(
            top=tuple(list(self.top) + list(act.place_top)),
            middle=tuple(list(self.middle) + list(act.place_middle)),
            bottom=tuple(list(self.bottom) + list(act.place_bottom)),
            discard=tuple(new_discard),
        )

    def validate(self) -> None:
        all_ids = list(self.top) + list(self.middle) + list(self.bottom) + list(self.discard)
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("invalid state: duplicate card ids")
        if len(self.top) > 3 or len(self.middle) > 5 or len(self.bottom) > 5:
            raise ValueError("invalid state: row overflow")


@dataclass(frozen=True, slots=True)
class DecisionLog:
    street: int  # 0 = initial5, 1..4 = 3-card rounds
    dealt: Tuple[int, ...]
    before: BoardState
    chosen: DealAction
    chosen_eval: float
    bug_flags: List[str]
    top_alternatives: List[Dict[str, Any]]  # small summaries (heuristic-ranked)
    policy: str = "heuristic"
    rollout_n: int = 0
    rollout_foul_rate: Optional[float] = None
    rollout_exp_score: Optional[float] = None
    rollout_utility: Optional[float] = None


@dataclass(frozen=True, slots=True)
class HandLog:
    seed: int
    hand_index: int
    initial5: Tuple[int, ...]
    rounds: Tuple[Tuple[int, int, int], ...]  # 4 rounds of 3
    decisions: List[DecisionLog]
    final: BoardState
    final_score: int
    final_foul: bool
    final_royalties: Dict[str, int]
    mistakes: List[Dict[str, Any]]

def _is_fantasy_land(top: Sequence[int]) -> bool:
    """
    Fantasy land trigger (common Pineapple rule): top is QQ+ OR trips.
    We use this for reporting only (not for strategy yet).
    """
    if len(top) != 3:
        return False
    ranks = sorted((card_id_to_card(cid).rank for cid in top), reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        return True
    if r1 == r2 or r2 == r3:
        pair = r2
        return pair >= 12  # QQ+
    return False


def _action_eval(state: BoardState, act: DealAction) -> float:
    new_top = list(state.top) + list(act.place_top)
    new_mid = list(state.middle) + list(act.place_middle)
    new_bot = list(state.bottom) + list(act.place_bottom)
    s = evaluate_board(new_top, new_mid, new_bot)
    if act.discard_card is not None:
        s -= _discard_penalty(act.discard_card, new_top, new_mid, new_bot)
    return float(s)


def _enumerate_initial5_actions(cards5: Sequence[int]) -> List[DealAction]:
    """
    Round 0: you must place all 5 cards (no discard). Enumerate all row assignments.
    """
    actions: List[DealAction] = []
    # Assign each of 5 cards to one of 3 rows.
    from itertools import product

    for rows in product(("top", "middle", "bottom"), repeat=5):
        add = {"top": 0, "middle": 0, "bottom": 0}
        for r in rows:
            add[r] += 1
        if add["top"] > LIMITS["top"] or add["middle"] > LIMITS["middle"] or add["bottom"] > LIMITS["bottom"]:
            continue
        pt: List[int] = []
        pm: List[int] = []
        pb: List[int] = []
        for c, r in zip(cards5, rows):
            if r == "top":
                pt.append(c)
            elif r == "middle":
                pm.append(c)
            else:
                pb.append(c)
        actions.append(DealAction(place_top=tuple(pt), place_middle=tuple(pm), place_bottom=tuple(pb), discard_card=None))
    return actions


def _play_policy_best_action(state: BoardState, dealt3: Sequence[int], cfg: PolicyConfig) -> DealAction:
    # Align simulator policy with the web UI: reuse /autoplace selection logic.
    resp = compute_auto_place(cfg.to_autoplace_req(state=state, dealt3=dealt3))
    return DealAction(
        place_top=tuple(resp.place_top),
        place_middle=tuple(resp.place_middle),
        place_bottom=tuple(resp.place_bottom),
        discard_card=resp.discard_card,
    )


def _mid_supported_proxy(middle: Sequence[int]) -> bool:
    # Same idea as heuristic's mid_supported, but local + conservative.
    mid_r = _rank_counts(middle)
    mid_has_pairish = (max(mid_r.values()) if mid_r else 0) >= 2
    mid_s = _suit_counts(middle)
    mid_flush_draw = (max(mid_s.values()) if mid_s else 0) >= 3
    uniq = sorted(mid_r.keys())
    mid_straighty = len(uniq) >= 3 and (uniq[-1] - uniq[0]) <= 4
    return bool(mid_has_pairish or mid_flush_draw or (len(middle) >= 3 and mid_straighty) or (len(middle) >= 4))


def _top_is_pair_or_trips(top: Sequence[int]) -> bool:
    r = _rank_counts(top)
    return (max(r.values()) if r else 0) >= 2


def _rollout_eval_action(
    *,
    state_before: BoardState,
    act: DealAction,
    remaining_deck: Sequence[int],
    rounds_remaining: int,
    rng: random.Random,
    n_rollouts: int,
    foul_lambda: float,
    cfg_after: PolicyConfig,
) -> Tuple[float, float, float]:
    """
    Returns (utility, foul_rate, exp_score).
    Utility = exp_score - foul_lambda * foul_rate.
    """
    if n_rollouts <= 0:
        raise ValueError("n_rollouts must be > 0")
    if rounds_remaining <= 0:
        # no future uncertainty; use deterministic final score
        final_state = state_before.with_action(act)
        score, foul, _ = _final_score_from_state(final_state)
        foul_rate = 1.0 if foul else 0.0
        exp_score = float(score)
        return exp_score - foul_lambda * foul_rate, foul_rate, exp_score

    foul_n = 0
    score_sum = 0.0
    # To avoid heavy cost, future policy during rollouts is baseline heuristic (no nested rollouts).
    for _ in range(n_rollouts):
        # Only sample the future cards we actually need (4 rounds * 3 cards = 12),
        # rather than shuffling the entire remaining deck every time.
        need = 3 * rounds_remaining
        perm = rng.sample(list(remaining_deck), need)
        cur = state_before.with_action(act)
        # play out rounds_remaining deals of 3
        for i in range(rounds_remaining):
            dealt3 = perm[i * 3 : i * 3 + 3]
            a = _play_policy_best_action(cur, dealt3, cfg_after)
            cur = cur.with_action(a)
        score, foul, _ = _final_score_from_state(cur)
        score_sum += float(score)
        if foul:
            foul_n += 1
    foul_rate = float(foul_n) / float(n_rollouts)
    exp_score = score_sum / float(n_rollouts)
    util = exp_score - foul_lambda * foul_rate
    return util, foul_rate, exp_score


def _play_policy_best_action_with_rollouts(*, state: BoardState, dealt3: Sequence[int], cfg: PolicyConfig) -> Tuple[DealAction, Dict[str, float]]:
    """
    Choose action using the backend /autoplace (which can do rollouts internally).
    """
    resp = compute_auto_place(cfg.to_autoplace_req(state=state, dealt3=dealt3))
    act = DealAction(
        place_top=tuple(resp.place_top),
        place_middle=tuple(resp.place_middle),
        place_bottom=tuple(resp.place_bottom),
        discard_card=resp.discard_card,
    )
    return act, {"utility": float(resp.score)}


def _final_score_from_state(state: BoardState) -> Tuple[int, bool, Dict[str, int]]:
    b = score_hand(state.top, state.middle, state.bottom)
    return (
        int(b.score),
        bool(b.foul),
        {"top": int(b.top_royalty), "middle": int(b.middle_royalty), "bottom": int(b.bottom_royalty)},
    )


def _rollout_to_end(state: BoardState, rounds_remaining: Sequence[Sequence[int]]) -> BoardState:
    cur = state
    for dealt3 in rounds_remaining:
        act = _play_policy_best_action(
            cur,
            dealt3,
            PolicyConfig(rollout_n=0, rollout_top_k=8, foul_lambda=8.0, strict_late_dead=False, dead_lambda=60.0),
        )
        cur = cur.with_action(act)
    return cur


def _bug_flags(state_before: BoardState, act: DealAction, state_after: BoardState) -> List[str]:
    """
    Not hindsight/regret. These are "this looks like a bug/anti-pattern" flags to help tune heuristics.
    """
    flags: List[str] = []

    # Invariant: no duplicates / overflow
    try:
        state_after.validate()
    except Exception:
        flags.append("invalid_state_after")

    # Inevitable foul flags (conservative)
    if len(state_after.middle) == 5 and len(state_after.bottom) < 5:
        mid_class, _ = rank5_ids(state_after.middle)
        need_rank = _class_rank_5(mid_class)
        max_bot_rank = _max_class_possible_5(state_after.bottom, 5 - len(state_after.bottom))
        if max_bot_rank < need_rank:
            flags.append("foul_inevitable_bottom_cannot_reach_middle_class")

    # If top is full and middle not, overbuilding top is high-risk; flag it for review.
    if len(state_after.top) == 3 and len(state_after.middle) <= 2:
        # crude category: trips/pair on top triggers risk flag
        ranks = sorted((card_id_to_card(cid).rank for cid in state_after.top), reverse=True)
        if ranks[0] == ranks[1] == ranks[2]:
            flags.append("top_trips_early_risk")
        elif ranks[0] == ranks[1] or ranks[1] == ranks[2]:
            flags.append("top_pair_early_risk")

    # Discard anti-pattern flags
    if act.discard_card is not None:
        disc = act.discard_card
        c = card_id_to_card(disc)
        bot_s = _suit_counts(state_before.bottom)
        if bot_s.get(c.suit, 0) >= 3 and (5 - len(state_before.bottom)) >= 2:
            flags.append("discarded_key_flush_card_bottom_3plus")
        # discard completes second pair on bottom?
        bot_r = _rank_counts(state_before.bottom)
        has_pair = (max(bot_r.values()) if bot_r else 0) >= 2
        if has_pair and bot_r.get(c.rank, 0) == 1:
            flags.append("discarded_second_pair_completer_bottom")

    return flags


def simulate_hand(
    seed: int,
    hand_index: int,
    *,
    top_k_initial: int = 25,
    top_k_round: int = 20,
    rollouts: int = 0,
    rollout_top_k: int = 8,
    rollout_lambda: float = 10.0,
    rollout_top_k_initial: int = 8,
    strict_late_dead: bool = False,
    dead_lambda: float = 60.0,
) -> HandLog:
    rng = random.Random((seed + hand_index) & 0xFFFFFFFF)
    deck = full_deck_ids()
    rng.shuffle(deck)
    ptr = 0
    initial5 = tuple(deck[ptr : ptr + 5])
    ptr += 5
    rounds = tuple(tuple(deck[ptr + 3 * i : ptr + 3 * (i + 1)]) for i in range(4))

    decisions: List[DecisionLog] = []
    state = BoardState()

    # --- Street 0: place initial 5 ---
    # Score all ~232 placements with heuristic, then apply value net to all of them.
    init_actions = _enumerate_initial5_actions(initial5)
    scored = sorted(((a, score_initial5_placement(initial5, a)) for a in init_actions), key=lambda x: x[1], reverse=True)

    def _r0_bg(act: DealAction) -> Tuple[List[int], List[int], List[int], List[int]]:
        return (
            list(act.place_top),
            list(act.place_middle),
            list(act.place_bottom),
            [] if act.discard_card is None else [act.discard_card],
        )

    scored = vnet_rerank(scored, board_getter=_r0_bg, round_idx=0)
    cand = scored[: max(1, min(top_k_initial, len(scored)))]
    chosen = cand[0][0]
    policy0 = "heuristic+vnet"
    r0: Dict[str, float] = {}
    if rollouts > 0:
        # Rollouts on a small top-K subset only (initial placement dominates foul rate).
        init_cand = cand[: max(1, min(rollout_top_k_initial, len(cand)))]
        remaining_unknown0 = deck[ptr:]  # 12 cards
        rounds_remaining0 = 4
        best_util = float("-inf")
        best_act = chosen
        rng0 = random.Random((seed + hand_index * 31 + 0 * 997) & 0xFFFFFFFF)
        for act, _hev in init_cand:
            util, foul_rate, exp_score = _rollout_eval_action(
                state_before=state,
                act=act,
                remaining_deck=remaining_unknown0,
                rounds_remaining=rounds_remaining0,
                rng=rng0,
                n_rollouts=rollouts,
                foul_lambda=rollout_lambda,
                cfg_after=PolicyConfig(
                    rollout_n=0,  # keep rollout policy cheap
                    rollout_top_k=int(rollout_top_k),
                    foul_lambda=float(rollout_lambda),
                    strict_late_dead=bool(strict_late_dead),
                    dead_lambda=float(dead_lambda),
                ),
            )
            if util > best_util:
                best_util = util
                best_act = act
                r0 = {"utility": float(util), "foul_rate": float(foul_rate), "exp_score": float(exp_score)}
        chosen = best_act
        policy0 = f"rollout{rollouts}"
    state_after = state.with_action(chosen)

    alt_summaries: List[Dict[str, Any]] = [
        {
            "place_top": list(act.place_top),
            "place_middle": list(act.place_middle),
            "place_bottom": list(act.place_bottom),
            "discard": act.discard_card,
            "heuristic": float(hev),
        }
        for act, hev in cand[:10]
    ]
    chosen_eval = score_initial5_placement(initial5, chosen)
    decisions.append(
        DecisionLog(
            street=0,
            dealt=initial5,
            before=state,
            chosen=chosen,
            chosen_eval=float(chosen_eval),
            bug_flags=_bug_flags(state, chosen, state_after),
            top_alternatives=alt_summaries[:10],
            policy=policy0,
            rollout_n=(rollouts if policy0.startswith("rollout") else 0),
            rollout_foul_rate=r0.get("foul_rate"),
            rollout_exp_score=r0.get("exp_score"),
            rollout_utility=r0.get("utility"),
        )
    )
    state = state_after

    # --- Streets 1..4 ---
    for i, dealt3 in enumerate(rounds, start=1):
        # remaining unseen cards for rollouts at this decision point
        cur_ptr = 5 + 3 * (i)  # after consuming this dealt3 in the fixed deck
        remaining_unknown = deck[cur_ptr:]
        rounds_remaining = 4 - i
        # Choose action using the same /autoplace policy as the UI.
        cfg = PolicyConfig(
            rollout_n=int(rollouts),
            rollout_top_k=int(rollout_top_k),
            foul_lambda=float(rollout_lambda),
            strict_late_dead=bool(strict_late_dead),
            dead_lambda=float(dead_lambda),
        )
        resp = compute_auto_place(cfg.to_autoplace_req(state=state, dealt3=dealt3))
        chosen = DealAction(
            place_top=tuple(resp.place_top),
            place_middle=tuple(resp.place_middle),
            place_bottom=tuple(resp.place_bottom),
            discard_card=resp.discard_card,
        )
        policy = f"autoplace(rn={int(rollouts)},k={int(rollout_top_k)},lam={float(rollout_lambda)},late_strict={bool(strict_late_dead)},dead_lam={float(dead_lambda)})"
        r_metrics = {"utility": float(resp.score)}

        # Keep alternatives list minimal (still useful for debugging).
        acts = enumerate_deal_actions(
            top=state.top, middle=state.middle, bottom=state.bottom, discard=state.discard, deal=dealt3, limits=LIMITS
        )
        scored_round = sorted(((a, _action_eval(state, a)) for a in acts), key=lambda x: x[1], reverse=True)
        cand_round = scored_round[: max(1, min(top_k_round, len(scored_round)))]
        alt_summaries = [
            {
                "place_top": list(act.place_top),
                "place_middle": list(act.place_middle),
                "place_bottom": list(act.place_bottom),
                "discard": act.discard_card,
                "heuristic": float(hev),
            }
            for act, hev in cand_round[:10]
        ]
        after = state.with_action(chosen)
        decisions.append(
            DecisionLog(
                street=i,
                dealt=tuple(dealt3),
                before=state,
                chosen=chosen,
                chosen_eval=float(_action_eval(state, chosen)),
                bug_flags=_bug_flags(state, chosen, after),
                top_alternatives=alt_summaries[:10],
                policy=policy,
                rollout_n=(rollouts if policy.startswith("rollout") else 0),
                rollout_foul_rate=r_metrics.get("foul_rate"),
                rollout_exp_score=r_metrics.get("exp_score"),
                rollout_utility=r_metrics.get("utility"),
            )
        )
        state = after
        state.validate()

    final_score, final_foul, royalties = _final_score_from_state(state)
    mistakes: List[Dict[str, Any]] = []
    for d in decisions:
        if d.bug_flags:
            mistakes.append(
                {
                    "street": d.street,
                    "bug_flags": list(d.bug_flags),
                    "dealt": list(d.dealt),
                    "before": {
                        "top": list(d.before.top),
                        "middle": list(d.before.middle),
                        "bottom": list(d.before.bottom),
                        "discard": list(d.before.discard),
                    },
                    "chosen": {
                        "place_top": list(d.chosen.place_top),
                        "place_middle": list(d.chosen.place_middle),
                        "place_bottom": list(d.chosen.place_bottom),
                        "discard": d.chosen.discard_card,
                    },
                }
            )
    if final_foul:
        mistakes.append({"street": "final", "bug_flags": ["final_foul"], "final": {"top": list(state.top), "middle": list(state.middle), "bottom": list(state.bottom)}})
    return HandLog(
        seed=int(seed),
        hand_index=int(hand_index),
        initial5=initial5,
        rounds=rounds,
        decisions=decisions,
        final=state,
        final_score=int(final_score),
        final_foul=bool(final_foul),
        final_royalties=royalties,
        mistakes=mistakes,
    )


def run_simulation(
    *,
    hands: int,
    seed: int,
    out_path: Path,
    top_k_initial: int = 25,
    top_k_round: int = 20,
    rollouts: int = 0,
    rollout_top_k: int = 8,
    rollout_lambda: float = 10.0,
    rollout_top_k_initial: int = 8,
    strict_late_dead: bool = False,
    dead_lambda: float = 60.0,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Aggregate stats (no hindsight/regret; just outcomes and sanity).
    total = 0
    foul_count = 0
    fantasy_count = 0
    sum_score = 0
    sum_roy_top = 0
    sum_roy_mid = 0
    sum_roy_bot = 0

    with out_path.open("w", encoding="utf-8") as f:
        for i in range(hands):
            hlog = simulate_hand(
                seed,
                i,
                top_k_initial=top_k_initial,
                top_k_round=top_k_round,
                rollouts=rollouts,
                rollout_top_k=rollout_top_k,
                rollout_lambda=rollout_lambda,
                rollout_top_k_initial=rollout_top_k_initial,
                strict_late_dead=bool(strict_late_dead),
                dead_lambda=float(dead_lambda),
            )
            # JSONL: one hand per line
            payload = {
                "seed": hlog.seed,
                "hand_index": hlog.hand_index,
                "initial5": list(hlog.initial5),
                "rounds": [list(r) for r in hlog.rounds],
                "final_score": hlog.final_score,
                "final_foul": hlog.final_foul,
                "final_royalties": hlog.final_royalties,
                "mistakes": hlog.mistakes,
                "final": {
                    "top": list(hlog.final.top),
                    "middle": list(hlog.final.middle),
                    "bottom": list(hlog.final.bottom),
                    "discard": list(hlog.final.discard),
                },
                "decisions": [
                    {
                        "street": d.street,
                        "dealt": list(d.dealt),
                        "before": {
                            "top": list(d.before.top),
                            "middle": list(d.before.middle),
                            "bottom": list(d.before.bottom),
                            "discard": list(d.before.discard),
                        },
                        "chosen": {
                            "place_top": list(d.chosen.place_top),
                            "place_middle": list(d.chosen.place_middle),
                            "place_bottom": list(d.chosen.place_bottom),
                            "discard": d.chosen.discard_card,
                        },
                        "chosen_eval": d.chosen_eval,
                        "bug_flags": list(d.bug_flags),
                        "top_alternatives": d.top_alternatives,
                        "policy": d.policy,
                        "rollout_n": d.rollout_n,
                        "rollout_foul_rate": d.rollout_foul_rate,
                        "rollout_exp_score": d.rollout_exp_score,
                        "rollout_utility": d.rollout_utility,
                    }
                    for d in hlog.decisions
                ],
            }
            f.write(json.dumps(payload) + "\n")

            total += 1
            sum_score += int(hlog.final_score)
            if hlog.final_foul:
                foul_count += 1
            else:
                if _is_fantasy_land(hlog.final.top):
                    fantasy_count += 1
                sum_roy_top += int(hlog.final_royalties.get("top", 0))
                sum_roy_mid += int(hlog.final_royalties.get("middle", 0))
                sum_roy_bot += int(hlog.final_royalties.get("bottom", 0))

    nonfoul = max(0, total - foul_count)
    foul_pct = (100.0 * foul_count / total) if total else 0.0
    fantasy_pct = (100.0 * fantasy_count / nonfoul) if nonfoul else 0.0
    avg_score = (sum_score / total) if total else 0.0  # fouls count as 0 royalties
    # Royalties per hand (RPH) among non-fouled hands.
    rph = ((sum_roy_top + sum_roy_mid + sum_roy_bot) / nonfoul) if nonfoul else 0.0
    avg_top = (sum_roy_top / nonfoul) if nonfoul else 0.0
    avg_mid = (sum_roy_mid / nonfoul) if nonfoul else 0.0
    avg_bot = (sum_roy_bot / nonfoul) if nonfoul else 0.0

    summary = {
        "hands": int(total),
        "fouls": int(foul_count),
        "foul_pct": float(foul_pct),
        "fantasy_land": int(fantasy_count),
        "fantasy_land_pct_of_nonfoul": float(fantasy_pct),
        "avg_score_including_fouls": float(avg_score),
        "rph_nonfoul": float(rph),
        "avg_royalties_nonfoul": {"top": float(avg_top), "middle": float(avg_mid), "bottom": float(avg_bot)},
    }

    # Write alongside the jsonl for easy inspection.
    try:
        summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except OSError:
        summary_path = None

    print("=== Self-play summary ===")
    print(f"hands: {total}")
    print(f"fouls: {foul_count} ({foul_pct:.1f}%)")
    print(f"fantasy_land (QQ+ or trips in top): {fantasy_count} ({fantasy_pct:.1f}% of nonfoul)")
    print(f"avg_score (0 for fouls): {avg_score:.3f}")
    print(f"RPH (nonfoul avg royalties): {rph:.3f} (top {avg_top:.3f}, mid {avg_mid:.3f}, bot {avg_bot:.3f})")
    if summary_path is not None:
        print(f"summary_json: {summary_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-play Pineapple hands and log decisions/mistakes.")
    ap.add_argument("--hands", type=int, default=50)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--top-k-initial", type=int, default=25)
    ap.add_argument("--top-k-round", type=int, default=20)
    ap.add_argument("--rollouts", type=int, default=0, help="Rollouts per candidate when trigger fires (0 disables).")
    ap.add_argument("--rollout-top-k", type=int, default=8, help="Evaluate rollouts among top-K heuristic candidates.")
    ap.add_argument("--rollout-top-k-initial", type=int, default=8, help="Initial placement: rollout among top-K heuristic placements.")
    ap.add_argument("--rollout-lambda", type=float, default=10.0, help="Utility = exp_score - lambda * foul_rate")
    ap.add_argument("--strict-late-dead", action="store_true", help="Late game: treat fouls as catastrophic during rollouts (matches UI Late strict toggle).")
    ap.add_argument("--dead-lambda", type=float, default=60.0, help="Extra foul penalty added in late game when --strict-late-dead is enabled.")
    ap.add_argument("--only-mistakes", action="store_true", help="Only write hands that have mistakes/flags (including final foul).")
    args = ap.parse_args()

    if args.out:
        out_path = Path(args.out)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path("runs") / f"selfplay_{ts}_hands{args.hands}_seed{args.seed}.jsonl"

    # If only-mistakes, stream to a temp file then filter to out_path (keeps code simple).
    if args.only_mistakes:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        run_simulation(
            hands=args.hands,
            seed=args.seed,
            out_path=tmp,
            top_k_initial=args.top_k_initial,
            top_k_round=args.top_k_round,
            rollouts=args.rollouts,
            rollout_top_k=args.rollout_top_k,
            rollout_lambda=args.rollout_lambda,
            rollout_top_k_initial=args.rollout_top_k_initial,
        )
        wrote = 0
        with tmp.open("r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
            for line in src:
                obj = json.loads(line)
                if obj.get("mistakes"):
                    dst.write(line)
                    wrote += 1
        try:
            tmp.unlink()
        except OSError:
            pass
        print(f"Wrote {wrote} flagged hands to {out_path}")
    else:
        run_simulation(
            hands=args.hands,
            seed=args.seed,
            out_path=out_path,
            top_k_initial=args.top_k_initial,
            top_k_round=args.top_k_round,
            rollouts=args.rollouts,
            rollout_top_k=args.rollout_top_k,
            rollout_lambda=args.rollout_lambda,
            rollout_top_k_initial=args.rollout_top_k_initial,
            strict_late_dead=bool(args.strict_late_dead),
            dead_lambda=float(args.dead_lambda),
        )
        print(f"Wrote {args.hands} hands to {out_path}")


if __name__ == "__main__":
    main()

