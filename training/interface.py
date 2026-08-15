from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from backend.poker.round0_deal import (
    Round0Placement,
    enumerate_round0_placements,
    score_round0_placement,
)
from backend.poker.round1_deal import _round1_adjustments
from backend.poker.round2_deal import _round2_adjustments
from backend.poker.round3_deal import _round3_adjustments
from backend.poker.synergy import (
    DealAction,
    _compute_marginals_for_deal,
    _score_deal_action,
    _stage_lambda,
    enumerate_deal_actions,
)
from backend.poker.ofc_scoring import score_hand

State = Dict[str, Any]
Action = Dict[str, Any]


def get_training_interface() -> Tuple[
    Callable[[State, Sequence[int]], List[Action]],
    Callable[[State, Action], State],
    Callable[[State, Action], float],
]:
    """
    Returns (legal_actions, apply_action, teacher_score).

    Note: teacher_score reads the current deal from state["deal"].
    """

    limits = {"top": 3, "middle": 5, "bottom": 5}

    def legal_actions(state: State, deal: Sequence[int]) -> List[Action]:
        round_idx = int(state["round"])
        top = list(state.get("top", []))
        middle = list(state.get("middle", []))
        bottom = list(state.get("bottom", []))
        discard = list(state.get("discard", []))

        if round_idx == 0:
            placements = enumerate_round0_placements(list(deal))
            return [{"top": list(p.top), "middle": list(p.middle), "bottom": list(p.bottom)} for p in placements]

        actions = []
        for act in enumerate_deal_actions(
            top=top,
            middle=middle,
            bottom=bottom,
            discard=discard,
            deal=deal,
            limits=limits,
        ):
            new_top = top + list(act.place_top)
            new_mid = middle + list(act.place_middle)
            new_bot = bottom + list(act.place_bottom)
            if round_idx == 4:
                if len(new_top) != 3 or len(new_mid) != 5 or len(new_bot) != 5:
                    continue
            actions.append(
                {
                    "place_top": list(act.place_top),
                    "place_middle": list(act.place_middle),
                    "place_bottom": list(act.place_bottom),
                    "discard_card": act.discard_card,
                }
            )
        return actions

    def apply_action(state: State, action: Action) -> State:
        round_idx = int(state["round"])
        top = list(state.get("top", []))
        middle = list(state.get("middle", []))
        bottom = list(state.get("bottom", []))
        discard = list(state.get("discard", []))

        if round_idx == 0:
            top = list(action.get("top", []))
            middle = list(action.get("middle", []))
            bottom = list(action.get("bottom", []))
        else:
            top += list(action.get("place_top", []))
            middle += list(action.get("place_middle", []))
            bottom += list(action.get("place_bottom", []))
            disc = action.get("discard_card", None)
            if disc is not None:
                discard.append(int(disc))

        return {
            "round": round_idx + 1,
            "top": top,
            "middle": middle,
            "bottom": bottom,
            "discard": discard,
        }

    def teacher_score(state: State, action: Action) -> float:
        round_idx = int(state["round"])
        deal = list(state.get("deal", []))
        top = list(state.get("top", []))
        middle = list(state.get("middle", []))
        bottom = list(state.get("bottom", []))
        discard = list(state.get("discard", []))

        if round_idx == 0:
            p = Round0Placement(
                top=tuple(int(x) for x in action.get("top", [])),
                middle=tuple(int(x) for x in action.get("middle", [])),
                bottom=tuple(int(x) for x in action.get("bottom", [])),
            )
            return float(score_round0_placement(deal, p).total)

        if round_idx == 4:
            new_top = top + list(action.get("place_top", []))
            new_mid = middle + list(action.get("place_middle", []))
            new_bot = bottom + list(action.get("place_bottom", []))
            if len(new_top) != 3 or len(new_mid) != 5 or len(new_bot) != 5:
                return -1e9
            return float(score_hand(new_top, new_mid, new_bot).score)

        act = DealAction(
            place_top=tuple(int(x) for x in action.get("place_top", [])),
            place_middle=tuple(int(x) for x in action.get("place_middle", [])),
            place_bottom=tuple(int(x) for x in action.get("place_bottom", [])),
            discard_card=(int(action["discard_card"]) if action.get("discard_card") is not None else None),
        )
        placed_total = int(len(top) + len(middle) + len(bottom))
        opp_lambda = float(_stage_lambda(placed_total))
        marginals = _compute_marginals_for_deal(
            top=top,
            middle=middle,
            bottom=bottom,
            deal=deal,
            limits=limits,
        )
        base = float(
            _score_deal_action(
                top_before=top,
                middle_before=middle,
                bottom_before=bottom,
                discard_before=discard,
                deal=deal,
                act=act,
                limits=limits,
                opp_lambda=float(opp_lambda),
                marginals=marginals,
            )
        )

        if round_idx == 1:
            score, _ = _round1_adjustments(
                top_before=top,
                middle_before=middle,
                bottom_before=bottom,
                discard_before=discard,
                deal=deal,
                act=act,
                base_score=base,
            )
            return float(score)
        if round_idx == 2:
            score, _ = _round2_adjustments(
                top_before=top,
                middle_before=middle,
                bottom_before=bottom,
                discard_before=discard,
                deal=deal,
                act=act,
                base_score=base,
            )
            return float(score)
        if round_idx == 3:
            score, _ = _round3_adjustments(
                top_before=top,
                middle_before=middle,
                bottom_before=bottom,
                discard_before=discard,
                deal=deal,
                act=act,
                base_score=base,
            )
            return float(score)

        return float(base)

    return legal_actions, apply_action, teacher_score
