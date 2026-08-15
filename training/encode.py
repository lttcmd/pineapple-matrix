from __future__ import annotations

from typing import Any, Dict, List, Sequence


State = Dict[str, Any]
Action = Dict[str, Any]


def _one_hot_cards(cards: Sequence[int]) -> List[float]:
    vec = [0.0] * 52
    for cid in cards:
        if 0 <= int(cid) < 52:
            vec[int(cid)] = 1.0
    return vec


def _round_one_hot(round_idx: int) -> List[float]:
    out = [0.0] * 5
    if 0 <= int(round_idx) < 5:
        out[int(round_idx)] = 1.0
    return out


def _zone_counts(top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> List[float]:
    # Normalize by max row sizes (Top=3, Mid=5, Bot=5)
    return [
        len(top) / 3.0,
        len(middle) / 5.0,
        len(bottom) / 5.0,
    ]


def encode_state(state: State) -> List[float]:
    top = list(state.get("top", []))
    middle = list(state.get("middle", []))
    bottom = list(state.get("bottom", []))
    discard = list(state.get("discard", []))
    round_idx = int(state.get("round", 0))
    return (
        _one_hot_cards(top)
        + _one_hot_cards(middle)
        + _one_hot_cards(bottom)
        + _one_hot_cards(discard)
        + _round_one_hot(round_idx)
        + _zone_counts(top, middle, bottom)
    )


def encode_deal(deal: Sequence[int]) -> List[float]:
    return _one_hot_cards(deal)


def encode_action(action: Action, round_idx: int) -> List[float]:
    if int(round_idx) == 0:
        top = list(action.get("top", []))
        middle = list(action.get("middle", []))
        bottom = list(action.get("bottom", []))
        discard = []
    else:
        top = list(action.get("place_top", []))
        middle = list(action.get("place_middle", []))
        bottom = list(action.get("place_bottom", []))
        discard_card = action.get("discard_card", None)
        discard = [int(discard_card)] if discard_card is not None else []
    return (
        _one_hot_cards(top)
        + _one_hot_cards(middle)
        + _one_hot_cards(bottom)
        + _one_hot_cards(discard)
    )


def encode_sample(state: State, deal: Sequence[int], action: Action) -> List[float]:
    round_idx = int(state.get("round", 0))
    return encode_state(state) + encode_deal(deal) + encode_action(action, round_idx)


def feature_dim() -> int:
    # 4 zones * 52 + round one-hot(5) + counts(3) + deal(52) + action(4 zones * 52)
    return (4 * 52) + 5 + 3 + 52 + (4 * 52)
