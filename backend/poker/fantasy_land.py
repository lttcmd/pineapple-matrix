from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card
from backend.poker.eval5 import HandClass, HandRank, rank5_ids


def _tb_scalar(tb5: Tuple[int, int, int, int, int]) -> int:
    base = 15
    return tb5[0] * (base**4) + tb5[1] * (base**3) + tb5[2] * (base**2) + tb5[3] * base + tb5[4]


def _is_royal_flush(hand_class: HandClass, hr: HandRank) -> bool:
    # eval5 only returns straight_flush; detect royal by straight-high == Ace (14).
    return hand_class == "straight_flush" and hr.tb5[0] == 14


def _rank3_like_scalar_and_desc(card_ids: Sequence[int]) -> Tuple[int, str]:
    """
    Returns (scalar, desc) where scalar is comparable to HandRank.scalar for foul ordering:
    - category: 0=high, 1=pair, 3=trips (matches eval5 categories for comparison)
    - tb5: padded to 5 ranks, descending, with missing kickers as 0
    """
    if len(card_ids) != 3:
        raise ValueError("top row must have exactly 3 cards")
    ranks = sorted((card_id_to_card(cid).rank for cid in card_ids), reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        cat = 3
        tb5 = (r1, 0, 0, 0, 0)
        desc = f"trips({r1}{r1}{r1})"
    elif r1 == r2 or r2 == r3:
        cat = 1
        pair_rank = r2
        kicker = r1 if r1 != pair_rank else r3
        tb5 = (pair_rank, kicker, 0, 0, 0)
        desc = f"pair({pair_rank}{pair_rank})"
    else:
        cat = 0
        tb5 = (r1, r2, r3, 0, 0)
        desc = f"high({r1},{r2},{r3})"
    scalar = cat * (15**5) + _tb_scalar(tb5)
    return scalar, desc


def _top_royalty(card_ids: Sequence[int], *, pairs_start_at_77: bool = True) -> int:
    if len(card_ids) != 3:
        return 0
    ranks = sorted((card_id_to_card(cid).rank for cid in card_ids), reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        # 222 -> 10 ... AAA -> 22
        return 10 + (r1 - 2)
    if r1 == r2 or r2 == r3:
        pair = r2
        if pairs_start_at_77:
            table = {7: 2, 8: 3, 9: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9}
        else:
            table = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9}
        return table.get(pair, 0)
    return 0


def _middle_royalty(hand_class: HandClass, hr: HandRank) -> int:
    if _is_royal_flush(hand_class, hr):
        return 50
    table = {
        "trips": 2,
        "straight": 4,
        "flush": 8,
        "full_house": 12,
        "quads": 20,
        "straight_flush": 30,
    }
    return int(table.get(hand_class, 0))


def _bottom_royalty(hand_class: HandClass, hr: HandRank) -> int:
    if _is_royal_flush(hand_class, hr):
        return 25
    table = {
        "straight": 2,
        "flush": 4,
        "full_house": 6,
        "quads": 10,
        "straight_flush": 15,
    }
    return int(table.get(hand_class, 0))


def _desc5(hand_class: HandClass, hr: HandRank) -> str:
    if _is_royal_flush(hand_class, hr):
        return "royal_flush"
    return str(hand_class)


@dataclass(frozen=True, slots=True)
class FantasyLandSolution:
    top: Tuple[int, int, int]
    middle: Tuple[int, int, int, int, int]
    bottom: Tuple[int, int, int, int, int]
    discard: int
    total_royalties: int
    top_royalty: int
    middle_royalty: int
    bottom_royalty: int
    top_desc: str
    middle_desc: str
    bottom_desc: str


def solve_fantasy_land(cards14: Sequence[int], *, pairs_start_at_77: bool = True) -> FantasyLandSolution:
    """
    Given 14 unique card ids, find the (Top=3, Middle=5, Bottom=5, Discard=1) assignment
    that maximizes total royalties, subject to non-foul ordering (bottom > middle > top).

    Exact brute force: C(14,3)*C(11,5)*C(6,5)=1,009,008 candidates.
    """
    if len(cards14) != 14:
        raise ValueError("solve_fantasy_land requires exactly 14 cards")
    cards = list(cards14)
    if len(set(cards)) != 14:
        raise ValueError("cards must be unique")
    for cid in cards:
        if not (0 <= cid <= 51):
            raise ValueError(f"card id out of range: {cid}")

    # Small caches dramatically cut compute time for 1M evaluations.
    cache3: Dict[Tuple[int, int, int], Tuple[int, int, str]] = {}
    cache5: Dict[Tuple[int, int, int, int, int], Tuple[int, HandClass, HandRank, int, str]] = {}

    def info3(ids3: Iterable[int]) -> Tuple[int, int, str]:
        key = tuple(sorted(ids3))
        v = cache3.get(key)
        if v is not None:
            return v
        scalar, desc = _rank3_like_scalar_and_desc(key)
        roy = _top_royalty(key, pairs_start_at_77=pairs_start_at_77)
        out = (scalar, int(roy), desc)
        cache3[key] = out
        return out

    def info5(ids5: Iterable[int], row: str) -> Tuple[int, int, str]:
        key = tuple(sorted(ids5))
        v = cache5.get(key)
        if v is None:
            hand_class, hr = rank5_ids(key)
            mid_roy = _middle_royalty(hand_class, hr)
            bot_roy = _bottom_royalty(hand_class, hr)
            desc = _desc5(hand_class, hr)
            v = (int(hr.scalar), hand_class, hr, int(mid_roy), desc)
            cache5[key] = v
        hr_scalar, hand_class, hr, mid_roy, desc = v
        if row == "middle":
            return hr_scalar, int(mid_roy), desc
        # bottom royalties differ (royal flush + table), so compute from class/hr
        return hr_scalar, _bottom_royalty(hand_class, hr), desc

    best: Optional[FantasyLandSolution] = None
    best_score = -10**9

    # Enumerate by value combinations; all ids are unique, so set subtraction is safe.
    for top in combinations(cards, 3):
        top_set = set(top)
        rem1 = [c for c in cards if c not in top_set]  # 11

        top_scalar, top_roy, top_desc = info3(top)
        # If Top is weak, we still need to consider all — no pruning here for correctness.

        for middle in combinations(rem1, 5):
            mid_set = set(middle)
            rem2 = [c for c in rem1 if c not in mid_set]  # 6

            mid_scalar, mid_roy, mid_desc = info5(middle, "middle")
            # Middle must beat Top.
            if mid_scalar <= top_scalar:
                continue

            for bottom in combinations(rem2, 5):
                bot_set = set(bottom)
                discard = next(c for c in rem2 if c not in bot_set)

                bot_scalar, bot_roy, bot_desc = info5(bottom, "bottom")
                if bot_scalar <= mid_scalar:
                    continue

                total = int(top_roy + mid_roy + bot_roy)
                if total > best_score:
                    best_score = total
                    best = FantasyLandSolution(
                        top=tuple(top),  # type: ignore[arg-type]
                        middle=tuple(middle),  # type: ignore[arg-type]
                        bottom=tuple(bottom),  # type: ignore[arg-type]
                        discard=int(discard),
                        total_royalties=int(total),
                        top_royalty=int(top_roy),
                        middle_royalty=int(mid_roy),
                        bottom_royalty=int(bot_roy),
                        top_desc=top_desc,
                        middle_desc=mid_desc,
                        bottom_desc=bot_desc,
                    )

    if best is None:
        # This should be extremely rare with 14 cards, but keep it explicit.
        raise RuntimeError("no non-foul assignment found for these 14 cards")
    return best

