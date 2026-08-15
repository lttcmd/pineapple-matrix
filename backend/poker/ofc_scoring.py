from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card
from backend.poker.eval5 import HandRank, HandClass, rank5_ids


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    foul: bool
    score: int
    top_royalty: int
    middle_royalty: int
    bottom_royalty: int
    top_desc: str
    middle_desc: str
    bottom_desc: str


def _tb_scalar(tb5: Tuple[int, int, int, int, int]) -> int:
    base = 15
    return tb5[0] * (base**4) + tb5[1] * (base**3) + tb5[2] * (base**2) + tb5[3] * base + tb5[4]


def _rank3_category_and_tb5(card_ids: Sequence[int]) -> Tuple[int, Tuple[int, int, int, int, int], str]:
    """
    Returns (category, tb5, desc) where category/tb5 are comparable to 5-card HandRank:
    - category: 0=high, 1=pair, 3=trips (matches eval5 categories for comparison)
    - tb5: padded to 5 ranks, descending, with missing kickers as 0

    This is used ONLY for foul checking (middle must beat top).
    """
    if len(card_ids) != 3:
        raise ValueError("top row must have exactly 3 cards for scoring")
    ranks = sorted((card_id_to_card(cid).rank for cid in card_ids), reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        # trips
        return 3, (r1, 0, 0, 0, 0), f"trips({r1}{r1}{r1})"
    if r1 == r2 or r2 == r3:
        pair_rank = r2
        kicker = r1 if r1 != pair_rank else r3
        return 1, (pair_rank, kicker, 0, 0, 0), f"pair({pair_rank}{pair_rank})"
    # high card
    return 0, (r1, r2, r3, 0, 0), f"high({r1},{r2},{r3})"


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


def _is_royal_flush(hand_class: HandClass, hr: HandRank) -> bool:
    # eval5 only returns straight_flush; detect royal by straight-high == Ace (14).
    return hand_class == "straight_flush" and hr.tb5[0] == 14


def _middle_royalty(card_ids: Sequence[int]) -> int:
    if len(card_ids) != 5:
        return 0
    hand_class, hr = rank5_ids(card_ids)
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
    return table.get(hand_class, 0)


def _bottom_royalty(card_ids: Sequence[int]) -> int:
    if len(card_ids) != 5:
        return 0
    hand_class, hr = rank5_ids(card_ids)
    if _is_royal_flush(hand_class, hr):
        return 25
    table = {
        "straight": 2,
        "flush": 4,
        "full_house": 6,
        "quads": 10,
        "straight_flush": 15,
    }
    return table.get(hand_class, 0)


def is_foul(top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> bool:
    """
    Ordering rule: bottom > middle > top.
    Uses rank5 ordering for 5-card rows, and a 5-card-comparable encoding for top.
    """
    if len(top) != 3 or len(middle) != 5 or len(bottom) != 5:
        raise ValueError("is_foul requires a complete (3/5/5) board")

    mid_class, mid_hr = rank5_ids(middle)
    bot_class, bot_hr = rank5_ids(bottom)

    top_cat, top_tb5, _ = _rank3_category_and_tb5(top)
    top_like_scalar = top_cat * (15**5) + _tb_scalar(top_tb5)

    if bot_hr.scalar <= mid_hr.scalar:
        return True
    if mid_hr.scalar <= top_like_scalar:
        return True
    return False


def score_hand(
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    *,
    pairs_start_at_77: bool = True,
) -> ScoreBreakdown:
    """
    Single-player scoring:
    - score = total royalties if not fouled
    - foul => score = 0  (fouling player earns zero royalties)

    Head-to-head foul handling is in score_vs():
      one player fouls → they get 0, opponent gets +6 (3 row wins + scoop).
    """
    if len(top) != 3 or len(middle) != 5 or len(bottom) != 5:
        raise ValueError("score_hand requires a complete (3/5/5) board")
    all_ids = list(top) + list(middle) + list(bottom)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("cards must be unique across the board")
    for cid in all_ids:
        if not (0 <= cid <= 51):
            raise ValueError(f"card id out of range: {cid}")

    foul = is_foul(top, middle, bottom)
    if foul:
        return ScoreBreakdown(
            foul=True,
            score=0,
            top_royalty=0,
            middle_royalty=0,
            bottom_royalty=0,
            top_desc="(foul)",
            middle_desc="(foul)",
            bottom_desc="(foul)",
        )

    top_roy = _top_royalty(top, pairs_start_at_77=pairs_start_at_77)
    mid_roy = _middle_royalty(middle)
    bot_roy = _bottom_royalty(bottom)

    top_cat, _, top_desc = _rank3_category_and_tb5(top)
    mid_class, mid_hr = rank5_ids(middle)
    bot_class, bot_hr = rank5_ids(bottom)

    def desc5(cls: HandClass, hr: HandRank) -> str:
        if _is_royal_flush(cls, hr):
            return "royal_flush"
        return cls

    return ScoreBreakdown(
        foul=False,
        score=int(top_roy + mid_roy + bot_roy),
        top_royalty=int(top_roy),
        middle_royalty=int(mid_roy),
        bottom_royalty=int(bot_roy),
        top_desc=top_desc,
        middle_desc=desc5(mid_class, mid_hr),
        bottom_desc=desc5(bot_class, bot_hr),
    )


def score_vs(
    *,
    player_top: Sequence[int],
    player_middle: Sequence[int],
    player_bottom: Sequence[int],
    bot_top: Sequence[int],
    bot_middle: Sequence[int],
    bot_bottom: Sequence[int],
) -> dict:
    """
    Head-to-head scoring:
    - +1 per row win (top/middle/bottom)
    - +3 scoop if all 3 rows won or opponent fouls
    """
    p = score_hand(player_top, player_middle, player_bottom)
    b = score_hand(bot_top, bot_middle, bot_bottom)

    # If one side fouls and the other doesn't, award scoop.
    if p.foul and not b.foul:
        return {
            "player": {"rows": 0, "scoop": False, "total": 0},
            "bot": {"rows": 3, "scoop": True, "total": 6},
            "detail": {
                "player_foul": True,
                "bot_foul": False,
                "row_wins": {"top": "bot", "middle": "bot", "bottom": "bot"},
            },
        }
    if b.foul and not p.foul:
        return {
            "player": {"rows": 3, "scoop": True, "total": 6},
            "bot": {"rows": 0, "scoop": False, "total": 0},
            "detail": {
                "player_foul": False,
                "bot_foul": True,
                "row_wins": {"top": "player", "middle": "player", "bottom": "player"},
            },
        }
    if p.foul and b.foul:
        return {
            "player": {"rows": 0, "scoop": False, "total": 0},
            "bot": {"rows": 0, "scoop": False, "total": 0},
            "detail": {
                "player_foul": True,
                "bot_foul": True,
                "row_wins": {"top": None, "middle": None, "bottom": None},
            },
        }

    # Compare rows
    p_rows = 0
    b_rows = 0
    row_wins = {"top": None, "middle": None, "bottom": None}

    # Top (3-card)
    p_top_cat, p_top_tb5, _ = _rank3_category_and_tb5(player_top)
    b_top_cat, b_top_tb5, _ = _rank3_category_and_tb5(bot_top)
    p_top_val = p_top_cat * (15**5) + _tb_scalar(p_top_tb5)
    b_top_val = b_top_cat * (15**5) + _tb_scalar(b_top_tb5)
    if p_top_val > b_top_val:
        p_rows += 1
        row_wins["top"] = "player"
    elif b_top_val > p_top_val:
        b_rows += 1
        row_wins["top"] = "bot"

    # Middle (5-card)
    _, p_mid_hr = rank5_ids(player_middle)
    _, b_mid_hr = rank5_ids(bot_middle)
    if p_mid_hr.scalar > b_mid_hr.scalar:
        p_rows += 1
        row_wins["middle"] = "player"
    elif b_mid_hr.scalar > p_mid_hr.scalar:
        b_rows += 1
        row_wins["middle"] = "bot"

    # Bottom (5-card)
    _, p_bot_hr = rank5_ids(player_bottom)
    _, b_bot_hr = rank5_ids(bot_bottom)
    if p_bot_hr.scalar > b_bot_hr.scalar:
        p_rows += 1
        row_wins["bottom"] = "player"
    elif b_bot_hr.scalar > p_bot_hr.scalar:
        b_rows += 1
        row_wins["bottom"] = "bot"

    p_scoop = p_rows == 3
    b_scoop = b_rows == 3
    p_total = p_rows + (3 if p_scoop else 0)
    b_total = b_rows + (3 if b_scoop else 0)

    return {
        "player": {"rows": p_rows, "scoop": p_scoop, "total": p_total},
        "bot": {"rows": b_rows, "scoop": b_scoop, "total": b_total},
        "detail": {"player_foul": False, "bot_foul": False, "row_wins": row_wins},
    }

