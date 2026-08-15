from __future__ import annotations

import functools
from collections import Counter
from dataclasses import dataclass
from typing import List, Literal, Sequence, Tuple

from backend.poker.cards import Card, card_id_to_card


HandClass = Literal[
    "high_card",
    "pair",
    "two_pair",
    "trips",
    "straight",
    "flush",
    "full_house",
    "quads",
    "straight_flush",
]


@dataclass(frozen=True, slots=True)
class EvalResult:
    hand_class: HandClass


def _straight_high(ranks: Sequence[int]) -> int | None:
    uniq = sorted(set(ranks))
    if len(uniq) != 5:
        return None
    # Wheel: A-5 straight
    if uniq == [2, 3, 4, 5, 14]:
        return 5
    if max(uniq) - min(uniq) == 4:
        return max(uniq)
    return None


def _tb_scalar(tb5: Tuple[int, int, int, int, int]) -> int:
    base = 15
    return (
        tb5[0] * (base**4)
        + tb5[1] * (base**3)
        + tb5[2] * (base**2)
        + tb5[3] * base
        + tb5[4]
    )


@dataclass(frozen=True, slots=True)
class HandRank:
    # category order matches HandClass order below
    category: int  # 0..8, higher is better
    tb5: Tuple[int, int, int, int, int]  # padded to 5 items, higher is better

    @property
    def tb_scalar(self) -> int:
        return _tb_scalar(self.tb5)

    @property
    def scalar(self) -> int:
        # A single comparable scalar that orders hands correctly by class then tiebreak.
        return self.category * (15**5) + self.tb_scalar


def eval5_cards(cards: Sequence[Card]) -> EvalResult:
    if len(cards) != 5:
        raise ValueError(f"eval5 requires 5 cards, got {len(cards)}")

    ranks = [c.rank for c in cards]
    suits = [c.suit for c in cards]

    rank_counts = Counter(ranks)
    counts_desc = sorted(rank_counts.values(), reverse=True)

    is_flush = len(set(suits)) == 1
    straight_high = _straight_high(ranks)
    is_straight = straight_high is not None

    if is_flush and is_straight:
        return EvalResult(hand_class="straight_flush")
    if counts_desc == [4, 1]:
        return EvalResult(hand_class="quads")
    if counts_desc == [3, 2]:
        return EvalResult(hand_class="full_house")
    if is_flush:
        return EvalResult(hand_class="flush")
    if is_straight:
        return EvalResult(hand_class="straight")
    if counts_desc == [3, 1, 1]:
        return EvalResult(hand_class="trips")
    if counts_desc == [2, 2, 1]:
        return EvalResult(hand_class="two_pair")
    if counts_desc == [2, 1, 1, 1]:
        return EvalResult(hand_class="pair")
    return EvalResult(hand_class="high_card")


def eval5_ids(card_ids: Sequence[int]) -> EvalResult:
    return eval5_cards([card_id_to_card(cid) for cid in card_ids])


def rank5_cards(cards: Sequence[Card]) -> Tuple[HandClass, HandRank]:
    """
    Returns (hand_class, hand_rank) where hand_rank includes tie-break ordering
    (e.g., A-high beats K-high; 9-high straight beats 8-high straight; K-high flush beats J-high flush).
    """
    if len(cards) != 5:
        raise ValueError(f"rank5 requires 5 cards, got {len(cards)}")

    ranks = [c.rank for c in cards]
    suits = [c.suit for c in cards]
    rank_counts = Counter(ranks)
    counts_desc = sorted(rank_counts.values(), reverse=True)

    is_flush = len(set(suits)) == 1
    straight_high = _straight_high(ranks)
    is_straight = straight_high is not None

    ranks_desc = sorted(ranks, reverse=True)
    uniq_desc = sorted(set(ranks), reverse=True)

    # straight flush
    if is_flush and is_straight:
        return "straight_flush", HandRank(category=8, tb5=(straight_high or 0, 0, 0, 0, 0))

    # quads
    if counts_desc == [4, 1]:
        quad_rank = max(r for r, c in rank_counts.items() if c == 4)
        kicker = max(r for r, c in rank_counts.items() if c == 1)
        return "quads", HandRank(category=7, tb5=(quad_rank, kicker, 0, 0, 0))

    # full house
    if counts_desc == [3, 2]:
        trip_rank = max(r for r, c in rank_counts.items() if c == 3)
        pair_rank = max(r for r, c in rank_counts.items() if c == 2)
        return "full_house", HandRank(category=6, tb5=(trip_rank, pair_rank, 0, 0, 0))

    # flush
    if is_flush:
        tb = tuple(sorted(ranks, reverse=True))
        return "flush", HandRank(category=5, tb5=(tb[0], tb[1], tb[2], tb[3], tb[4]))

    # straight
    if is_straight:
        return "straight", HandRank(category=4, tb5=(straight_high or 0, 0, 0, 0, 0))

    # trips
    if counts_desc == [3, 1, 1]:
        trip_rank = max(r for r, c in rank_counts.items() if c == 3)
        kickers = sorted((r for r, c in rank_counts.items() if c == 1), reverse=True)
        return "trips", HandRank(category=3, tb5=(trip_rank, kickers[0], kickers[1], 0, 0))

    # two pair
    if counts_desc == [2, 2, 1]:
        pairs = sorted((r for r, c in rank_counts.items() if c == 2), reverse=True)
        kicker = max(r for r, c in rank_counts.items() if c == 1)
        return "two_pair", HandRank(category=2, tb5=(pairs[0], pairs[1], kicker, 0, 0))

    # pair
    if counts_desc == [2, 1, 1, 1]:
        pair_rank = max(r for r, c in rank_counts.items() if c == 2)
        kickers = sorted((r for r, c in rank_counts.items() if c == 1), reverse=True)
        return "pair", HandRank(category=1, tb5=(pair_rank, kickers[0], kickers[1], kickers[2], 0))

    # high card
    return "high_card", HandRank(category=0, tb5=(ranks_desc[0], ranks_desc[1], ranks_desc[2], ranks_desc[3], ranks_desc[4]))


@functools.lru_cache(maxsize=131072)
def _rank5_ids_cached(card_ids: tuple) -> Tuple[HandClass, HandRank]:
    """Cached implementation — input must be a sorted tuple for consistent cache keys."""
    return rank5_cards([card_id_to_card(cid) for cid in card_ids])


def rank5_ids(card_ids: Sequence[int]) -> Tuple[HandClass, HandRank]:
    """
    Evaluate 5 card IDs to (HandClass, HandRank).

    Backed by an LRU cache (maxsize=131072): there are only C(52,5)=2,598,960
    possible 5-card combinations so hit rates become very high after warmup.
    Input may be a list or tuple — it is normalised internally.
    """
    return _rank5_ids_cached(tuple(sorted(card_ids)))

