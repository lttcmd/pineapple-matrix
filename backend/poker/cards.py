from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Iterable, List, Sequence


RANKS: List[int] = list(range(2, 15))  # 2..14 (A)
SUITS: List[int] = [0, 1, 2, 3]  # 0..3


@dataclass(frozen=True, slots=True)
class Card:
    rank: int  # 2..14
    suit: int  # 0..3


# Precomputed fast-path lookup arrays indexed by card_id (0-51).
# Avoids Card object creation in tight loops — use directly where speed matters.
import array as _array
CARD_RANKS: _array.array = _array.array("b", [2 + (i % 13) for i in range(52)])  # rank: 2-14
CARD_SUITS: _array.array = _array.array("b", [i // 13 for i in range(52)])        # suit: 0-3


@functools.lru_cache(maxsize=None)
def card_id_to_card(card_id: int) -> Card:
    if not (0 <= card_id <= 51):
        raise ValueError(f"card_id out of range: {card_id}")
    suit = card_id // 13
    rank_idx = card_id % 13
    return Card(rank=RANKS[rank_idx], suit=suit)


def card_to_card_id(card: Card) -> int:
    if card.suit not in SUITS:
        raise ValueError(f"invalid suit: {card.suit}")
    if card.rank not in RANKS:
        raise ValueError(f"invalid rank: {card.rank}")
    return card.suit * 13 + (card.rank - 2)


def full_deck_ids() -> List[int]:
    return list(range(52))


def remaining_deck_ids(excluded_ids: Iterable[int]) -> List[int]:
    excluded = set(excluded_ids)
    return [cid for cid in range(52) if cid not in excluded]

