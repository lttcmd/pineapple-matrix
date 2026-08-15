"""
Round-0 (Initial 5-Card) Placement Heuristics for OFC Pineapple.

Primary objective: create a low-foul, high-optionality board that
- Biases strength downward
- Keeps the top flexible
- Preserves multiple upgrade paths (fantasy, flush, straight, full house)
- Avoids committing prematurely when many cards remain unseen
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from backend.poker.cards import card_id_to_card


# =============================================================================
# Card Pattern Detection Functions
# =============================================================================


@dataclass(frozen=True, slots=True)
class TripsInfo:
    """Info about trips found in the 5 cards."""
    has_trips: bool
    trip_rank: int  # 0 if no trips
    trip_card_ids: Tuple[int, ...]  # the 3 card IDs forming trips


@dataclass(frozen=True, slots=True)
class PairInfo:
    """Info about pairs found in the 5 cards."""
    pairs: List[Tuple[int, Tuple[int, ...]]]  # list of (rank, card_ids)
    # sorted by rank descending


@dataclass(frozen=True, slots=True)
class FlushInfo:
    """Info about flush potential in the 5 cards."""
    is_made_flush: bool
    flush_suit: int  # -1 if no flush
    is_open_royal: bool  # AKQJx suited, keep open for royal/SF equity
    flush_card_ids: Tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StraightInfo:
    """Info about straight potential in the 5 cards."""
    is_made_straight: bool
    is_wheel: bool  # A-2-3-4-5
    is_broadway: bool  # T-J-Q-K-A or any high straight (7+)
    straight_card_ids: Tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SuitedGroup:
    """A group of 2+ suited cards."""
    suit: int
    card_ids: Tuple[int, ...]
    ranks: Tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ConnectedGroup:
    """A group of connected cards (within 4-rank span)."""
    card_ids: Tuple[int, ...]
    ranks: Tuple[int, ...]
    span: int  # max_rank - min_rank


def detect_trips(cards5: Sequence[int]) -> TripsInfo:
    """Find any trips in the 5 cards."""
    ranks: Dict[int, List[int]] = {}
    for cid in cards5:
        r = card_id_to_card(cid).rank
        ranks.setdefault(r, []).append(cid)

    for rank, cids in ranks.items():
        if len(cids) >= 3:
            return TripsInfo(
                has_trips=True,
                trip_rank=rank,
                trip_card_ids=tuple(cids[:3]),
            )
    return TripsInfo(has_trips=False, trip_rank=0, trip_card_ids=())


def detect_pairs(cards5: Sequence[int]) -> PairInfo:
    """Find all pairs in the 5 cards, sorted by rank descending."""
    ranks: Dict[int, List[int]] = {}
    for cid in cards5:
        r = card_id_to_card(cid).rank
        ranks.setdefault(r, []).append(cid)

    pairs = []
    for rank, cids in ranks.items():
        if len(cids) >= 2:
            pairs.append((rank, tuple(cids[:2])))

    pairs.sort(key=lambda x: x[0], reverse=True)
    return PairInfo(pairs=pairs)


def detect_flush(cards5: Sequence[int]) -> FlushInfo:
    """Detect made 5-card flush and whether it's an open royal draw."""
    if len(cards5) != 5:
        return FlushInfo(
            is_made_flush=False,
            flush_suit=-1,
            is_open_royal=False,
            flush_card_ids=(),
        )

    suits: Dict[int, List[int]] = {}
    for cid in cards5:
        c = card_id_to_card(cid)
        suits.setdefault(c.suit, []).append(cid)

    for suit, cids in suits.items():
        if len(cids) == 5:
            # Check if it's AKQJ+ suited (open royal potential)
            ranks = sorted([card_id_to_card(c).rank for c in cids], reverse=True)
            # AKQJ = 14,13,12,11 - if we have these 4, it's open for royal
            is_open_royal = all(r in ranks for r in [14, 13, 12, 11])
            return FlushInfo(
                is_made_flush=True,
                flush_suit=suit,
                is_open_royal=is_open_royal,
                flush_card_ids=tuple(cids),
            )

    return FlushInfo(
        is_made_flush=False,
        flush_suit=-1,
        is_open_royal=False,
        flush_card_ids=(),
    )


def detect_straight(cards5: Sequence[int]) -> StraightInfo:
    """Detect made straight, wheel vs broadway."""
    if len(cards5) != 5:
        return StraightInfo(
            is_made_straight=False,
            is_wheel=False,
            is_broadway=False,
            straight_card_ids=(),
        )

    ranks = sorted([card_id_to_card(cid).rank for cid in cards5])
    uniq = sorted(set(ranks))

    if len(uniq) != 5:
        # Has duplicates, can't be a straight
        return StraightInfo(
            is_made_straight=False,
            is_wheel=False,
            is_broadway=False,
            straight_card_ids=(),
        )

    # Check for wheel: A-2-3-4-5 = [2,3,4,5,14]
    is_wheel = uniq == [2, 3, 4, 5, 14]
    # Check for regular straight: consecutive ranks
    is_regular_straight = (uniq[-1] - uniq[0] == 4)

    if is_wheel or is_regular_straight:
        # Broadway = high straight (lowest rank >= 7, or T-J-Q-K-A)
        is_broadway = not is_wheel and uniq[0] >= 7
        return StraightInfo(
            is_made_straight=True,
            is_wheel=is_wheel,
            is_broadway=is_broadway,
            straight_card_ids=tuple(cards5),
        )

    return StraightInfo(
        is_made_straight=False,
        is_wheel=False,
        is_broadway=False,
        straight_card_ids=(),
    )


def detect_suited_groups(cards5: Sequence[int]) -> List[SuitedGroup]:
    """Find all groups of 2+ suited cards."""
    suits: Dict[int, List[Tuple[int, int]]] = {}  # suit -> [(cid, rank)]
    for cid in cards5:
        c = card_id_to_card(cid)
        suits.setdefault(c.suit, []).append((cid, c.rank))

    groups = []
    for suit, cards in suits.items():
        if len(cards) >= 2:
            cards.sort(key=lambda x: x[1], reverse=True)
            groups.append(SuitedGroup(
                suit=suit,
                card_ids=tuple(c[0] for c in cards),
                ranks=tuple(c[1] for c in cards),
            ))

    # Sort by size descending, then by highest rank
    groups.sort(key=lambda g: (len(g.card_ids), max(g.ranks)), reverse=True)
    return groups


def detect_connected_groups(cards5: Sequence[int]) -> List[ConnectedGroup]:
    """
    Find groups of connected cards (within 4-rank span, for straight potential).
    Returns groups of 2+ cards that are "connected" (span <= 4).
    """
    cards = [(cid, card_id_to_card(cid).rank) for cid in cards5]
    cards.sort(key=lambda x: x[1])

    # Simple approach: find maximal connected subsequences
    groups = []
    i = 0
    while i < len(cards):
        group_cards = [cards[i]]
        j = i + 1
        while j < len(cards):
            # Check if this card extends the group (span still <= 4)
            min_rank = min(c[1] for c in group_cards)
            max_rank = max(c[1] for c in group_cards)
            new_rank = cards[j][1]
            new_span = max(max_rank, new_rank) - min(min_rank, new_rank)
            if new_span <= 4:
                group_cards.append(cards[j])
                j += 1
            else:
                break

        if len(group_cards) >= 2:
            ranks = tuple(c[1] for c in group_cards)
            groups.append(ConnectedGroup(
                card_ids=tuple(c[0] for c in group_cards),
                ranks=ranks,
                span=max(ranks) - min(ranks),
            ))
        i = j if j > i + 1 else i + 1

    # Also check for wheel connectivity: A-2-3-4-5
    # If we have Ace and low cards (2-5), they're connected
    ace_cids = [cid for cid, r in cards if r == 14]
    low_cids = [(cid, r) for cid, r in cards if 2 <= r <= 5]
    if ace_cids and low_cids:
        # Add Ace as rank 1 for wheel purposes
        wheel_group = [(ace_cids[0], 1)] + low_cids
        if len(wheel_group) >= 2:
            ranks = tuple(c[1] for c in wheel_group)
            groups.append(ConnectedGroup(
                card_ids=tuple(c[0] for c in wheel_group),
                ranks=ranks,
                span=max(ranks) - min(ranks),
            ))

    # Sort by size descending
    groups.sort(key=lambda g: len(g.card_ids), reverse=True)
    return groups


# =============================================================================
# Helper functions for placement analysis
# =============================================================================


def _get_ranks(card_ids: Sequence[int]) -> List[int]:
    """Get sorted ranks (descending) for a set of cards."""
    return sorted([card_id_to_card(cid).rank for cid in card_ids], reverse=True)


def _get_suits(card_ids: Sequence[int]) -> Dict[int, int]:
    """Get suit counts for a set of cards."""
    suits: Dict[int, int] = {}
    for cid in card_ids:
        s = card_id_to_card(cid).suit
        suits[s] = suits.get(s, 0) + 1
    return suits


def _has_pair_in_row(card_ids: Sequence[int]) -> bool:
    """Check if a row has a pair."""
    ranks: Dict[int, int] = {}
    for cid in card_ids:
        r = card_id_to_card(cid).rank
        ranks[r] = ranks.get(r, 0) + 1
        if ranks[r] >= 2:
            return True
    return False


def _count_face_cards(card_ids: Sequence[int]) -> int:
    """Count face cards (J, Q, K, A) in a row."""
    return sum(1 for cid in card_ids if card_id_to_card(cid).rank >= 11)


def _are_suited(card_ids: Sequence[int]) -> bool:
    """Check if 2+ cards share a suit."""
    if len(card_ids) < 2:
        return False
    suits = _get_suits(card_ids)
    return max(suits.values()) >= 2 if suits else False


def _are_connected(card_ids: Sequence[int]) -> bool:
    """Check if 2+ cards are connected (span <= 4)."""
    if len(card_ids) < 2:
        return False
    ranks = [card_id_to_card(cid).rank for cid in card_ids]
    # Check regular connectivity
    span = max(ranks) - min(ranks)
    if span <= 4:
        return True
    # Check wheel connectivity (A with 2-5)
    if 14 in ranks and any(2 <= r <= 5 for r in ranks):
        low_ranks = [r for r in ranks if 2 <= r <= 5] + [1]  # Ace as 1
        span2 = max(low_ranks) - min(low_ranks)
        if span2 <= 4:
            return True
    return False


def _cards_in_row(action, row: str) -> Tuple[int, ...]:
    """Get card IDs placed in a specific row by an action."""
    if row == "top":
        return action.place_top
    elif row == "middle":
        return action.place_middle
    else:
        return action.place_bottom


def _row_distribution(action) -> Tuple[int, int, int]:
    """Get (top_count, middle_count, bottom_count) for an action."""
    return (
        len(action.place_top),
        len(action.place_middle),
        len(action.place_bottom),
    )


# =============================================================================
# Score Initial 5-Card Placement
# =============================================================================


def score_initial5_placement(cards5: Sequence[int], action) -> float:
    """
    Score a Round-0 placement. Higher = better.

    Delegates to the cached implementation. Accepts list or tuple for cards5.
    """
    return _score_initial5_cached(tuple(cards5), action)


@functools.lru_cache(maxsize=8192)
def _score_initial5_cached(cards5: tuple, action) -> float:
    """
    Cached implementation of score_initial5_placement.

    Cached with lru_cache (maxsize=8192): in each 1v1 game both P1 and P2 evaluate
    the same dealt5 hand against all ~232 placements, so P2's scoring is free
    (100% cache-hit rate on the same dealt5 within a single game).

    Args:
        cards5: The 5 dealt cards (as card IDs) — tuple (hashable)
        action: A DealAction (frozen dataclass, hashable)

    Returns:
        Float score. Higher is better.
    """
    score = 0.0

    top = action.place_top
    middle = action.place_middle
    bottom = action.place_bottom

    # Detect patterns in the full 5 cards
    trips_info = detect_trips(cards5)
    pairs_info = detect_pairs(cards5)
    flush_info = detect_flush(cards5)
    straight_info = detect_straight(cards5)
    suited_groups = detect_suited_groups(cards5)
    connected_groups = detect_connected_groups(cards5)

    # =========================================================================
    # HARD RULES (massive penalties)
    # =========================================================================

    # 1.1 Trips are atomic - must stay together on Bottom
    if trips_info.has_trips:
        trip_ids = set(trips_info.trip_card_ids)
        bottom_set = set(bottom)
        # All three trip cards must be in bottom
        if not trip_ids.issubset(bottom_set):
            score -= 50.0

    # 2. No pair on Top in Round-0 — with FL-grade exemption (Q/K/A)
    if _has_pair_in_row(top):
        top_rank_counts: Dict[int, int] = {}
        for cid in top:
            r = card_id_to_card(cid).rank
            top_rank_counts[r] = top_rank_counts.get(r, 0) + 1
        top_pair_rank = max((r for r, c in top_rank_counts.items() if c >= 2), default=0)
        if top_pair_rank >= 12:
            # QQ/KK/AA on top = Fantasy Land seed — reward it instead of penalising
            score += 3.0
        else:
            # Low or mid pair on Top: keep the hard penalty (foul prevention)
            score -= 40.0

    # 6. Top row doctrine violations
    # Top must NOT contain:
    # - Two face cards
    if _count_face_cards(top) >= 2:
        score -= 30.0

    # - Suited cards (2+ of same suit)
    if _are_suited(top):
        score -= 20.0

    # - Connected cards (keep connectivity out of Top; it's real value)
    if _are_connected(top):
        score -= 15.0

    # =========================================================================
    # MADE HANDS: Straight and Flush placement
    # =========================================================================

    # 1.2 Made flush handling
    if flush_info.is_made_flush:
        flush_ids = set(flush_info.flush_card_ids)
        bottom_set = set(bottom)
        if flush_info.is_open_royal:
            # AKQJx suited - don't lock immediately, keep for royal/SF equity
            # Slight bonus for keeping it open (not all 5 on bottom)
            if flush_ids == bottom_set:
                score -= 2.0  # Small penalty for locking royal draw
        else:
            # Regular flush - prefer bottom
            if flush_ids == bottom_set:
                score += 4.0  # Made flush on bottom

    # 3.1 Wheel (A-2-3-4-5) -> Middle
    if straight_info.is_made_straight and straight_info.is_wheel:
        straight_ids = set(straight_info.straight_card_ids)
        middle_set = set(middle)
        if straight_ids == middle_set:
            score += 8.0  # Wheel in middle preserves bottom strength freedom

    # 3.2 Broadway / high straight -> Bottom
    if straight_info.is_made_straight and straight_info.is_broadway:
        straight_ids = set(straight_info.straight_card_ids)
        bottom_set = set(bottom)
        if straight_ids == bottom_set:
            score += 6.0

    # =========================================================================
    # PAIR HANDLING
    # =========================================================================

    # 2.2 Single pair handling
    if len(pairs_info.pairs) == 1:
        pair_rank, pair_cids = pairs_info.pairs[0]
        pair_set = set(pair_cids)
        bottom_set = set(bottom)
        middle_set = set(middle)

        # TT+ -> Bottom (strong preference)
        if pair_rank >= 10:
            if pair_set.issubset(bottom_set):
                score += 5.0
            elif pair_set.issubset(middle_set):
                score += 1.0  # Okay but not ideal

        # 66-99 -> Bottom (default) unless enabling fantasy via middle A
        elif 6 <= pair_rank <= 9:
            if pair_set.issubset(bottom_set):
                score += 3.0
            elif pair_set.issubset(middle_set):
                # Check if this enables fantasy route (Ace in middle too)
                mid_ranks = _get_ranks(middle)
                if 14 in mid_ranks:
                    score += 4.0  # AA middle fantasy route
                else:
                    score += 1.0

        # <=55 -> Bottom or Middle (context-dependent)
        else:
            if pair_set.issubset(bottom_set):
                score += 2.0
            elif pair_set.issubset(middle_set):
                score += 2.0  # Small pairs are fine in middle

    # 2.1 Two pairs handling
    elif len(pairs_info.pairs) >= 2:
        pair1_rank, pair1_cids = pairs_info.pairs[0]  # higher pair
        pair2_rank, pair2_cids = pairs_info.pairs[1]  # lower pair
        pair1_set = set(pair1_cids)
        pair2_set = set(pair2_cids)
        bottom_set = set(bottom)
        middle_set = set(middle)

        # Option A: Full house line - both pairs on bottom
        both_bottom = pair1_set.issubset(bottom_set) and pair2_set.issubset(bottom_set)
        if both_bottom:
            score += 5.0  # Strong full house potential

        # Option B: Split for stability - higher bottom, lower middle
        high_bottom_low_mid = pair1_set.issubset(bottom_set) and pair2_set.issubset(middle_set)
        if high_bottom_low_mid:
            score += 4.0  # Good stability

    # =========================================================================
    # ACE HANDLING
    # =========================================================================

    # 4.1 Lone Ace in Middle is actively good
    mid_ranks = _get_ranks(middle)
    if 14 in mid_ranks:
        # Count aces in middle
        ace_count = sum(1 for cid in middle if card_id_to_card(cid).rank == 14)
        if ace_count == 1:
            score += 4.0  # Enables AA middle, QQ+ top fantasy routes

    # 4.2 Ace on top - only allowed if lone and unconnected
    top_ranks = _get_ranks(top)
    if 14 in top_ranks:
        if len(top) == 1:
            score += 1.0  # Single Ace on top is a valid fantasy seed
        else:
            # Multiple cards with Ace on top - check if it's problematic
            if _are_connected(top):
                score -= 5.0  # Connected with Ace is bad

    # =========================================================================
    # SUITED AND CONNECTED CARD PLACEMENT
    # =========================================================================

    # 5.1 Suited cards should remain together, prefer Bottom > Middle > Top
    for sg in suited_groups:
        sg_set = set(sg.card_ids)
        bottom_set = set(bottom)
        middle_set = set(middle)

        if sg_set.issubset(bottom_set):
            # Stronger reward for larger suited clusters on bottom.
            if len(sg.card_ids) >= 4:
                score += 5.0  # 4-to-flush on bottom is premium
            elif len(sg.card_ids) == 3:
                score += 3.5
            else:
                score += 3.0  # Flush draw on bottom
        elif sg_set.issubset(middle_set):
            score += 2.0  # Flush draw on middle
        # Suited on top is already penalized above

        # Penalty: splitting a 4+ card suited group across rows (especially off bottom).
        if len(sg.card_ids) >= 4 and not sg_set.issubset(bottom_set):
            score -= 4.0

    # 5.2 Connected cards together on lowest possible row
    for cg in connected_groups:
        cg_set = set(cg.card_ids)
        bottom_set = set(bottom)
        middle_set = set(middle)

        if cg_set.issubset(bottom_set):
            score += 2.0  # Straight draw on bottom
        elif cg_set.issubset(middle_set):
            score += 1.5  # Straight draw on middle

        # Penalty: splitting a connected group across rows, especially into Top.
        # If any card from the connected set is on Top and any are in Middle/Bottom,
        # we are wasting straight potential just to "fill" Top.
        if (cg_set & set(top)) and (cg_set & (set(middle) | set(bottom))):
            score -= 3.0

    # =========================================================================
    # DISTRIBUTION PATTERNS
    # =========================================================================

    dist = _row_distribution(action)
    top_n, mid_n, bot_n = dist

    # Preferred patterns
    if (top_n, mid_n, bot_n) == (1, 2, 2):
        score += 2.0  # Default optimal distribution
    elif (top_n, mid_n, bot_n) == (1, 1, 3):
        score += 2.5  # Strong bottom start
    elif (top_n, mid_n, bot_n) == (0, 2, 3):
        score += 2.0  # Empty top is fine if rest is coherent
    elif (top_n, mid_n, bot_n) == (0, 1, 4):
        score += 1.5  # Aggressive bottom start, keep top empty
    elif (top_n, mid_n, bot_n) == (2, 1, 2):
        # Only acceptable for fantasy-seed setup
        if all(card_id_to_card(cid).rank >= 12 for cid in top):
            score += 2.0  # Q/K/A FL seeds — stronger reward
        else:
            score -= 3.0  # Bad distribution
    elif (top_n, mid_n, bot_n) == (2, 2, 1):
        # Also acceptable for FL seed with more middle development
        if all(card_id_to_card(cid).rank >= 12 for cid in top):
            score += 1.5  # Q/K/A FL seeds with stronger middle start
        else:
            score -= 3.0  # Bad distribution

    # Boost (0,1,4) further if the 4 cards in bottom are a 4-flush.
    if (top_n, mid_n, bot_n) == (0, 1, 4):
        bot_suits = _get_suits(bottom)
        if bot_suits and max(bot_suits.values()) >= 4:
            score += 2.0  # Honor 4-to-flush bottom configuration

    # =========================================================================
    # OPTIONALITY METRIC
    # =========================================================================

    # Count how many plans remain viable
    plans_alive = 0

    # Flush draw alive? (3+ suited on bottom or middle)
    bot_suits = _get_suits(bottom)
    mid_suits = _get_suits(middle)
    if bot_suits and max(bot_suits.values()) >= 2:
        plans_alive += 1
    if mid_suits and max(mid_suits.values()) >= 2:
        plans_alive += 0.5

    # Straight draw alive? (3+ connected on bottom or middle)
    bot_ranks = _get_ranks(bottom)
    mid_ranks_list = _get_ranks(middle)
    if len(bot_ranks) >= 2 and max(bot_ranks) - min(bot_ranks) <= 4:
        plans_alive += 1
    if len(mid_ranks_list) >= 2 and max(mid_ranks_list) - min(mid_ranks_list) <= 4:
        plans_alive += 0.5

    # Pair-up potential (singleton high cards that can pair later)
    all_ranks = _get_ranks(cards5)
    rank_counts: Dict[int, int] = {}
    for r in all_ranks:
        rank_counts[r] = rank_counts.get(r, 0) + 1
    singletons = [r for r, c in rank_counts.items() if c == 1]
    high_singletons = [r for r in singletons if r >= 10]
    plans_alive += len(high_singletons) * 0.3

    # Fantasy route alive? (Q/K/A on top or ready to go there)
    if len(top) == 1:
        top_rank = card_id_to_card(top[0]).rank
        if top_rank >= 12:  # Q, K, A
            plans_alive += 1

    score += plans_alive * 1.5

    # =========================================================================
    # TOP ROW QUALITY
    # =========================================================================

    # Top should be able to finish as high card or weak pair without help
    # Single weak card on top is ideal
    if len(top) == 1:
        top_rank = card_id_to_card(top[0]).rank
        if top_rank <= 10:  # Trash card
            score += 1.0
        elif top_rank >= 12:  # Fantasy seed
            score += 1.5

    # Empty top is fine (will fill later with true trash)
    if len(top) == 0:
        score += 0.8

    return score
