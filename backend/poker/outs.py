from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from backend.poker.cards import card_id_to_card, remaining_deck_ids


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def used_set(
    *,
    top: Sequence[int] = (),
    middle: Sequence[int] = (),
    bottom: Sequence[int] = (),
    discard: Sequence[int] = (),
    deal: Sequence[int] = (),
) -> set[int]:
    """Build the set of all card ids that are known/seen."""
    return set(int(x) for x in (list(top) + list(middle) + list(bottom) + list(discard) + list(deal)))


def live_rank_counts(*, used: Iterable[int]) -> dict[int, int]:
    """Rank (2..14) -> count of that rank still in the deck."""
    out: dict[int, int] = {}
    for cid in remaining_deck_ids(set(int(x) for x in used)):
        r = int(card_id_to_card(int(cid)).rank)
        out[r] = out.get(r, 0) + 1
    return out


def live_suit_counts(*, used: Iterable[int]) -> dict[int, int]:
    """Suit (0..3) -> count of that suit still in the deck."""
    out: dict[int, int] = {}
    for cid in remaining_deck_ids(set(int(x) for x in used)):
        s = int(card_id_to_card(int(cid)).suit)
        out[s] = out.get(s, 0) + 1
    return out


def _row_rank_counts(row_ids: Sequence[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for cid in row_ids:
        r = int(card_id_to_card(int(cid)).rank)
        out[r] = out.get(r, 0) + 1
    return out


def _row_suit_counts(row_ids: Sequence[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for cid in row_ids:
        s = int(card_id_to_card(int(cid)).suit)
        out[s] = out.get(s, 0) + 1
    return out


# ---------------------------------------------------------------------------
# Individual draw-type outs
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class StraightOuts:
    best_outs: int
    missing_ranks: tuple[int, ...]
    window: tuple[int, ...]


def best_straight_outs_5row(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
    slots_left: int,
) -> StraightOuts:
    """
    Best straight live outs for a partial 5-card row (Middle/Bottom).
    Enumerates all 10 windows (A2345..TJQKA), picks the feasible window
    (missing <= slots_left) with the most live missing-rank cards.

    Returns outs=0 if no window is reachable — meaning the cards you need
    for any straight are already dead in the used set.
    """
    slots_left = int(max(0, slots_left))
    ranks = {int(card_id_to_card(int(cid)).rank) for cid in row_ids}
    rc = live_rank_counts(used=used)

    best_outs = 0
    best_missing: tuple[int, ...] = tuple()
    best_window: tuple[int, ...] = tuple()

    for start in range(1, 11):
        window = tuple(int(start + i) for i in range(5))
        present = set(ranks)
        if 14 in present:
            present = set(present)
            present.add(1)

        missing = tuple(int(x) for x in window if int(x) not in present)
        if len(missing) > slots_left:
            continue

        outs = 0
        window_blocked = False
        for mr in missing:
            rr = 14 if int(mr) == 1 else int(mr)
            live = int(rc.get(int(rr), 0))
            if live == 0:
                # This rank is completely dead — the window is unreachable.
                window_blocked = True
                break
            outs += live

        if window_blocked:
            continue

        if outs > best_outs:
            best_outs = int(outs)
            best_missing = tuple(int(x) for x in missing)
            best_window = tuple(int(x) for x in window)

    return StraightOuts(best_outs=int(best_outs), missing_ranks=best_missing, window=best_window)


def best_pair_outs(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
) -> int:
    """Best pair outs: max live count of any rank already in the row."""
    ranks = {int(card_id_to_card(int(cid)).rank) for cid in row_ids}
    rc = live_rank_counts(used=used)
    return int(max((int(rc.get(int(r), 0)) for r in ranks), default=0))


@dataclass(frozen=True, slots=True)
class FlushOuts:
    outs: int        # cards of the dominant suit left in the deck
    suit: int        # dominant suit (0-3), -1 if no flush draw possible
    have: int        # cards of that suit currently in the row
    needed: int      # more cards of that suit needed to complete flush
    possible: bool   # True if flush is still achievable given slots_left


def flush_outs(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
    slots_left: int,
    row_size: int = 5,
) -> FlushOuts:
    """
    Flush outs for a partial row.

    For 5-card rows: you need 5 of the same suit.
    For 3-card rows (top): flush doesn't score, so always returns impossible.

    Example: 4 hearts in bottom, slots_left=1 → flush needs 1 more heart.
    If 5 hearts remain in the deck → 5 outs.
    If 0 hearts remain → 0 outs (your flush draw is dead).
    """
    if row_size < 5:
        return FlushOuts(outs=0, suit=-1, have=0, needed=0, possible=False)

    sc_row = _row_suit_counts(row_ids)
    if not sc_row:
        return FlushOuts(outs=0, suit=-1, have=0, needed=0, possible=False)

    dominant_suit = max(sc_row, key=lambda s: sc_row[s])
    have = int(sc_row[dominant_suit])
    needed = int(max(0, 5 - have))

    if needed > int(slots_left):
        return FlushOuts(outs=0, suit=int(dominant_suit), have=have, needed=needed, possible=False)

    sc_live = live_suit_counts(used=used)
    live_of_suit = int(sc_live.get(int(dominant_suit), 0))

    if live_of_suit < needed:
        # Not enough of this suit left in the deck to complete a flush.
        return FlushOuts(outs=0, suit=int(dominant_suit), have=have, needed=needed, possible=False)

    return FlushOuts(outs=int(live_of_suit), suit=int(dominant_suit), have=have, needed=needed, possible=True)


@dataclass(frozen=True, slots=True)
class TripsOuts:
    outs: int   # cards that would complete trips (from a pair)
    rank: int   # which rank (-1 if no pair in row)
    has_pair: bool
    has_trips: bool


def trips_outs(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
) -> TripsOuts:
    """
    Outs to make trips.
    - If you already have trips: outs = 0 (already there).
    - If you have a pair: outs = remaining cards of that rank (typically 2).
    - If no pair: outs = 0 (can't make trips without a pair first).
    """
    rc_row = _row_rank_counts(row_ids)
    rc_live = live_rank_counts(used=used)

    best_trips_rank = -1
    best_trips_outs = 0
    has_pair = False
    has_trips = False

    for rank, cnt in rc_row.items():
        if cnt >= 3:
            has_trips = True
        if cnt >= 2:
            has_pair = True
            # Outs to improve the pair to trips (or to quads if already trips).
            live = int(rc_live.get(int(rank), 0))
            if live > best_trips_outs:
                best_trips_outs = live
                best_trips_rank = int(rank)

    if has_trips:
        # Already have trips — no outs needed to "make" trips.
        # (Quads outs is a separate function.)
        return TripsOuts(outs=0, rank=best_trips_rank, has_pair=True, has_trips=True)

    return TripsOuts(outs=int(best_trips_outs), rank=int(best_trips_rank), has_pair=has_pair, has_trips=False)


@dataclass(frozen=True, slots=True)
class FullHouseOuts:
    outs: int
    note: str   # "trips_to_fh", "two_pair_to_fh", "already_fh", "none"


def full_house_outs(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
    slots_left: int,
) -> FullHouseOuts:
    """
    Outs to make a full house.

    - Already have FH: outs = 0, note = "already_fh"
    - Have trips + slots_left >= 2: outs = cards that can pair up
      (any rank with ≥1 live card that isn't the trips rank)
    - Have two pair + slots_left >= 1: outs = live cards of either pair rank
    - Otherwise: 0
    """
    rc_row = _row_rank_counts(row_ids)
    rc_live = live_rank_counts(used=used)

    trips_rank = -1
    pairs: list[int] = []

    for rank, cnt in rc_row.items():
        if cnt >= 3:
            trips_rank = int(rank)
        elif cnt == 2:
            pairs.append(int(rank))

    # Already a full house
    if trips_rank >= 0 and pairs:
        return FullHouseOuts(outs=0, note="already_fh")

    # Trips seeking a pair (need 2 more slots)
    if trips_rank >= 0 and int(slots_left) >= 2:
        # Any card that can contribute to a pair among the remaining 2 slots.
        # Proxy: count all live cards of ranks ≠ trips_rank that have ≥1 copy remaining.
        pairable_outs = 0
        for rank, live in rc_live.items():
            if int(rank) != trips_rank and live >= 1:
                pairable_outs += int(live)
        return FullHouseOuts(outs=int(pairable_outs), note="trips_to_fh")

    # Two pair seeking to convert one pair to trips (need 1 slot, get the full house)
    if len(pairs) >= 2 and int(slots_left) >= 1:
        outs = sum(int(rc_live.get(r, 0)) for r in pairs)
        return FullHouseOuts(outs=int(outs), note="two_pair_to_fh")

    return FullHouseOuts(outs=0, note="none")


@dataclass(frozen=True, slots=True)
class QuadsOuts:
    outs: int
    rank: int   # trips rank, -1 if no trips


def quads_outs(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
) -> QuadsOuts:
    """
    Outs to make four-of-a-kind (quads).
    Only meaningful if you already have trips in the row.
    Returns remaining cards of the trips rank.
    """
    rc_row = _row_rank_counts(row_ids)
    rc_live = live_rank_counts(used=used)

    for rank, cnt in rc_row.items():
        if cnt >= 3:
            live = int(rc_live.get(int(rank), 0))
            return QuadsOuts(outs=int(live), rank=int(rank))

    return QuadsOuts(outs=0, rank=-1)


# ---------------------------------------------------------------------------
# Comprehensive per-row and full-board outs summary
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class RowOuts:
    """Complete outs picture for a single partial row."""
    flush: FlushOuts
    straight: StraightOuts
    pair: int
    trips: TripsOuts
    full_house: FullHouseOuts
    quads: QuadsOuts

    # High-level summary
    best_draw: str       # "flush_draw", "oesd", "gutshot", "trips_draw", "pair_draw", "quads_draw", "none"
    best_draw_outs: int
    impossible: list[str]  # e.g. ["straight_impossible", "flush_impossible"]
    cards_placed: int
    slots_left: int


def compute_row_outs(
    *,
    row_ids: Sequence[int],
    used: Iterable[int],
    slots_left: int,
    row_size: int = 5,
) -> RowOuts:
    """
    Full outs breakdown for one partial row.

    row_size=5 for middle/bottom, row_size=3 for top.
    slots_left = how many more cards this row can accept.
    """
    used_list = list(used)
    cards_placed = int(len(row_ids))

    fl = flush_outs(row_ids=row_ids, used=used_list, slots_left=slots_left, row_size=row_size)

    if row_size == 5:
        st = best_straight_outs_5row(row_ids=row_ids, used=used_list, slots_left=slots_left)
    else:
        # Straight doesn't apply to 3-card top row in OFC.
        st = StraightOuts(best_outs=0, missing_ranks=(), window=())

    pa = best_pair_outs(row_ids=row_ids, used=used_list)
    tr = trips_outs(row_ids=row_ids, used=used_list)
    fh = full_house_outs(row_ids=row_ids, used=used_list, slots_left=slots_left)
    qd = quads_outs(row_ids=row_ids, used=used_list)

    # Build impossible list: draws that are definitively dead.
    impossible: list[str] = []
    if row_size == 5:
        if not fl.possible and cards_placed >= 2:
            impossible.append("flush_impossible")
        if st.best_outs == 0 and cards_placed >= 2:
            impossible.append("straight_impossible")

    # Determine best draw type and outs count.
    best_draw = "none"
    best_draw_outs = 0

    # Quads (highest value)
    if qd.outs > 0:
        if qd.outs > best_draw_outs:
            best_draw_outs = qd.outs
            best_draw = "quads_draw"

    # Full house
    if fh.outs > best_draw_outs:
        best_draw_outs = fh.outs
        best_draw = fh.note  # "trips_to_fh" or "two_pair_to_fh"

    # Flush draw (9 outs = classic flush draw)
    if fl.outs > best_draw_outs:
        best_draw_outs = fl.outs
        best_draw = "flush_draw"

    # Straight draw
    missing_count = len(st.missing_ranks)
    if st.best_outs > 0:
        if missing_count == 1:
            draw_label = "oesd" if _is_open_ended(st.window, st.missing_ranks) else "gutshot"
        else:
            draw_label = "straight_draw"
        if st.best_outs > best_draw_outs:
            best_draw_outs = st.best_outs
            best_draw = draw_label

    # Trips draw
    if tr.outs > 0 and not tr.has_trips:
        if tr.outs > best_draw_outs:
            best_draw_outs = tr.outs
            best_draw = "trips_draw"

    # Pair draw (lowest priority)
    if pa > 0 and best_draw == "none":
        best_draw_outs = pa
        best_draw = "pair_draw"

    return RowOuts(
        flush=fl,
        straight=st,
        pair=int(pa),
        trips=tr,
        full_house=fh,
        quads=qd,
        best_draw=best_draw,
        best_draw_outs=int(best_draw_outs),
        impossible=impossible,
        cards_placed=int(cards_placed),
        slots_left=int(slots_left),
    )


def _is_open_ended(window: tuple[int, ...], missing: tuple[int, ...]) -> bool:
    """True if the missing card is at one of the two ends of the straight window."""
    if not window or not missing:
        return False
    ends = {int(window[0]), int(window[-1])}
    return bool(set(int(m) for m in missing) & ends)


@dataclass(frozen=True, slots=True)
class BoardOuts:
    """Outs for all three rows of an OFC board."""
    top: RowOuts
    middle: RowOuts
    bottom: RowOuts
    cards_in_deck: int
    total_known: int  # cards accounted for (placed + discard + current deal)


def compute_board_outs(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int] = (),
    deal: Sequence[int] = (),
) -> BoardOuts:
    """
    Compute the full outs picture for a board in progress.

    Pass all known cards so the deck-remaining calculation is accurate.
    'deal' should include the cards currently being decided on (they are
    seen but not yet placed, so they count as used for deck purposes).
    """
    used = used_set(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal)
    cards_in_deck = int(52 - len(used))

    top_outs = compute_row_outs(
        row_ids=list(top),
        used=used,
        slots_left=int(max(0, 3 - len(top))),
        row_size=3,
    )
    mid_outs = compute_row_outs(
        row_ids=list(middle),
        used=used,
        slots_left=int(max(0, 5 - len(middle))),
        row_size=5,
    )
    bot_outs = compute_row_outs(
        row_ids=list(bottom),
        used=used,
        slots_left=int(max(0, 5 - len(bottom))),
        row_size=5,
    )

    return BoardOuts(
        top=top_outs,
        middle=mid_outs,
        bottom=bot_outs,
        cards_in_deck=int(cards_in_deck),
        total_known=int(len(used)),
    )
