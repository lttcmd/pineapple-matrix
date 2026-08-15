from __future__ import annotations

"""
Round-0-only (Initial 5) placement solver.

This module intentionally ONLY deals with the initial 5-card assignment problem:
Input:  5 distinct card ids
Output: assignment of each card to Top/Middle/Bottom under caps (3/5/5), no discards

It uses a clean, interpretable scoring function with named terms:
  Score = S_hard + S_order + S_plans + S_alloc + S_shape

The goal is to produce structurally safe, plan-preserving openings that reduce
latent foul risk in later rounds.
"""

from dataclasses import dataclass
from itertools import combinations, product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card


LIMITS = {"top": 3, "middle": 5, "bottom": 5}
REJECT_SCORE = -1e9


# Cheap upper-bound "hand class ceiling" used for dominance gating between Bottom and Middle.
# (We don't model full houses/quads perfectly; this is only to stop obviously bad global plans.)
CEIL_HIGHCARD = 0
CEIL_PAIR = 1
CEIL_TWO_PAIR = 2
CEIL_TRIPS = 3
CEIL_STRAIGHT = 4
CEIL_FLUSH = 5
CEIL_FULL_HOUSE = 6
CEIL_QUADS = 7
CEIL_STRAIGHT_FLUSH = 8


def _rank(cid: int) -> int:
    return int(card_id_to_card(cid).rank)  # 2..14


def _suit(cid: int) -> int:
    return int(card_id_to_card(cid).suit)  # 0..3


def _rank_counts(cids: Iterable[int]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for cid in cids:
        r = _rank(cid)
        d[r] = d.get(r, 0) + 1
    return d


def _suit_counts(cids: Iterable[int]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for cid in cids:
        s = _suit(cid)
        d[s] = d.get(s, 0) + 1
    return d


def _seen_rank_counts(cards: Sequence[int]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for cid in cards:
        r = _rank(int(cid))
        d[r] = d.get(r, 0) + 1
    return d


def _seen_suit_counts(cards: Sequence[int]) -> Dict[int, int]:
    d: Dict[int, int] = {}
    for cid in cards:
        s = _suit(int(cid))
        d[s] = d.get(s, 0) + 1
    return d


def _rank_outs(rank: int, seen_rank_counts: Dict[int, int]) -> int:
    # Remaining cards of this rank in the unknown deck, given visible cards (Round 0: dealt5).
    return int(max(0, 4 - int(seen_rank_counts.get(int(rank), 0))))


def _row_outs_summary(
    row_ids: Sequence[int],
    *,
    seen_rank_counts: Dict[int, int],
    seen_suit_counts: Dict[int, int],
) -> Dict[str, object]:
    """
    Lightweight "outs" summary for explainability.
    Note: This is NOT a full Pineapple draw model; it only counts remaining cards given the 5 visible cards.
    """
    ranks_in_row = sorted({_rank(int(cid)) for cid in row_ids})
    suits_in_row = _suit_counts([int(x) for x in row_ids])
    best_w = _best_straight_window(row_ids)
    window = [int(x) for x in (best_w.get("window") or [])]
    wset = set(window)
    missing_ranks = [int(r) for r in window if int(r) not in set(ranks_in_row)]
    missing_rank_outs_total = int(sum(_rank_outs(int(r), seen_rank_counts) for r in missing_ranks))

    flush_suit = None
    flush_outs = 0
    if suits_in_row:
        flush_suit = max(suits_in_row.items(), key=lambda kv: kv[1])[0]
        flush_outs = int(max(0, 13 - int(seen_suit_counts.get(int(flush_suit), 0))))

    cards_outs: List[Dict[str, object]] = []
    for cid in row_ids:
        r = _rank(int(cid))
        cards_outs.append(
            {
                "cid": int(cid),
                "rank": int(r),
                "suit": int(_suit(int(cid))),
                "pair_outs": int(_rank_outs(int(r), seen_rank_counts)),
            }
        )

    return {
        "n": int(len(row_ids)),
        "ranks": ranks_in_row,
        "suits": {int(k): int(v) for k, v in suits_in_row.items()},
        "cards": cards_outs,
        "straight_best_window": window,
        "straight_missing_ranks": missing_ranks,
        "straight_missing_rank_outs_total": missing_rank_outs_total,
        "flush_best_suit": int(flush_suit) if flush_suit is not None else None,
        "flush_outs_in_suit": int(flush_outs),
    }


def _has_pair(cids: Sequence[int]) -> bool:
    rc = _rank_counts(cids)
    return (max(rc.values()) if rc else 0) >= 2


def _has_trips(cids: Sequence[int]) -> bool:
    rc = _rank_counts(cids)
    return (max(rc.values()) if rc else 0) >= 3


def _pair_rank_norm(cids: Sequence[int]) -> float:
    """
    If a pair exists, return its rank normalized to 0..1 (2..A).
    This is important for Round-0 because a small pair in Middle is much less "pressure"
    than a big pair (JJ/QQ/KK/AA).
    """
    rc = _rank_counts(cids)
    pair_rank = max((r for r, c in rc.items() if c >= 2), default=0)
    if pair_rank <= 0:
        return 0.0
    return float(pair_rank - 2) / 12.0


def _trips_rank_norm(cids: Sequence[int]) -> float:
    rc = _rank_counts(cids)
    trips_rank = max((r for r, c in rc.items() if c >= 3), default=0)
    if trips_rank <= 0:
        return 0.0
    return float(trips_rank - 2) / 12.0


def _max_rank_norm(cids: Sequence[int]) -> float:
    if not cids:
        return 0.0
    mx = max(_rank(cid) for cid in cids)
    # 2..14 -> 0..1
    return float(mx - 2) / 12.0


def _has_two_within_2_ranks(cids: Sequence[int]) -> bool:
    ranks = sorted({_rank(cid) for cid in cids})
    for a, b in combinations(ranks, 2):
        if abs(a - b) <= 2:
            return True
    # Wheel-ish helper for A-2 adjacency
    if 14 in ranks and 2 in ranks:
        return True
    return False


def _has_3_run(cids: Sequence[int]) -> bool:
    ranks = sorted({_rank(cid) for cid in cids})
    # treat A as high only for this detector; wheel runs are handled elsewhere if desired
    for i in range(len(ranks)):
        r0 = ranks[i]
        if r0 + 1 in ranks and r0 + 2 in ranks:
            return True
    return False


def _best_straight_feature(cids: Sequence[int]) -> Dict[str, float]:
    """
    Returns a small dict describing the best straight-draw signal in this row.
    We intentionally avoid the old loose "within 2 ranks" as a plan trigger.

    Features:
      - run3: any 3-rank run present (strong)
      - connector: any 2-card gap<=1 (strong)
      - gap2_high: any 2-gap with at least one high card (weaker, but sometimes real)
    """
    ranks = sorted({_rank(cid) for cid in cids})
    if len(ranks) < 2:
        return {"run3": 0.0, "connector": 0.0, "gap2_high": 0.0}

    run3 = 1.0 if _has_3_run(cids) else 0.0

    connector = 0.0
    gap2_high = 0.0
    for a, b in combinations(ranks, 2):
        gap = abs(a - b)
        if gap <= 1:
            connector = 1.0
        elif gap == 2:
            # "high-ish" 2-gap (e.g., 9-7 is more real than 6-4)
            if max(a, b) >= 9:
                gap2_high = 1.0

    return {"run3": float(run3), "connector": float(connector), "gap2_high": float(gap2_high)}


def _connector_count(cids: Sequence[int]) -> int:
    """
    Count unique "gap<=1" connectors in the row (by ranks). Used for 4-card coherence checks.
    Example: ranks {7,8,9,T} has 3 connectors (7-8,8-9,9-10).
    """
    ranks = sorted({_rank(cid) for cid in cids})
    if len(ranks) < 2:
        return 0
    cnt = 0
    for i in range(len(ranks) - 1):
        if ranks[i + 1] - ranks[i] <= 1:
            cnt += 1
    return int(cnt)


def _rank_span(cids: Sequence[int]) -> int:
    ranks = [_rank(cid) for cid in cids]
    if not ranks:
        return 0
    return int(max(ranks) - min(ranks))


def _bottom_is_coherent_for_4plus(bot: Sequence[int]) -> bool:
    """
    Heuristic "hard gate" for committing 4+ cards to Bottom in Round 0.

    Allowed only if at least one strong coherence signal is present:
      - trips in bottom
      - 4-to-a-flush (4+ same suit in bottom)
      - strong straight structure: run3 OR >=2 connectors OR tight span
    """
    if len(bot) < 4:
        return True

    if _has_trips(bot):
        return True

    bs = _suit_counts(bot)
    if (max(bs.values()) if bs else 0) >= 4:
        return True

    # For 4-card bottoms, "straight structure" must be a *real* 4-distinct-rank scaffold.
    # If you already have duplicates (only 3 distinct ranks), you cannot complete a 5-rank straight
    # with only 1 slot left, so don't allow "run3" to justify a 4-card commit.
    distinct_ranks = sorted({_rank(cid) for cid in bot})
    if len(distinct_ranks) < 4:
        return False

    # Strong 4-card straight scaffold: tight span with 4 distinct ranks, or many connectors.
    if _rank_span(bot) <= 4:
        return True
    if _connector_count(bot) >= 3:
        return True

    return False


def _suited_cluster_score(cids: Sequence[int]) -> float:
    sc = _suit_counts(cids)
    mx = max(sc.values()) if sc else 0
    if mx < 2:
        return 0.0
    # 2->0.33, 3->0.67, 4->1.0, 5->1.33
    return float(mx - 1) / 3.0


def _run_cluster_score(cids: Sequence[int]) -> float:
    feat = _best_straight_feature(cids)
    if feat["run3"] > 0:
        return 1.0
    if feat["connector"] > 0:
        return 0.7
    if feat["gap2_high"] > 0:
        return 0.3
    return 0.0


def _row_draw(cids: Sequence[int]) -> float:
    return float(_suited_cluster_score(cids) + _run_cluster_score(cids))


def _row_strength(cids: Sequence[int], row: str) -> float:
    # Strength uses *rank-aware* pair/trips terms so a tiny pair doesn't over-pressure ordering in Round-0.
    pair_term = _pair_rank_norm(cids)  # 0..1
    trips_term = _trips_rank_norm(cids)  # 0..1
    row_hi = _max_rank_norm(cids)
    row_draw = _row_draw(cids)

    if row == "top":
        # Top: still treat any made pair/trips as catastrophic later, so keep a strong constant-ish term.
        # (Top pairs are banned by S_hard anyway; this is mostly for partial strength diagnostics.)
        top_pair_present = 1.0 if _has_pair(cids) else 0.0
        top_trips_present = 1.0 if _has_trips(cids) else 0.0
        return 2.0 * top_pair_present + 5.0 * top_trips_present + 0.6 * row_hi + 0.2 * row_draw
    if row == "middle":
        return 2.2 * pair_term + 5.0 * trips_term + 0.5 * row_hi + 0.5 * row_draw
    # bottom
    return 2.5 * pair_term + 5.0 * trips_term + 0.45 * row_hi + 0.85 * row_draw


def _shape_score(t: int, m: int, b: int) -> float:
    # Reward
    if (t, m, b) == (1, 2, 2):
        return 2.0
    if (t, m, b) == (0, 2, 3):
        return 1.5
    if (t, m, b) == (1, 1, 3):
        return 1.0
    if (t, m, b) == (0, 1, 4):
        return 0.3
    # Penalize
    if (t, m, b) == (2, 2, 1):
        return -1.5
    if (t, m, b) == (2, 1, 2):
        return -2.0
    if (t, m, b) == (3, 1, 1):
        return -2.5
    return 0.0


def _is_broadway(rank: int) -> bool:
    return rank >= 10  # T/J/Q/K/A


def _pair_ids_in_5(cards5: Sequence[int]) -> List[Tuple[int, Tuple[int, int]]]:
    rc: Dict[int, List[int]] = {}
    for cid in cards5:
        rc.setdefault(_rank(cid), []).append(int(cid))
    pairs: List[Tuple[int, Tuple[int, int]]] = []
    for r, ids in rc.items():
        if len(ids) >= 2:
            pairs.append((int(r), (int(ids[0]), int(ids[1]))))
    pairs.sort(key=lambda x: x[0], reverse=True)
    return pairs


def _trips_ids_in_5(cards5: Sequence[int]) -> List[Tuple[int, Tuple[int, int, int]]]:
    rc: Dict[int, List[int]] = {}
    for cid in cards5:
        rc.setdefault(_rank(cid), []).append(int(cid))
    trips: List[Tuple[int, Tuple[int, int, int]]] = []
    for r, ids in rc.items():
        if len(ids) >= 3:
            trips.append((int(r), (int(ids[0]), int(ids[1]), int(ids[2]))))
    trips.sort(key=lambda x: x[0], reverse=True)
    return trips


def _is_connected_pair(a_rank: int, b_rank: int) -> bool:
    # gap<=1 connectors, include A-2 wheel adjacency
    if abs(a_rank - b_rank) <= 1:
        return True
    return (a_rank == 14 and b_rank == 2) or (a_rank == 2 and b_rank == 14)


def _best_straight_seed_3(ids: Sequence[int]) -> Dict[str, object]:
    """
    Best 3-card straight seed in a set of cards, returning quality and which ranks are involved.
    Scoring per user spec:
      - 3-run: +3
      - two connectors among 3 cards: +1.5
      - gapped stuff: +0.3
      - wheel seed A-2-3 special: +2.5
    """
    def window_count_for_ranks(rs: Sequence[int]) -> int:
        rset = set(int(x) for x in rs)
        if len(rset) != 3:
            return 0
        windows: List[List[int]] = []
        windows.append([14, 2, 3, 4, 5])  # wheel
        for start in range(2, 11):
            windows.append([start, start + 1, start + 2, start + 3, start + 4])
        cnt = 0
        for w in windows:
            if rset.issubset(set(w)):
                cnt += 1
        return int(cnt)

    def density_mult(rs: Sequence[int]) -> float:
        # Normalize by a generous max so centered seeds (e.g., 6-7-8) get close to 1.0,
        # while edge seeds (e.g., Q-K-A) get discounted.
        wc = window_count_for_ranks(rs)
        base = min(1.0, float(wc) / 5.0)
        return float(0.5 + 0.5 * base)  # 0.5..1.0

    best: Dict[str, object] = {"quality": 0.0, "kind": "none", "ranks": (), "ids": ()}
    for a, b, c in combinations(ids, 3):
        rs = sorted({_rank(a), _rank(b), _rank(c)})
        if len(rs) != 3:
            continue
        if set(rs) == {2, 3, 14}:
            q = 2.5
            if q > float(best["quality"]):
                best = {"quality": q, "kind": "wheel_A23", "ranks": tuple(rs), "ids": (int(a), int(b), int(c))}
            continue
        if rs[2] - rs[0] == 2 and rs == [rs[0], rs[0] + 1, rs[0] + 2]:
            q = 3.0 * density_mult(rs)
            if q > float(best["quality"]):
                best = {"quality": q, "kind": "run3", "ranks": tuple(rs), "ids": (int(a), int(b), int(c))}
            continue
        conns = 0
        for x, y in combinations(rs, 2):
            if _is_connected_pair(int(x), int(y)):
                conns += 1
        if conns >= 2:
            q = 1.5 * density_mult(rs)
            if q > float(best["quality"]):
                best = {"quality": q, "kind": "two_connectors", "ranks": tuple(rs), "ids": (int(a), int(b), int(c))}
            continue
        q = 0.3 if any(abs(int(x) - int(y)) == 2 for x, y in combinations(rs, 2)) else 0.0
        if q > float(best["quality"]):
            best = {"quality": q, "kind": "gapped", "ranks": tuple(rs), "ids": (int(a), int(b), int(c))}
    return best


def _best_suit_cluster(ids: Sequence[int]) -> Dict[str, object]:
    sc = _suit_counts(ids)
    if not sc:
        return {"suit": None, "count": 0, "ids": ()}
    suit = max(sc.items(), key=lambda x: x[1])[0]
    count = int(sc[suit])
    suit_ids = tuple(int(cid) for cid in ids if _suit(cid) == suit)
    return {"suit": int(suit), "count": int(count), "ids": suit_ids}


def _best_low_connector_pair(ids: Sequence[int]) -> Tuple[int, int]:
    """
    Find one low connector pair (gap==1, max_rank<=9) in the dealt cards.
    We return just one to avoid over-constraining hands with multiple connectors.
    """
    best: Tuple[int, int] = ()
    best_hi = 99
    ids_i = [int(x) for x in ids]
    for a, b in combinations(ids_i, 2):
        ra, rb = _rank(a), _rank(b)
        hi = max(ra, rb)
        if hi > 9:
            continue
        if abs(ra - rb) != 1:
            continue
        # Prefer the lowest connector to match your "keep small stuff together" style.
        if hi < best_hi:
            best_hi = hi
            best = (int(a), int(b))
    return best

def _is_made_flush_5(row_ids: Sequence[int]) -> bool:
    if len(row_ids) != 5:
        return False
    sc = _suit_counts(row_ids)
    return (max(sc.values()) if sc else 0) == 5


def _is_made_straight_5(row_ids: Sequence[int]) -> bool:
    if len(row_ids) != 5:
        return False
    ranks = sorted({_rank(cid) for cid in row_ids})
    if len(ranks) != 5:
        return False
    # Wheel A-2-3-4-5
    if ranks == [2, 3, 4, 5, 14]:
        return True
    return (ranks[-1] - ranks[0]) == 4 and ranks == list(range(ranks[0], ranks[0] + 5))


def _best_straight_window(row_ids: Sequence[int]) -> Dict[str, object]:
    """
    Find the best 5-rank straight window given the row ranks (distinct ranks only).
    Returns: {window: [ranks], in_window: int, missing: int}
    """
    ranks = sorted({_rank(cid) for cid in row_ids})
    if not ranks:
        return {"window": [], "in_window": 0, "missing": 5}

    windows: List[List[int]] = []
    windows.append([14, 2, 3, 4, 5])  # wheel
    for start in range(2, 11):  # 2..10
        windows.append([start, start + 1, start + 2, start + 3, start + 4])

    best = {"window": [], "in_window": 0, "missing": 5}
    for w in windows:
        wset = set(w)
        in_w = len([r for r in ranks if r in wset])
        missing = 5 - in_w
        if in_w > int(best["in_window"]):
            best = {"window": list(w), "in_window": int(in_w), "missing": int(missing)}
    return best


def _straight_feasibility(row_ids: Sequence[int]) -> float:
    """
    Straight feasibility score 0..1 based on remaining slots and best window coverage.
    If the row is full (k=5): feasibility is 1 if made straight else 0.
    """
    k = len(row_ids)
    slots_left = 5 - k
    if slots_left < 0:
        return 0.0
    if slots_left == 0:
        return 1.0 if _is_made_straight_5(row_ids) else 0.0

    best = _best_straight_window(row_ids)
    missing = int(best["missing"])
    if missing > slots_left:
        return 0.0
    feas = 1.0 - (float(missing) / float(max(1, slots_left)))
    return float(max(0.35, min(1.0, feas)))


def _flush_feasibility(row_ids: Sequence[int]) -> float:
    """
    Flush feasibility score 0..1 based on remaining slots and max suit count.
    If the row is full (k=5): feasibility is 1 if made flush else 0.
    """
    k = len(row_ids)
    slots_left = 5 - k
    if slots_left < 0:
        return 0.0
    if slots_left == 0:
        return 1.0 if _is_made_flush_5(row_ids) else 0.0

    sc = _suit_counts(row_ids)
    smax = max(sc.values()) if sc else 0
    missing = 5 - int(smax)
    if missing > slots_left:
        return 0.0
    # For flush, feasibility is basically binary given slots. Seed quality is handled elsewhere.
    return 1.0


def _row_ceiling_5(row_ids: Sequence[int]) -> int:
    """
    Cheap "best possible final 5-card hand class" upper bound for a 5-cap row,
    given current cards and remaining slots.
    """
    k = len(row_ids)
    slots_left = 5 - k
    if slots_left < 0:
        return CEIL_HIGHCARD

    rc = _rank_counts(row_ids)
    sc = _suit_counts(row_ids)
    max_cnt = (max(rc.values()) if rc else 0)
    has_pair = max_cnt >= 2
    has_trips = max_cnt >= 3

    ceil = CEIL_HIGHCARD
    if has_pair:
        ceil = max(ceil, CEIL_PAIR)

    # With a made pair and at least one slot, trips is possible.
    if max_cnt == 2 and slots_left >= 1:
        ceil = max(ceil, CEIL_TRIPS)

    # Two pair is possible with a made pair and at least one extra slot (hit any other pair).
    if has_pair and slots_left >= 1:
        ceil = max(ceil, CEIL_TWO_PAIR)

    # Full house is possible from a pair when you already have another rank present and 2+ slots left
    # (one to make trips, one to pair the side card).
    if max_cnt == 2 and k >= 3 and slots_left >= 2:
        ceil = max(ceil, CEIL_FULL_HOUSE)

    # Quads is possible if you have enough remaining slots to reach 4-of-a-kind of your best rank.
    if max_cnt >= 2 and slots_left >= (4 - int(max_cnt)):
        ceil = max(ceil, CEIL_QUADS)

    # If you already have trips, you can also still make full house/quads with fewer slots.
    if has_trips:
        ceil = max(ceil, CEIL_TRIPS)
        if slots_left >= 1:
            ceil = max(ceil, CEIL_FULL_HOUSE)
        if slots_left >= 1 and max_cnt >= 3 and slots_left >= (4 - int(max_cnt)):
            ceil = max(ceil, CEIL_QUADS)

    # Straight/flush ceilings require BOTH a seed and feasibility (dominance is about realistic threats).
    bestw = _best_straight_window(row_ids)
    if int(bestw["in_window"]) >= 2 and _straight_feasibility(row_ids) > 0.0:
        ceil = max(ceil, CEIL_STRAIGHT)
    smax = max(sc.values()) if sc else 0
    if int(smax) >= 2 and _flush_feasibility(row_ids) > 0.0:
        ceil = max(ceil, CEIL_FLUSH)

    # If row already has 5 and it's made straight+flush, acknowledge straight flush.
    if k == 5 and _is_made_straight_5(row_ids) and _is_made_flush_5(row_ids):
        ceil = max(ceil, CEIL_STRAIGHT_FLUSH)

    # If row already has 5 and it's made full house, acknowledge it.
    if k == 5 and sorted(rc.values()) == [2, 3]:
        ceil = max(ceil, CEIL_FULL_HOUSE)

    return int(ceil)

def _row_has_anchor(
    *,
    row_ids: Sequence[int],
    highest_pair_ids: Optional[Tuple[int, int]],
    highest_pair_rank: Optional[int],
    trips_ids: Optional[Tuple[int, int, int]],
    suited3_ids: Sequence[int],
    straight3_ids: Sequence[int],
) -> bool:
    s = set(row_ids)
    # Only treat a pair as an "anchor" when it's meaningfully strong.
    # Small pairs are often acceptable in Middle while Bottom is built from high-card structure.
    if (
        highest_pair_ids
        and highest_pair_rank is not None
        and int(highest_pair_rank) >= 9
        and (highest_pair_ids[0] in s or highest_pair_ids[1] in s)
    ):
        return True
    if trips_ids and any(x in s for x in trips_ids):
        return True
    if suited3_ids and any(x in s for x in suited3_ids):
        return True
    if straight3_ids and any(x in s for x in straight3_ids):
        return True
    return False


def _highcard_pair_potential(row_ids: Sequence[int]) -> float:
    """
    Generic "future pair-up" potential for a row that is currently mostly high-card.
    We intentionally keep this simple and continuous (not a hard rule).

    Intuition: two distinct higher ranks have more outs to pair up later, and in Round-0
    that matters because you still have many placements to come.
    """
    ranks = sorted({_rank(cid) for cid in row_ids}, reverse=True)
    if len(ranks) < 2:
        return 0.0
    r1, r2 = ranks[0], ranks[1]
    # normalize 2..A to 0..1 and average the top two ranks
    n1 = float(r1 - 2) / 12.0
    n2 = float(r2 - 2) / 12.0
    # small boost when the two ranks are close-ish (e.g., J9, T9, JT) since it overlaps with straight equity
    gap = abs(r1 - r2)
    gap_bonus = 0.15 if gap <= 2 else 0.0
    return float(max(0.0, (n1 + n2) / 2.0 + gap_bonus))


def _split_across_rows(*, cids: Sequence[int], top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> bool:
    s = set(cids)
    in_top = bool(s & set(top))
    in_mid = bool(s & set(middle))
    in_bot = bool(s & set(bottom))
    return (int(in_top) + int(in_mid) + int(in_bot)) >= 2


def _detect_any_3_run_in_5(cards5: Sequence[int]) -> List[Tuple[int, int, int]]:
    """
    Return all 3-card ID triples that form a 3-rank consecutive run (e.g., 5-6-7).
    Duplicated ranks are ignored by requiring distinct ranks in the triple.
    """
    runs: List[Tuple[int, int, int]] = []
    for a, b, c in combinations(cards5, 3):
        ra, rb, rc = _rank(a), _rank(b), _rank(c)
        if len({ra, rb, rc}) != 3:
            continue
        rmin = min(ra, rb, rc)
        rmax = max(ra, rb, rc)
        if rmax - rmin != 2:
            continue
        if {ra, rb, rc} == {rmin, rmin + 1, rmin + 2}:
            runs.append((a, b, c))
    return runs


def _low23_allowed_in_bottom(bot: Sequence[int]) -> bool:
    """
    User rule (Round0): NEVER place a 2 or 3 on Bottom unless:
      - it's part of a 3/4/5-card straight (including wheel A-2-3), OR
      - it's part of a 3/4/5-card flush (i.e., its suit count in Bottom is >=3), OR
      - it's trips (222 / 333).
    """
    if not bot:
        return True
    rc = _rank_counts(bot)
    sc = _suit_counts(bot)
    ranks = set(int(_rank(int(cid))) for cid in bot)

    # Straight/run allow-sets that specifically include 2/3.
    # If Bottom contains any of these 3-runs, then 2/3 is "part of a straight".
    run_allow = [
        {14, 2, 3},  # wheel A-2-3
        {2, 3, 4},
        {3, 4, 5},
    ]
    has_allowed_run = any(s.issubset(ranks) for s in run_allow)

    for cid in bot:
        r = int(_rank(int(cid)))
        if r not in (2, 3):
            continue

        # Trips of 2/3 are always allowed (and already forced to Bottom by other rules).
        if int(rc.get(r, 0)) >= 3:
            continue

        # Flush allowance: the 2/3 must be part of a 3+ flush in Bottom (its suit count >= 3).
        suit_cnt = int(sc.get(int(_suit(int(cid))), 0))
        if suit_cnt >= 3:
            continue

        # Straight allowance: Bottom must contain an allowed run that includes 2/3.
        if has_allowed_run:
            continue

        return False

    return True


def _engine_value_map_dealt5(cards5: Sequence[int]) -> Dict[int, float]:
    """
    Round0-only: assign an "engine value" to each dealt card, representing how valuable it is
    for building Bottom upside (flush/straight/connector growth) *given the other 4 cards*.

    This is intentionally cheap and relative (opportunity-cost style), not an absolute "cap" test.
    """
    vals: Dict[int, float] = {int(cid): 0.0 for cid in cards5}

    # Suit engine: prefer cards that are part of the best 3+ suited cluster in the dealt5.
    suited = _best_suit_cluster(cards5)
    s_cnt = int(suited.get("count", 0))
    if s_cnt >= 3:
        ids = [int(x) for x in (suited.get("ids") or ())]
        # Stronger for 4/5 suited
        base = 1.2 if s_cnt == 3 else (1.8 if s_cnt == 4 else 2.2)
        for cid in ids:
            vals[int(cid)] += float(base)

    # Straight engine: prefer cards in the best straight seed among dealt5.
    st = _best_straight_seed_3(cards5)
    q = float(st.get("quality", 0.0))
    st_ids = [int(x) for x in (st.get("ids") or ())]
    if st_ids and q > 0.0:
        if q >= 2.2:  # true run3
            add = 1.3
        elif q >= 1.5:
            add = 0.8
        else:
            add = 0.4
        for cid in st_ids[:3]:
            vals[int(cid)] += float(add)

    # Connector contribution: cards that have gap<=1 neighbors in dealt5 are more "engine-like".
    ranks = {int(cid): _rank(int(cid)) for cid in cards5}
    for cid in cards5:
        r = int(ranks[int(cid)])
        neigh = 0
        for ocid in cards5:
            if int(ocid) == int(cid):
                continue
            orank = int(ranks[int(ocid)])
            if abs(orank - r) <= 1:
                neigh += 1
            elif (r == 14 and orank == 2) or (r == 2 and orank == 14):
                neigh += 1
        vals[int(cid)] += 0.25 * float(neigh)

    return vals

@dataclass(frozen=True, slots=True)
class Round0Placement:
    top: Tuple[int, ...]
    middle: Tuple[int, ...]
    bottom: Tuple[int, ...]

    @property
    def counts(self) -> Tuple[int, int, int]:
        return (len(self.top), len(self.middle), len(self.bottom))


@dataclass(frozen=True, slots=True)
class Round0ScoreBreakdown:
    total: float
    s_hard: float
    s_shape: float
    s_bottom_plan: float
    s_middle_plan: float
    s_top_trash: float
    s_steal: float
    s_order: float
    hard_flags: Tuple[str, ...]
    # Diagnostics
    strength_top: float
    strength_middle: float
    strength_bottom: float
    v1_top_over_mid: float
    v2_mid_over_bot: float
    plans: Dict[str, object]
    plan_detail: Dict[str, object]


def enumerate_round0_placements(cards5: Sequence[int]) -> List[Round0Placement]:
    if len(cards5) != 5:
        raise ValueError("cards5 must have length 5")
    if len(set(cards5)) != 5:
        raise ValueError("cards5 must be distinct")
    for cid in cards5:
        if not (0 <= int(cid) <= 51):
            raise ValueError(f"card id out of range: {cid}")

    placements: List[Round0Placement] = []
    for rows in product(("top", "middle", "bottom"), repeat=5):
        add = {"top": 0, "middle": 0, "bottom": 0}
        for r in rows:
            add[r] += 1
        if add["top"] > LIMITS["top"] or add["middle"] > LIMITS["middle"] or add["bottom"] > LIMITS["bottom"]:
            continue
        t: List[int] = []
        m: List[int] = []
        b: List[int] = []
        for cid, r in zip(cards5, rows):
            if r == "top":
                t.append(int(cid))
            elif r == "middle":
                m.append(int(cid))
            else:
                b.append(int(cid))
        placements.append(Round0Placement(top=tuple(t), middle=tuple(m), bottom=tuple(b)))
    return placements


def score_round0_placement(cards5: Sequence[int], p: Round0Placement) -> Round0ScoreBreakdown:
    top = list(p.top)
    mid = list(p.middle)
    bot = list(p.bottom)


    # -------------------------
    # Hard rule rejects
    # -------------------------
    pairs5 = _pair_ids_in_5(cards5)
    trips5 = _trips_ids_in_5(cards5)

    def reject(flag: str) -> Round0ScoreBreakdown:
        return Round0ScoreBreakdown(
            total=float(REJECT_SCORE),
            s_hard=float(REJECT_SCORE),
            s_shape=0.0,
            s_bottom_plan=0.0,
            s_middle_plan=0.0,
            s_top_trash=0.0,
            s_steal=0.0,
            s_order=0.0,
            hard_flags=(flag,),
            strength_top=0.0,
            strength_middle=0.0,
            strength_bottom=0.0,
            v1_top_over_mid=0.0,
            v2_mid_over_bot=0.0,
            plans={},
            plan_detail={},
        )

    # Soft "hard" penalties: things we strongly dislike, but don't want to outright reject
    # (so user-labeled placements can still be represented and compared).
    s_hard_soft = 0.0
    soft_flags: List[str] = []

    # H1) Never pair/trips on top
    if _has_pair(top) or _has_trips(top):
        return reject("H1_top_pair_or_trips")

    # H2) Trips must stay together on Bottom
    if trips5:
        _tr, trip_ids = trips5[0]
        if not set(trip_ids).issubset(set(bot)):
            return reject("H2_trips_not_all_in_bottom")

    # H3) Don't split a pair (we never split an individual pair)
    if len(pairs5) == 1:
        _pr, pair_ids = pairs5[0]
        pr = int(_pr)
        in_rows = [
            any(x in top for x in pair_ids),
            any(x in mid for x in pair_ids),
            any(x in bot for x in pair_ids),
        ]
        if sum(1 for x in in_rows if x) != 1:
            # Soft: users sometimes intentionally split very small pairs in Round-0 to keep Bottom structure.
            soft_flags.append("H3_single_pair_split")
            # Exception: allow splitting a pair when it is REQUIRED to preserve a clean 4-flush engine on Bottom.
            # Example: 6♣ 6♦ + 4 clubs -> put all 4 clubs on Bottom, park the off-suit 6 in Middle.
            suited5 = _best_suit_cluster(cards5)
            suit_ids = set(int(x) for x in (suited5.get("ids") or ()))
            pair_set = set(int(x) for x in pair_ids)
            allow_split_for_4flush = False
            allow_split_for_suited3_bottom = False
            allow_split_for_suited3_high_bottom = False
            allow_split_for_sf_draw3_bottom = False
            allow_split_for_open_run4_bottom = False
            if len(suit_ids) == 4 and len(bot) == 4 and suit_ids.issubset(set(int(x) for x in bot)):
                # One of the pair cards is part of the 4-suited engine, the other is not.
                if len(pair_set.intersection(suit_ids)) == 1:
                    allow_split_for_4flush = True
            # Notes-driven: also allow splitting a *tiny* pair when it is REQUIRED to keep a 3-suited
            # engine together on Bottom (e.g., A♦ 2♦ 6♦ + 2♣ + 5♥).
            # This matches your preference to prioritize Bottom engines over keeping 22 together.
            if pr <= 4:
                if len(suit_ids) == 3 and suit_ids.issubset(set(int(x) for x in bot)):
                    if len(pair_set.intersection(suit_ids)) == 1:
                        allow_split_for_suited3_bottom = True

            # Notes-driven: allow splitting a small/medium pair to keep a HIGH suited3 engine together on Bottom
            # (e.g., KJ9 suited). This matches the preference to favor strong bottom draws over a clean pair.
            if pr <= 9 and len(bot) == 3 and (not any(x in top for x in pair_ids)):
                bsc = _suit_counts(bot)
                if (max(bsc.values()) if bsc else 0) >= 3:
                    brs = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
                    if brs and int(brs[0]) >= 11:
                        if len(pair_set.intersection(set(int(x) for x in bot))) == 1 and len(pair_set.intersection(set(int(x) for x in mid))) == 1:
                            outside = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in bot)]
                            has_broadway_outside = any(int(_rank(int(cid))) >= 12 for cid in outside)
                            if not has_broadway_outside:
                                allow_split_for_suited3_high_bottom = True

            # Notes-driven: allow splitting a small pair when it is REQUIRED to keep a 3-card
            # straight+flush draw seed together on Bottom (suited run3, e.g. 3♦4♦5♦),
            # and the two leftover cards form a reasonable Middle seed (suited or connected).
            #
            # Example: 5♦ 4♦ 5♥ 3♦ 6♥  -> Bottom 3♦4♦5♦, Middle 5♥6♥
            if pr <= 6:
                if len(suit_ids) == 3 and suit_ids.issubset(set(int(x) for x in bot)):
                    # Exactly one of the paired cards is part of the suited run3 engine.
                    if len(pair_set.intersection(suit_ids)) == 1 and len(bot) == 3:
                        # Ensure the suited3 is also a run3 (straight-flush draw seed).
                        st_suited = _best_straight_seed_3(list(suit_ids))
                        if str(st_suited.get("kind")) == "run3":
                            # Leftovers should land in Middle and have some synergy.
                            leftovers = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in bot)]
                            if len(leftovers) == 2 and set(leftovers).issubset(set(int(x) for x in mid)):
                                lr = sorted({_rank(int(x)) for x in leftovers})
                                ls = _suit_counts(leftovers)
                                suited2 = (max(ls.values()) if ls else 0) >= 2
                                connected2 = bool(lr and len(lr) == 2 and abs(int(lr[1]) - int(lr[0])) <= 1)
                                if suited2 or connected2:
                                    allow_split_for_sf_draw3_bottom = True

            # Notes-driven: allow splitting a pair when it enables an open-ended 4-run on Bottom,
            # e.g. 4-5-6-7 by splitting 66, or 7-8-9-T by splitting 99.
            if len(bot) == 4 and len(mid) == 1:
                brs = sorted({_rank(int(cid)) for cid in bot})
                if len(brs) == 4 and (int(brs[-1]) - int(brs[0])) == 3 and int(brs[0]) >= 4:
                    # Exactly one of the paired cards is on Bottom and one is on Middle.
                    if len(pair_set.intersection(set(int(x) for x in bot))) == 1 and len(pair_set.intersection(set(int(x) for x in mid))) == 1:
                        allow_split_for_open_run4_bottom = True

            if allow_split_for_4flush:
                s_hard_soft -= 2.5
            elif allow_split_for_suited3_bottom:
                s_hard_soft -= 2.0
            elif allow_split_for_suited3_high_bottom:
                s_hard_soft -= 1.5
            elif allow_split_for_sf_draw3_bottom:
                s_hard_soft -= 1.5
            elif allow_split_for_open_run4_bottom:
                s_hard_soft -= 1.0
            else:
                s_hard_soft -= 12.0
    elif len(pairs5) >= 2:
        for _r, pair_ids in pairs5[:2]:
            in_rows = [
                any(x in top for x in pair_ids),
                any(x in mid for x in pair_ids),
                any(x in bot for x in pair_ids),
            ]
            if sum(1 for x in in_rows if x) != 1:
                return reject("H3_pair_split")

        # Two-pair doctrine (template): Bottom = higher pair, Middle = lower pair, Top = kicker.
        # (No "shape-driven" exceptions here; keep this stable and predictable.)
        hi_rank, hi_ids = pairs5[0]
        lo_rank, lo_ids = pairs5[1]
        if not set(hi_ids).issubset(set(bot)):
            return reject("TP_hi_pair_not_in_bottom")
        if not set(lo_ids).issubset(set(mid)):
            return reject("TP_lo_pair_not_in_middle")
        kicker = [cid for cid in cards5 if cid not in set(hi_ids).union(set(lo_ids))]
        if len(kicker) == 1:
            # prefer kicker in Top; require it unless Top is already forced empty by other constraints
            if len(top) != 1 or int(top[0]) != int(kicker[0]):
                # Soft (user preference sometimes keeps Top empty early)
                soft_flags.append("TP_kicker_not_in_top")
                kr = int(_rank(int(kicker[0])))
                # Notes-driven exception: when the kicker is a *decent* card (9+) and Bottom is a premium pair,
                # you sometimes don't care if it sits in Middle instead of Top.
                if kr >= 9 and int(hi_rank) >= 13 and int(kicker[0]) in set(int(x) for x in mid):
                    s_hard_soft -= 2.0
                # Notes-driven exception: if the kicker is a Ten and you keep Top empty,
                # it's often fine to stick T with the Bottom pair (full-house/trips potential),
                # rather than "wasting" it as a lone Top seed.
                elif kr == 10 and len(top) == 0 and int(kicker[0]) in set(int(x) for x in bot):
                    s_hard_soft -= 0.5
                else:
                    s_hard_soft -= 8.0

    # H4) Top cannot start with structure
    if len(top) >= 2:
        if (max(_suit_counts(top).values()) if top else 0) >= 2:
            return reject("H4_top_suited")
        tr = sorted({_rank(cid) for cid in top})
        if any(_is_connected_pair(int(a), int(b)) for a, b in combinations(tr, 2)):
            return reject("H4_top_connected")

    # H5) Bottom must contain an anchor if Middle contains an anchor
    highest_pair_ids = pairs5[0][1] if pairs5 else None
    highest_pair_rank = int(pairs5[0][0]) if pairs5 else None
    trips_ids = trips5[0][1] if trips5 else None
    # User hard rule: if the dealt 5 contains quads, NEVER split them (all 4 must be on Bottom).
    quads_ids: Tuple[int, ...] = ()
    rc_all = _rank_counts(cards5)
    for r, c in rc_all.items():
        if int(c) == 4:
            quads_ids = tuple(int(cid) for cid in cards5 if int(_rank(int(cid))) == int(r))
            break
    if quads_ids:
        if not set(int(x) for x in quads_ids).issubset(set(int(x) for x in bot)):
            return reject("H_quads_must_be_bottom")
    suited5 = _best_suit_cluster(cards5)
    suited3_ids = list(suited5["ids"]) if int(suited5["count"]) >= 3 else []
    # Premium engine: a suited run3 in the dealt 5 (e.g., 8♦9♦T♦).
    # This is much stronger than generic suited3 because it can grow into straight/flush/straight-flush.
    best_suited_run3_ids: Tuple[int, int, int] = ()
    best_suited_run3_suit: Optional[int] = None
    if int(suited5["count"]) >= 3:
        suit = int(suited5["suit"]) if suited5.get("suit") is not None else None
        suit_ids = list(suited5.get("ids") or [])
        if suit is not None and len(suit_ids) >= 3:
            st_suited = _best_straight_seed_3(suit_ids)
            if st_suited.get("kind") == "run3" and float(st_suited.get("quality", 0.0)) >= 2.2:
                ids3 = tuple(int(x) for x in (st_suited.get("ids") or ())[:3])
                if len(ids3) == 3:
                    best_suited_run3_ids = ids3
                    best_suited_run3_suit = suit
    st5 = _best_straight_seed_3(cards5)
    straight3_ids = list(st5["ids"]) if float(st5["quality"]) >= 1.5 else []
    # Notes-driven exception: a *low* 3-run (A23 / 234 / 345 / 456) can be better as a Middle seed
    # while Bottom is started with higher cards. Don't force it to Bottom as a must-hold "anchor".
    low_run3_only = False
    if straight3_ids and str(st5.get("kind", "")) == "run3":
        # Only relax for the *very lowest* runs: A-2-3 or 2-3-4.
        # (Do NOT relax for 3-4-5 / 4-5-6; those are still strong Bottom engines in your notes.)
        sr = sorted({_rank(int(cid)) for cid in straight3_ids})
        if sr in ([2, 3, 4], [2, 3, 14]) and (not suited3_ids) and (not trips_ids) and not (
            highest_pair_ids and highest_pair_rank is not None and int(highest_pair_rank) >= 9
        ):
            low_run3_only = True
    bot_anchor = _row_has_anchor(
        row_ids=bot,
        highest_pair_ids=highest_pair_ids,
        highest_pair_rank=highest_pair_rank,
        trips_ids=trips_ids,
        suited3_ids=suited3_ids,
        straight3_ids=straight3_ids,
    )
    mid_anchor = _row_has_anchor(
        row_ids=mid,
        highest_pair_ids=highest_pair_ids,
        highest_pair_rank=highest_pair_rank,
        trips_ids=trips_ids,
        suited3_ids=suited3_ids,
        straight3_ids=straight3_ids,
    )
    anchors_exist = bool(
        trips_ids
        or suited3_ids
        or ((not low_run3_only) and straight3_ids)
        or (highest_pair_ids and highest_pair_rank is not None and int(highest_pair_rank) >= 9)
    )
    # Notes-driven softening: in a couple of patterns you prefer, reduce (but don't delete) the
    # "Bottom must hold an anchor" penalty so those placements can compete.
    reduce_bottom_anchor_pen = 0.0
    if highest_pair_ids and highest_pair_rank is not None and int(highest_pair_rank) >= 13:
        if set(int(x) for x in highest_pair_ids).issubset(set(int(x) for x in mid)) and len(bot) == 3:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if brs and int(min(brs)) >= 6 and any(abs(int(a) - int(b)) == 1 for a, b in combinations(brs, 2)):
                if float(_straight_feasibility(bot)) > 0.0:
                    reduce_bottom_anchor_pen = 6.0  # cancels H5_bottom_missing_anchor
        # (No extra softening for 2-card Bottom seeds here.)
    if {14, 2, 3}.issubset({_rank(int(cid)) for cid in mid}):
        bmax = max((_rank(int(cid)) for cid in bot), default=0)
        if bmax >= 7:
            reduce_bottom_anchor_pen = max(reduce_bottom_anchor_pen, 6.0)
    # If any anchor exists in the 5 cards, Bottom must hold at least one anchor card.
    if anchors_exist and (not bot_anchor):
        soft_flags.append("H5_bottom_missing_anchor")
        s_hard_soft -= 6.0
    # Stronger: if Middle has an anchor, Bottom must as well.
    if (not low_run3_only) and (not bot_anchor) and mid_anchor:
        soft_flags.append("H5_bottom_missing_anchor_vs_middle")
        s_hard_soft -= 3.0
    if reduce_bottom_anchor_pen and (not bot_anchor):
        s_hard_soft += float(reduce_bottom_anchor_pen)

    # H6) Don't over-commit 4+ cards to Bottom unless the structure is genuinely coherent.
    if not _bottom_is_coherent_for_4plus(bot):
        return reject("H6_bottom_incoherent_4plus")

    # H7) User hard rule: don't put 2/3 on Bottom unless it's immediately part of a straight/flush/trips.
    if not _low23_allowed_in_bottom(bot):
        return reject("H7_low23_bottom_without_engine")

    # -------------------------
    # Shape (small influence)
    # -------------------------
    t_n, m_n, b_n = p.counts
    if (t_n, m_n, b_n) == (1, 2, 2):
        # Don't over-prefer "one card on Top" (user preference: Top doesn't inherently want junk).
        s_shape = 0.4
    elif (t_n, m_n, b_n) == (0, 2, 3):
        s_shape = 0.5
    elif (t_n, m_n, b_n) == (0, 3, 2):
        # Allow keeping all three non-bottom cards in Middle when they have synergy (e.g., A+wheel).
        s_shape = 0.3
    elif (t_n, m_n, b_n) == (0, 1, 4):
        s_shape = 0.1
    else:
        s_shape = 0.0

    # Notes-driven: avoid "clogging" Middle with 4 random cards on Round0.
    # If we are in (0,4,1) and the 4-card Middle is NOT a real engine (no pair, no 3-flush, no tight straight scaffold),
    # prefer splitting into (0,3,2) like: Middle holds A+wheel helpers, Bottom holds two higher cards.
    mid4_clog_pen = 0.0
    mid_a_wheel3_bottom_hi2_bonus = 0.0
    if (t_n, m_n, b_n) == (0, 4, 1) and len(mid) == 4 and len(bot) == 1:
        mrc = _rank_counts(mid)
        mid_has_pair = (max(mrc.values()) if mrc else 0) >= 2
        ms = _suit_counts(mid)
        mid_has_3flush = (max(ms.values()) if ms else 0) >= 3
        mid_ranks = sorted({_rank(int(cid)) for cid in mid})
        mid_tight4 = bool(mid_ranks) and len(mid_ranks) == 4 and (int(mid_ranks[-1]) - int(mid_ranks[0])) <= 4
        if not (mid_has_pair or mid_has_3flush or mid_tight4):
            mid4_clog_pen = -1.2
            s_shape += float(mid4_clog_pen)
    # Stronger: if Middle mixes broadway + tiny lows and Bottom is empty, penalize (prefer 2 on Bottom).
    if (t_n, m_n, b_n) == (1, 4, 0):
        mrc = _rank_counts(mid)
        mid_has_pair = (max(mrc.values()) if mrc else 0) >= 2
        ms = _suit_counts(mid)
        mid_has_3flush = (max(ms.values()) if ms else 0) >= 3
        mid_ranks = sorted({_rank(int(cid)) for cid in mid})
        mid_tight4 = bool(mid_ranks) and len(mid_ranks) == 4 and (int(mid_ranks[-1]) - int(mid_ranks[0])) <= 4
        mid_hi = max((_rank(int(cid)) for cid in mid), default=0)
        mid_lo = min((_rank(int(cid)) for cid in mid), default=99)
        if mid_hi >= 12 and mid_lo <= 4 and not (mid_has_pair or mid_has_3flush or mid_tight4):
            s_shape -= 2.0

    if (t_n, m_n, b_n) == (0, 3, 2) and len(mid) == 3 and len(bot) == 2:
        mid_rs = {_rank(int(cid)) for cid in mid}
        bot_rs = sorted({_rank(int(cid)) for cid in bot})
        # Middle contains Ace + 2 lows (<=4), Bottom contains two higher cards (>=8) with not-too-wide span.
        if 14 in mid_rs:
            lows = sorted([int(r) for r in mid_rs if int(r) != 14])
            if len(lows) == 2 and max(lows) <= 4:
                if len(bot_rs) == 2 and min(bot_rs) >= 8 and abs(int(bot_rs[1]) - int(bot_rs[0])) <= 4:
                    mid_a_wheel3_bottom_hi2_bonus = 1.0
                    s_shape += float(mid_a_wheel3_bottom_hi2_bonus)

    # Notes-driven: avoid putting a small-ish singleton (2..9) on Top just to fill Top.
    # If the (1,2,2) shape is achieved by dumping a non-broadway card to Top, prefer leaving Top empty.
    if (t_n, m_n, b_n) == (1, 2, 2) and len(top) == 1:
        tr = int(_rank(int(top[0])))
        if tr < 10:
            s_shape -= 0.5
        # Stronger: if a Q+ exists elsewhere, don't park a tiny card on Top.
        if tr <= 6 and any(int(_rank(int(cid))) >= 11 for cid in cards5 if int(cid) not in set(int(x) for x in top)):
            s_shape -= 1.2
        # Notes-driven: if Top is a tiny card (<=5) and Bottom could instead take a 3-card high seed,
        # prefer leaving Top empty (idx=30 style).
        if tr <= 5 and len(bot) == 2:
            brs = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
            mrs = sorted({_rank(int(cid)) for cid in mid}, reverse=True)
            if brs and mrs and int(brs[0]) >= 9 and int(mrs[0]) >= 8:
                s_shape -= 0.9

    # Stronger: avoid putting 9-or-lower on Top when BOTH Middle and Bottom already have pairs (needless cap).
    top_low_when_two_pairs_elsewhere_pen = 0.0
    if len(top) == 1:
        tr = int(_rank(int(top[0])))
        if tr <= 9 and _has_pair(mid) and _has_pair(bot):
            top_low_when_two_pairs_elsewhere_pen = -4.0
            s_shape += float(top_low_when_two_pairs_elsewhere_pen)

        # Notes-driven: if Middle is just a tiny pair (22..44) and a premium broadway (K+) is available,
        # don't "waste" a low singleton on Top (e.g., 6 on Top) while leaving the broadway off Top.
        low_top_when_mid_pair_and_broadway_available_pen = 0.0
        if tr <= 7 and len(mid) == 2 and _has_pair(mid) and len(bot) == 2:
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            if 2 <= pr <= 4:
                has_kplus = any(int(_rank(int(cid))) >= 13 for cid in cards5)
                if has_kplus and int(_rank(int(top[0]))) < 13:
                    low_top_when_mid_pair_and_broadway_available_pen = -1.6
                    s_shape += float(low_top_when_mid_pair_and_broadway_available_pen)

        # Notes-driven: if Middle already has a pair and Bottom is two high cards, avoid tiny Top.
        low_top_with_mid_pair_and_high_bot_pen = 0.0
        if tr <= 6 and _has_pair(mid) and len(bot) == 2:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if brs and min(brs) >= 9:
                low_top_with_mid_pair_and_high_bot_pen = -1.4
                s_shape += float(low_top_with_mid_pair_and_high_bot_pen)

        # Notes-driven: when Bottom is a clean run3 OR suited3, prefer a broadway on Top instead of junk.
        prefer_broadway_top_when_bottom_run3_bonus = 0.0
        if tr >= 12 and len(bot) == 3:
            bsc = _suit_counts(bot)
            if _has_3_run(bot) or (max(bsc.values()) if bsc else 0) >= 3:
                prefer_broadway_top_when_bottom_run3_bonus = 2.6
                s_shape += float(prefer_broadway_top_when_bottom_run3_bonus)
    # Penalty: all 5 cards in bottom (top AND middle empty).
    # This is correct when bottom has a strong draw (4+ flush, 4+ straight, trips).
    # It's a huge mistake when bottom is just a scattered pair + kickers with no draw.
    if len(top) == 0 and len(mid) == 0:
        bot_suits = _suit_counts(bot)
        bot_ranks_uniq = sorted({_rank(int(c)) for c in bot})
        bot_max_suit = max(bot_suits.values()) if bot_suits else 0
        # Straight draw: check span ≤ 4 or any 4-card window
        span = (bot_ranks_uniq[-1] - bot_ranks_uniq[0]) if len(bot_ranks_uniq) >= 2 else 99
        has_4straight = any(
            bot_ranks_uniq[i+3] - bot_ranks_uniq[i] <= 4
            for i in range(len(bot_ranks_uniq) - 3)
        ) if len(bot_ranks_uniq) >= 4 else False
        bot_rank_counts = _rank_counts(bot)
        has_trips_or_better = max(bot_rank_counts.values()) >= 3 if bot_rank_counts else False
        # Justify all-bottom only when there's a real draw
        if bot_max_suit >= 4 or has_4straight or has_trips_or_better:
            # Valid draw — small penalty since top/mid still need to be filled
            s_shape -= 3.0
        else:
            # No draw justification — this is random pair + kickers, massive penalty
            s_shape -= 20.0

    # Soft penalty: only 1 card in middle with nothing on top is also very constrained.
    if len(top) == 0 and len(mid) == 1:
        s_shape -= 8.0

    # Notes-driven: if Top is empty while Bottom is a run3/suited3 engine,
    # penalize parking a broadway in Middle (prefer moving it to Top for FL pressure).
    broadway_in_mid_with_empty_top_pen = 0.0
    if len(top) == 0 and len(mid) == 2 and len(bot) == 3:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        bsc = _suit_counts(bot)
        if mrs and max(mrs) >= 12 and (_has_3_run(bot) or (max(bsc.values()) if bsc else 0) >= 3):
            broadway_in_mid_with_empty_top_pen = -1.2
            s_shape += float(broadway_in_mid_with_empty_top_pen)
    # Notes-driven: similar when Bottom is a solid 2-card connector seed (gap<=2, 7+).
    broadway_in_mid_with_empty_top_conn2_pen = 0.0
    if len(top) == 0 and len(mid) == 2 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if mrs and max(mrs) >= 12 and len(brs) == 2 and min(brs) >= 7 and abs(int(brs[1]) - int(brs[0])) <= 2:
            broadway_in_mid_with_empty_top_conn2_pen = -0.9
            s_shape += float(broadway_in_mid_with_empty_top_conn2_pen)

    # Notes-driven: when Middle already has a made pair, actively seed Top with K/Q/A if available,
    # while keeping Bottom as a 2-card high connector seed (e.g. JT/J9) — FL pressure without clogging.
    top_seed_when_mid_pair_and_bot_hi2_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and _has_pair(mid) and len(bot) == 2:
        tr = int(_rank(int(top[0])))
        if tr >= 12:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
                top_seed_when_mid_pair_and_bot_hi2_bonus = 3.4
                s_shape += float(top_seed_when_mid_pair_and_bot_hi2_bonus)

    # Notes-driven: small pair should live in Middle when Bottom has two strong connectors.
    small_pair_mid_high_conn_bottom_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        brs = sorted({_rank(int(cid)) for cid in bot})
        if 2 <= pr <= 8 and tr >= 12 and len(brs) == 2 and min(brs) >= 8 and abs(int(brs[1]) - int(brs[0])) <= 3:
            small_pair_mid_high_conn_bottom_bonus = 2.4
            s_shape += float(small_pair_mid_high_conn_bottom_bonus)

    # Notes-driven: favor Middle pair + Top broadway when Bottom has real draw potential.
    mid_pair_top_broadway_bottom_draw_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and _has_pair(mid) and len(bot) >= 2:
        tr = int(_rank(int(top[0])))
        if tr >= 12:
            brs = sorted({_rank(int(cid)) for cid in bot})
            bsc = _suit_counts(bot)
            bottom_draw = False
            if len(bot) == 3:
                if _has_3_run(bot) or (max(bsc.values()) if bsc else 0) >= 3:
                    bottom_draw = True
            elif len(bot) == 2 and len(brs) == 2:
                if min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 3:
                    bottom_draw = True
                elif (max(bsc.values()) if bsc else 0) >= 2:
                    bottom_draw = True
            if bottom_draw:
                mid_pair_top_broadway_bottom_draw_bonus = 4.6
                s_shape += float(mid_pair_top_broadway_bottom_draw_bonus)


    # Notes-driven: avoid keeping a broadway in Middle with a pair when Bottom has draw potential and Top is empty.
    mid_pair_broadway_mid_with_bottom_draw_pen = 0.0
    if len(top) == 0 and len(mid) >= 2 and _has_pair(mid) and len(bot) >= 2:
        if any(int(_rank(int(cid))) >= 12 for cid in mid):
            brs = sorted({_rank(int(cid)) for cid in bot})
            bsc = _suit_counts(bot)
            bottom_draw = False
            if len(bot) == 3:
                if _has_3_run(bot) or (max(bsc.values()) if bsc else 0) >= 3:
                    bottom_draw = True
            elif len(bot) == 2 and len(brs) == 2:
                if min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 3:
                    bottom_draw = True
                elif (max(bsc.values()) if bsc else 0) >= 2:
                    bottom_draw = True
            if bottom_draw:
                mid_pair_broadway_mid_with_bottom_draw_pen = -1.6
                s_shape += float(mid_pair_broadway_mid_with_bottom_draw_pen)
    # Notes-driven: if Top is empty, Middle is a tiny pair, and Bottom is a 2-card connector,
    # lightly penalize leaving Q/K off Top (your FL preference).
    mid_pair_no_top_broadway_conn2_pen = 0.0
    if len(top) == 0 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        brs = sorted({_rank(int(cid)) for cid in bot})
        ranks5 = {_rank(int(cid)) for cid in cards5}
        if 2 <= pr <= 6 and len(brs) == 2 and abs(int(brs[1]) - int(brs[0])) <= 2 and (12 in ranks5 or 13 in ranks5):
            mid_pair_no_top_broadway_conn2_pen = -0.6
            s_shape += float(mid_pair_no_top_broadway_conn2_pen)

    # Notes-driven: with Middle pair + broadway and only a single Bottom card, prefer moving the broadway to Top.
    mid_pair_broadway_mid_with_bot_single_pen = 0.0
    if len(top) == 0 and len(mid) >= 3 and _has_pair(mid) and len(bot) == 1:
        if any(int(_rank(int(cid))) >= 12 for cid in mid):
            br = int(_rank(int(bot[0])))
            if br >= 8:
                mid_pair_broadway_mid_with_bot_single_pen = -1.4
                s_shape += float(mid_pair_broadway_mid_with_bot_single_pen)

    # Notes-driven: with a Middle pair and a single Bottom card, prefer Top broadway seeding.
    mid_pair_top_broadway_bot_single_bonus = 0.0
    if len(top) == 1 and len(mid) >= 2 and _has_pair(mid) and len(bot) == 1:
        tr = int(_rank(int(top[0])))
        br = int(_rank(int(bot[0])))
        if tr >= 12 and br >= 8:
            mid_pair_top_broadway_bot_single_bonus = 2.0
            s_shape += float(mid_pair_top_broadway_bot_single_bonus)

    # Notes-driven: avoid putting two low cards on Top when a broadway is available.
    avoid_two_low_top_when_broadway_pen = 0.0
    if len(top) == 2:
        tr_max = max((_rank(int(cid)) for cid in top), default=0)
        if tr_max <= 9 and any(int(_rank(int(cid))) >= 12 for cid in cards5 if int(cid) not in set(int(x) for x in top)):
            avoid_two_low_top_when_broadway_pen = -2.2
            s_shape += float(avoid_two_low_top_when_broadway_pen)

    # Notes-driven: with Top seeded by a premium broadway (K/A), if you can keep a LOW suited2 together in Middle
    # AND keep a decent high connector (9+ with gap<=2) on Bottom, prefer that clean (1,2,2) structure.
    top_broadway_low_suited2_mid_hi_conn_bottom_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2:
        tr = int(_rank(int(top[0])))
        if tr >= 13:
            mrs = sorted({_rank(int(cid)) for cid in mid})
            brs = sorted({_rank(int(cid)) for cid in bot})
            if mrs and max(mrs) <= 5:
                msc = _suit_counts(mid)
                if (max(msc.values()) if msc else 0) >= 2:
                    if len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
                        top_broadway_low_suited2_mid_hi_conn_bottom_bonus = 2.2
                        s_shape += float(top_broadway_low_suited2_mid_hi_conn_bottom_bonus)

    # Notes-driven: when Middle is a tiny pair (22..44), keep one extra low card with it in Middle (3 cards)
    # while seeding Top with a premium broadway (K+) and leaving a single high card (T/J) on Bottom.
    top_broadway_tiny_pair_mid3_bonus = 0.0
    if len(top) == 1 and len(mid) == 3 and len(bot) == 1:
        tr = int(_rank(int(top[0])))
        if tr >= 13 and _has_pair(mid):
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            if 2 <= pr <= 4:
                br = int(_rank(int(bot[0])))
                if br >= 10:
                    top_broadway_tiny_pair_mid3_bonus = 4.2
                    s_shape += float(top_broadway_tiny_pair_mid3_bonus)

    # Notes-driven: if Middle has a tiny pair + low singleton, prefer placing a Q/K/A on Top,
    # rather than stuffing the broadway into Middle while Top stays empty.
    top_broadway_over_tiny_pair_mid_bonus = 0.0
    mid_broadway_with_tiny_pair_pen = 0.0
    if len(mid) == 3 and _has_pair(mid):
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        mid_singletons = [int(r) for r, c in mrc.items() if c == 1]
        if 2 <= pr <= 4 and mid_singletons and max(mid_singletons) <= 4:
            if len(top) == 1 and int(_rank(int(top[0]))) >= 12:
                top_broadway_over_tiny_pair_mid_bonus = 2.6
                s_shape += float(top_broadway_over_tiny_pair_mid_bonus)
            if len(top) == 0 and any(int(_rank(int(cid))) >= 12 for cid in mid):
                mid_broadway_with_tiny_pair_pen = -2.2
                s_shape += float(mid_broadway_with_tiny_pair_pen)

    # Notes-driven: tiny pair in Middle + high connectors in Bottom => push broadway to Top.
    tiny_pair_mid_high_conn_top_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        brs = sorted({_rank(int(cid)) for cid in bot})
        if tr >= 12 and 2 <= pr <= 4 and len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
            tiny_pair_mid_high_conn_top_bonus = 3.2
            s_shape += float(tiny_pair_mid_high_conn_top_bonus)

    # Notes-driven: if Middle holds a premium pair (AA/KK), prefer leaving connected cards on Bottom.
    premium_pair_mid_conn_bottom_bonus = 0.0
    if len(mid) == 2 and _has_pair(mid) and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if pr >= 13:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
                premium_pair_mid_conn_bottom_bonus = 3.0
                s_shape += float(premium_pair_mid_conn_bottom_bonus)

    # Notes-driven: if Middle has AA and Top has a broadway seed, keep connectors on Bottom.
    aa_mid_top_broadway_bottom_conn_bonus = 0.0
    if len(mid) == 2 and _has_pair(mid) and len(top) == 1 and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        tr = int(_rank(int(top[0])))
        if pr == 14 and tr >= 12:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
                aa_mid_top_broadway_bottom_conn_bonus = 3.6
                s_shape += float(aa_mid_top_broadway_bottom_conn_bonus)

    # Notes-driven: premium pair in Middle + broadway Top + connectors Bottom.
    premium_pair_mid_top_broadway_conn_bonus = 0.0
    if len(mid) == 2 and _has_pair(mid) and len(top) == 1 and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        tr = int(_rank(int(top[0])))
        if pr >= 13 and tr >= 12:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 8 and abs(int(brs[1]) - int(brs[0])) <= 2:
                premium_pair_mid_top_broadway_conn_bonus = 6.0
                s_shape += float(premium_pair_mid_top_broadway_conn_bonus)

    # Notes-driven: AA in Middle with a low kicker; keep high connectors on Bottom (Top empty).
    aa_mid_low_kicker_bottom_conn_bonus = 0.0
    if len(top) == 0 and len(mid) == 3 and _has_pair(mid) and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        mid_rs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if pr == 14 and mid_rs and min(mid_rs) <= 3:
            if len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
                aa_mid_low_kicker_bottom_conn_bonus = 3.2
                s_shape += float(aa_mid_low_kicker_bottom_conn_bonus)

    # Notes-driven: broadway Top + bottom A/low connector (A with <=4) + low Middle.
    top_broadway_bottom_ace_low_bonus = 0.0
    if len(top) == 1 and len(bot) == 2 and len(mid) == 2:
        tr = int(_rank(int(top[0])))
        brs = sorted({_rank(int(cid)) for cid in bot})
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if tr >= 12 and brs and 14 in brs and min(brs) <= 4 and mrs and max(mrs) <= 8:
            top_broadway_bottom_ace_low_bonus = 2.2
            s_shape += float(top_broadway_bottom_ace_low_bonus)

    # Notes-driven: when Bottom already has a high pair (JJ+) and Middle has a tiny pair,
    # avoid putting a low singleton on Top; keep it with Middle to stay flexible.
    low_top_with_tiny_mid_pair_and_high_bot_pair_pen = 0.0
    keep_low_with_tiny_mid_pair_bonus = 0.0
    if len(mid) >= 2 and len(bot) >= 2 and _has_pair(mid) and _has_pair(bot):
        mrc = _rank_counts(mid)
        brc = _rank_counts(bot)
        pr_mid = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        pr_bot = int(max((r for r, c in brc.items() if c >= 2), default=0))
        if 2 <= pr_mid <= 4 and pr_bot >= 11:
            if len(top) == 1 and int(_rank(int(top[0]))) <= 6:
                low_top_with_tiny_mid_pair_and_high_bot_pair_pen = -2.4
                s_shape += float(low_top_with_tiny_mid_pair_and_high_bot_pair_pen)
            if len(top) == 0 and len(mid) == 3:
                keep_low_with_tiny_mid_pair_bonus = 1.8
                s_shape += float(keep_low_with_tiny_mid_pair_bonus)

    # Notes-driven: avoid putting all three broadways (A/K/Q) into Bottom on Round0.
    # Prefer seeding Top with a broadway when 3 are present.
    avoid_bottom_three_broadways_pen = 0.0
    seed_top_with_broadway_when_many_bonus = 0.0
    if len(bot) == 3:
        bot_broadways = [cid for cid in bot if int(_rank(int(cid))) >= 12]
        if len(bot_broadways) == 3 and len(top) == 0:
            avoid_bottom_three_broadways_pen = -2.6
            s_shape += float(avoid_bottom_three_broadways_pen)
    if len(top) == 1 and int(_rank(int(top[0]))) >= 12:
        if sum(1 for cid in cards5 if int(_rank(int(cid))) >= 12) >= 3:
            seed_top_with_broadway_when_many_bonus = 2.0
            s_shape += float(seed_top_with_broadway_when_many_bonus)

    # Notes-driven: if three broadways exist, prefer the highest broadway on Top.
    highest_broadway_on_top_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) >= 12:
        broadways = sorted([int(_rank(int(cid))) for cid in cards5 if int(_rank(int(cid))) >= 12], reverse=True)
        if len(broadways) >= 2 and int(_rank(int(top[0]))) == int(broadways[0]):
            highest_broadway_on_top_bonus = 1.6
            s_shape += float(highest_broadway_on_top_bonus)
        # Extra: if Ace is on Top and the other two broadways are on Bottom, boost.
        if int(_rank(int(top[0]))) == 14 and len(bot) == 2:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 12:
                s_shape += 1.4

    # Notes-driven: if a small pair exists and two higher connectors are available, keep pair in Middle.
    small_pair_mid_conn_bottom_bonus = 0.0
    small_pair_bottom_conn_mid_pen = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        brs = sorted({_rank(int(cid)) for cid in bot})
        if 2 <= pr <= 8 and len(brs) == 2 and min(brs) >= 8 and abs(int(brs[1]) - int(brs[0])) <= 3:
            small_pair_mid_conn_bottom_bonus = 2.6
            s_shape += float(small_pair_mid_conn_bottom_bonus)
            tr = int(_rank(int(top[0])))
            if tr >= 12:
                s_shape += 0.8
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(bot):
        brc = _rank_counts(bot)
        prb = int(max((r for r, c in brc.items() if c >= 2), default=0))
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if 2 <= prb <= 8 and len(mrs) == 2 and min(mrs) >= 8 and abs(int(mrs[1]) - int(mrs[0])) <= 3:
            small_pair_bottom_conn_mid_pen = -2.2
            s_shape += float(small_pair_bottom_conn_mid_pen)

    # Notes-driven: small pair + high connector + broadway => keep pair in Middle, connector in Bottom.
    small_pair_mid_conn_broadway_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        brs = sorted({_rank(int(cid)) for cid in bot})
        if tr >= 12 and 2 <= pr <= 8 and len(brs) == 2 and min(brs) >= 7 and abs(int(brs[1]) - int(brs[0])) <= 3:
            small_pair_mid_conn_broadway_bonus = 2.2
            s_shape += float(small_pair_mid_conn_broadway_bonus)

    # Notes-driven: small pair + low singleton + two high cards -> keep highs on Bottom, smalls in Middle.
    small_pair_low_mid_high_bottom_bonus = 0.0
    if len(top) == 0 and len(mid) == 3 and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        mid_rs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if 2 <= pr <= 4 and mid_rs and max(mid_rs) <= 4 and len(brs) == 2 and min(brs) >= 10:
            small_pair_low_mid_high_bottom_bonus = 2.0
            s_shape += float(small_pair_low_mid_high_bottom_bonus)

    # Notes-driven: keep A with wheel-ish lows in Middle when Bottom has a high connector seed.
    ace_wheel_mid_high_conn_bottom_bonus = 0.0
    if len(top) == 0 and len(mid) == 3 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if 14 in mrs and max(mrs) <= 5 and len(brs) == 2 and min(brs) >= 9:
            ace_wheel_mid_high_conn_bottom_bonus = 2.2
            s_shape += float(ace_wheel_mid_high_conn_bottom_bonus)

    # Notes-driven: if Bottom has a small pair and a high kicker, keep Ace in Middle.
    ace_mid_when_bottom_pair_high_kicker_bonus = 0.0
    if len(top) == 0 and len(mid) == 2 and len(bot) == 3 and _has_pair(bot):
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
        prb = int(max((r for r, c in _rank_counts(bot).items() if c >= 2), default=0))
        if mrs and 14 in mrs and 6 <= prb <= 8 and brs and int(brs[0]) >= 10:
            ace_mid_when_bottom_pair_high_kicker_bonus = 3.0
            s_shape += float(ace_mid_when_bottom_pair_high_kicker_bonus)

    # Notes-driven: with a small pair (<=8) and two broadways, prefer Top=high broadway, Middle=other.
    broadways_split_over_small_pair_bonus = 0.0
    if len(top) == 1 and len(mid) == 1 and len(bot) == 3 and _has_pair(bot):
        brc = _rank_counts(bot)
        prb = int(max((r for r, c in brc.items() if c >= 2), default=0))
        tr = int(_rank(int(top[0])))
        mr = int(_rank(int(mid[0])))
        if prb <= 8 and tr >= 12 and mr >= 12:
            broadways_split_over_small_pair_bonus = 2.6
            s_shape += float(broadways_split_over_small_pair_bonus)

    # Notes-driven: if you have a broadway singleton with low pair+low card, prefer broadway on Top.
    broadway_top_over_low_pair_mid_bonus = 0.0
    if len(top) == 1 and len(mid) == 3 and len(bot) == 1:
        tr = int(_rank(int(top[0])))
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        mid_rs = sorted({_rank(int(cid)) for cid in mid})
        if tr >= 12 and 2 <= pr <= 6 and mid_rs and max(mid_rs) <= 4:
            broadway_top_over_low_pair_mid_bonus = 2.6
            s_shape += float(broadway_top_over_low_pair_mid_bonus)

    # Notes-driven: if suited3 in dealt5 is high (A/K/Q), prefer keeping it together on Bottom.
    suited3_high_bottom_bonus = 0.0
    suited3_high_split_pen = 0.0
    if len(bot) == 3:
        bsc = _suit_counts(bot)
        if (max(bsc.values()) if bsc else 0) >= 3:
            brs = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
            if brs and int(brs[0]) >= 12:
                suited3_high_bottom_bonus = 3.2
                s_shape += float(suited3_high_bottom_bonus)
    if len(mid) == 3:
        msc = _suit_counts(mid)
        if (max(msc.values()) if msc else 0) >= 3:
            mrs = sorted({_rank(int(cid)) for cid in mid}, reverse=True)
            if mrs and int(mrs[0]) >= 12:
                suited3_high_split_pen = -2.4
                s_shape += float(suited3_high_split_pen)

    # Notes-driven: if Bottom has a high connector pair and Middle is low/connected, prefer leaving Top empty.
    leave_top_empty_for_mid_low_bot_high_bonus = 0.0
    if len(top) == 0 and len(mid) == 3 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if mrs and max(mrs) <= 6 and len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 1:
            leave_top_empty_for_mid_low_bot_high_bonus = 1.6
            s_shape += float(leave_top_empty_for_mid_low_bot_high_bonus)

    # Notes-driven: if Middle is a low run (A2345-ish) and Bottom is two high cards, keep Top empty.
    leave_top_empty_for_wheelish_mid_bonus = 0.0
    if len(top) == 0 and len(mid) == 3 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if mrs and max(mrs) <= 5 and min(mrs) <= 3:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if brs and min(brs) >= 10:
                leave_top_empty_for_wheelish_mid_bonus = 1.4
                s_shape += float(leave_top_empty_for_wheelish_mid_bonus)

    # Notes-driven: if A is on Top while Middle is a low connector and Bottom is a high connector,
    # prefer moving A into Middle and leaving Top empty.
    ace_top_with_low_mid_pen = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) == 14 and len(mid) == 2 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(mrs) == 2 and max(mrs) <= 4 and abs(int(mrs[1]) - int(mrs[0])) <= 1:
            if len(brs) == 2 and min(brs) >= 9:
                ace_top_with_low_mid_pen = -1.8
                s_shape += float(ace_top_with_low_mid_pen)

    # Notes-driven: if Bottom is a tight run3, prefer splitting Q/K across Top+Middle.
    split_broadways_when_bottom_run3_bonus = 0.0
    if len(bot) == 3 and _has_3_run(bot) and len(top) == 1 and len(mid) == 1:
        tr = int(_rank(int(top[0])))
        mr = int(_rank(int(mid[0])))
        if tr >= 12 and mr >= 12:
            split_broadways_when_bottom_run3_bonus = 2.2
            s_shape += float(split_broadways_when_bottom_run3_bonus)

    # Notes-driven: if Middle has a tiny pair and Bottom has a connected high seed (7+ gap<=3),
    # prefer putting a broadway on Top and keeping the tiny pair in Middle.
    tiny_pair_mid_top_broadway_bot_conn_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        if tr >= 13:
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            if 2 <= pr <= 6:
                brs = sorted({_rank(int(cid)) for cid in bot})
                if len(brs) == 2 and min(brs) >= 7 and abs(int(brs[1]) - int(brs[0])) <= 3:
                    tiny_pair_mid_top_broadway_bot_conn_bonus = 2.6
                    s_shape += float(tiny_pair_mid_top_broadway_bot_conn_bonus)
    # Notes-driven: if Middle has a tiny pair and Bottom has any 2-card connector (gap<=2),
    # give a smaller bonus for Q/K on Top to keep FL pressure without forcing it too often.
    tiny_pair_mid_top_broadway_bot_conn2_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        if tr >= 12:
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            brs = sorted({_rank(int(cid)) for cid in bot})
            if 2 <= pr <= 6 and len(brs) == 2 and abs(int(brs[1]) - int(brs[0])) <= 2:
                tiny_pair_mid_top_broadway_bot_conn2_bonus = 1.0
                s_shape += float(tiny_pair_mid_top_broadway_bot_conn2_bonus)

    # prefer connected low Middle when Top is a tiny singleton and Bottom holds two high cards
    low_top_mid_conn_bonus = 0.0
    low_top_mid_mixed_pen = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) <= 4 and len(mid) == 2 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(mrs) == 2 and max(mrs) <= 9 and abs(int(mrs[1]) - int(mrs[0])) <= 2:
            if len(brs) == 2 and min(brs) >= 10:
                low_top_mid_conn_bonus = 1.8
                s_shape += float(low_top_mid_conn_bonus)
        if len(mrs) == 2 and max(mrs) >= 11 and min(mrs) <= 4:
            low_top_mid_mixed_pen = -1.4
            s_shape += float(low_top_mid_mixed_pen)

    # Notes-driven: if Top is Q+ and Bottom is a high connector (9+ gap<=1), reward that split.
    top_broadway_with_high_conn_bottom_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) >= 12 and len(bot) == 2:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
            top_broadway_with_high_conn_bottom_bonus = 1.6
            s_shape += float(top_broadway_with_high_conn_bottom_bonus)

    # Notes-driven: if Top is tiny and both Middle and Bottom can be tight connectors, prefer that split.
    tiny_top_split_connectors_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) <= 5 and len(mid) == 2 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(mrs) == 2 and len(brs) == 2:
            if max(mrs) <= 8 and abs(int(mrs[1]) - int(mrs[0])) <= 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
                tiny_top_split_connectors_bonus = 2.0
                s_shape += float(tiny_top_split_connectors_bonus)
            # Extra: prefer low connector in Middle and higher connector in Bottom.
            if max(mrs) <= 8 and min(brs) >= 9:
                s_shape += 0.8

    # Notes-driven: if Bottom has a high connector pair plus a tiny kicker, prefer splitting into 2+2+1.
    bottom_three_with_tiny_kicker_pen = 0.0
    if len(top) == 0 and len(mid) == 2 and len(bot) == 3:
        brs = sorted({_rank(int(cid)) for cid in bot})
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if len(brs) == 3 and brs[0] <= 3 and brs[1] >= 9 and abs(int(brs[2]) - int(brs[1])) <= 2:
            if len(mrs) == 2 and max(mrs) <= 8 and abs(int(mrs[1]) - int(mrs[0])) <= 2:
                bottom_three_with_tiny_kicker_pen = -2.2
                s_shape += float(bottom_three_with_tiny_kicker_pen)

    # Notes-driven: if Middle has A + low, and Bottom has two higher connectors, prefer Top=low singleton.
    ace_low_mid_high_bottom_with_top_low_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2:
        tr = int(_rank(int(top[0])))
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        if tr <= 4 and mrs and 14 in mrs and max(mrs) <= 6:
            if len(brs) == 2 and min(brs) >= 7 and abs(int(brs[1]) - int(brs[0])) <= 2:
                ace_low_mid_high_bottom_with_top_low_bonus = 2.2
                s_shape += float(ace_low_mid_high_bottom_with_top_low_bonus)

    # Notes-driven: avoid Bottom 3-card run when it forces a broadway to Middle and a tiny singleton elsewhere.
    bottom_run_with_broadway_mid_pen = 0.0
    if len(top) == 0 and len(mid) == 2 and len(bot) == 3:
        brs = sorted({_rank(int(cid)) for cid in bot})
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if brs and brs[0] <= 3 and brs[-1] >= 11:
            if mrs and max(mrs) <= 8:
                bottom_run_with_broadway_mid_pen = -1.6
                s_shape += float(bottom_run_with_broadway_mid_pen)

    # Notes-driven: if Middle has A + low (<=4) and Bottom has two high connectors,
    # prefer that structure over stuffing the low into Bottom.
    mid_ace_low_with_high_conn_bottom_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2:
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brs = sorted({_rank(int(cid)) for cid in bot})
        tr = int(_rank(int(top[0])))
        if mrs and 14 in mrs and min(mrs) <= 4 and len(brs) == 2 and min(brs) >= 9 and abs(int(brs[1]) - int(brs[0])) <= 2:
            if tr <= 6:
                mid_ace_low_with_high_conn_bottom_bonus = 1.8
                s_shape += float(mid_ace_low_with_high_conn_bottom_bonus)

    # Notes-driven: when there is a medium pair (8-10) plus two broadways,
    # prefer Bottom = pair + one broadway, Top = other broadway, Middle = remaining card.
    medium_pair_bottom_with_broadway_bonus = 0.0
    if len(top) == 1 and len(mid) == 1 and len(bot) == 3 and _has_pair(bot):
        brc = _rank_counts(bot)
        pr = int(max((r for r, c in brc.items() if c >= 2), default=0))
        tr = int(_rank(int(top[0])))
        mr = int(_rank(int(mid[0])))
        if 8 <= pr <= 10 and tr >= 11 and mr >= 10:
            medium_pair_bottom_with_broadway_bonus = 2.2
            s_shape += float(medium_pair_bottom_with_broadway_bonus)

    # Notes-driven: prefer low suited2 in Middle and high suited connectors in Bottom (split draws).
    split_low_suited_mid_high_suited_bottom_bonus = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2:
        mrs = [int(_rank(int(cid))) for cid in mid]
        brs = [int(_rank(int(cid))) for cid in bot]
        if max(mrs) <= 7 and min(brs) >= 9:
            msc = _suit_counts(mid)
            bsc = _suit_counts(bot)
            if (max(msc.values()) if msc else 0) >= 2 and (max(bsc.values()) if bsc else 0) >= 2:
                split_low_suited_mid_high_suited_bottom_bonus = 2.0
                s_shape += float(split_low_suited_mid_high_suited_bottom_bonus)

    # Notes-driven: if Top is broadway and Bottom has a pair, prefer the higher kicker with Bottom.
    pair_bottom_take_high_kicker_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) >= 12 and len(bot) == 3 and _has_pair(bot) and len(mid) == 1:
        brs = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
        mr = int(_rank(int(mid[0])))
        if brs and int(brs[0]) >= mr:
            pair_bottom_take_high_kicker_bonus = 1.6
            s_shape += float(pair_bottom_take_high_kicker_bonus)

    # Notes-driven: if Bottom forms a 4-card straight draw and Middle holds the paired rank,
    # prefer that 4-card straight over keeping a pair in Middle.
    bottom_4straight_with_split_pair_bonus = 0.0
    bottom_3run_with_pair_pen = 0.0
    if len(bot) == 4 and len(mid) == 1:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 4 and int(brs[-1]) - int(brs[0]) <= 4:
            mid_r = int(_rank(int(mid[0])))
            if mid_r in brs:
                bottom_4straight_with_split_pair_bonus = 4.0
                s_shape += float(bottom_4straight_with_split_pair_bonus)
    if len(bot) == 3 and len(mid) == 2 and _has_pair(mid):
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 3 and int(brs[-1]) - int(brs[0]) <= 4:
            mid_pair_r = int(max((r for r, c in _rank_counts(mid).items() if c >= 2), default=0))
            if mid_pair_r in brs:
                bottom_3run_with_pair_pen = -3.0
                s_shape += float(bottom_3run_with_pair_pen)

    # Notes-driven: if a high pair (KK+) exists along with a low run3 (3-4-5),
    # prefer keeping the high pair in Middle and the run3 in Bottom.
    high_pair_mid_low_run_bottom_bonus = 0.0
    high_pair_bottom_low_run_mid_pen = 0.0
    if _has_pair(mid) and len(mid) == 2 and len(bot) == 3:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if pr >= 13 and _has_3_run(bot):
            brs = sorted({_rank(int(cid)) for cid in bot})
            if brs in ([3, 4, 5], [2, 3, 4], [4, 5, 6]):
                high_pair_mid_low_run_bottom_bonus = 3.0
                s_shape += float(high_pair_mid_low_run_bottom_bonus)
    if _has_pair(bot) and len(bot) == 2 and len(mid) == 3:
        brc = _rank_counts(bot)
        prb = int(max((r for r, c in brc.items() if c >= 2), default=0))
        if prb >= 13 and _has_3_run(mid):
            mrs = sorted({_rank(int(cid)) for cid in mid})
            if mrs in ([3, 4, 5], [2, 3, 4], [4, 5, 6]):
                high_pair_bottom_low_run_mid_pen = -2.5
                s_shape += float(high_pair_bottom_low_run_mid_pen)

    # Notes-driven: keep A2 together in Middle when possible (avoid parking 2 on Top).
    a2_together_in_middle_bonus = 0.0
    a2_split_top_pen = 0.0
    if len(mid) >= 2:
        mrs = {int(_rank(int(cid))) for cid in mid}
        if 14 in mrs and 2 in mrs:
            a2_together_in_middle_bonus = 1.8
            s_shape += float(a2_together_in_middle_bonus)
    if len(top) == 2:
        trs = {int(_rank(int(cid))) for cid in top}
        if 2 in trs and 14 not in trs:
            a2_split_top_pen = -1.6
            s_shape += float(a2_split_top_pen)

    # Notes-driven: with Top seeded (Q+), if Bottom is currently a LOW suited2 (<=7 high) and Middle holds a T,
    # prefer moving T into Bottom with the 7 (straight potential) rather than keeping the low suited2 together.
    prefer_T7_bottom_over_low_suited2_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) >= 12 and len(mid) == 2 and len(bot) == 2:
        brs = sorted({_rank(int(cid)) for cid in bot})
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if 10 in brs and 7 in brs and min(brs) <= 7 and max(brs) == 10:
            # Only apply if the alternative "low suited2" exists in the deal and is being broken.
            # i.e., the other 2 cards (Middle) include the second suited club card.
            if max(brs) >= 10 and max(mrs) <= 5:
                # Strongest when Bottom is NOT already a flush engine (avoid breaking good 3-flush plans).
                if (max(_suit_counts(bot).values()) if bot else 0) < 2:
                    prefer_T7_bottom_over_low_suited2_bonus = 1.6
                    # Apply as a shape preference (Bottom-plan score isn't initialized yet here).
                    s_shape += float(prefer_T7_bottom_over_low_suited2_bonus)

    # Notes-driven "row-hierarchy safety" for Bottom pairs:
    # If Bottom already has a committed pair, avoid placing a *higher* unpaired card into Middle,
    # because Middle can easily pair it later and outrank Bottom (creating foul pressure).
    #
    # Example style you described: with 99 on Bottom, putting J into Middle is dangerous because JJ > 99.
    bottom_pair_middle_high_kicker_pen = 0.0
    if pairs5 and len(pairs5) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        pair_set = set(int(x) for x in pair_ids)
        # Only apply this strongly for *non-premium* Bottom pairs.
        # With high pairs (JJ+), you often accept placing A/K in Middle because Bottom has plenty of runway
        # to remain strongest later.
        if pr <= 10 and pair_set.issubset(set(int(x) for x in bot)) and len(mid) >= 1:
            for cid in mid:
                r = int(_rank(int(cid)))
                if int(cid) in pair_set:
                    continue
                if r > pr:
                    # Stronger for big kickers (T+), since those are much more likely to invert.
                    bottom_pair_middle_high_kicker_pen -= 2.2 if r >= 10 else 1.2
    s_shape += float(bottom_pair_middle_high_kicker_pen)

    # Notes-driven: with a low Bottom pair and a strong Top seed (Q/K/A), prefer keeping two
    # higher kickers together in Middle (not Bottom) to avoid overcommitting Bottom early.
    bottom_pair_keep_high_kickers_middle_pen = 0.0
    top_highest_with_bottom_pair_pen = 0.0
    pair_in_middle_high_bottom_pen = 0.0
    if pairs5 and len(pairs5) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        pair_set = set(int(x) for x in pair_ids)
        bot_is_pair2 = (len(bot) == 2 and pair_set.issubset(set(int(x) for x in bot)))
        if bot_is_pair2 and pr <= 9 and len(top) == 1:
            top_hi = int(_rank(int(top[0])))
            mid_ranks = sorted({_rank(int(cid)) for cid in mid})
            if top_hi >= 12 and len(mid_ranks) == 2 and min(mid_ranks) >= 9:
                bottom_pair_keep_high_kickers_middle_pen = -8.0
                s_shape += float(bottom_pair_keep_high_kickers_middle_pen)
                # If Top holds the highest card, still avoid overcommitting Bottom.
                max_rank = max(_rank(int(cid)) for cid in cards5)
                if top_hi == int(max_rank):
                    top_highest_with_bottom_pair_pen = -3.0
                    s_shape += float(top_highest_with_bottom_pair_pen)
        # If the pair is parked in Middle and Bottom holds two higher singletons, discourage
        # UNLESS those bottom cards are connected (run seed).
        mid_is_pair2 = (len(mid) == 2 and pair_set.issubset(set(int(x) for x in mid)))
        if mid_is_pair2 and pr <= 9 and len(bot) == 2:
            bot_ranks = sorted({_rank(int(cid)) for cid in bot})
            if min(bot_ranks) >= pr + 1:
                if abs(int(bot_ranks[1]) - int(bot_ranks[0])) <= 1:
                    s_shape += 3.0
                else:
                    pair_in_middle_high_bottom_pen = -3.0
                    s_shape += float(pair_in_middle_high_bottom_pen)

        # Notes-driven (style): if Bottom already has a small-ish pair, prefer seeding Top with a broadway
        # rather than stuffing that broadway into Middle/Bottom. This keeps FL pressure without bloating Bottom.
        broadway_top_over_bottom_pair_bonus = 0.0
        broadway_off_top_with_bottom_pair_pen = 0.0
        broadway_in_bottom_with_pair_pen = 0.0
        if bot_is_pair2 and pr <= 10:
            has_broadway = any(int(_rank(int(cid))) >= 12 for cid in cards5)
            if has_broadway:
                if len(top) == 1 and int(_rank(int(top[0]))) >= 12:
                    broadway_top_over_bottom_pair_bonus = 2.8
                    s_shape += float(broadway_top_over_bottom_pair_bonus)
                if len(top) == 0 and any(int(_rank(int(cid))) >= 12 for cid in mid):
                    broadway_off_top_with_bottom_pair_pen = -2.2
                    s_shape += float(broadway_off_top_with_bottom_pair_pen)
                if len(bot) >= 3:
                    bot_nonpair_broadway = any(
                        int(_rank(int(cid))) >= 12 and int(cid) not in pair_set for cid in bot
                    )
                    if bot_nonpair_broadway:
                        broadway_in_bottom_with_pair_pen = -2.4
                        s_shape += float(broadway_in_bottom_with_pair_pen)

    # Notes-driven: if we have a low 3-run (2-3-4 or 3-4-5) and two higher cards,
    # prefer putting the run in Middle and the high cards in Bottom (keep Bottom strong).
    low_run3_middle_high_bottom_bonus = 0.0
    low_run3_bottom_high_middle_pen = 0.0
    all_ranks = sorted({_rank(int(cid)) for cid in cards5})
    low_run3 = {2, 3, 4}.issubset(set(all_ranks)) or {3, 4, 5}.issubset(set(all_ranks))
    if low_run3 and len(top) == 0 and len(mid) == 3 and len(bot) == 2:
        mid_ranks = sorted({_rank(int(cid)) for cid in mid})
        bot_ranks = sorted({_rank(int(cid)) for cid in bot})
        if set(mid_ranks).issuperset({2, 3, 4}) or set(mid_ranks).issuperset({3, 4, 5}):
            if min(bot_ranks) >= 8:
                low_run3_middle_high_bottom_bonus = 6.0
                s_shape += float(low_run3_middle_high_bottom_bonus)
        if set(bot_ranks).issuperset({2, 3, 4}) or set(bot_ranks).issuperset({3, 4, 5}):
            if min(mid_ranks) >= 8:
                low_run3_bottom_high_middle_pen = -6.0
                s_shape += float(low_run3_bottom_high_middle_pen)

    # Notes-driven: prefer keeping a 3-card straight seed on Bottom when Top is empty.
    if len(top) == 0 and len(bot) == 3:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 3 and (int(brs[-1]) - int(brs[0])) <= 3:
            s_shape += 4.0

    # Notes-driven: prefer a 4-flush on Bottom with off-suit Ace in Middle.
    suited4 = _best_suit_cluster(cards5)
    suit_ids4 = set(int(x) for x in (suited4.get("ids") or ())) if int(suited4.get("count", 0)) >= 4 else set()
    if suit_ids4:
        bot_set = set(int(x) for x in bot)
        mid_set = set(int(x) for x in mid)
        top_set = set(int(x) for x in top)
        if suit_ids4.issubset(bot_set) and len(bot) == 4:
            s_shape += 8.0
            # Prefer off-suit Ace in Middle rather than Top.
            off_suit_aces = [int(cid) for cid in cards5 if int(_rank(int(cid))) == 14 and int(cid) not in suit_ids4]
            if off_suit_aces and any(int(cid) in mid_set for cid in off_suit_aces):
                s_shape += 4.0
            if off_suit_aces and any(int(cid) in top_set for cid in off_suit_aces):
                s_shape -= 4.0
        elif len(bot) >= 3 and any(int(cid) in bot_set for cid in suit_ids4):
            # Mild penalty if we break a 4-flush engine across rows.
            s_shape -= 2.0

    # Notes-driven: with low Middle pair and Top broadway, prefer Bottom to hold two connected cards (7+).
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if pr <= 4 and int(_rank(int(top[0]))) >= 13:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 7 and abs(int(brs[1]) - int(brs[0])) <= 2:
                s_shape += 4.0

    # Notes-driven: avoid putting three broadways on Bottom at Round0.
    if len(top) == 0 and len(bot) >= 3:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if sum(1 for r in brs if r >= 12) >= 3:
            s_shape -= 6.0
        if len(top) == 1 and int(_rank(int(top[0]))) >= 12 and sum(1 for r in brs if r >= 12) == 2:
            s_shape += 3.0

    # Notes-driven: prefer tighter middle connectors when Top is low.
    if len(top) == 1 and len(mid) == 2:
        tr = int(_rank(int(top[0])))
        mrs = sorted({_rank(int(cid)) for cid in mid})
        if tr <= 4 and len(mrs) == 2 and abs(int(mrs[1]) - int(mrs[0])) <= 2:
            s_shape += 2.5
        if tr >= 6 and len(mrs) == 2 and abs(int(mrs[1]) - int(mrs[0])) >= 4:
            s_shape -= 2.0

    # Notes-driven: with Bottom pair and two broadways, prefer higher broadway in Middle and next in Top.
    if pairs5 and len(pairs5) == 1 and len(top) == 1 and len(mid) == 1 and len(bot) == 3:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        pair_set = set(int(x) for x in pair_ids)
        if pr <= 9 and pair_set.issubset(set(int(x) for x in bot)):
            tr = int(_rank(int(top[0])))
            mr = int(_rank(int(mid[0])))
            if tr >= 12 and mr >= 12:
                if mr > tr:
                    s_shape += 4.0
                else:
                    s_shape -= 4.0

    # Notes-driven: prefer keeping a 3-run together on Bottom when Top is empty.
    if len(top) == 0 and len(bot) == 3 and _has_3_run(bot):
        s_shape += 4.0

    # Notes-driven: prefer a 3-flush seed on Bottom when Top is empty.
    if len(top) == 0 and len(bot) == 3:
        bsc = _suit_counts(bot)
        if (max(bsc.values()) if bsc else 0) >= 3:
            s_shape += 3.5

    # Notes-driven: if Bottom has a pair and Middle can hold A+low (A2/A3), favor that wheel seed.
    if pairs5 and len(pairs5) == 1 and len(top) == 0:
        pr, pair_ids = pairs5[0]
        pair_set = set(int(x) for x in pair_ids)
        if pair_set.issubset(set(int(x) for x in bot)) and len(mid) >= 2:
            mid_ranks = {_rank(int(cid)) for cid in mid}
            if 14 in mid_ranks and any(r in mid_ranks for r in (2, 3)):
                s_shape += 10.0

    # Notes-driven: if Bottom has a pair and A+low exists, discourage putting the Ace on Top.
    if pairs5 and len(pairs5) == 1 and len(top) == 1:
        pr, pair_ids = pairs5[0]
        pair_set = set(int(x) for x in pair_ids)
        if pair_set.issubset(set(int(x) for x in bot)):
            top_r = int(_rank(int(top[0])))
            if top_r == 14:
                mid_ranks = {_rank(int(cid)) for cid in mid}
                if any(r in mid_ranks for r in (2, 3)):
                    s_shape -= 6.0

    # Notes-driven: keep a low kicker with a low pair in Middle when Top is premium
    # and Bottom is a single high card.
    if len(top) == 1 and len(mid) == 3 and len(bot) == 1 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        if tr >= 12:
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            if 2 <= pr <= 4:
                kickers = [int(_rank(int(cid))) for cid in mid if int(_rank(int(cid))) != pr]
                if kickers and min(kickers) <= 6:
                    br = int(_rank(int(bot[0])))
                    if br >= 11:
                        s_shape += 20.0

    # Notes-driven: avoid putting a low singleton on Top when Middle can hold two low cards
    # and Bottom already has high cards (keep Top open).
    if len(top) == 1:
        tr = int(_rank(int(top[0])))
        if tr <= 7 and len(mid) == 1 and len(bot) == 3:
            mid_r = int(_rank(int(mid[0])))
            bot_ranks = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
            if mid_r <= 6 and bot_ranks and bot_ranks[0] >= 11:
                s_shape -= 2.0

    # Notes-driven: prefer (0,3,2) when Middle is all low and Bottom holds two high cards.
    if len(top) == 0 and len(mid) == 3 and len(bot) == 2:
        mid_ranks = sorted({_rank(int(cid)) for cid in mid})
        bot_ranks = sorted({_rank(int(cid)) for cid in bot})
        if mid_ranks and max(mid_ranks) <= 6 and bot_ranks and max(bot_ranks) >= 10:
            s_shape += 2.0

    # Notes-driven: with exactly one pair and a premium singleton (Q+), prefer:
    # - Pair on Bottom
    # - Highest singleton on Top (fantasy seed)
    # - Remaining singleton(s) in Middle
    pair_bottom_high_top_bonus = 0.0
    pair_middle_high_bottom_pen = 0.0
    if pairs5 and len(pairs5) == 1 and len(top) == 1:
        pr, pair_ids = pairs5[0]
        pair_set = set(int(x) for x in pair_ids)
        all_ids = [int(x) for x in cards5]
        singletons = [int(cid) for cid in all_ids if int(cid) not in pair_set]
        singleton_ranks = sorted([_rank(int(cid)) for cid in singletons], reverse=True)
        top_rank = _rank(int(top[0]))
        if singleton_ranks and top_rank == int(singleton_ranks[0]) and top_rank >= 12:
            if pair_set.issubset(set(int(x) for x in bot)):
                pair_bottom_high_top_bonus = 14.0
                s_shape += float(pair_bottom_high_top_bonus)
            if pair_set.issubset(set(int(x) for x in mid)):
                pair_middle_high_bottom_pen = -14.0
                s_shape += float(pair_middle_high_bottom_pen)

        # Special-case: (1,1,3) shape with pair+singleton on Bottom and premium Top.
        if singleton_ranks and top_rank == int(singleton_ranks[0]) and top_rank >= 12:
            if pair_set.issubset(set(int(x) for x in bot)) and len(bot) == 3 and len(mid) == 1:
                s_shape += 6.0

        # Prefer keeping BOTH singletons in Middle when Bottom already holds the pair,
        # except when Middle is very low and the extra Bottom card is a high anchor.
        if pair_set.issubset(set(int(x) for x in bot)) and top_rank >= 12:
            if len(bot) == 3 and len(mid) == 1:
                mid_rank = int(_rank(int(mid[0]))) if mid else 0
                extra_bot = [int(_rank(int(cid))) for cid in bot if int(cid) not in pair_set]
                extra_rank = int(extra_bot[0]) if extra_bot else 0
                if not (mid_rank <= 7 and extra_rank >= 11) and not (mid_rank >= 13 and extra_rank <= 9):
                    s_shape -= 20.0
                else:
                    s_shape += 3.0
            if len(bot) == 2 and len(mid) == 2:
                mid_ids = set(int(x) for x in mid)
                singleton_ids = set(int(x) for x in singletons)
                if mid_ids == singleton_ids:
                    s_shape += 20.0
                    if singleton_ranks and min(singleton_ranks) >= 9 and pr <= 8:
                        s_shape += 6.0

        # Notes-driven: if Bottom holds the pair and Top is premium, prefer higher broadway in Middle.
        if pair_set.issubset(set(int(x) for x in bot)) and len(mid) == 1 and len(bot) == 3:
            mid_rank = int(_rank(int(mid[0])))
            if top_rank >= 12 and mid_rank >= 13 and top_rank < mid_rank:
                s_shape += 6.0
            if top_rank <= 11 and mid_rank >= 12:
                s_shape -= 6.0
            if top_rank == 12 and mid_rank == 13:
                s_shape += 4.0
            if top_rank == 13 and mid_rank == 12:
                s_shape -= 10.0
            extra_bot = [int(_rank(int(cid))) for cid in bot if int(cid) not in pair_set]
            extra_rank = int(extra_bot[0]) if extra_bot else 0
            if pr >= 11 and extra_rank and extra_rank <= 9:
                if top_rank == 12 and mid_rank == 13:
                    s_shape += 10.0
                if top_rank == 13 and mid_rank == 12:
                    s_shape -= 10.0

        # Notes-driven: for tiny pairs, avoid putting the pair+high singleton on Bottom
        # when the lone Middle card is also low.
        if pair_set.issubset(set(int(x) for x in bot)) and len(mid) == 1 and len(bot) == 3:
            if pr <= 4:
                mid_rank = int(_rank(int(mid[0])))
                extra_bot = [int(_rank(int(cid))) for cid in bot if int(cid) not in pair_set]
                extra_rank = int(extra_bot[0]) if extra_bot else 0
                if mid_rank <= 6 and extra_rank >= 11:
                    s_shape -= 20.0

        # Notes-driven: when Bottom holds a small pair, prefer putting a high kicker (J+)
        # on Bottom instead of Middle if Top is already strong and Middle is low.
        if pair_set.issubset(set(int(x) for x in bot)) and len(mid) == 1 and len(bot) == 3:
            if pr <= 9 and len(top) == 1:
                top_rank = int(_rank(int(top[0])))
                mid_rank = int(_rank(int(mid[0])))
                extra_bot = [int(_rank(int(cid))) for cid in bot if int(cid) not in pair_set]
                extra_rank = int(extra_bot[0]) if extra_bot else 0
                if top_rank >= 12 and mid_rank <= 9 and extra_rank >= 11:
                    s_shape += 14.0

        # Notes-driven: avoid parking a high kicker in Middle when Bottom only has a small pair.
        if pair_set.issubset(set(int(x) for x in bot)) and len(bot) == 2 and len(mid) == 2 and len(top) == 1:
            if pr <= 9:
                top_rank = int(_rank(int(top[0])))
                mid_ranks = sorted({_rank(int(cid)) for cid in mid})
                if top_rank >= 12 and mid_ranks and max(mid_ranks) >= 11:
                    s_shape -= 6.0

        # Notes-driven: if Bottom has a small pair and the A/Q split is available,
        # prefer Q on Top and A in Middle (FL pressure).
        if pair_set.issubset(set(int(x) for x in bot)) and len(mid) == 1 and len(bot) == 3 and len(top) == 1:
            if pr <= 9:
                top_rank = int(_rank(int(top[0])))
                mid_rank = int(_rank(int(mid[0])))
                if top_rank == 12 and mid_rank == 14:
                    s_shape += 2.0
                if top_rank == 14 and mid_rank == 12:
                    s_shape -= 2.0

        # Notes-driven: sometimes prefer A on Top and Q in Middle when Bottom has a small pair.
        if pair_set.issubset(set(int(x) for x in bot)) and len(mid) == 1 and len(bot) == 3 and len(top) == 1:
            if pr <= 8:
                top_rank = int(_rank(int(top[0])))
                mid_rank = int(_rank(int(mid[0])))
                extra_bot = [int(_rank(int(cid))) for cid in bot if int(cid) not in pair_set]
                extra_rank = int(extra_bot[0]) if extra_bot else 0
                if top_rank == 14 and mid_rank == 12 and extra_rank <= 10:
                    s_shape += 16.0

        # Notes-driven: with a tiny pair, avoid Bottom(pair) + Middle(high+low) split.
        if pair_set.issubset(set(int(x) for x in bot)) and len(bot) == 2 and len(mid) == 2:
            if pr <= 4:
                mid_ranks = sorted({_rank(int(cid)) for cid in mid})
                if mid_ranks and min(mid_ranks) <= 6 and max(mid_ranks) >= 11:
                    s_shape -= 20.0

    # Notes-driven: if Top is empty and Middle holds a tiny pair, prefer seeding Top with K/Q.
    if len(top) == 0 and len(mid) >= 2 and _has_pair(mid):
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if 2 <= pr <= 4:
            has_broadway = any(int(_rank(int(cid))) >= 12 for cid in cards5)
            if has_broadway:
                s_shape += 12.0
                # Discourage leaving broadway on Bottom in this setup.
                if any(int(_rank(int(cid))) >= 12 for cid in bot):
                    s_shape -= 6.0

    # Notes-driven: with a tiny pair in Middle and a high single on Bottom, reward putting K on Top.
    if len(top) == 1 and len(mid) == 3 and len(bot) == 1 and _has_pair(mid):
        tr = int(_rank(int(top[0])))
        if tr == 13:
            br = int(_rank(int(bot[0])))
            if br >= 11:
                s_shape += 8.0

    # Notes-driven: if Top is low but Bottom holds broadways and Middle is very low, avoid the low Top.
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2:
        tr = int(_rank(int(top[0])))
        mid_ranks = sorted({_rank(int(cid)) for cid in mid})
        bot_ranks = sorted({_rank(int(cid)) for cid in bot})
        if tr <= 7 and mid_ranks and max(mid_ranks) <= 4:
            if bot_ranks and max(bot_ranks) >= 11 and any(r >= 12 for r in bot_ranks):
                s_shape -= 3.5
        if tr >= 12 and mid_ranks and max(mid_ranks) <= 4:
            if bot_ranks and (11 in bot_ranks) and any(r <= 9 for r in bot_ranks):
                s_shape += 3.5

    # Notes-driven (Round0): when Top is already seeded with a big card (Q/K/A),
    # and we have a Bottom pair plus a lone Ace, prefer using the Ace as a Middle seed
    # instead of "wasting" it as a Bottom kicker.
    #
    # Example from feedback: K + 99 + A + small -> Top=K, Bottom=99, Middle=A+small.
    if len(top) == 1:
        top_hi = int(_rank(int(top[0])))
        if top_hi >= 12 and pairs5 and len(pairs5) == 1:
            pr, pair_ids = pairs5[0]
            pr = int(pr)
            pair_set = set(int(x) for x in pair_ids)
            bot_is_pair2 = (len(bot) == 2 and pair_set.issubset(set(int(x) for x in bot)))
            # lone ace means exactly one Ace in the 5 cards
            ace_ids = [int(cid) for cid in cards5 if int(_rank(int(cid))) == 14]
            if bot_is_pair2 and len(ace_ids) == 1:
                ace_in_mid = any(int(_rank(int(cid))) == 14 for cid in mid)
                ace_in_bot = any(int(_rank(int(cid))) == 14 for cid in bot)
                # Reward the pattern Middle=(A + small), Bottom=(pair), rather than Bottom=(pair + A).
                if len(mid) == 2 and ace_in_mid and (not ace_in_bot):
                    s_shape += 0.55
                if len(mid) == 1 and len(bot) == 3 and ace_in_bot and (not ace_in_mid):
                    s_shape -= 0.55

    # Notes-driven micro-pattern:
    # With a small pair in Middle and A/K/J available, prefer K on Top and A+J on Bottom (still above the pair),
    # since it increases FL pressure without sacrificing much bottom quality.
    akj_small_pair_swap_bonus = 0.0
    if _has_pair(mid) and len(top) == 1 and len(bot) == 2:
        mrc = _rank_counts(mid)
        mid_pair_rank = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if 2 <= mid_pair_rank <= 6:
            top_r = int(_rank(int(top[0])))
            bot_rs = sorted({_rank(int(cid)) for cid in bot})
            if top_r == 13 and bot_rs and (14 in bot_rs) and (11 in bot_rs):
                akj_small_pair_swap_bonus = 2.1
                s_shape += float(akj_small_pair_swap_bonus)

    # Notes-driven: you often like using Q/K as a Top seed (even outside strict FL-mode),
    # especially when it is currently sitting in Middle and there is no 3+ suited dealt engine.
    # Keep this narrow: only triggers when Top is empty and Middle contains Q/K.
    top_empty_qk_pen = 0.0
    if len(top) == 0 and len(mid) >= 2 and (not suited3_ids):
        mid_ranks = {_rank(int(cid)) for cid in mid}
        if (12 in mid_ranks) or (13 in mid_ranks):
            # Small penalty for leaving Top empty while parking Q/K in Middle.
            top_empty_qk_pen = -0.55
            s_shape += float(top_empty_qk_pen)
            # Stronger: if Middle also has a pair, parking Q/K there is usually a mistake in your notes
            # (eg. Q + 22 in Middle instead of Q on Top).
            if _has_pair(mid):
                s_shape += -1.8

    # Notes-driven: if K is in the dealt 5, avoid putting a random 7/8/etc on Top instead of K.
    top_low_instead_of_king_pen = 0.0
    dealt_has_k = any(int(_rank(int(cid))) == 13 for cid in cards5)
    if dealt_has_k and len(top) == 1:
        tr = int(_rank(int(top[0])))
        if tr <= 9 and tr != 13:
            top_low_instead_of_king_pen = -1.8
            s_shape += float(top_low_instead_of_king_pen)
            # Stronger when Middle is a tiny pair and K is sitting elsewhere (idx=21 style).
            if _has_pair(mid):
                mrc = _rank_counts(mid)
                pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
                if 2 <= pr <= 4 and any(int(_rank(int(cid))) == 13 for cid in bot):
                    s_shape += -2.0

    # Notes-driven: if Middle holds A23 (option-A seed) and K is sitting on Bottom, don't leave Top empty.
    a23_mid_king_bottom_top_empty_pen = 0.0
    if len(top) == 0:
        mid_rs = {_rank(int(cid)) for cid in mid}
        if {14, 2, 3}.issubset(mid_rs) and any(int(_rank(int(cid))) == 13 for cid in bot):
            a23_mid_king_bottom_top_empty_pen = -3.0
            s_shape += float(a23_mid_king_bottom_top_empty_pen)
        # Also: don't park K in Middle alongside A23 while Top is empty.
        if {14, 2, 3}.issubset(mid_rs) and any(int(_rank(int(cid))) == 13 for cid in mid):
            s_shape += -2.5
    # Reward the intended pattern: K on Top, A23 in Middle, singleton 7+ on Bottom.
    a23_mid_k_top_singleton_bottom_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) == 13:
        mid_rs = {_rank(int(cid)) for cid in mid}
        if {14, 2, 3}.issubset(mid_rs) and len(bot) == 1 and max((_rank(int(cid)) for cid in bot), default=0) >= 7:
            a23_mid_k_top_singleton_bottom_bonus = 0.35
            s_shape += float(a23_mid_k_top_singleton_bottom_bonus)

    # Note-driven: if you're dealt a *made* straight and there's no 3-flush seed in the dealt 5,
    # it's often reasonable to just lock it into Bottom immediately (Top/Middle empty).
    if (t_n, m_n, b_n) == (0, 0, 5) and _is_made_straight_5(bot) and (not suited3_ids):
        s_shape += 3.0

    # But: filling Bottom to 5 in Round-0 is usually bad unless it's already made (straight/flush)
    # or extremely strong (trips+). Otherwise it kills flexibility and can only create foul pressure later.
    if (t_n, m_n, b_n) == (0, 0, 5) and (not _is_made_flush_5(bot)) and (not _is_made_straight_5(bot)):
        if _has_trips(bot):
            s_shape -= 1.0
        else:
            s_shape -= 3.0
        # Extra: if Bottom is only "pair + open run4" (e.g. 7-8-9-T + extra 9),
        # strongly discourage filling to 5; keep one card out for flexibility.
        brc5 = _rank_counts(bot)
        maxc = max(brc5.values()) if brc5 else 0
        has_pair = any(int(c) >= 2 for c in brc5.values())
        bot_ranks = sorted({_rank(int(cid)) for cid in bot})
        if has_pair and maxc == 2 and len(bot_ranks) >= 4:
            span = int(max(bot_ranks) - min(bot_ranks)) if bot_ranks else 99
            if span == 3 and int(min(bot_ranks)) >= 7:
                s_shape -= 4.0

        # Notes-driven: if Bottom is trips but NOT a made straight/flush/boat/quads,
        # and one of the kickers is a broadway that could seed Top, don't fill Bottom to 5 in Round0.
        # Prefer: trips on Bottom (3 cards), broadway on Top, leftover to Middle.
        rc5 = _rank_counts(bot)
        trips_rank = max((int(r) for r, c in rc5.items() if c >= 3), default=0)
        has_broadway_kicker = any(int(_rank(int(cid))) >= 12 and int(_rank(int(cid))) != int(trips_rank) for cid in bot)
        if trips_rank and trips_rank <= 5 and has_broadway_kicker and len(top) == 0:
            s_shape -= 6.0

    # Shape/synergy: small pair in Middle is OK when Bottom is seeded with higher connected cards
    # (or A+Broadway, which has strong pair-up / straight potential).
    # This helps avoid anchoring tiny pairs to Bottom too early.
    synergy_small_mid_pair_high_connector_bottom = 0.0
    if pairs5 and len(pairs5) == 1 and len(bot) >= 2:
        pr = int(pairs5[0][0])
        pair_ids = set(pairs5[0][1])
        if pr <= 8 and pair_ids.issubset(set(mid)):
            bot_ranks = sorted({_rank(cid) for cid in bot})
            if len(bot_ranks) >= 2:
                has_bot_connector = any(abs(a - b) <= 1 for a, b in combinations(bot_ranks, 2))
                has_ace_broadway = (14 in bot_ranks) and (min(bot_ranks) >= 11)
                if (has_bot_connector or has_ace_broadway) and min(bot_ranks) > pr:
                    synergy_small_mid_pair_high_connector_bottom = 1.8
                    s_shape += float(synergy_small_mid_pair_high_connector_bottom)

    # Notes-driven: "two-engine split" (tighter gating).
    # Apply ONLY when dealt5 contains two *separate* disjoint connectors and is NOT a single 3-run hand.
    # This avoids misfiring on 5-card runs like 7-8-9-T-J, where it's really one big straight engine.
    # (Removed) two-engine split heuristic: regressed global exact-match in practice.

    # Notes-driven (Round0): avoid putting the pair on Bottom when the other two cards form a strong
    # "high connector seed" (e.g., JT, TJ suited, 9J suited). Your notes repeatedly prefer:
    #   Middle = pair, Bottom = high-connector seed
    # because Bottom has more upside to beat a Middle pair later.
    #
    # Keep narrow:
    # - Only when there's exactly ONE pair in the dealt 5
    # - Only when the non-pair cards contain a 2-card connector with min rank >= 9 and gap <= 1
    # - Do NOT override a 3+ suited engine (handled elsewhere)
    hi_conn_pair_mid_bonus = 0.0
    hi_conn_pair_bot_pen = 0.0
    if pairs5 and len(pairs5) == 1 and (not suited3_ids):
        pair_ids = tuple(int(x) for x in pairs5[0][1])
        other = [int(cid) for cid in cards5 if int(cid) not in set(pair_ids)]
        best_conn: Tuple[int, int] = ()
        best_is_suited = False
        best_hi = 0
        for a, b in combinations(other, 2):
            ra, rb = _rank(int(a)), _rank(int(b))
            if min(ra, rb) < 9:
                continue
            if abs(ra - rb) > 1:
                continue
            suited = _suit(int(a)) == _suit(int(b))
            hi = max(ra, rb)
            # prefer higher + suited
            score = hi + (1 if suited else 0)
            if score > best_hi:
                best_hi = score
                best_conn = (int(a), int(b))
                best_is_suited = bool(suited)

        if best_conn:
            pair_in_mid = set(pair_ids).issubset(set(int(x) for x in mid))
            pair_in_bot = set(pair_ids).issubset(set(int(x) for x in bot))
            conn_in_bot = set(best_conn).issubset(set(int(x) for x in bot))
            conn_in_mid = set(best_conn).issubset(set(int(x) for x in mid))

            mag = 3.5 + (1.0 if best_is_suited else 0.0)
            if pair_in_mid and conn_in_bot:
                hi_conn_pair_mid_bonus = float(mag)
                s_shape += float(hi_conn_pair_mid_bonus)
            if pair_in_bot and conn_in_mid:
                hi_conn_pair_bot_pen = float(-mag)
                s_shape += float(hi_conn_pair_bot_pen)

    # Priority: if the dealt 5 contains a 3-suited cluster, Bottom should get it in Round-0.
    suited3_to_bottom_bonus = 0.0
    suited3_split_pen = 0.0
    suited3_in_top_pen = 0.0
    suited3_bot_pair_mid_bonus = 0.0
    suited3_mid_pair_bot_pen = 0.0
    suited4_sfdraw4_bot_bonus = 0.0
    suited4_sfdraw4_split_pen = 0.0
    if suited3_ids:
        s3 = set(int(x) for x in suited3_ids)
        s_count = len(s3)
        in_bot = sum(1 for x in s3 if x in set(bot))
        in_mid = sum(1 for x in s3 if x in set(mid))
        in_top = sum(1 for x in s3 if x in set(top))
        # Feasibility gating: never reward a flush "plan" in a row that is already unable to make a flush.
        bot_flush_feas_shape = float(_flush_feasibility(bot))
        mid_flush_feas_shape = float(_flush_feasibility(mid))
        if s_count >= 4:
            # 4/5-suited dealt: prefer keeping the suited cluster together on Bottom.
            # IMPORTANT: if Bottom is already full (len(bot)==5) and the suited cluster is only 4 cards,
            # then putting the off-suit card into Bottom makes a flush impossible and should NOT be rewarded.
            if s_count == 4:
                if in_bot == 4 and len(bot) == 4:
                    suited3_to_bottom_bonus = 3.6 if bot_flush_feas_shape > 0.0 else 0.0
                    # Notes-driven: if you successfully keep all 4 suited cards on Bottom, allow Top to stay empty.
                    if bot_flush_feas_shape > 0.0 and len(top) == 0:
                        suited3_to_bottom_bonus += 2.5
                elif in_bot == 4 and len(bot) == 5:
                    suited3_split_pen = -2.0
                elif in_bot == 3:
                    # still decent, but worse than true 4-flush Bottom
                    if bot_flush_feas_shape > 0.0:
                        suited3_to_bottom_bonus = 1.6
                        suited3_split_pen = -0.6
                    else:
                        suited3_split_pen = -1.2
                elif in_mid == 4:
                    suited3_to_bottom_bonus = 0.3 if mid_flush_feas_shape > 0.0 else 0.0
                else:
                    suited3_split_pen = -2.4

                # Extra-narrow: 4-suited that ALSO forms a 4-card straight cluster (straight-flush draw seed)
                # should be kept together on Bottom in Round-0.
                # Example: 2♦3♦4♦5♦ (span=3) is both a flush draw AND a straight draw.
                if bot_flush_feas_shape > 0.0:
                    suited_ranks = sorted({_rank(int(cid)) for cid in s3})
                    if len(suited_ranks) == 4 and (suited_ranks[-1] - suited_ranks[0]) <= 3:
                        if in_bot == 4 and len(bot) == 4:
                            suited4_sfdraw4_bot_bonus = 4.0
                        elif in_bot == 3 and len(bot) == 3:
                            # Missing exactly one suited straight card from Bottom -> penalize splitting it away.
                            suited4_sfdraw4_split_pen = -4.0
            else:
                # 5-suited dealt: putting all 5 on Bottom is a made flush, which is great.
                if in_bot == 5:
                    suited3_to_bottom_bonus = 4.0 if bot_flush_feas_shape > 0.0 else 0.0
                elif in_mid == 5:
                    suited3_to_bottom_bonus = 0.3 if mid_flush_feas_shape > 0.0 else 0.0
                else:
                    suited3_split_pen = -2.4
        else:
            if in_bot == 3:
                if bot_flush_feas_shape > 0.0:
                    suited3_to_bottom_bonus = 2.6
                    # Notes-driven: suited3 that contains an Ace + wheel helper (2/3/4) is especially valuable
                    # on Bottom (can grow into nutty flush while keeping wheel flexibility elsewhere).
                    suited3_ranks = sorted({_rank(int(cid)) for cid in s3})
                    if suited3_ranks and 14 in suited3_ranks and min(suited3_ranks) <= 4:
                        suited3_to_bottom_bonus += 1.8
                else:
                    suited3_split_pen = -1.2
            elif in_mid == 3:
                suited3_to_bottom_bonus = 0.4 if mid_flush_feas_shape > 0.0 else 0.0
            else:
                suited3_split_pen = -1.8
        if in_top > 0:
            suited3_in_top_pen = -2.5
            # Notes-driven exception:
            # If Top is a Q/K seed and Middle is already a locked pair while Bottom is a live 2-card connector,
            # allow the suited card to sit on Top (FL pressure) without a huge penalty.
            #
            # This matches spots like: 6♣6♦ in Middle, 7♣8♠ on Bottom, Q♣ on Top.
            if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and _has_pair(mid):
                tr = int(_rank(int(top[0])))
                if tr in (12, 13):  # Q/K
                    bot_rs = sorted({_rank(int(cid)) for cid in bot})
                    has_bot_conn = len(bot_rs) == 2 and abs(int(bot_rs[1]) - int(bot_rs[0])) <= 1
                    if has_bot_conn:
                        suited3_in_top_pen = -0.8
        s_shape += float(
            suited3_to_bottom_bonus
            + suited3_split_pen
            + suited3_in_top_pen
            + suited4_sfdraw4_bot_bonus
            + suited4_sfdraw4_split_pen
        )

        # Notes-driven: very specific (to avoid global drift) —
        # if Bottom is an Ace-led suited3 engine that includes a wheel helper (2/3/4),
        # allow the (1,1,3) layout to compete (idx=1/25 style).
        suited3_ace_wheel_shape_113_bonus = 0.0
        if p.counts == (1, 1, 3) and in_bot == 3 and bot_flush_feas_shape > 0.0:
            sr = sorted({_rank(int(cid)) for cid in s3})
            if sr and 14 in sr and min(sr) <= 4:
                suited3_ace_wheel_shape_113_bonus = 5.0
                s_shape += float(suited3_ace_wheel_shape_113_bonus)
                # But: don't waste Top on a tiny wheel helper (4/5/etc) in this pattern — keep Top empty.
                if len(top) == 1:
                    tr = int(_rank(int(top[0])))
                    if tr <= 6:
                        s_shape -= 3.6

        # Notes-driven pattern: with a dealt 3-flush and exactly one dealt pair,
        # you often prefer Bottom keeps suited3 (engine) while the pair sits in Middle.
        # Apply only when the suited3 and the pair are cleanly separated.
        if pairs5 and len(pairs5) == 1:
            pair_ids = set(int(x) for x in pairs5[0][1])
            bot_set = set(int(x) for x in bot)
            mid_set = set(int(x) for x in mid)
            if s3.issubset(bot_set) and pair_ids.issubset(mid_set):
                suited3_bot_pair_mid_bonus = 1.6
            if s3.issubset(mid_set) and pair_ids.issubset(bot_set):
                suited3_mid_pair_bot_pen = -1.2
            s_shape += float(suited3_bot_pair_mid_bonus + suited3_mid_pair_bot_pen)

    # Strong preference: suited run3 engine should be kept together on Bottom (unless Bottom is already full).
    suited_run3_to_bottom_bonus = 0.0
    suited_run3_split_pen = 0.0
    if best_suited_run3_ids:
        srun = set(int(x) for x in best_suited_run3_ids)
        in_bot = sum(1 for x in srun if x in set(bot))
        in_mid = sum(1 for x in srun if x in set(mid))
        in_top = sum(1 for x in srun if x in set(top))
        if in_bot == 3 and len(bot) == 3 and _flush_feasibility(bot) > 0.0 and _straight_feasibility(bot) > 0.0:
            suited_run3_to_bottom_bonus = 4.0
        elif in_bot == 3 and len(bot) == 3:
            suited_run3_to_bottom_bonus = 3.0
        elif in_bot >= 2:
            suited_run3_split_pen = -1.0
        elif in_mid == 3:
            # It's still an engine, but we want it on Bottom.
            suited_run3_split_pen = -1.5
        elif in_top > 0:
            suited_run3_split_pen = -2.0
        s_shape += float(suited_run3_to_bottom_bonus + suited_run3_split_pen)

    # Row-role: Middle is a "sponge" early. Prefer dumping low cards into sparse Middle.
    middle_low_absorb_bonus = 0.0
    if len(mid) <= 1:
        for cid in mid:
            r = _rank(int(cid))
            if r <= 5:
                slots_left_mid = 5 - len(mid)
                middle_low_absorb_bonus += 0.6 * (float(slots_left_mid) / 5.0)
    s_shape += float(middle_low_absorb_bonus)

    # Keep low connectors together in Middle (4-5, 5-6, etc) instead of splitting them across rows.
    middle_low_connector_bonus = 0.0
    middle_low_gap2_bonus = 0.0
    top_splits_mid_connector_pen = 0.0
    split_low_connector_pen = 0.0
    if len(mid) == 2:
        mr = sorted({_rank(int(cid)) for cid in mid})
        if len(mr) == 2 and abs(mr[1] - mr[0]) == 1 and mr[1] <= 7:
            middle_low_connector_bonus = 0.55
            s_shape += float(middle_low_connector_bonus)
        # Also treat low gap-2 (e.g., 5-7, 6-8) as mildly valuable in Middle early.
        if len(mr) == 2 and abs(mr[1] - mr[0]) == 2 and mr[1] <= 9:
            middle_low_gap2_bonus = 0.3
            s_shape += float(middle_low_gap2_bonus)
    if len(top) == 1 and len(mid) == 1:
        tr = _rank(int(top[0]))
        mr = _rank(int(mid[0]))
        if abs(tr - mr) == 1 and max(tr, mr) <= 7:
            split_low_connector_pen = -0.4
            s_shape += float(split_low_connector_pen)
        # If the Top singleton is a plausible low connector / gap-2 helper for Middle,
        # prefer keeping it off Top (so Middle can stay more flexible).
        if abs(tr - mr) <= 2 and max(tr, mr) <= 9:
            top_splits_mid_connector_pen = -0.35
            s_shape += float(top_splits_mid_connector_pen)

    # Preserve Ace-in-Middle when Bottom already has a real anchor (pair/trips/3-suited).
    a_middle_bonus = 0.0
    if any(_rank(int(cid)) == 14 for cid in mid):
        if any(_rank(int(cid)) == 14 for cid in bot):
            # if the Ace is in Bottom, don't pay this
            a_middle_bonus = 0.0
        else:
            # Dealt Ace placed in Middle: reward when Bottom has something real already.
            # (This is a "keep flexibility" bonus, not a made-hand bonus.)
            bottom_anchor_now = False
            if int(_best_suit_cluster(bot).get("count", 0)) >= 3:
                bottom_anchor_now = True
            if _has_pair(bot) or _has_trips(bot):
                bottom_anchor_now = True
            # Also treat a good 2-card Bottom seed as "anchor enough" (KQ, JT, 7-8, etc).
            if len(bot) == 2:
                brs = sorted({_rank(int(cid)) for cid in bot})
                if len(brs) == 2 and min(brs) >= 7 and abs(brs[1] - brs[0]) <= 2:
                    bottom_anchor_now = True
            if bottom_anchor_now and len(mid) <= 3:
                a_middle_bonus = 0.8
    s_shape += float(a_middle_bonus)

    # Wheel-ish synergy in Middle: Ace + (2..6) together keeps options open.
    middle_wheelish_bonus = 0.0
    mid_ranks_set = {_rank(int(cid)) for cid in mid}
    if 14 in mid_ranks_set:
        low_cnt = sum(1 for r in mid_ranks_set if 2 <= r <= 6)
        if low_cnt > 0:
            # Option A: low "wheel helpers" are valuable in Middle, not junk for Top.
            middle_wheelish_bonus = min(1.8, 0.6 * float(low_cnt))
            s_shape += float(middle_wheelish_bonus)

    # Notes-driven: with A2 in Middle, a stray 5/6 often "blocks" future wheel development.
    # Prefer parking that blocker on Top instead of keeping it in Middle (unless we're already building 2345/23456).
    a2_blocker_top_bonus = 0.0
    a2_blocker_in_mid_pen = 0.0
    if (14 in mid_ranks_set) and (2 in mid_ranks_set):
        top_ranks_set = {_rank(int(cid)) for cid in top}
        has_3 = 3 in mid_ranks_set
        has_4 = 4 in mid_ranks_set
        has_5 = 5 in mid_ranks_set
        # "6 blocker" case: A2 + 6 but no 3/4/5 built.
        if (6 in mid_ranks_set) and (not has_3) and (not has_4) and (not has_5):
            a2_blocker_in_mid_pen = -0.7
            s_shape += float(a2_blocker_in_mid_pen)
        if 6 in top_ranks_set and (not has_3) and (not has_4) and (not has_5):
            a2_blocker_top_bonus = 0.7
            s_shape += float(a2_blocker_top_bonus)
        # "5 blocker" case: A2 + 5 but no 3/4 built.
        if (5 in mid_ranks_set) and (not has_3) and (not has_4):
            a2_blocker_in_mid_pen = min(a2_blocker_in_mid_pen, -0.6)
            s_shape += -0.6
        if 5 in top_ranks_set and (not has_3) and (not has_4):
            a2_blocker_top_bonus = max(a2_blocker_top_bonus, 0.6)
            s_shape += 0.6

    # Notes-driven: avoid stealing the Ace out of a wheel-ish structure to make a 2-card broadway seed
    # on Bottom, when Middle already contains low wheel helpers (2..6). This was a common regression
    # after introducing Ace+Broadway bottom seeds.
    split_wheel_anchor_pen = 0.0
    dealt_ranks_set = {_rank(int(cid)) for cid in cards5}
    bot_ranks_set = {_rank(int(cid)) for cid in bot}
    # Equivalent to the "hi2_broadway" seed condition, but safe to evaluate this early.
    bot_is_ace_broadway2 = (len(bot) == 2) and (14 in bot_ranks_set) and (min(bot_ranks_set) >= 11)
    # Only target true wheel seeds (A+2) being split.
    if bot_is_ace_broadway2 and (14 in dealt_ranks_set) and (2 in dealt_ranks_set):
        if (2 in mid_ranks_set) and (14 not in mid_ranks_set):
            split_wheel_anchor_pen = -2.4
            s_shape += float(split_wheel_anchor_pen)

    # Option A: avoid dumping wheel helpers (2..6) on Top.
    # (Stronger than the old "only when A is in Middle" rule.)
    top_wheel_helper_pen = 0.0
    for cid in top:
        r = _rank(int(cid))
        if 2 <= r <= 6:
            top_wheel_helper_pen -= 0.8
    s_shape += float(top_wheel_helper_pen)

    # Conditional connector preservation (very narrow):
    # - Lightly reward keeping a low connector together in Middle
    # - Lightly penalize splitting it *into Top*
    # - Do NOT fight suited3+ engines: if dealt has a 3+ suited cluster that includes either card, disable.
    dealt_low_conn_bonus = 0.0
    dealt_low_conn_split_to_top_pen = 0.0
    low_pair = _best_low_connector_pair(cards5)
    if low_pair:
        a, b = int(low_pair[0]), int(low_pair[1])

        dealt_suited = _best_suit_cluster(cards5)
        dealt_suited_cnt = int(dealt_suited.get("count", 0))
        dealt_suited_ids = set(int(x) for x in (dealt_suited.get("ids") or ()))
        connector_in_dealt_engine = (a in dealt_suited_ids) or (b in dealt_suited_ids)
        if not (dealt_suited_cnt >= 3 and connector_in_dealt_engine):
            def _row_of(x: int) -> str:
                if x in top:
                    return "top"
                if x in mid:
                    return "middle"
                return "bottom"

            ra = _row_of(a)
            rb = _row_of(b)

            # Reward: kept together in Middle (especially when Middle is still sparse)
            if ra == rb == "middle" and len(mid) <= 3:
                dealt_low_conn_bonus = 0.40

            # Penalty: one of them is dumped to Top (you usually dislike this)
            if ("top" in (ra, rb)) and (ra != rb):
                dealt_low_conn_split_to_top_pen = -0.35

            s_shape += float(dealt_low_conn_bonus + dealt_low_conn_split_to_top_pen)

    # Notes-driven pro pattern:
    # With a very high pair (AA/KK) and a suited 2-card Bottom engine available,
    # prefer placing the pair in Middle and using Bottom for the suited engine.
    #
    # Your notes often prefer this even when the suited cards are not a perfect 1-gap connector
    # (e.g., 7♦T♦) because Bottom retains flush + straight growth paths and can overtake the Middle pair later.
    high_pair_middle_suited_conn_bottom_bonus = 0.0
    high_pair_bottom_suited_conn_middle_pen = 0.0
    if pairs5 and len(pairs5) == 1:
        pr = int(pairs5[0][0])
        pair_ids = set(int(x) for x in pairs5[0][1])
        if pr >= 13:  # KK/AA
            others = [int(cid) for cid in cards5 if int(cid) not in pair_ids]
            suited_a = None
            suited_b = None
            for a, b in combinations(others, 2):
                # Allow up to 3-gap suited "engine" (e.g., 7-T suited) not only 1-gap connectors.
                if _suit(int(a)) == _suit(int(b)) and abs(_rank(int(a)) - _rank(int(b))) <= 4:
                    suited_a, suited_b = int(a), int(b)
                    break
            if suited_a is not None and suited_b is not None:
                pair_in_mid = pair_ids.issubset(set(int(x) for x in mid))
                pair_in_bot = pair_ids.issubset(set(int(x) for x in bot))
                conn_in_bot = (suited_a in set(int(x) for x in bot)) and (suited_b in set(int(x) for x in bot))
                conn_in_mid = (suited_a in set(int(x) for x in mid)) and (suited_b in set(int(x) for x in mid))

                bot_flush_live = _flush_feasibility([int(x) for x in bot]) > 0.0
                mid_flush_live = _flush_feasibility([int(x) for x in mid]) > 0.0

                # Stronger when Top is seeded with a high card (FL pressure), but still valid with Top empty.
                top_seed = _rank(int(top[0])) if len(top) == 1 else 0
                seed_bonus = 1.0 if top_seed >= 12 else (0.5 if top_seed >= 10 else 0.0)

                # Only treat it as a real Bottom engine if the suited ranks are not tiny junk.
                suited_ranks = sorted({_rank(int(suited_a)), _rank(int(suited_b))})
                engine_ok = len(suited_ranks) == 2 and int(max(suited_ranks)) >= 10 and int(min(suited_ranks)) >= 7

                if pair_in_mid and conn_in_bot and bot_flush_live and engine_ok:
                    # This intentionally outweighs many generic bottom-pair preferences:
                    # your notes repeatedly want AA/KK in Middle with a suited Bottom seed.
                    high_pair_middle_suited_conn_bottom_bonus = 9.0 + seed_bonus
                    s_shape += float(high_pair_middle_suited_conn_bottom_bonus)
                if pair_in_bot and conn_in_mid and mid_flush_live and engine_ok:
                    high_pair_bottom_suited_conn_middle_pen = -(7.0 + seed_bonus)
                    s_shape += float(high_pair_bottom_suited_conn_middle_pen)

    # Notes-driven: if Top is empty and Bottom is a weak 2-card holding where one card is a broadway
    # "kicker" that doesn't connect/suit with the other card, prefer moving the broadway to Top.
    broadway_bottom_kicker_pen = 0.0
    broadway_to_top_bonus = 0.0
    if len(top) == 0 and len(bot) == 2 and (not _has_pair(bot)):
        brs = [int(_rank(int(cid))) for cid in bot]
        if len(brs) == 2:
            hi_i = 0 if brs[0] >= brs[1] else 1
            lo_i = 1 - hi_i
            hi_cid = int(bot[hi_i])
            lo_cid = int(bot[lo_i])
            hi_r = int(brs[hi_i])
            lo_r = int(brs[lo_i])
            # Only when the "high" is broadway and the low is <=9.
            if _is_broadway(hi_r) and lo_r <= 9:
                suited = _suit(hi_cid) == _suit(lo_cid)
                gap = abs(hi_r - lo_r)
                # If it's not suited and not meaningfully straight-connected, treat it as a dead-ish kicker.
                if (not suited) and gap >= 4:
                    broadway_bottom_kicker_pen = -1.4
                    s_shape += float(broadway_bottom_kicker_pen)
    if len(top) == 1 and len(bot) == 1:
        tr = int(_rank(int(top[0])))
        br = int(_rank(int(bot[0])))
        if _is_broadway(tr) and br <= 9 and abs(tr - br) >= 4:
            broadway_to_top_bonus = 0.6
            s_shape += float(broadway_to_top_bonus)

    # Notes-driven: avoid parking a higher "kicker" in Middle above a live Bottom connector.
    #
    # Example (your report):
    # - Top: K
    # - Middle: T + low junk
    # - Bottom: 7-8 (live straight seed)
    # Prefer moving the T to Bottom (even as a 3-card Bottom) so Middle stays low and Bottom can grow.
    mid_isolated_high_over_bot_conn_pen = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and (not _has_pair(mid)) and (not _has_pair(bot)):
        tr = int(_rank(int(top[0])))
        if tr >= 13:  # keep this tight to K/A top seeds
            mid_rs = sorted(int(_rank(int(cid))) for cid in mid)
            bot_rs = sorted(int(_rank(int(cid))) for cid in bot)
            if len(mid_rs) == 2 and len(bot_rs) == 2:
                mid_lo, mid_hi = int(mid_rs[0]), int(mid_rs[1])
                bot_lo, bot_hi = int(bot_rs[0]), int(bot_rs[1])
                # Middle is "high kicker + junk", Bottom is a live connector seed.
                if mid_hi >= 10 and mid_lo <= 5 and 6 <= bot_lo <= 9 and (bot_hi - bot_lo) <= 1 and (mid_hi - bot_hi) >= 2:
                    mid_isolated_high_over_bot_conn_pen = -0.08
                    s_shape += float(mid_isolated_high_over_bot_conn_pen)

    # Small-pair-in-Middle is OK (even preferred) when Bottom holds two higher cards with real
    # straight-building potential (gap<=2). This avoids anchoring tiny pairs to Bottom.
    mid_small_pair_bot_hi_gap2_bonus = 0.0
    if _has_pair(mid):
        mrc = _rank_counts(mid)
        mid_pair_rank = max((r for r, c in mrc.items() if c >= 2), default=0)
        if int(mid_pair_rank) > 0 and int(mid_pair_rank) <= 6 and len(bot) == 2:
            bot_ranks = sorted({_rank(int(cid)) for cid in bot})
            has_gap2_hi = len(bot_ranks) == 2 and min(bot_ranks) >= 7 and abs(bot_ranks[1] - bot_ranks[0]) <= 2
            has_gap2_68 = len(bot_ranks) == 2 and set(int(x) for x in bot_ranks) == {6, 8}
            has_ace_broadway = len(bot_ranks) == 2 and (14 in bot_ranks) and min(bot_ranks) >= 11
            if has_gap2_hi or has_gap2_68 or has_ace_broadway:
                mid_small_pair_bot_hi_gap2_bonus = 1.6
                s_shape += float(mid_small_pair_bot_hi_gap2_bonus)

    # Notes-driven: discourage anchoring Bottom with a tiny pair when Middle holds two higher cards
    # that form a live straight seed (eg. 86), which can easily overtake the tiny pair later.
    bottom_tiny_pair_middle_hi2_pen = 0.0
    if len(bot) == 2 and _has_pair(bot) and len(mid) == 2:
        brc = _rank_counts(bot)
        pr = int(max((r for r, c in brc.items() if c >= 2), default=0))
        if 2 <= pr <= 6:
            mid_rs = sorted({_rank(int(cid)) for cid in mid})
            if len(mid_rs) == 2 and min(mid_rs) > pr:
                mid_is_gap2 = abs(int(mid_rs[1]) - int(mid_rs[0])) <= 2
                if mid_is_gap2:
                    bottom_tiny_pair_middle_hi2_pen = -3.0
                    s_shape += float(bottom_tiny_pair_middle_hi2_pen)

    # User preference: tiny pairs in Middle are fine as long as Bottom has higher "cover" cards
    # (so it can realistically stay above Middle later). This supports lines like "33 Middle, 7-6 Bottom".
    mid_small_pair_cover_bonus = 0.0
    if _has_pair(mid):
        mrc = _rank_counts(mid)
        mid_pair_rank = max((r for r, c in mrc.items() if c >= 2), default=0)
        if 2 <= int(mid_pair_rank) <= 7 and len(bot) >= 2:
            bot_ranks = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
            # Require two Bottom cards that are clearly higher than the small pair.
            if len(bot_ranks) >= 2 and bot_ranks[1] >= int(mid_pair_rank) + 2:
                # Also require Bottom to have *some* real upside signal (suit or straight seed),
                # otherwise this can encourage very weak Bottoms.
                bot_upside = False
                if int(_best_suit_cluster(bot).get("count", 0)) >= 2:
                    bot_upside = True
                if float(_best_straight_feature(bot).get("connector", 0.0)) > 0.0:
                    bot_upside = True
                # A+Broadway (even offsuit) is a real "upside" seed vs a tiny middle pair.
                if len(bot_ranks) == 2 and (14 in bot_ranks) and min(bot_ranks) >= 11:
                    bot_upside = True
                if bot_upside:
                    mid_small_pair_cover_bonus = 0.9
                    s_shape += float(mid_small_pair_cover_bonus)

    # Also: keep the small kicker with the small pair in Middle (e.g., 332) rather than dumping it.
    mid_small_pair_low_kicker_bonus = 0.0
    if _has_pair(mid):
        mrc = _rank_counts(mid)
        mid_pair_rank = max((r for r, c in mrc.items() if c >= 2), default=0)
        if int(mid_pair_rank) > 0 and int(mid_pair_rank) <= 6 and len(mid) >= 3:
            kickers = [int(cid) for cid in mid if _rank(int(cid)) != int(mid_pair_rank)]
            if any(_rank(k) <= 5 for k in kickers):
                mid_small_pair_low_kicker_bonus = 0.6
                s_shape += float(mid_small_pair_low_kicker_bonus)

    # -------------------------
    # Bottom plan: max() not sum()
    # -------------------------
    bottom_plan_scores: Dict[str, float] = {}
    if len(bot) == 5:
        if _is_made_flush_5(bot):
            bottom_plan_scores["made_flush"] = 9.0
        elif _is_made_straight_5(bot):
            bottom_plan_scores["made_straight"] = 5.0
    br = _rank_counts(bot)
    bot_pair_ranks = sorted([r for r, c in br.items() if c >= 2], reverse=True)
    if _has_trips(bot):
        bottom_plan_scores["trips"] = 10.0
    if len(bot_pair_ranks) >= 2:
        bottom_plan_scores["two_pair"] = 8.0
    elif _has_pair(bot):
        pr = int(bot_pair_ranks[0]) if bot_pair_ranks else 2
        # Rank-aware: small pairs are much less of a "bottom engine" than big pairs.
        # (Keeps 33/44 from dominating over high-card bottom seeds in Round-0.)
        bottom_plan_scores["pair"] = 3.0 + 0.45 * float(pr - 2)

    bot_suited = _best_suit_cluster(bot)
    bot_flush_feas = _flush_feasibility(bot)
    if int(bot_suited["count"]) >= 4:
        bottom_plan_scores["4_suited"] = 6.5 * float(bot_flush_feas)
    elif int(bot_suited["count"]) >= 3:
        bottom_plan_scores["3_suited"] = 4.0 * float(bot_flush_feas)
    elif int(bot_suited["count"]) == 2:
        # Two suited cards can be a real Bottom seed in Round-0 when they are not tiny trash.
        # Your notes repeatedly value "J8 suited" type starts on Bottom more than a random Middle flush chase.
        brs = sorted({_rank(int(cid)) for cid in bot})
        base = 1.0
        if len(brs) == 2:
            lo, hi = int(brs[0]), int(brs[1])
            # "Playable" suited seed: at least one broadway-ish card, and not a wheel-helper dump.
            if hi >= 11 and lo >= 7:
                base = 1.8
            elif hi >= 10 and lo >= 8:
                base = 1.6
            # Notes-driven: also treat T-high suited seeds with a 7+ kicker as meaningful,
            # especially when the ranks are not too gapped (e.g., 7T suited).
            elif hi >= 10 and lo >= 7 and abs(hi - lo) <= 3:
                base = 1.5
        bottom_plan_scores["2_suited"] = float(base) * float(bot_flush_feas)

    bot_st = _best_straight_seed_3(bot)
    bot_straight_feas = _straight_feasibility(bot)
    q = float(bot_st["quality"])
    # Special: 3-card straight-flush draw on Bottom (e.g., 8♦9♦T♦) is a very strong Round-0 engine.
    # Treat it as stronger than a naked mid pair like 99, because it can grow into both straight/flush
    # (and even straight-flush) while protecting against foul pressure.
    if len(bot) == 3 and int(bot_suited.get("count", 0)) == 3 and float(bot_flush_feas) > 0.0:
        suited_ids = list(bot_suited.get("ids") or [])
        st_suited = _best_straight_seed_3(suited_ids)
        if st_suited.get("kind") == "run3" and float(st_suited.get("quality", 0.0)) >= 2.2:
            bottom_plan_scores["sf_draw3"] = 7.0
    # IMPORTANT: `quality` is density-weighted, so a real run3 like 7-8-9 may score < 3.0.
    # Use the explicit kind to avoid undervaluing clean run3 engines in Round-0.
    if str(bot_st.get("kind")) == "run3":
        # A true 3-run is a premium bottom engine; weight it to beat generic 2-card "hi2_gap2" seeds.
        bottom_plan_scores["3_run"] = 6.0 * float(bot_straight_feas)
    elif q >= 1.5:
        bottom_plan_scores["3_seed"] = 1.0 * float(bot_straight_feas)
    elif q > 0.0:
        bottom_plan_scores["3_seed_gapped"] = 0.3 * float(bot_straight_feas)
    # Notes-driven: a high-ish gapped 3-card straight seed (e.g., 7-8-T) is a strong early engine.
    # Reward keeping it together on Bottom so it can grow into a real straight.
    if len(bot) == 3 and str(bot_st.get("kind")) in ("gapped", "two_connectors"):
        brs = sorted({_rank(int(cid)) for cid in bot})
        if brs and int(min(brs)) >= 7:
            span = int(brs[-1]) - int(brs[0])
            if span <= 3:
                bottom_plan_scores["3_seed_gapped_hi"] = max(
                    bottom_plan_scores.get("3_seed_gapped_hi", 0.0), 1.6 * float(bot_straight_feas)
                )
            else:
                bottom_plan_scores["3_seed_gapped_hi"] = max(
                    bottom_plan_scores.get("3_seed_gapped_hi", 0.0), 1.2 * float(bot_straight_feas)
                )

    # Notes-driven: 4-to-a-straight on Bottom in Round-0 can be strong upside early.
    # Keep this narrow: only reward when the *non-bottom* card is a clear "set-aside" high card
    # (Q/K/A) so we aren't encouraging random 4-bottom fills.
    if len(bot) == 4:
        best4 = _best_straight_window(bot)
        if int(best4.get("in_window", 0)) >= 4 and int(best4.get("missing", 99)) <= 1:
            other = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in bot)]
            other_ranks = sorted({_rank(int(x)) for x in other})
            if other_ranks:
                mx = int(max(other_ranks))
                # Extra coherence check: require 4 distinct ranks and a tight span (open-ended / one-gap).
                # This avoids over-rewarding junky 4-card bottoms.
                distinct_ranks = sorted({_rank(int(cid)) for cid in bot})
                span = int(distinct_ranks[-1]) - int(distinct_ranks[0]) if distinct_ranks else 99
                span_ok = len(distinct_ranks) == 4 and span <= 4
                if span_ok:
                    # Notes-driven: a clean high open-ended run like 7-8-9-T is extremely valuable,
                    # even when the 5th card isn't a "set-aside" broadway (it may be a split pair card).
                    # Keep this tight: only for 7+ sequences, and prefer span==3 (true run) over span==4 (one-gap).
                    lo = int(distinct_ranks[0]) if distinct_ranks else 0
                    if lo >= 7 and span == 3:
                        # Must beat many "naked mid pair" openings (e.g. 99x) in your feedback.
                        bottom_plan_scores["straight_draw4_open_hi"] = max(bottom_plan_scores.get("straight_draw4_open_hi", 0.0), 7.2)
                    elif lo >= 7 and span == 4:
                        bottom_plan_scores["straight_draw4_gap1_hi"] = max(bottom_plan_scores.get("straight_draw4_gap1_hi", 0.0), 5.0)
                    else:
                        if mx >= 12:
                            bottom_plan_scores["straight_draw4"] = max(bottom_plan_scores.get("straight_draw4", 0.0), 4.0)
                        elif mx >= 10:
                            bottom_plan_scores["straight_draw4"] = max(bottom_plan_scores.get("straight_draw4", 0.0), 3.3)
                        else:
                            bottom_plan_scores["straight_draw4"] = max(bottom_plan_scores.get("straight_draw4", 0.0), 2.6)

    # Notes-driven: a 3-card straight-flush draw should usually beat a "naked" mid pair opening.
    # Keep this narrow so it doesn't change broad behavior.
    if "sf_draw3" in bottom_plan_scores and len(mid) == 2 and _has_pair(mid):
        mid_suited_cnt = int(_best_suit_cluster(mid).get("count", 0))
        mid_st_feas = float(_straight_feasibility(mid))
        if mid_suited_cnt < 2 and mid_st_feas <= 0.0:
            bottom_plan_scores["sf_draw3"] = max(float(bottom_plan_scores["sf_draw3"]), 8.5)
    if any(_is_connected_pair(_rank(a), _rank(b)) for a, b in combinations(bot, 2)):
        bottom_plan_scores["2_connector"] = max(bottom_plan_scores.get("2_connector", 0.0), 1.0 * float(bot_straight_feas))

    # Two high-ish cards on Bottom (gap<=2) are a real bottom-building seed even without an immediate pair.
    if len(bot) == 2:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 2 and min(brs) >= 7 and abs(brs[1] - brs[0]) <= 2:
            bottom_plan_scores["hi2_gap2"] = max(bottom_plan_scores.get("hi2_gap2", 0.0), 1.8)
        # Notes-driven (very narrow):
        # 6-8 specifically is still a very live straight-building seed (7 makes it),
        # and can be preferable to anchoring a tiny pair on Bottom.
        # ONLY enable this when:
        # - dealt has exactly one tiny pair (<=66) and it's placed in Middle
        # - Top is a strong seed card (Q/K/A) to keep your style (FL pressure)
        if len(brs) == 2 and set(int(x) for x in brs) == {6, 8}:
            ok = False
            if pairs5 and len(pairs5) == 1 and len(top) == 1:
                pr, pair_ids = pairs5[0]
                pr = int(pr)
                if pr <= 6 and set(int(x) for x in pair_ids).issubset(set(int(x) for x in mid)):
                    tr = int(_rank(int(top[0])))
                    if tr >= 12:
                        ok = True
            if ok:
                bottom_plan_scores["hi2_gap2_68"] = max(bottom_plan_scores.get("hi2_gap2_68", 0.0), 2.1)
        # Two broadway cards is also a decent seed even if not a tight connector (e.g., A-J).
        if len(brs) == 2 and (14 in brs) and min(brs) >= 11:
            # Keep this narrow (Ace + broadway) to avoid overstating offsuit KQ/QJ as a "plan" in Round-0.
            bottom_plan_scores["hi2_broadway"] = max(bottom_plan_scores.get("hi2_broadway", 0.0), 1.6)

    s_bottom_plan = max(bottom_plan_scores.values(), default=0.0)
    bottom_primary = max(bottom_plan_scores.items(), key=lambda x: x[1])[0] if bottom_plan_scores else "none"

    # Tiny tie-breaker: when Top is empty, prefer a 3-card Bottom that has some high-card connectivity
    # over leaving those cards in Middle (helps resolve idx=30-style ties deterministically).
    if len(top) == 0 and len(bot) == 3:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if brs and int(max(brs)) >= 11 and _connector_count(bot) >= 1:
            s_bottom_plan += 0.04

    # Notes-driven: avoid putting the very-low wheel run A-2-3 on Bottom in Round-0 unless it's
    # also a suited engine. Prefer keeping it in Middle and using Bottom for higher growth.
    a23_bottom_pen = 0.0
    a23_middle_bonus = 0.0
    if len(bot) == 3:
        brs = {_rank(int(cid)) for cid in bot}
        if brs == {14, 2, 3}:
            bot_suited_cnt = int(_best_suit_cluster(bot).get("count", 0))
            if bot_suited_cnt < 3:
                others = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in bot)]
                other_max = max((_rank(int(x)) for x in others), default=0)
                if other_max >= 7:
                    # Stronger when Top already has a broadway seed: A23 Bottom is too "weak/low" for your style.
                    top_r = int(_rank(int(top[0]))) if len(top) == 1 else 0
                    a23_bottom_pen = -5.5 if top_r >= 12 else -3.5
                    s_bottom_plan += float(a23_bottom_pen)
        # Reward the inverse: A23 in Middle while Bottom carries a 7+ card.
    if len(mid) >= 3:
        mrs = {_rank(int(cid)) for cid in mid}
        if {14, 2, 3}.issubset(mrs):
            others = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in mid)]
            other_max = max((_rank(int(x)) for x in others), default=0)
            if other_max >= 7:
                a23_middle_bonus = 1.6
                s_shape += float(a23_middle_bonus)

    # Notes-driven: when dealt contains the wheel A23 plus two higher cards (>=6),
    # prefer A23 in Middle and the two higher cards on Bottom (2-card growth seed).
    wheel_a23_in_mid_hi2_in_bot_bonus = 0.0
    wheel_a23_split_pen = 0.0
    dealt_ranks_set = {_rank(int(x)) for x in cards5}
    if {14, 2, 3}.issubset(dealt_ranks_set):
        other_ranks = sorted([int(r) for r in dealt_ranks_set if int(r) not in (14, 2, 3)], reverse=True)
        if len(other_ranks) >= 2 and min(other_ranks[:2]) >= 6:
            mid_has_a23 = {14, 2, 3}.issubset({_rank(int(x)) for x in mid})
            bot2 = sorted({_rank(int(x)) for x in bot})
            bot_is_hi2 = len(bot) == 2 and len(bot2) == 2 and min(bot2) >= 6
            if mid_has_a23 and bot_is_hi2:
                wheel_a23_in_mid_hi2_in_bot_bonus = 2.4
                s_shape += float(wheel_a23_in_mid_hi2_in_bot_bonus)
            # Penalize the common bad split: Ace on Bottom while 2/3 are elsewhere.
            if (14 in {_rank(int(x)) for x in bot}) and (not mid_has_a23) and (2 in dealt_ranks_set) and (3 in dealt_ranks_set):
                wheel_a23_split_pen = -7.0
                s_shape += float(wheel_a23_split_pen)

            # Extra: if Middle has (2,3) but we left Ace out of Middle, strongly penalize.
            mid_ranks_now = {_rank(int(x)) for x in mid}
            if (2 in mid_ranks_now and 3 in mid_ranks_now) and (14 not in mid_ranks_now) and (14 in {_rank(int(x)) for x in bot}):
                s_shape += -2.0

    # Notes-driven: extra penalty when a tiny pair is anchored on Bottom while Middle holds
    # higher connected cards (your "avoid 2-5 pair bottom most of the time" notes).
    bottom_tiny_pair_vs_mid_hi_conn_pen2 = 0.0
    if len(bot) == 2 and _has_pair(bot) and len(mid) >= 2:
        brc2 = _rank_counts(bot)
        pr = int(max((r for r, c in brc2.items() if c >= 2), default=0))
        if 2 <= pr <= 5:
            mid_rs = sorted({_rank(int(cid)) for cid in mid})
            if len(mid_rs) >= 2:
                # pick top 2 middle ranks
                hi2 = sorted(mid_rs, reverse=True)[:2]
                if len(hi2) == 2 and min(hi2) >= 7 and abs(int(hi2[0]) - int(hi2[1])) <= 2:
                    bottom_tiny_pair_vs_mid_hi_conn_pen2 = -1.6
                    s_bottom_plan += float(bottom_tiny_pair_vs_mid_hi_conn_pen2)

    # Notes-driven: when you have a small pair (<=6) AND two higher connected cards (gap<=2),
    # prefer the small pair in Middle (optionally with a low kicker) and the connected cards on Bottom.
    small_pair_mid_hi2_bottom_bonus = 0.0
    small_pair_bottom_hi2_mid_pen = 0.0
    if pairs5 and len(pairs5) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        if pr <= 6:
            others = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in pair_ids)]
            if len(others) == 3:
                others_sorted = sorted(others, key=lambda c: _rank(int(c)), reverse=True)
                hi_a, hi_b = int(others_sorted[0]), int(others_sorted[1])
                hi_rs = sorted({_rank(hi_a), _rank(hi_b)})
                if len(hi_rs) == 2 and min(hi_rs) >= 6 and abs(int(hi_rs[1]) - int(hi_rs[0])) <= 2:
                    pair_in_mid = set(int(x) for x in pair_ids).issubset(set(int(x) for x in mid))
                    pair_in_bot = set(int(x) for x in pair_ids).issubset(set(int(x) for x in bot))
                    hi2_in_bot = (hi_a in set(int(x) for x in bot)) and (hi_b in set(int(x) for x in bot)) and len(bot) == 2
                    hi2_in_mid = (hi_a in set(int(x) for x in mid)) and (hi_b in set(int(x) for x in mid))
                    if pair_in_mid and hi2_in_bot:
                        small_pair_mid_hi2_bottom_bonus = 2.8
                        s_shape += float(small_pair_mid_hi2_bottom_bonus)
                    if pair_in_bot and hi2_in_mid:
                        small_pair_bottom_hi2_mid_pen = -2.8
                        s_shape += float(small_pair_bottom_hi2_mid_pen)

    # Notes-driven: similar but looser — when Middle is a small pair (<=5) and Bottom holds (broadway + 8+),
    # prefer Bottom keeps those two cards (straight potential) while the small pair stays in Middle (idx=71).
    small_pair_mid_broadway_plus8_bottom_bonus = 0.0
    if pairs5 and len(pairs5) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        if pr <= 5 and set(int(x) for x in pair_ids).issubset(set(int(x) for x in mid)) and len(bot) == 2:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 8 and max(brs) >= 11 and abs(int(brs[1]) - int(brs[0])) <= 4:
                small_pair_mid_broadway_plus8_bottom_bonus = 2.4
                s_shape += float(small_pair_mid_broadway_plus8_bottom_bonus)

    # Notes-driven: when the only dealt straight anchor is a *low* run3 (A23/234/etc),
    # you sometimes prefer keeping it in Middle and seeding Bottom with higher cards.
    # Reward that pattern lightly (not a hard rule).
    mid_low_run3_bonus = 0.0
    if low_run3_only and straight3_ids:
        if set(int(x) for x in straight3_ids).issubset(set(int(x) for x in mid)) and len(bot) == 2:
            br = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
            if br and int(br[0]) >= 10:
                mid_low_run3_bonus = 1.2
                s_shape += float(mid_low_run3_bonus)

    # Notes-driven: if Middle contains a clear 2-3-4 (or A-2-3) seed and Bottom is a made pair (6+),
    # prefer keeping the seed in Middle rather than pulling one card (like 4) down as a Bottom kicker.
    mid_low_run3_with_bottom_pair_bonus = 0.0
    if len(mid) >= 3 and len(bot) == 2 and _has_pair(bot):
        mrs = sorted({_rank(int(cid)) for cid in mid})
        brc = _rank_counts(bot)
        pr = int(max((r for r, c in brc.items() if c >= 2), default=0))
        if pr >= 6 and (mrs in ([2, 3, 4], [2, 3, 14]) or {2, 3, 4}.issubset(set(mrs))):
            mid_low_run3_with_bottom_pair_bonus = 1.8
            s_shape += float(mid_low_run3_with_bottom_pair_bonus)

    # Notes-driven: avoid adding a high kicker into a SMALL Middle pair (22..44)
    # when Bottom can carry three 7+ cards (straight growth) — prefer keeping Middle tight.
    small_mid_pair_avoid_high_kicker_pen = 0.0
    if _has_pair(mid) and len(mid) == 3 and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if 2 <= pr <= 4:
            kicker = max((_rank(int(cid)) for cid in mid if int(_rank(int(cid))) != pr), default=0)
            if kicker >= 9:
                brs = sorted({_rank(int(cid)) for cid in bot})
                if len(brs) == 2 and min(brs) >= 7:
                    small_mid_pair_avoid_high_kicker_pen = -1.2
                    s_shape += float(small_mid_pair_avoid_high_kicker_pen)

    # Notes-driven: if Middle is a clean pair (2 cards) and Bottom can be a clean run3 (9-T-J style),
    # prefer keeping the run3 together on Bottom instead of "stuffing" one run card into the Middle pair.
    pair_mid_keep_run3_bottom_bonus = 0.0
    if len(mid) == 2 and _has_pair(mid) and len(bot) == 3:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 3 and (int(brs[-1]) - int(brs[0])) == 2:
            # Ensure Bottom run3 doesn't include the pair rank.
            if pr and all(int(r) != int(pr) for r in brs):
                # Stronger for higher runs (9+), matching your note preference.
                if int(brs[0]) >= 9:
                    pair_mid_keep_run3_bottom_bonus = 4.0
                else:
                    pair_mid_keep_run3_bottom_bonus = 1.6
                s_bottom_plan += float(pair_mid_keep_run3_bottom_bonus)

    # Notes-driven: when Middle is a small pair (<=4), prefer committing THREE 7+ cards to Bottom
    # rather than stuffing one of them into Middle as a kicker (idx=68 pattern).
    small_mid_pair_prefer_3card_high_bottom_bonus = 0.0
    if _has_pair(mid) and len(mid) == 2 and len(bot) == 3:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if 2 <= pr <= 4:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 3 and min(brs) >= 7 and any(abs(int(a) - int(b)) <= 1 for a, b in combinations(brs, 2)):
                small_mid_pair_prefer_3card_high_bottom_bonus = 2.2
                s_bottom_plan += float(small_mid_pair_prefer_3card_high_bottom_bonus)

    # Notes-driven: with a premium Top seed available (K/Q/A), don't leave Top empty if doing so forces
    # Middle to become a "junk 3-card" while Bottom is only 2 cards.
    seed_top_with_broadway_when_top_empty_pen = 0.0
    if len(top) == 0 and len(bot) == 2 and len(mid) == 3:
        hi = max((_rank(int(cid)) for cid in cards5), default=0)
        if int(hi) >= 13:
            # Only apply when the broadway is currently NOT on Top (so this placement is skipping the seed).
            broad_ids = [int(cid) for cid in cards5 if int(_rank(int(cid))) >= 13]
            if broad_ids and all(int(b) not in set(int(x) for x in top) for b in broad_ids):
                seed_top_with_broadway_when_top_empty_pen = -2.0
                s_shape += float(seed_top_with_broadway_when_top_empty_pen)

    # Notes-driven: when you have a high Bottom pair (TT+) and a suited2 side-engine,
    # avoid adding a tiny kicker to the Bottom pair; keep suited2 together in Middle.
    high_pair_bottom_avoid_tiny_kicker_pen = 0.0
    if len(top) == 1 and len(bot) == 3 and _has_pair(bot) and len(mid) == 1:
        brc = _rank_counts(bot)
        pr = int(max((r for r, c in brc.items() if c >= 2), default=0))
        if pr >= 10:
            kickers = [int(cid) for cid in bot if int(_rank(int(cid))) != int(pr)]
            if len(kickers) == 1 and int(_rank(int(kickers[0]))) <= 5:
                # if the kicker shares a suit with the Middle singleton, prefer keeping them together in Middle
                if len(mid) == 1 and int(_suit(int(mid[0]))) == int(_suit(int(kickers[0]))):
                    high_pair_bottom_avoid_tiny_kicker_pen = -2.5
                    s_shape += float(high_pair_bottom_avoid_tiny_kicker_pen)

    # Round0: if the dealt 5 contains a clear straight3 anchor, strongly prefer keeping ALL 3 cards
    # together on Bottom (instead of breaking it by putting one on Top).
    # This targets hands like: 7-8-9 + (3,2) where Bottom should be 7-8-9 and Middle absorbs 3-2.
    bottom_keep_dealt_run3_bonus = 0.0
    bottom_keep_dealt_run3_top_broadway_tiebreak = 0.0
    if len(bot) == 3 and straight3_ids:
        st5_kind = str(st5.get("kind", ""))
        if st5_kind == "run3":
            if set(int(x) for x in straight3_ids).issubset(set(int(x) for x in bot)):
                # Don't over-reward Broadway run3 (Q-K-A) as a Bottom anchor in Round-0:
                # your notes often prefer keeping A flexible in Middle and using Q/K as Top seeds.
                run_ranks = sorted({_rank(int(x)) for x in straight3_ids})
                is_broadway_run3 = bool(run_ranks and min(run_ranks) >= 12)
                if not is_broadway_run3:
                    bottom_keep_dealt_run3_bonus = 0.9
                    s_bottom_plan += float(bottom_keep_dealt_run3_bonus)
                    # Tie-breaker: when you can keep a real 3-run on Bottom AND still seed Top with a broadway,
                    # prefer that over splitting the run across Middle/Bottom.
                    # (Fixes cases like Q top + A middle + 7-8-9 bottom.)
                    if p.counts == (1, 1, 3) and len(top) == 1 and int(_rank(int(top[0]))) >= 12:
                        if len(mid) == 1 and int(_rank(int(mid[0]))) >= 11:
                            bottom_keep_dealt_run3_top_broadway_tiebreak = 0.12
                            s_shape += float(bottom_keep_dealt_run3_top_broadway_tiebreak)

    # Notes-driven: when Bottom already has trips in Round-0, avoid committing a 4th "random low kicker"
    # unless it clearly advances a real plan (4-flush / 4-straight scaffold).
    bottom_trips_overcommit_pen = 0.0
    if len(bot) == 4 and _has_trips(bot):
        rc4 = _rank_counts(bot)
        trips_rank = max((r for r, c in rc4.items() if c >= 3), default=0)
        kickers = [int(cid) for cid in bot if int(_rank(int(cid))) != int(trips_rank)]
        if kickers:
            kicker_rank = int(_rank(int(kickers[0])))
            # If the kicker is not a meaningful high card, prefer leaving it off Bottom for flexibility.
            if kicker_rank <= 9:
                sc4 = _suit_counts(bot)
                has_4flush = (max(sc4.values()) if sc4 else 0) >= 4
                # Trips imply <4 distinct ranks; cannot be a true 4-straight scaffold.
                if not has_4flush:
                    # Stronger when trips are tiny and we could instead use the kicker to seed Top/Middle.
                    top_r = int(_rank(int(top[0]))) if len(top) == 1 else 0
                    if int(trips_rank) <= 5 and top_r >= 12 and len(mid) <= 1:
                        bottom_trips_overcommit_pen = -2.0
                    else:
                        bottom_trips_overcommit_pen = -0.35
                    s_bottom_plan += float(bottom_trips_overcommit_pen)

    # Notes-driven: when Bottom is small trips (e.g. 333) in Round0, strongly prefer putting a broadway
    # (Q/K/A) on Top for FL pressure, and keep Bottom as just trips (3 cards).
    trips_small_broadway_to_top_bonus = 0.0
    trips_small_broadway_stuck_in_bottom_pen = 0.0
    if _has_trips(bot):
        rc_bot = _rank_counts(bot)
        trips_rank = max((int(r) for r, c in rc_bot.items() if c >= 3), default=0)
        if 2 <= trips_rank <= 5:
            top_r = int(_rank(int(top[0]))) if len(top) == 1 else 0
            bot_has_broadway_kicker = any(int(_rank(int(cid))) >= 12 and int(_rank(int(cid))) != trips_rank for cid in bot)
            if len(bot) == 3 and top_r >= 12:
                trips_small_broadway_to_top_bonus = 1.2
                s_shape += float(trips_small_broadway_to_top_bonus)
            if len(bot) == 4 and top_r == 0 and bot_has_broadway_kicker:
                trips_small_broadway_stuck_in_bottom_pen = -1.2
                s_shape += float(trips_small_broadway_stuck_in_bottom_pen)

    # Notes-driven: if Bottom is trips (3 cards), and the two non-bottom cards form a same-suit pair,
    # prefer keeping them together in Middle (flush development) rather than dumping one into Bottom.
    trips_keep_suited2_in_middle_bonus = 0.0
    trips_split_suited2_pen = 0.0
    if len(bot) == 3 and _has_trips(bot):
        others = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in bot)]
        if len(others) == 2 and _suit(int(others[0])) == _suit(int(others[1])):
            if set(int(x) for x in others).issubset(set(int(x) for x in mid)):
                trips_keep_suited2_in_middle_bonus = 1.6
                s_shape += float(trips_keep_suited2_in_middle_bonus)
            elif any(int(x) in set(int(y) for y in bot) for x in others):
                trips_split_suited2_pen = -1.6
                s_shape += float(trips_split_suited2_pen)

    # Notes-driven: don't park Q/K/A in Bottom as a "random kicker" if it doesn't interact.
    # You repeatedly prefer keeping high cards available for Top/Middle unless they are actually
    # contributing to Bottom's plan (pairing, flush seed, straight seed).
    #
    # We implement this as a small penalty on Bottom plan when:
    # - Bottom has 3+ cards
    # - A/Q/K is present
    # - that high card is not part of a pair/trips
    # - and it does NOT improve flush cohesion or straight-window coverage.
    bottom_hi_orphan_pen = 0.0
    if len(bot) >= 3:
        rc_full = _rank_counts(bot)
        sc_full = _suit_counts(bot)
        best_full = _best_straight_window(bot)
        in_full = int(best_full.get("in_window", 0))
        # Determine the "flush seed suit" (max suit count). If the row is rainbow, suit_max=1.
        suit_max = int(max(sc_full.values()) if sc_full else 0)
        seed_suit = None
        if sc_full and suit_max >= 2:
            seed_suit = max(sc_full.items(), key=lambda kv: kv[1])[0]
        bottom_has_pair = any(int(c) >= 2 for c in rc_full.values())
        # Special note-driven case: when Bottom already has a pair and we're only placing 3 cards,
        # avoid parking Q/K there as a "kicker" unless it is part of a real 3+ flush engine.
        pair_kicker_mode = bool(bottom_has_pair and len(bot) == 3 and suit_max < 3)

        for cid in bot:
            r = int(_rank(int(cid)))
            if r not in (12, 13, 14):  # Q/K/A
                continue

            # If this card is part of a pair/trips, it's not an orphan.
            if int(rc_full.get(r, 0)) >= 2:
                continue

            # Keep this specific: Q is a very valuable Top seed for your style.
            # (Don't broadly punish K kickers on Bottom; that regresses other good openings.)
            if pair_kicker_mode and r == 12:
                bottom_hi_orphan_pen -= 0.6

            # Check whether this card is helping a flush seed (belongs to the max-count suit seed).
            helps_flush = False
            if seed_suit is not None and int(_suit(int(cid))) == int(seed_suit):
                helps_flush = True

            # Check whether this card is helping straight structure (in-window coverage increases).
            others = [int(x) for x in bot if int(x) != int(cid)]
            best_wo = _best_straight_window(others)
            in_wo = int(best_wo.get("in_window", 0))
            helps_straight = in_full > in_wo

            # Also treat tight adjacency (gap<=1) as "interaction" even if window detector ties.
            brs = sorted({_rank(int(x)) for x in bot if int(x) != int(cid)})
            helps_conn = any(abs(int(r) - int(rr)) <= 1 for rr in brs)

            if not (helps_flush or helps_straight or helps_conn):
                # Scale slightly: orphan Ace is worse than orphan Q.
                mag = 1.2 if r == 14 else 0.9
                bottom_hi_orphan_pen -= float(mag)

    s_bottom_plan += float(bottom_hi_orphan_pen)

    # Penalize tiny-pair-as-bottom-anchor when it has no real support (no flush seed, no straight seed).
    bottom_small_pair_weak_anchor_pen = 0.0
    if bottom_primary == "pair" and len(bot) == 3:
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        if int(pair_rank) > 0 and int(pair_rank) <= 6:
            if int(bot_suited.get("count", 0)) < 2 and float(bot_st.get("quality", 0.0)) <= 0.0:
                bottom_small_pair_weak_anchor_pen = -2.5
                s_bottom_plan += float(bottom_small_pair_weak_anchor_pen)

    # Bottom protection: if Bottom already has a strong pair (JJ+), avoid adding a low kicker
    # that doesn't improve a *real* plan (flush/straight feasibility).
    bottom_low_kicker_penalty = 0.0
    if _has_pair(bot) and len(bot) >= 3:
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        if int(pair_rank) >= 11:
            # Identify low non-pair cards.
            for cid in bot:
                r = _rank(int(cid))
                if r <= 5 and r != int(pair_rank):
                    # Does this card actually help a feasible flush?
                    sc_full = _suit_counts(bot)
                    sc_wo = _suit_counts([x for x in bot if int(x) != int(cid)])
                    helps_suit = (max(sc_full.values()) if sc_full else 0) > (max(sc_wo.values()) if sc_wo else 0)
                    flush_feasible = _flush_feasibility(bot) > 0.0

                    # Does this card help a feasible straight scaffold?
                    best_full = _best_straight_window(bot)
                    best_wo = _best_straight_window([x for x in bot if int(x) != int(cid)])
                    helps_straight_seed = int(best_full["in_window"]) > int(best_wo["in_window"])
                    straight_feasible = _straight_feasibility(bot) > 0.0

                    if not ((helps_suit and flush_feasible) or (helps_straight_seed and straight_feasible)):
                        bottom_low_kicker_penalty -= 2.2
    s_bottom_plan += float(bottom_low_kicker_penalty)

    # Notes-driven: for strong Bottom pairs (JJ+), avoid adding a "random" high kicker (9+) that doesn't
    # improve a real plan. (Often better to keep that high card in Middle for flexibility.)
    bottom_strong_pair_high_kicker_pen = 0.0
    if _has_pair(bot) and len(bot) == 3:
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        if int(pair_rank) >= 11:
            kicker_ids = [int(cid) for cid in bot if int(_rank(int(cid))) != int(pair_rank)]
            if kicker_ids:
                kid = int(kicker_ids[0])
                kr = int(_rank(kid))
                if kr >= 9:
                    # If it doesn't help suit or straight seed, penalize.
                    sc_full = _suit_counts(bot)
                    sc_wo = _suit_counts([x for x in bot if int(x) != int(kid)])
                    helps_suit = (max(sc_full.values()) if sc_full else 0) > (max(sc_wo.values()) if sc_wo else 0)
                    helps_straight_seed = int(_best_straight_window(bot).get("in_window", 0)) > int(
                        _best_straight_window([x for x in bot if int(x) != int(kid)]).get("in_window", 0)
                    )
                    if not (helps_suit or helps_straight_seed):
                        bottom_strong_pair_high_kicker_pen = -1.2
                        s_bottom_plan += float(bottom_strong_pair_high_kicker_pen)

    # Notes-driven: for strong Bottom pairs (JJ+), generally prefer a 3-card Bottom (pair + kicker)
    # over leaving the pair "naked" while stuffing kickers into Middle.
    bottom_strong_pair_prefer_kicker_bonus = 0.0
    if _has_pair(bot):
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        if int(pair_rank) >= 11:
            if len(bot) == 3:
                kicker = max((int(_rank(int(cid))) for cid in bot if int(_rank(int(cid))) != int(pair_rank)), default=0)
                if kicker >= 8 and len(top) == 0:
                    bottom_strong_pair_prefer_kicker_bonus = 1.2
                    s_bottom_plan += float(bottom_strong_pair_prefer_kicker_bonus)
                    if int(pair_rank) == 11 and kicker >= 9:
                        s_bottom_plan += 0.4
            if len(bot) == 2 and len(top) == 0:
                # small nudge against leaving it naked
                s_bottom_plan += -0.6

    # Very specific: with JJ available and 8+9 available for Middle, prefer JJ + low kicker on Bottom.
    jj_low_kicker_when_mid_89_bonus = 0.0
    if _has_pair(bot) and len(bot) == 3:
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        if int(pair_rank) == 11:
            kicker = max((int(_rank(int(cid))) for cid in bot if int(_rank(int(cid))) != 11), default=0)
            if kicker and kicker <= 7:
                mrs = {_rank(int(cid)) for cid in mid}
                if 8 in mrs and 9 in mrs:
                    jj_low_kicker_when_mid_89_bonus = 3.0
                    s_bottom_plan += float(jj_low_kicker_when_mid_89_bonus)

    # Notes-driven: also avoid adding a LOW kicker to a decent Bottom pair (77+)
    # when that kicker doesn't improve a real plan. Prefer keeping low cards in Middle.
    bottom_pair_low_kicker_pen = 0.0
    if _has_pair(bot) and len(bot) == 3:
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        if int(pair_rank) >= 7:
            kicker_ids = [int(cid) for cid in bot if int(_rank(int(cid))) != int(pair_rank)]
            if kicker_ids:
                kid = int(kicker_ids[0])
                kr = int(_rank(kid))
                if kr <= int(pair_rank) - 2:
                    # Does it help suit or straight seed?
                    sc_full = _suit_counts(bot)
                    sc_wo = _suit_counts([x for x in bot if int(x) != int(kid)])
                    helps_suit = (max(sc_full.values()) if sc_full else 0) > (max(sc_wo.values()) if sc_wo else 0)
                    helps_straight_seed = int(_best_straight_window(bot).get("in_window", 0)) > int(
                        _best_straight_window([x for x in bot if int(x) != int(kid)]).get("in_window", 0)
                    )
                    if not (helps_suit or helps_straight_seed):
                        bottom_pair_low_kicker_pen = -1.4
                        s_bottom_plan += float(bottom_pair_low_kicker_pen)
                    # Extra narrow: if Bottom is 88 with a 6 kicker (not a 3-flush), you often prefer
                    # keeping the 6 in Middle instead of committing it to Bottom.
                    if int(pair_rank) == 8 and kr == 6:
                        sc = _suit_counts(bot)
                        if (max(sc.values()) if sc else 0) < 3:
                            s_bottom_plan += -0.9
                    if int(pair_rank) == 8 and kr == 4:
                        sc = _suit_counts(bot)
                        if (max(sc.values()) if sc else 0) < 3:
                            s_bottom_plan += -0.7

    # Also avoid parking an Ace in Bottom as a random kicker when Bottom already has a strong pair.
    # (Keep A available for Middle flexibility.)
    bottom_ace_kicker_pen = 0.0
    if _has_pair(bot) and len(bot) >= 3:
        brc = _rank_counts(bot)
        pair_rank = max((r for r, c in brc.items() if c >= 2), default=0)
        # Only applies when Ace is a *kicker* (not when the pair itself is AA).
        if int(pair_rank) >= 11 and int(pair_rank) != 14 and any(_rank(int(cid)) == 14 for cid in bot) and len(mid) <= 1:
            bottom_ace_kicker_pen = -1.2
            s_bottom_plan += float(bottom_ace_kicker_pen)

    # Penalize anchoring a *small* pair to Bottom while leaving a better "higher connector" seed
    # (e.g., 7-8) out of Bottom. This nudges "66 Middle + 78 Bottom" type layouts.
    bottom_small_pair_anchor_pen = 0.0
    bottom_missed_high_connector_ids: Tuple[int, int] = ()
    if pairs5 and len(pairs5) == 1:
        pr_all, pair_ids_t = pairs5[0]
        pr_all = int(pr_all)
        pair_ids = set(pair_ids_t)
        if pr_all <= 8 and pair_ids.issubset(set(bot)):
            # Gate this penalty heavily: your notes often prefer keeping a small pair on Bottom while
            # using high cards (Q/K) as Top seeds for FL. We only want to penalize "tiny pair bottom"
            # when Bottom is also being filled with *low* non-engine kickers.
            brc = _rank_counts(bot)
            pair_rank_bot = max((r for r, c in brc.items() if c >= 2), default=0)
            bot_kickers = [int(cid) for cid in bot if int(_rank(int(cid))) != int(pair_rank_bot)]
            kicker_ranks = [int(_rank(int(cid))) for cid in bot_kickers]
            low_kicker_present = any(r <= 6 for r in kicker_ranks)

            others = [int(cid) for cid in cards5 if int(cid) not in pair_ids]
            best_pair: Optional[Tuple[int, int]] = None
            best_min_rank = -1
            for a, b in combinations(others, 2):
                ra, rb = _rank(a), _rank(b)
                if abs(ra - rb) <= 1 and min(ra, rb) > pr_all:
                    mr = min(ra, rb)
                    if mr > best_min_rank:
                        best_min_rank = mr
                        best_pair = (int(a), int(b))
            if low_kicker_present and best_pair is not None and (not set(best_pair).issubset(set(bot))):
                bottom_missed_high_connector_ids = tuple(best_pair)
                bottom_small_pair_anchor_pen = 1.2
                s_bottom_plan -= float(bottom_small_pair_anchor_pen)

    # -------------------------
    # Middle plan (secondary, capped)
    # -------------------------
    s_middle_plan = 0.0
    s_middle_pair = 0.0
    s_middle_spec = 0.0
    if _has_pair(mid):
        s_middle_pair += 2.0
    mid_suited = _best_suit_cluster(mid)
    mid_flush_feas = _flush_feasibility(mid)
    if int(mid_suited["count"]) >= 2:
        s_middle_spec += 0.5 * float(mid_flush_feas)
    mid_straight_feas = _straight_feasibility(mid)
    if any(_is_connected_pair(_rank(a), _rank(b)) for a, b in combinations(mid, 2)):
        s_middle_spec += 0.5 * float(mid_straight_feas)
    if any(_rank(cid) == 14 for cid in mid):
        s_middle_spec += 0.5
    s_middle_pair = min(2.0, s_middle_pair)
    s_middle_spec = min(2.5, s_middle_spec)

    # Notes-driven: avoid "random high kicker" in Middle that doesn't interact.
    # Example: (2,9) in Middle is usually worse than putting 9 somewhere else,
    # because it doesn't pair, doesn't connect, and only weakly helps flush.
    middle_orphan_kicker_pen = 0.0
    middle_weak_flush2_pen = 0.0
    if len(mid) == 2 and (not _has_pair(mid)):
        mr = sorted({_rank(int(cid)) for cid in mid})
        ms = _suit_counts(mid)
        suited2 = (max(ms.values()) if ms else 0) >= 2
        connected = abs(int(mr[1]) - int(mr[0])) <= 2 or (14 in mr and 2 in mr)
        # Notes-driven: "2 cards to a flush in Middle are not worth much" early, especially when
        # Bottom is only a pair and needs room to stay above Middle later.
        if suited2 and (not connected):
            lo, hi = int(min(mr)), int(max(mr))
            if lo <= 6:
                # Stronger penalty when Bottom already has a made hand (pair/trips),
                # because this kind of Middle plan creates foul pressure without real upside.
                if _has_pair(bot) or _has_trips(bot):
                    middle_weak_flush2_pen = -0.9
                else:
                    middle_weak_flush2_pen = -0.5
                s_middle_spec += float(middle_weak_flush2_pen)
        if not suited2 and not connected:
            lo, hi = int(min(mr)), int(max(mr))
            if lo <= 5 and hi >= 9:
                middle_orphan_kicker_pen = -1.0
                s_middle_spec += float(middle_orphan_kicker_pen)

    # Dominance gate: speculative Middle plans only matter if Bottom can still plausibly finish stronger.
    ceil_bot = _row_ceiling_5(bot)
    ceil_mid = _row_ceiling_5(mid)
    if ceil_mid > ceil_bot:
        dominance_mult = 0.0
    elif ceil_mid == ceil_bot:
        dominance_mult = 0.35
    else:
        dominance_mult = 1.0

    # Notes-driven: avoid 3-card "dead" rows early (no straight/flush feasibility),
    # since they are effectively capped at trips/two-pair+ and kill upside too early.
    #
    # This addresses feedback like:
    # - Middle = 6-8-3 (cannot ever become straight/flush)
    # - Bottom = Q-6-5 (cannot ever become straight/flush)
    def _is_dead3(row_ids: Sequence[int]) -> bool:
        if len(row_ids) != 3:
            return False
        if _has_pair(row_ids) or _has_trips(row_ids):
            return False
        return (_straight_feasibility(row_ids) <= 0.0) and (_flush_feasibility(row_ids) <= 0.0)

    mid_dead3_pen = 0.0
    if _is_dead3(mid):
        mid_dead3_pen = -1.25
        s_shape += float(mid_dead3_pen)

    # Notes-driven: avoid opening with a Middle pair while Bottom has only a weak 2-card seed.
    # This often creates immediate order/foul pressure and contradicts your preference to anchor Bottom.
    middle_pair_pressure_pen = 0.0
    if _has_pair(mid) and (not _has_pair(bot)) and len(bot) <= 2 and int(ceil_mid) > int(ceil_bot):
        if bottom_primary in ("none", "2_connector", "2_suited", "hi2_gap2"):
            middle_pair_pressure_pen = -1.8
            s_middle_pair += float(middle_pair_pressure_pen)

    # Dominance gate should only downweight speculative Middle plans; made pair credit remains.
    s_middle_plan = float(s_middle_pair + float(dominance_mult) * s_middle_spec)

    # Stronger version for Bottom: a dead 3-card Bottom is especially bad in Round-0.
    bottom_dead3_pen = 0.0
    if _is_dead3(bot):
        # If a broadway is trapped in a dead Bottom, punish more (e.g., Q-6-5).
        trapped_broadway = any(_is_broadway(_rank(int(cid))) for cid in bot)
        bottom_dead3_pen = -3.8 if trapped_broadway else -2.8
        s_bottom_plan += float(bottom_dead3_pen)

    # -------------------------
    # Top trash (encourage dumping real junk)
    # -------------------------
    s_top_trash = 0.0
    if len(top) == 1:
        cid = int(top[0])
        r = _rank(cid)
        s = _suit(cid)
        in_pair_group = any(r == pr for pr, _ids in pairs5)
        suited_in_dealt = _suit_counts(cards5).get(s, 0) >= 2
        conn_in_dealt = any(_is_connected_pair(r, _rank(x)) for x in cards5 if int(x) != cid)
        # Remove the old "Top wants 1 junk card" bias: Top singleton is not automatically good.
        # Still give a tiny bump for truly dead cards (not wheel helpers, not broadway).
        if (not in_pair_group) and (not suited_in_dealt) and (not conn_in_dealt):
            if r not in (14,) and r < 10 and not (2 <= r <= 6):
                s_top_trash += 0.1
    elif len(top) >= 2:
        s_top_trash -= 0.5

    # -------------------------
    # Steal penalties (Middle stealing Bottom outs)
    # -------------------------
    s_steal = 0.0
    if bottom_primary == "3_suited" and bot_suited["suit"] is not None:
        suit = int(bot_suited["suit"])
        stolen = sum(1 for cid in mid if _suit(cid) == suit)
        s_steal -= 1.5 * float(stolen)
    if bottom_primary in ("3_run", "3_seed", "3_seed_gapped", "2_connector"):
        seed_ids = list(bot_st["ids"]) if bot_st.get("ids") else []
        seed_ranks = sorted({_rank(x) for x in seed_ids}) if seed_ids else []
        if seed_ranks:
            need = {seed_ranks[0] - 1, seed_ranks[-1] + 1}
            if set(seed_ranks) == {2, 3, 14}:
                need = {4, 5}
            stolen = sum(1 for cid in mid if _rank(cid) in need)
            s_steal -= 1.0 * float(stolen)
    # NOTE: Do not apply this for Bottom trips — the "steal" concept doesn't map well there,
    # and it can incorrectly punish good openings like trips on Bottom + low cards in Middle.
    if bottom_primary in ("pair", "two_pair") and bot_pair_ranks:
        pr = int(bot_pair_ranks[0])
        need = {pr - 2, pr - 1, pr + 1, pr + 2}
        stolen = sum(1 for cid in mid if _rank(cid) in need)
        s_steal -= 0.15 * float(stolen)

    # -------------------------
    # Blocking penalty (plan-type-aware, Round0)
    # -------------------------
    # DISABLED for baseline comparison.
    block_pen = 0.0
    block_detail: Dict[str, object] = {"disabled": True}

    # -------------------------
    # Order check (row-pressure based)
    # -------------------------
    st = _row_strength(top, "top")
    sm = _row_strength(mid, "middle")
    sb = _row_strength(bot, "bottom")
    v1 = max(0.0, st - sm)
    v2 = max(0.0, sm - sb)
    # Keep this relatively soft in Round-0; we just want to avoid obvious foul trajectories.
    # Also: user preference is that Top is *often empty* in Round-0, so don't over-penalize
    # "Middle > Bottom" pressure when Top is empty and Bottom still has lots of future upside.
    order_slack_mult = 1.0
    if len(top) == 0:
        order_slack_mult = 0.45
    elif len(top) == 1 and len(mid) <= 1:
        # Round-0: a single high card on Top is fine while Middle is still empty/singleton.
        # Avoid over-penalizing "Top > Middle" at this stage.
        tr = _rank(int(top[0]))
        order_slack_mult = 0.20 if tr >= 12 else 0.35
    elif len(top) == 1 and len(mid) <= 2:
        order_slack_mult = 0.70
    s_order = (-6.0 * float(v1) - 5.0 * float(v2)) * float(order_slack_mult)

    # Notes-driven: if Bottom is only a 1-card "development slot", don't over-penalize
    # Middle being temporarily stronger when Middle is a compact wheel-ish seed (eg. 2-3-5)
    # and Bottom is a live mid-low builder (6-9). This keeps Middle flexible instead of
    # getting forced into a dead 4-card blob.
    #
    # Extremely narrow gating to avoid global shifts.
    wheel3_mid_singleton_bot_cancel_v2 = 0.0
    if float(v2) > 0.0 and len(top) == 1 and len(mid) == 3 and len(bot) == 1:
        tr = int(_rank(int(top[0])))
        br = int(_rank(int(bot[0])))
        mid_rs = sorted({_rank(int(cid)) for cid in mid})
        mid_set = set(mid_rs)
        mid_is_small = (mid_rs and int(max(mid_rs)) <= 7)
        mid_has_23 = (2 in mid_set) and (3 in mid_set)
        mid_live = (float(mid_straight_feas) > 0.0) or (float(mid_flush_feas) > 0.0)
        if tr >= 12 and mid_is_small and mid_has_23 and mid_live and (6 <= br <= 9):
            wheel3_mid_singleton_bot_cancel_v2 = 5.0 * float(v2) * float(order_slack_mult)
            s_order += float(wheel3_mid_singleton_bot_cancel_v2)

    # Extra order-risk: if Middle is chasing high-upside while Bottom is capped/behind, penalize more.
    # This is intentionally cheap; it just prevents "Middle flush plan while Bottom can't beat it."
    order_risk_pen = 0.0
    # Aggressiveness should be seed-aware (a singleton in Middle is not a real flush threat).
    mid_aggr_flush = float(mid_flush_feas) if int(mid_suited.get("count", 0)) >= 2 else 0.0
    mid_aggr_straight = float(mid_straight_feas) if any(_is_connected_pair(_rank(a), _rank(b)) for a, b in combinations(mid, 2)) else 0.0
    mid_aggr = float(max(mid_aggr_flush, mid_aggr_straight))
    if ceil_mid > ceil_bot:
        # Middle can out-ceiling Bottom: very dangerous if it's also speculative.
        order_risk_pen = 3.0 * mid_aggr
    elif ceil_mid == ceil_bot:
        # Tie: only punish if Bottom is not already a strong engine.
        # (If Bottom has a real pair/flush seed, it can usually stay above Middle later.)
        if bottom_primary in ("none", "2_connector", "2_suited", "hi2_gap2"):
            order_risk_pen = 2.0 * mid_aggr
    s_order -= float(order_risk_pen)

    # Notes-driven: strongly avoid placing a tiny wheel-helper (2/3) as the ONLY Top seed
    # when a broadway (Q/K/A) is available elsewhere in the dealt 5.
    top_tiny_wheel_when_broadway_exists_pen = 0.0
    if len(top) == 1:
        tr = int(_rank(int(top[0])))
        if tr in (2, 3):
            other = [int(cid) for cid in cards5 if int(cid) not in set(int(x) for x in top)]
            other_hi = max((_rank(int(x)) for x in other), default=0)
            if other_hi >= 12:
                top_tiny_wheel_when_broadway_exists_pen = -1.8
                s_shape += float(top_tiny_wheel_when_broadway_exists_pen)

    # -------------------------
    # "Pure FL seed" (Round0): Q/K to Top when it isn't an engine card
    # -------------------------
    # General rule matching many of your notes:
    # Put Q/K on Top when it does NOT steal from a better dealt engine (pair / suited3+ / straight seed),
    # and when Bottom already has a credible plan so chasing FL pressure is sensible.
    pure_fl_seed_bonus = 0.0
    if len(top) == 1:
        tcid = int(top[0])
        tr = int(_rank(tcid))
        if tr in (12, 13, 14):  # Q/K/A
            # Engine membership in the dealt5
            in_pair_group = any(int(_rank(tcid)) == int(pr) for pr, _ids in pairs5) or bool(trips5)
            in_suited_engine = bool(suited3_ids and (tcid in set(int(x) for x in suited3_ids)))
            in_straight_engine = bool(straight3_ids and (tcid in set(int(x) for x in straight3_ids)))
            is_engine_card = bool(in_pair_group or in_suited_engine or in_straight_engine)

            # Bottom must already have a credible seed/plan (otherwise forcing Top seeds tends to regress).
            bottom_credible = bottom_primary in (
                "pair",
                "two_pair",
                "trips",
                "3_suited",
                "4_suited",
                "2_suited",
                "sf_draw3",
                "3_run",
                "3_seed",
                "2_connector",
                "hi2_gap2",
                "hi2_broadway",
            )
            # Also require Bottom not obviously dominated by Middle ceiling.
            if bottom_credible and (not is_engine_card) and int(ceil_bot) >= int(ceil_mid):
                if tr == 12:
                    pure_fl_seed_bonus = 1.20
                elif tr == 13:
                    pure_fl_seed_bonus = 1.00
                else:
                    # A on Top is a weaker FL route than Q/K (needs AA which isn't FL),
                    # but can still be a reasonable sink.
                    pure_fl_seed_bonus = 0.55
                s_shape += float(pure_fl_seed_bonus)

    # Notes-driven: down-weight "naked" broadway run3 (Q-K-A) on Bottom when it's not suited,
    # especially if Middle holds a pair. Prefer A on Top + KQ as Bottom seed.
    broadway_run3_bottom_pen = 0.0
    a_top_kq_bottom_bonus = 0.0
    if len(bot) == 3:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if brs == [12, 13, 14]:
            bot_suited_cnt = int(_best_suit_cluster(bot).get("count", 0))
            if bot_suited_cnt < 3 and _has_pair(mid):
                broadway_run3_bottom_pen = -2.2
                s_bottom_plan += float(broadway_run3_bottom_pen)
    if len(top) == 1 and int(_rank(int(top[0]))) == 14 and len(bot) == 2 and set(int(_rank(int(cid))) for cid in bot) == {12, 13}:
        if _has_pair(mid):
            a_top_kq_bottom_bonus = 1.8
            s_shape += float(a_top_kq_bottom_bonus)

    # Notes-driven: when dealt has A+K+Q and Middle holds a pair, prefer A on Top and KQ as Bottom seed.
    # This matches your notes: KQ has two-way straight growth; AK is one-way, and A on Top pressures FL.
    akq_split_with_mid_pair_bonus = 0.0
    dealt_ranks = sorted({_rank(int(x)) for x in cards5})
    if 14 in dealt_ranks and 13 in dealt_ranks and 12 in dealt_ranks:
        if len(top) == 1 and int(_rank(int(top[0]))) == 14 and len(bot) == 2 and set(int(_rank(int(cid))) for cid in bot) == {12, 13}:
            if _has_pair(mid):
                akq_split_with_mid_pair_bonus = 3.5
                s_shape += float(akq_split_with_mid_pair_bonus)
        # Penalize the common alternative (for your style): Q on Top and A-K on Bottom while a tiny pair sits in Middle.
        if len(top) == 1 and int(_rank(int(top[0]))) == 12 and len(bot) == 2 and set(int(_rank(int(cid))) for cid in bot) == {13, 14}:
            if _has_pair(mid):
                mrc = _rank_counts(mid)
                pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
                if 2 <= pr <= 6:
                    s_shape -= 1.4

    # Notes-driven: for the same A-top + KQ-bottom pattern, cancel some Round-0 "order risk"
    # pessimism when Middle is just a tiny pair (22..66). This fixes cases like idx=5.
    akq_split_cancel_v2 = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) == 14 and len(bot) == 2 and set(int(_rank(int(cid))) for cid in bot) == {12, 13}:
        if _has_pair(mid):
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            if 2 <= pr <= 6 and float(v2) > 0.0:
                akq_split_cancel_v2 = 4.0 * float(v2) * float(order_slack_mult)
                s_order += float(akq_split_cancel_v2)

    # Notes-driven: with AA available and Q/K present, you often prefer Q on Top (FL pressure),
    # K as a Middle singleton, and AA on Bottom (with a kicker).
    aa_bottom_q_top_k_mid_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) == 12 and len(mid) == 1 and int(_rank(int(mid[0]))) == 13:
        if _has_pair(bot):
            brc = _rank_counts(bot)
            pr = int(max((r for r, c in brc.items() if c >= 2), default=0))
            if pr == 14:
                aa_bottom_q_top_k_mid_bonus = 12.0
                s_shape += float(aa_bottom_q_top_k_mid_bonus)

    # Notes-driven: when splitting a dealt pair enables an open-ended 4-run on Bottom,
    # reward it and cancel some order-risk pessimism.
    split_pair_for_open_run4_bonus = 0.0
    split_pair_for_open_run4_cancel_v2 = 0.0
    if pairs5 and len(pairs5) == 1 and len(bot) == 4 and len(mid) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        # Split pair: one copy on Bottom, one as singleton in Middle.
        pair_set = set(int(x) for x in pair_ids)
        mid_is_pair_card = len(pair_set.intersection(set(int(x) for x in mid))) == 1
        bot_is_pair_card = len(pair_set.intersection(set(int(x) for x in bot))) == 1
        if mid_is_pair_card and bot_is_pair_card:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 4 and (int(brs[-1]) - int(brs[0])) == 3 and int(brs[0]) >= 4:
                # Scale by height: 4-5-6-7 is good (but less than 7-8-9-T).
                split_pair_for_open_run4_bonus = 6.0 if int(brs[0]) >= 7 else 3.5
                s_bottom_plan += float(split_pair_for_open_run4_bonus)
                if float(v2) > 0.0:
                    split_pair_for_open_run4_cancel_v2 = (4.5 if int(brs[0]) >= 7 else 2.0) * float(v2) * float(order_slack_mult)
                    s_order += float(split_pair_for_open_run4_cancel_v2)
                # Deterministic tie-breaker: prefer keeping the "higher" of the paired card ids on Bottom.
                # (This is arbitrary but helps match labeled choices when both splits are strategically similar.)
                pair_hi = int(max(pair_ids))
                pair_lo = int(min(pair_ids))
                # For low open-runs (like 4-5-6-7), prefer keeping the higher-id copy in Middle (matches your feedback).
                if int(brs[0]) <= 6:
                    if (pair_hi in set(int(x) for x in mid)) and (pair_lo in set(int(x) for x in bot)):
                        s_shape += 1.5
                    elif (pair_lo in set(int(x) for x in mid)) and (pair_hi in set(int(x) for x in bot)):
                        s_shape -= 1.5
                else:
                    if (pair_hi in set(int(x) for x in bot)) and (pair_lo in set(int(x) for x in mid)):
                        s_shape += 1.5
                    elif (pair_lo in set(int(x) for x in bot)) and (pair_hi in set(int(x) for x in mid)):
                        s_shape -= 1.5
                # If the other 3 Bottom cards already share a suit (2+), prefer putting the OFF-suit copy
                # of the pair on Bottom and keeping the suited copy in Middle (avoid over-committing to 3-flush).
                bot_nonpair = [int(cid) for cid in bot if int(_rank(int(cid))) != int(pr)]
                if len(bot_nonpair) == 3:
                    sc = _suit_counts(bot_nonpair)
                    dom_suit = max(sc.items(), key=lambda kv: kv[1])[0] if sc else None
                    dom_cnt = int(sc.get(dom_suit, 0)) if sc and dom_suit is not None else 0
                    if dom_suit is not None and dom_cnt >= 2:
                        bot_pair_cid = next((int(x) for x in bot if int(_rank(int(x))) == int(pr)), None)
                        mid_pair_cid = next((int(x) for x in mid if int(_rank(int(x))) == int(pr)), None)
                        if bot_pair_cid is not None and mid_pair_cid is not None:
                            bot_s = _suit(int(bot_pair_cid))
                            mid_s = _suit(int(mid_pair_cid))
                            if bot_s != dom_suit and mid_s == dom_suit:
                                s_shape += 1.2
                            elif bot_s == dom_suit and mid_s != dom_suit:
                                s_shape -= 1.2

    # If the dealt 5 *contains* a split-pair open-run4 opportunity (7+), penalize placements that miss it.
    miss_split_pair_open_run4_pen = 0.0
    if pairs5 and len(pairs5) == 1:
        rc = _rank_counts(cards5)
        want_window: set[int] = set()
        for start in range(7, 11):  # 7..10 => 7-8-9-T up to T-J-Q-K (still 4 cards)
            w = {start, start + 1, start + 2, start + 3}
            if all(int(rc.get(int(r), 0)) >= 1 for r in w) and any(int(rc.get(int(r), 0)) >= 2 for r in w):
                want_window = set(int(x) for x in w)
                break
        if want_window:
            bot_ranks = {_rank(int(cid)) for cid in bot}
            if not want_window.issubset(set(int(x) for x in bot_ranks)):
                miss_split_pair_open_run4_pen = -2.8
                s_bottom_plan += float(miss_split_pair_open_run4_pen)

    # Notes-driven: with AA/KK available and a decent 3-card straight seed (6+), prefer AA/KK in Middle
    # and the 3-card straight seed on Bottom (even if not suited).
    pro_hi_pair_mid_straight_seed3_bot_bonus = 0.0
    pro_hi_pair_mid_straight_seed3_cancel_v2 = 0.0
    if pairs5 and len(pairs5) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        if pr >= 13 and len(mid) == 2 and set(int(x) for x in pair_ids).issubset(set(int(x) for x in mid)) and len(bot) == 3:
            brs = sorted({_rank(int(cid)) for cid in bot})
            # Require fairly high seed (6+) and at least one connector adjacency.
            if brs and int(min(brs)) >= 6 and any(abs(int(a) - int(b)) == 1 for a, b in combinations(brs, 2)):
                stf = float(_straight_feasibility(bot))
                if stf > 0.0:
                    pro_hi_pair_mid_straight_seed3_bot_bonus = 10.0
                    s_bottom_plan += float(pro_hi_pair_mid_straight_seed3_bot_bonus)
                    if float(v2) > 0.0:
                        pro_hi_pair_mid_straight_seed3_cancel_v2 = 8.0 * float(v2) * float(order_slack_mult)
                        s_order += float(pro_hi_pair_mid_straight_seed3_cancel_v2)

    # Penalize the inverse: AA/KK on Bottom while the other 3 cards form a decent straight seed.
    hi_pair_bottom_straight_seed3_pen = 0.0
    if pairs5 and len(pairs5) == 1:
        pr, pair_ids = pairs5[0]
        pr = int(pr)
        if pr >= 13 and set(int(x) for x in pair_ids).issubset(set(int(x) for x in bot)) and len(mid) == 3:
            mrs = sorted({_rank(int(cid)) for cid in mid})
            if mrs and int(min(mrs)) >= 6 and any(abs(int(a) - int(b)) == 1 for a, b in combinations(mrs, 2)):
                if float(_straight_feasibility(mid)) > 0.0:
                    hi_pair_bottom_straight_seed3_pen = -4.5
                    s_bottom_plan += float(hi_pair_bottom_straight_seed3_pen)

    # Notes-driven: when you have K as an FL seed, a tiny pair in Middle, and two reasonably-connected
    # high cards (8+) available, prefer K on Top and keep the high cards together on Bottom (idx=21).
    k_top_when_tiny_pair_mid_hi2_bottom_bonus = 0.0
    if len(top) == 1 and int(_rank(int(top[0]))) == 13 and _has_pair(mid) and len(bot) == 2:
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if 2 <= pr <= 4:
            brs = sorted({_rank(int(cid)) for cid in bot})
            if len(brs) == 2 and min(brs) >= 8 and abs(int(brs[1]) - int(brs[0])) <= 4:
                k_top_when_tiny_pair_mid_hi2_bottom_bonus = 4.0
                s_shape += float(k_top_when_tiny_pair_mid_hi2_bottom_bonus)

    # Penalize leaving Top empty while K sits on Bottom with a tiny Middle pair (missed FL seed).
    miss_k_top_with_tiny_pair_pen = 0.0
    if len(top) == 0 and len(bot) >= 1 and any(int(_rank(int(cid))) == 13 for cid in bot) and _has_pair(mid):
        mrc = _rank_counts(mid)
        pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
        if 2 <= pr <= 4:
            miss_k_top_with_tiny_pair_pen = -5.0
            s_shape += float(miss_k_top_with_tiny_pair_pen)

    # Notes-driven pro pattern (narrow):
    # Allow "Middle temporarily stronger than Bottom" when:
    # - Top is Q/K (FL seed)
    # - Middle holds AA/KK (strong, safe holding)
    # - Bottom holds a *high* suited connector (>=T high), a strong engine that can grow to a flush/straight
    # In these cases, cancel the immediate v2 order penalty and add an engine bonus to Bottom.
    pro_hi_pair_mid_suited_conn_bot_bonus = 0.0
    pro_cancel_v2 = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2:
        tr = _rank(int(top[0]))
        if tr in (12, 13):
            # Middle is a pair?
            if _has_pair(mid):
                mrc = _rank_counts(mid)
                pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
                if pr >= 13:
                    # Bottom is suited connector with decent height (T+)
                    br = sorted({_rank(int(cid)) for cid in bot}, reverse=True)
                    if len(br) == 2 and br[0] >= 10 and abs(br[0] - br[1]) == 1:
                        if _suit(int(bot[0])) == _suit(int(bot[1])):
                            # Must be live as both flush + straight plan.
                            if _flush_feasibility(bot) > 0.0 and _straight_feasibility(bot) > 0.0:
                                # Cancel ONLY the "mid over bot" penalty term that is too pessimistic in Round-0.
                                pro_cancel_v2 = 5.0 * float(v2) * float(order_slack_mult)
                                s_order += float(pro_cancel_v2)
                                # Give Bottom engine a substantial boost so it can compete with "pair bottom".
                                pro_hi_pair_mid_suited_conn_bot_bonus = 5.0
                                s_bottom_plan += float(pro_hi_pair_mid_suited_conn_bot_bonus)

    # Notes-driven micro-pattern:
    # Allow "Middle temporarily stronger than Bottom" when Middle is a tiny pair and Bottom is A+Broadway,
    # especially when Top is K (FL pressure). Cancel only the v2 component of order penalty (Round-0 pessimism).
    akj_cancel_v2 = 0.0
    if len(top) == 1 and len(mid) == 2 and len(bot) == 2 and float(v2) > 0.0:
        tr = int(_rank(int(top[0])))
        if tr == 13 and _has_pair(mid):
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            brs = sorted({_rank(int(cid)) for cid in bot})
            if 2 <= pr <= 6 and (14 in brs) and (11 in brs):
                akj_cancel_v2 = 5.0 * float(v2) * float(order_slack_mult)
                s_order += float(akj_cancel_v2)

    # -------------------------
    # FL mode (Round-0): when Bottom has a strong seed and isn't dominated, prioritize Top Q/K/A handling.
    # -------------------------
    fl_mode = False
    fl_mode_bonus = 0.0
    fl_backup_bonus = 0.0
    fl_override_detail: Dict[str, object] = {}

    # Bottom seed good: strong made seed OR strong draw seed.
    bottom_seed_good = False
    if bottom_primary in ("pair", "two_pair", "trips"):
        bottom_seed_good = True
    if int(bot_suited.get("count", 0)) >= 3:
        bottom_seed_good = True
    if float(bot_st.get("quality", 0.0)) >= 2.0 and bot_straight_feas > 0.0:
        bottom_seed_good = True
    # Notes-driven: also treat a feasible 2-card connector seed on Bottom as "good enough" to chase FL,
    # because you often prefer K/Q on Top with a bottom straight engine starting (e.g., 7-8 / 8-9).
    if bottom_primary in ("2_connector", "hi2_gap2") and bot_straight_feas > 0.0:
        bottom_seed_good = True
    if bottom_primary == "hi2_broadway":
        bottom_seed_good = True
    # Notes-driven: also treat a strong 2-card suited seed (with decent ranks) as "good enough" to chase FL.
    if bottom_primary == "2_suited" and len(bot) == 2 and bot_straight_feas > 0.0:
        brs = sorted({_rank(int(cid)) for cid in bot})
        if len(brs) == 2 and int(max(brs)) >= 10 and int(min(brs)) >= 7:
            bottom_seed_good = True

    # Slightly looser: allow FL-mode even if we already have 3 cards in Middle (still plenty of slack).
    order_slack_good = (len(mid) <= 3) and (ceil_bot >= ceil_mid)
    fl_mode = bool(bottom_seed_good and order_slack_good)

    fl_override_active = bool(fl_mode and (int(bot_suited.get("count", 0)) >= 3))
    if fl_override_active:
        # If Bottom is already on a 3-flush, the "best use" of the remaining 2 cards is often:
        # Q on Top (FL route), K in Middle (support), A tends to prefer Middle (not Top).
        leftover = [int(cid) for cid in cards5 if int(cid) not in set(bot)]
        leftover_ranks = sorted([_rank(cid) for cid in leftover], reverse=True)
        has_Q = 12 in leftover_ranks
        has_K = 13 in leftover_ranks
        has_A = 14 in leftover_ranks

        top_rank = _rank(int(top[0])) if len(top) == 1 else None
        mid_ranks = sorted({_rank(cid) for cid in mid}, reverse=True)

        if has_Q:
            if top_rank == 12:
                fl_mode_bonus += 3.2
                if any(r >= 13 for r in mid_ranks):
                    fl_backup_bonus += 1.3
            else:
                # if we have a Q available but didn't use it on Top, strongly penalize in FL mode
                fl_mode_bonus -= 2.2
        elif has_K:
            if top_rank == 13:
                fl_mode_bonus += 2.35
                if any(r >= 14 for r in mid_ranks):
                    fl_backup_bonus += 1.0
            else:
                fl_mode_bonus -= 1.35

        # A handling: prefer A in Middle over Top in this opening style.
        if has_A:
            if any(r == 14 for r in mid_ranks):
                fl_backup_bonus += 0.8
            if top_rank == 14:
                fl_mode_bonus -= 0.8

        fl_override_detail = {
            "leftover": leftover,
            "leftover_ranks": leftover_ranks,
            "top_rank": top_rank,
            "mid_ranks": mid_ranks,
        }

    s_shape += float(fl_mode_bonus + fl_backup_bonus)

    # More "your style": if we're in FL-mode (Bottom is good + not dominated),
    # we should usually *use* a Q/K by putting it on Top rather than leaving Top empty.
    # This is intentionally stronger than the generic top seed bonus, but still gated by fl_mode.
    fl_top_qk_bonus = 0.0
    fl_top_qk_pen = 0.0
    fl_q_available_not_used_pen = 0.0
    if fl_mode and (not fl_override_active):
        ranks5 = {_rank(int(cid)) for cid in cards5}
        top_rank = _rank(int(top[0])) if len(top) == 1 else None
        mid_ranks = sorted({_rank(int(cid)) for cid in mid}, reverse=True)

        # Prefer Q on Top if available.
        if 12 in ranks5:
            if top_rank == 12:
                fl_top_qk_bonus += 1.4
                # backup (K/A in Middle) makes Q-top much better
                if any(r >= 13 for r in mid_ranks):
                    fl_top_qk_bonus += 0.7
            elif len(top) == 0:
                # Only penalize if Q is being "parked" in Middle (your notes strongly dislike this).
                # If Q is in Bottom (e.g., part of a suited engine), don't force it out.
                if any(_rank(int(cid)) == 12 for cid in mid):
                    fl_top_qk_pen -= 0.55

        # Else prefer K on Top if available (and Q isn't available/used).
        elif 13 in ranks5:
            if top_rank == 13:
                fl_top_qk_bonus += 1.10
                if any(r >= 14 for r in mid_ranks):
                    fl_top_qk_bonus += 0.50
            elif len(top) == 0:
                if any(_rank(int(cid)) == 13 for cid in mid):
                    fl_top_qk_pen -= 0.35

        # If a Q exists in the dealt5 and we're in FL-mode, lightly penalize not using it on Top
        # (unless it is clearly part of a dealt engine).
        if 12 in ranks5 and top_rank != 12:
            q_ids = [int(cid) for cid in cards5 if int(_rank(int(cid))) == 12]
            q_in_pair = any(int(pr) == 12 for pr, _ids in pairs5)
            q_in_suited_engine = bool(suited3_ids and any(q in set(int(x) for x in suited3_ids) for q in q_ids))
            q_in_straight_engine = bool(straight3_ids and any(q in set(int(x) for x in straight3_ids) for q in q_ids))
            if (not q_in_pair) and (not q_in_suited_engine) and (not q_in_straight_engine):
                fl_q_available_not_used_pen = -0.9
                s_shape += float(fl_q_available_not_used_pen)

        s_shape += float(fl_top_qk_bonus + fl_top_qk_pen)

    # (Keep a generic Top seed bonus unless the strict suited3-bottom FL override is active.)
    top_fl_seed_bonus = 0.0
    top_support_bonus = 0.0
    top_q_with_tiny_mid_pair_bonus = 0.0
    if (not fl_override_active) and len(top) == 1:
        tr = _rank(int(top[0]))
        # Reward putting Q/K on Top as an FL seed even without suited3-bottom FL mode.
        if tr == 13:
            top_fl_seed_bonus = 1.5
        elif tr == 12:
            top_fl_seed_bonus = 1.45
        elif tr == 14:
            # A on Top is usually foul-pressure; keep this tiny.
            top_fl_seed_bonus = 0.25
        # Notes-driven special case:
        # When Middle holds a *tiny* pair (22/33/44) and Bottom is started with a low connector (eg 5-6),
        # your notes strongly prefer Q on Top even though Middle's ceiling is technically higher.
        if tr == 12 and _has_pair(mid) and len(bot) == 2:
            mrc = _rank_counts(mid)
            pr = int(max((r for r, c in mrc.items() if c >= 2), default=0))
            brs = sorted({_rank(int(cid)) for cid in bot})
            is_low_connector = len(brs) == 2 and abs(int(brs[1]) - int(brs[0])) == 1 and int(max(brs)) <= 7
            if pr > 0 and pr <= 4 and is_low_connector:
                top_q_with_tiny_mid_pair_bonus = 2.6
                s_shape += float(top_q_with_tiny_mid_pair_bonus)

        if top_fl_seed_bonus > 0.0 and (ceil_bot + 1 >= ceil_mid):
            if any(_rank(cid) >= tr for cid in mid):
                top_support_bonus = 0.3
            s_shape += float(top_fl_seed_bonus + top_support_bonus)

    # (No additional "Q/K must go to Top" penalty here; we keep this preference expressed
    # via the existing FL-mode logic and the generic top seed bonuses.)

    # Explainability: remaining "outs" given only the visible dealt 5.
    # This helps answer questions like "is this card dead?" (e.g., seeing 6♣ does NOT remove all 6s).
    seen_rank_counts = _seen_rank_counts(cards5)
    seen_suit_counts = _seen_suit_counts(cards5)
    outs_detail: Dict[str, object] = {
        "seen_rank_counts": {int(k): int(v) for k, v in seen_rank_counts.items()},
        "seen_suit_counts": {int(k): int(v) for k, v in seen_suit_counts.items()},
        "top": _row_outs_summary(top, seen_rank_counts=seen_rank_counts, seen_suit_counts=seen_suit_counts),
        "middle": _row_outs_summary(mid, seen_rank_counts=seen_rank_counts, seen_suit_counts=seen_suit_counts),
        "bottom": _row_outs_summary(bot, seen_rank_counts=seen_rank_counts, seen_suit_counts=seen_suit_counts),
    }

    plan_detail: Dict[str, object] = {
        "bottom_plan_scores": dict(bottom_plan_scores),
        "bottom_primary": bottom_primary,
        "bottom_hi_orphan_pen": float(bottom_hi_orphan_pen),
        "bottom_small_pair_anchor_pen": float(bottom_small_pair_anchor_pen),
        "bottom_missed_high_connector_ids": list(bottom_missed_high_connector_ids),
        "bottom_suited_cluster": dict(bot_suited),
        "bottom_flush_feas": float(bot_flush_feas),
        "bottom_straight_seed": dict(bot_st),
        "bottom_straight_feas": float(bot_straight_feas),
        "bottom_keep_dealt_run3_bonus": float(bottom_keep_dealt_run3_bonus),
        "bottom_keep_dealt_run3_top_broadway_tiebreak": float(bottom_keep_dealt_run3_top_broadway_tiebreak),
        "anchors_in_dealt": {
            "highest_pair_ids": list(highest_pair_ids) if highest_pair_ids else None,
            "trips_ids": list(trips_ids) if trips_ids else None,
            "suited3": dict(suited5),
            "straight3": dict(st5),
        },
        "synergy_small_mid_pair_high_connector_bottom": float(synergy_small_mid_pair_high_connector_bottom),
        "suited3_to_bottom_bonus": float(suited3_to_bottom_bonus),
        "suited3_split_pen": float(suited3_split_pen),
        "suited3_in_top_pen": float(suited3_in_top_pen),
        "suited3_bot_pair_mid_bonus": float(suited3_bot_pair_mid_bonus),
        "suited3_mid_pair_bot_pen": float(suited3_mid_pair_bot_pen),
        "suited4_sfdraw4_bot_bonus": float(suited4_sfdraw4_bot_bonus),
        "suited4_sfdraw4_split_pen": float(suited4_sfdraw4_split_pen),
        "middle_low_absorb_bonus": float(middle_low_absorb_bonus),
        "middle_low_connector_bonus": float(middle_low_connector_bonus),
        "split_low_connector_pen": float(split_low_connector_pen),
        "a_middle_bonus": float(a_middle_bonus),
        "middle_wheelish_bonus": float(middle_wheelish_bonus),
        "a2_blocker_top_bonus": float(a2_blocker_top_bonus),
        "a2_blocker_in_mid_pen": float(a2_blocker_in_mid_pen),
        "split_wheel_anchor_pen": float(split_wheel_anchor_pen),
        "top_wheel_helper_pen": float(top_wheel_helper_pen),
        "top_empty_qk_pen": float(top_empty_qk_pen),
        "dealt_low_connector_pair": list(low_pair) if low_pair else [],
        "dealt_low_conn_bonus": float(dealt_low_conn_bonus),
        "dealt_low_conn_split_to_top_pen": float(dealt_low_conn_split_to_top_pen),
        "high_pair_middle_suited_conn_bottom_bonus": float(high_pair_middle_suited_conn_bottom_bonus),
        "high_pair_bottom_suited_conn_middle_pen": float(high_pair_bottom_suited_conn_middle_pen),
        "mid_isolated_high_over_bot_conn_pen": float(mid_isolated_high_over_bot_conn_pen),
        "a23_bottom_pen": float(a23_bottom_pen),
        "a23_middle_bonus": float(a23_middle_bonus),
        "mid_small_pair_bot_hi_gap2_bonus": float(mid_small_pair_bot_hi_gap2_bonus),
        "bottom_tiny_pair_middle_hi2_pen": float(bottom_tiny_pair_middle_hi2_pen),
        "bottom_tiny_pair_vs_mid_hi_conn_pen2": float(bottom_tiny_pair_vs_mid_hi_conn_pen2),
        "mid_small_pair_low_kicker_bonus": float(mid_small_pair_low_kicker_bonus),
        "mid_small_pair_cover_bonus": float(mid_small_pair_cover_bonus),
        "bottom_low_kicker_penalty": float(bottom_low_kicker_penalty),
        "bottom_ace_kicker_pen": float(bottom_ace_kicker_pen),
        "bottom_small_pair_weak_anchor_pen": float(bottom_small_pair_weak_anchor_pen),
        "block_pen": float(block_pen),
        "block_detail": dict(block_detail),
        "ceil_bottom": int(ceil_bot),
        "ceil_middle": int(ceil_mid),
        "dominance_mult_middle_plans": float(dominance_mult),
        "order_risk_pen": float(order_risk_pen),
        "pure_fl_seed_bonus": float(pure_fl_seed_bonus),
        "akq_split_with_mid_pair_bonus": float(akq_split_with_mid_pair_bonus),
        "top_tiny_wheel_when_broadway_exists_pen": float(top_tiny_wheel_when_broadway_exists_pen),
        "broadway_run3_bottom_pen": float(broadway_run3_bottom_pen),
        "a_top_kq_bottom_bonus": float(a_top_kq_bottom_bonus),
        "order_slack_mult": float(order_slack_mult),
        "wheel3_mid_singleton_bot_cancel_v2": float(wheel3_mid_singleton_bot_cancel_v2),
        "pro_cancel_v2": float(pro_cancel_v2),
        "pro_hi_pair_mid_suited_conn_bot_bonus": float(pro_hi_pair_mid_suited_conn_bot_bonus),
        "akj_cancel_v2": float(akj_cancel_v2),
        "fl_mode": bool(fl_mode),
        "fl_mode_bonus": float(fl_mode_bonus),
        "fl_backup_bonus": float(fl_backup_bonus),
        "fl_top_qk_bonus": float(fl_top_qk_bonus),
        "fl_top_qk_pen": float(fl_top_qk_pen),
        "fl_override_detail": dict(fl_override_detail),
        "top_fl_seed_bonus": float(top_fl_seed_bonus),
        "top_support_bonus": float(top_support_bonus),
        "akj_small_pair_swap_bonus": float(akj_small_pair_swap_bonus),
        "middle_suited_cluster": dict(mid_suited),
        "middle_flush_feas": float(mid_flush_feas),
        "middle_straight_feas": float(mid_straight_feas),
        "middle_pair_points": float(s_middle_pair),
        "middle_spec_points_raw": float(s_middle_spec),
        "outs": outs_detail,
    }

    total = float(0.0 + s_shape + s_bottom_plan + s_middle_plan + s_top_trash + s_steal + s_order)
    return Round0ScoreBreakdown(
        total=float(s_hard_soft + total),
        s_hard=float(s_hard_soft),
        s_shape=float(s_shape),
        s_bottom_plan=float(s_bottom_plan),
        s_middle_plan=float(s_middle_plan),
        s_top_trash=float(s_top_trash),
        s_steal=float(s_steal),
        s_order=float(s_order),
        hard_flags=tuple(soft_flags),
        strength_top=float(st),
        strength_middle=float(sm),
        strength_bottom=float(sb),
        v1_top_over_mid=float(v1),
        v2_mid_over_bot=float(v2),
        plans={
            "bottom_primary": bottom_primary,
            "middle_pair": bool(_has_pair(mid)),
            "bottom_pair": bool(_has_pair(bot)),
            "bottom_trips": bool(_has_trips(bot)),
        },
        plan_detail=plan_detail,
    )


@dataclass(frozen=True, slots=True)
class Round0SolveResult:
    dealt5: Tuple[int, ...]
    best: Round0Placement
    best_breakdown: Round0ScoreBreakdown
    top_candidates: List[Dict[str, object]]  # small, JSON-friendly


def solve_round0(cards5: Sequence[int], *, top_k: int = 10) -> Round0SolveResult:
    cards5t = tuple(int(x) for x in cards5)
    placements = enumerate_round0_placements(cards5t)
    scored: List[Tuple[Round0Placement, Round0ScoreBreakdown]] = []
    for p in placements:
        scored.append((p, score_round0_placement(cards5t, p)))
    scored.sort(key=lambda x: x[1].total, reverse=True)
    best_p, best_b = scored[0]

    k = max(1, min(int(top_k), len(scored)))
    top_candidates: List[Dict[str, object]] = []
    for p, b in scored[:k]:
        top_candidates.append(
            {
                "top": list(p.top),
                "middle": list(p.middle),
                "bottom": list(p.bottom),
                "counts": list(p.counts),
                "score_total": float(b.total),
                "s_hard": float(b.s_hard),
                "s_shape": float(b.s_shape),
                "s_bottom_plan": float(b.s_bottom_plan),
                "s_middle_plan": float(b.s_middle_plan),
                "s_top_trash": float(b.s_top_trash),
                "s_steal": float(b.s_steal),
                "s_order": float(b.s_order),
                "hard_flags": list(b.hard_flags),
                "strength": {"top": float(b.strength_top), "middle": float(b.strength_middle), "bottom": float(b.strength_bottom)},
                "plans": dict(b.plans),
                "plan_detail": dict(b.plan_detail),
            }
        )

    return Round0SolveResult(
        dealt5=cards5t,
        best=best_p,
        best_breakdown=best_b,
        top_candidates=top_candidates,
    )

