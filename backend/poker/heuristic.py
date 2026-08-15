from __future__ import annotations

from math import comb as _comb
from typing import List, Sequence, Tuple

from backend.poker.cards import card_id_to_card
from backend.poker.eval5 import rank5_ids
from backend.poker.outs import flush_outs as _outs_flush, best_straight_outs_5row as _outs_straight


def _rank3_strength(card_ids: Sequence[int]) -> Tuple[int, int]:
    """
    Returns (category_rank, kicker_score)
    category_rank: 2=trips, 1=pair, 0=high
    kicker_score: base-15 encoding for tie-break within the category
    """
    if len(card_ids) != 3:
        raise ValueError("rank3 requires exactly 3 cards")
    ranks = sorted([card_id_to_card(cid).rank for cid in card_ids], reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        return 2, r1 * (15**2)
    if r1 == r2 or r2 == r3:
        pair = r2
        kicker = r1 if r1 != pair else r3
        return 1, pair * (15**2) + kicker
    # high card
    return 0, r1 * (15**2) + r2 * 15 + r3


def _tb_scalar_5(tb5: Tuple[int, int, int, int, int]) -> int:
    base = 15
    return tb5[0] * (base**4) + tb5[1] * (base**3) + tb5[2] * (base**2) + tb5[3] * base + tb5[4]


def _top_like_scalar_3_as_5(card_ids: Sequence[int]) -> int:
    """
    Encode the 3-card Top row into the SAME scalar space as eval5's HandRank.scalar:
      scalar = category*(15**5) + tb_scalar

    Category mapping for comparison purposes:
      high_card -> 0, pair -> 1, trips -> 3
    (matches OFC foul checking in backend/poker/ofc_scoring.py)
    """
    if len(card_ids) != 3:
        raise ValueError("top_like_scalar requires exactly 3 cards")
    ranks = sorted((card_id_to_card(cid).rank for cid in card_ids), reverse=True)
    r1, r2, r3 = ranks
    # trips
    if r1 == r2 == r3:
        cat = 3
        tb5 = (r1, 0, 0, 0, 0)
        return cat * (15**5) + _tb_scalar_5(tb5)
    # pair
    if r1 == r2 or r2 == r3:
        pair_rank = r2
        kicker = r1 if r1 != pair_rank else r3
        cat = 1
        tb5 = (pair_rank, kicker, 0, 0, 0)
        return cat * (15**5) + _tb_scalar_5(tb5)
    # high card
    cat = 0
    tb5 = (r1, r2, r3, 0, 0)
    return cat * (15**5) + _tb_scalar_5(tb5)


def _top_royalty(card_ids: Sequence[int]) -> int:
    if len(card_ids) != 3:
        return 0
    ranks = sorted([card_id_to_card(cid).rank for cid in card_ids], reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        return 10 + (r1 - 2)  # 222 ->10 ... AAA ->22
    if r1 == r2:
        pair = r1
        table = {
            7: 2,
            8: 3,
            9: 4,
            10: 5,
            11: 6,
            12: 7,
            13: 8,
            14: 9,
        }
        return table.get(pair, 0)
    return 0


def _mid_bot_royalty(card_ids: Sequence[int], row: str) -> int:
    if len(card_ids) != 5:
        return 0
    hand_class, hr = rank5_ids(card_ids)
    if row == "middle":
        table = {
            "straight": 4,
            "flush": 8,
            "full_house": 12,
            "quads": 20,
            "straight_flush": 30,
            "trips": 2,
        }
        return table.get(hand_class, 0)
    # bottom
    table = {
        "straight": 2,
        "flush": 4,
        "full_house": 6,
        "quads": 10,
        "straight_flush": 15,
    }
    return table.get(hand_class, 0)


def _class_rank_5(hand_class: str) -> int:
    # Higher is stronger.
    order = {
        "high_card": 0,
        "pair": 1,
        "two_pair": 2,
        "trips": 3,
        "straight": 4,
        "flush": 5,
        "full_house": 6,
        "quads": 7,
        "straight_flush": 8,
    }
    return order.get(hand_class, 0)


def _straight_possible(ranks: Sequence[int], slots_left: int) -> bool:
    if slots_left < 0:
        return False
    uniq = set(ranks)
    if 14 in uniq:
        uniq.add(1)  # wheel
    # A2345 (start=1) through TJQKA (start=10)
    for start in range(1, 11):
        need = {start + i for i in range(5)}
        if len(need - uniq) <= slots_left:
            return True
    return False


def _max_class_possible_5(cards: Sequence[int], slots_left: int) -> int:
    """
    Upper bound on best possible 5-card *hand class* reachable from a partial row,
    ignoring deck removal. Used only to avoid steering into inevitable fouls.
    """
    suits: dict[int, int] = {}
    ranks: dict[int, int] = {}
    for cid in cards:
        c = card_id_to_card(cid)
        suits[c.suit] = suits.get(c.suit, 0) + 1
        ranks[c.rank] = ranks.get(c.rank, 0) + 1

    max_suit = max(suits.values()) if suits else 0
    flush_possible = (max_suit + slots_left) >= 5
    straight_possible = _straight_possible(list(ranks.keys()), slots_left)

    counts = sorted(ranks.values(), reverse=True) if ranks else []
    best_count = counts[0] if counts else 0

    quads_possible = (best_count + slots_left) >= 4
    trips_possible = (best_count + slots_left) >= 3
    pair_possible = (best_count + slots_left) >= 2

    full_house_possible = False
    if trips_possible:
        other_counts = counts[1:] if len(counts) > 1 else []
        if any(c >= 2 for c in other_counts):
            full_house_possible = True
        else:
            full_house_possible = slots_left >= 2

    if flush_possible and straight_possible:
        return _class_rank_5("straight_flush")
    if quads_possible:
        return _class_rank_5("quads")
    if full_house_possible:
        return _class_rank_5("full_house")
    if flush_possible:
        return _class_rank_5("flush")
    if straight_possible:
        return _class_rank_5("straight")
    if trips_possible:
        return _class_rank_5("trips")

    # two-pair rough upper bound: at least two ranks can become pairs
    if ranks:
        pairish = sum(1 for c in ranks.values() if c >= 2) + (1 if slots_left >= 1 else 0)
        if pairish >= 2:
            return _class_rank_5("two_pair")

    if pair_possible:
        return _class_rank_5("pair")
    return _class_rank_5("high_card")


def _realistic_class_cap_5(cards: Sequence[int], slots_left: int) -> int:
    """
    A conservative (\"realistic\") upper bound on what class this row is trending toward,
    based on actual structure. Used to avoid overbuilding Middle when Bottom has no plan.
    """
    if slots_left < 0:
        return _class_rank_5("high_card")
    suits: dict[int, int] = {}
    ranks: dict[int, int] = {}
    for cid in cards:
        c = card_id_to_card(cid)
        suits[c.suit] = suits.get(c.suit, 0) + 1
        ranks[c.rank] = ranks.get(c.rank, 0) + 1

    max_suit = max(suits.values()) if suits else 0
    uniq = sorted(ranks.keys())
    best_count = max(ranks.values()) if ranks else 0
    pair_ranks = sum(1 for c in ranks.values() if c >= 2)

    # Made-ish / strong draws only.
    flush_draw = False
    if max_suit >= 4:
        flush_draw = True
    elif max_suit >= 3 and slots_left >= 2:
        flush_draw = True

    straight_draw = False
    if len(uniq) >= 3:
        span = uniq[-1] - uniq[0]
        # Require fairly tight span; this is conservative.
        if span <= 4 + max(0, slots_left - 1):
            straight_draw = True
    # Wheel support
    if 14 in uniq and 2 in uniq and 3 in uniq and (4 in uniq or 5 in uniq):
        straight_draw = True

    # Full house / quads only if already on that track.
    if best_count >= 4:
        return _class_rank_5("quads")
    if best_count >= 3 and (pair_ranks >= 2 or slots_left >= 2):
        # trips + pair already, or enough room to plausibly pair something
        return _class_rank_5("full_house")

    if flush_draw and straight_draw and max_suit >= 4:
        # Only call straight flush \"realistic\" if we're already 4-to-flush and straighty
        return _class_rank_5("straight_flush")
    if flush_draw:
        return _class_rank_5("flush")
    if straight_draw:
        return _class_rank_5("straight")
    if best_count >= 3:
        return _class_rank_5("trips")
    if pair_ranks >= 2:
        return _class_rank_5("two_pair")
    if best_count >= 2:
        return _class_rank_5("pair")
    return _class_rank_5("high_card")


def _potential_partial_5(cards: Sequence[int], slots_left: int, row: str) -> float:
    suits = {}
    ranks = {}
    for cid in cards:
        c = card_id_to_card(cid)
        suits[c.suit] = suits.get(c.suit, 0) + 1
        ranks[c.rank] = ranks.get(c.rank, 0) + 1
    max_suit = max(suits.values()) if suits else 0
    max_rank = max(ranks.values()) if ranks else 0

    pot = 0.0
    # Flush potential — provides routing signal for rollout inner policy and marginal
    # calculations. The outer policy (_score_deal_action) adds on top of this via
    # lookahead_target_score at full weight (1.0) for probability-weighted EV.
    if max_suit + slots_left >= 5:
        pot += 1.2 if row == "middle" else 0.8
    # Straight-ish potential (very rough)
    uniq = sorted(ranks.keys())
    if uniq:
        span = uniq[-1] - uniq[0]
        if span <= 4 + slots_left:
            pot += 1.0
    # Pair/trips option value
    if max_rank >= 2:
        pot += 0.8
    # Two-pair development value (important in OFC ordering and foul avoidance).
    # If we already have two distinct pairs (or better), that's meaningfully stronger than "one pair".
    pair_ranks = sum(1 for c in ranks.values() if c >= 2)
    if pair_ranks >= 2:
        pot += 1.0 if row == "bottom" else 0.9
    elif pair_ranks == 1 and slots_left >= 1 and any(c == 1 for c in ranks.values()):
        # One pair + a live singleton to pair up later has some value.
        pot += 0.35 if row == "bottom" else 0.30
    # High-card slack
    pot += (sum(uniq) / (14 * max(1, len(uniq)))) * 0.4
    return pot


def _potential_top(cards: Sequence[int], slots_left: int) -> float:
    ranks = {}
    for cid in cards:
        r = card_id_to_card(cid).rank
        ranks[r] = ranks.get(r, 0) + 1
    max_rank = max(ranks.values()) if ranks else 0
    pot = 0.0
    # option value for potential pair
    if max_rank >= 2:
        pot += 1.2
    # high card option
    if ranks:
        high = max(ranks.keys())
        if high >= 12:
            pot += 0.6
        pot += (high / 14.0) * 0.4
    # empty slots keep some slack
    pot += slots_left * 0.15
    return pot


def _stage_from_placed(n: int) -> str:
    """
    Rough street proxy based on cards placed:
    5 (after initial) -> early, 7/9 -> mid, 11/13 -> late
    """
    if n <= 7:
        return "early"
    if n <= 9:
        return "mid"
    return "late"


def _live_plans(top: Sequence[int], middle: Sequence[int], bottom: Sequence[int]) -> int:
    """
    Count how many distinct plans are alive: flush draw, straighty draw, pairish, fantasy seed.
    """
    def suit_draw(row: Sequence[int]) -> bool:
        suits: dict[int, int] = {}
        for cid in row:
            s = card_id_to_card(cid).suit
            suits[s] = suits.get(s, 0) + 1
        if not suits:
            return False
        m = max(suits.values())
        slots = 5 - len(row)
        return (m >= 2) and (m + slots) >= 5

    def straighty(row: Sequence[int]) -> bool:
        ranks = sorted({card_id_to_card(c).rank for c in row})
        if len(ranks) < 2:
            return False
        span = ranks[-1] - ranks[0]
        slots = 5 - len(row)
        return span <= 4 + slots

    def pairish(row: Sequence[int]) -> bool:
        counts: dict[int, int] = {}
        for cid in row:
            r = card_id_to_card(cid).rank
            counts[r] = counts.get(r, 0) + 1
        return (max(counts.values()) if counts else 0) >= 2

    def fantasy_seed(top: Sequence[int], middle: Sequence[int]) -> bool:
        # Loose: a single Q/K/A on top, or Ace in middle plus empty/weak top
        if len(top) == 1 and card_id_to_card(top[0]).rank >= 12:
            return True
        if (len(top) == 0 or (len(top) == 1 and card_id_to_card(top[0]).rank <= 10)):
            for cid in middle:
                if card_id_to_card(cid).rank == 14:
                    return True
        return False

    plans = set()
    if suit_draw(middle):
        plans.add("mid_flush")
    if suit_draw(bottom):
        plans.add("bot_flush")
    if straighty(middle):
        plans.add("mid_straight")
    if straighty(bottom):
        plans.add("bot_straight")
    if pairish(middle) or pairish(bottom):
        plans.add("pairs")
    if fantasy_seed(top, middle):
        plans.add("fantasy")
    return len(plans)


def evaluate_board(top: List[int], middle: List[int], bottom: List[int]) -> float:
    """
    Heuristic scalar for partial board. Higher is better.
    - Uses royalties when rows are full.
    - Adds potential bonuses for partial rows.
    - Penalizes ordering fouls when rows are complete.
    - Slightly biases progress bottom > middle > top to avoid early top overbuild.
    """
    # Top
    top_full = len(top) == 3
    if top_full:
        top_cat, top_tb = _rank3_strength(top)
        top_roy = _top_royalty(top)
        top_pot = 0.0
    else:
        top_cat, top_tb = (0, 0)
        top_roy = 0
        top_pot = _potential_top(top, 3 - len(top))

    # Middle
    mid_full = len(middle) == 5
    if mid_full:
        mid_class, mid_hr = rank5_ids(middle)
        mid_strength = mid_hr.scalar
        mid_roy = _mid_bot_royalty(middle, "middle")
        mid_pot = 0.0
        mid_suit_counts: dict[int, int] = {}
        for cid in middle:
            s = card_id_to_card(cid).suit
            mid_suit_counts[s] = mid_suit_counts.get(s, 0) + 1
        if mid_class != "flush":
            if mid_suit_counts and max(mid_suit_counts.values()) == 4:
                mid_pot -= 8.0  # penalty for breaking 4-flush at 5 cards in middle
    else:
        mid_class = None
        mid_strength = 0
        mid_roy = 0
        mid_pot = _potential_partial_5(middle, 5 - len(middle), "middle")

    # Bottom
    bot_full = len(bottom) == 5
    if bot_full:
        bot_class, bot_hr = rank5_ids(bottom)
        bot_strength = bot_hr.scalar
        bot_roy = _mid_bot_royalty(bottom, "bottom")
        bot_pot = 0.0
        # Penalty: if we reach 5 cards with 4-to-a-flush but missed it (max suit == 4, not a flush),
        # this was almost always a mistake.
        bot_suit_counts: dict[int, int] = {}
        for cid in bottom:
            s = card_id_to_card(cid).suit
            bot_suit_counts[s] = bot_suit_counts.get(s, 0) + 1
        if bot_class != "flush":
            if bot_suit_counts and max(bot_suit_counts.values()) == 4:
                bot_pot -= 10.0  # strong penalty for breaking a 4-flush at 5 cards
    else:
        bot_class = None
        bot_strength = 0
        bot_roy = 0
        bot_pot = _potential_partial_5(bottom, 5 - len(bottom), "bottom")

    # Foul checks (early bail-outs when two rows are complete)
    if mid_full and bot_full:
        if bot_strength <= mid_strength:
            return -6.0
    if top_full and mid_full:
        # IMPORTANT: compare in the same scalar space as eval5 (15**5 scale).
        top_like = _top_like_scalar_3_as_5(top)
        if mid_strength <= top_like:
            return -6.0
    if top_full and mid_full and bot_full:
        top_like = _top_like_scalar_3_as_5(top)
        if not (bot_strength > mid_strength > top_like):
            return -6.0

    score = float(top_roy + mid_roy + bot_roy)
    score += top_pot + mid_pot + bot_pot

    placed_total = len(top) + len(middle) + len(bottom)
    stage = _stage_from_placed(placed_total)

    # Live plans preservation (avoid giving up too early).
    plans_alive = _live_plans(top, middle, bottom)
    if stage == "early":
        if plans_alive >= 2:
            score += 2.0
        elif plans_alive <= 1:
            score -= 2.0
    elif stage == "mid":
        if plans_alive >= 2:
            score += 1.0
        elif plans_alive <= 1:
            score -= 1.0

    # ==========================================================================
    # Prevent Middle overbuilding that Bottom can't beat (foul driver: bot<=mid).
    # Structure-aware: 3-to-flush/straight in Middle is optionality, not a commitment.
    # Penalties spike only when Middle is more committed OR Bottom has few slots.
    # ==========================================================================

    # Stage scaling for mid>bot penalties
    if stage == "early":
        mid_pair_pen = 0.6  # lighter early to allow upside
    elif stage == "mid":
        mid_pair_pen = 0.85
    else:
        mid_pair_pen = 1.05  # tighten late

    # Compute Middle pair info
    mid_pair_ranks: dict[int, int] = {}
    for cid in middle:
        r = card_id_to_card(cid).rank
        mid_pair_ranks[r] = mid_pair_ranks.get(r, 0) + 1
    mid_max_count = max(mid_pair_ranks.values()) if mid_pair_ranks else 0
    mid_best_pair_rank = max((r for r, c in mid_pair_ranks.items() if c >= 2), default=0)
    mid_has_two_pair = sum(1 for c in mid_pair_ranks.values() if c >= 2) >= 2

    # Compute Bottom pair info
    bot_pair_ranks: dict[int, int] = {}
    for cid in bottom:
        r = card_id_to_card(cid).rank
        bot_pair_ranks[r] = bot_pair_ranks.get(r, 0) + 1
    bot_max_count = max(bot_pair_ranks.values()) if bot_pair_ranks else 0
    bot_best_pair_rank = max((r for r, c in bot_pair_ranks.items() if c >= 2), default=0)
    bot_has_two_pair = sum(1 for c in bot_pair_ranks.values() if c >= 2) >= 2

    # Strong Bottom draw detection (used to avoid over-penalizing "mid pair while bot unpaired").
    # We only treat TRUE 4-distinct-rank straight scaffolds as "strong" here.
    bot_uniq_ranks = sorted(bot_pair_ranks.keys())
    bot_has_strong_straight_draw4 = False
    if bot_max_count < 2 and len(bottom) >= 4 and len(bot_uniq_ranks) >= 4:
        span = int(bot_uniq_ranks[-1] - bot_uniq_ranks[0])
        if span <= 4:
            bot_has_strong_straight_draw4 = True

    # Strong Bottom flush draw detection (3+ to a flush with room left).
    # Used to avoid over-penalizing "mid pair while bot unpaired" when Bottom has a real engine.
    bot_has_strong_flush_draw3 = False
    bot_has_strong_flush_draw4 = False
    if bot_max_count < 2 and len(bottom) >= 3 and (not bot_full):
        bot_suits: dict[int, int] = {}
        for cid in bottom:
            s = card_id_to_card(cid).suit
            bot_suits[s] = bot_suits.get(s, 0) + 1
        mx = (max(bot_suits.values()) if bot_suits else 0)
        if mx >= 3:
            bot_has_strong_flush_draw3 = True
        if mx >= 4:
            bot_has_strong_flush_draw4 = True

    # -------------------------------------------------------------------------
    # PAIR vs PAIR comparison: If Middle has a pair and Bottom has a smaller pair
    # (or no pair), this is heading toward a foul.
    # -------------------------------------------------------------------------
    if mid_max_count >= 2 and not mid_full:
        # Middle is building a pair
        if bot_max_count >= 2:
            # Bottom also has a pair
            if mid_best_pair_rank > bot_best_pair_rank:
                # Middle's pair is higher than Bottom's pair - DANGER
                # Unless Bottom can make two-pair or better
                bot_slots = 5 - len(bottom)
                if bot_has_two_pair:
                    pass  # Bottom already has two-pair, it can beat Middle's pair
                elif bot_slots >= 2:
                    # Some chance to improve; keep this mild early
                    score -= 10.0 * mid_pair_pen
                elif bot_slots == 1:
                    # Very little room to improve
                    score -= 28.0 * mid_pair_pen
                else:
                    # Bottom is full and pair < Middle pair
                    score -= 60.0 * mid_pair_pen
        else:
            # Bottom has NO pair yet - Middle pair is very dangerous
            bot_slots = 5 - len(bottom)
            # Exception: if Bottom is already a strong 4-card straight draw, allow a small Middle pair
            # (this is a common Round1 pattern like: Middle pairs 55 while Bottom is 7-8-9-T).
            if (bot_has_strong_straight_draw4 and mid_best_pair_rank <= 7 and bot_slots <= 1) or (
                bot_has_strong_flush_draw4 and bot_slots <= 1
            ) or (bot_has_strong_flush_draw3 and mid_best_pair_rank <= 8 and bot_slots <= 2):
                pass
            elif bot_slots >= 3:
                score -= 1.5 * mid_pair_pen   # Still early, allow development
            elif bot_slots == 2:
                score -= 14.0 * mid_pair_pen
            elif bot_slots == 1:
                score -= 30.0 * mid_pair_pen
            else:
                score -= 80.0 * mid_pair_pen  # Bottom is full with no pair, Middle has pair

    # -------------------------------------------------------------------------
    # BONUS: Trips on Bottom is very strong (foul-proof against most Middles)
    # -------------------------------------------------------------------------
    if bot_max_count >= 3:
        score += 8.0  # Strong bonus for Bottom trips

    # -------------------------------------------------------------------------
    # CRITICAL: Trips in Middle (partial) while Bottom can't realistically reach
    # Full House or better.
    #
    # Trips in Middle requires Bottom to beat it (i.e., Bottom must be FH/flush/
    # straight/quads or higher).  If Bottom's realistic trajectory is below FH,
    # this is heading for a certain foul.
    # -------------------------------------------------------------------------
    if mid_max_count >= 3 and not mid_full:
        bot_real_cap = _realistic_class_cap_5(bottom, 5 - len(bottom))
        fh_rank = _class_rank_5("full_house")  # = 6
        if bot_real_cap < fh_rank:
            bot_slots = 5 - len(bottom)
            if bot_slots == 0:
                score -= 90.0   # Full bottom below FH while Middle has trips = certain foul
            elif bot_slots == 1:
                score -= 60.0   # One slot: very unlikely to escape
            elif bot_slots == 2:
                score -= 35.0   # Two slots: hard
            elif bot_slots == 3:
                score -= 18.0   # Three slots: still quite risky

    # -------------------------------------------------------------------------
    # CRITICAL: Middle has pair but Bottom has no pair - VERY dangerous
    # This is the most common foul pattern now.
    # -------------------------------------------------------------------------
    if mid_max_count >= 2 and bot_max_count < 2:
        bot_slots = 5 - len(bottom)
        # Exception: Bottom already has a strong 4-card straight draw; don't over-penalize a *small* Middle pair.
        if (bot_has_strong_straight_draw4 and mid_best_pair_rank <= 7 and bot_slots <= 1) or (
            bot_has_strong_flush_draw4 and bot_slots <= 1
        ) or (bot_has_strong_flush_draw3 and mid_best_pair_rank <= 8 and bot_slots <= 2):
            pass
        elif bot_slots == 0:
            # Bottom is full with no pair, Middle has pair = foul
            score -= 100.0 * mid_pair_pen
        elif bot_slots == 1:
            # Very little chance to pair up
            score -= 32.0 * mid_pair_pen
        elif bot_slots == 2:
            score -= 12.0 * mid_pair_pen
        else:
            score -= 3.0  # Early, still time to develop

    # -------------------------------------------------------------------------
    # BONUS: Strongly prefer Bottom pairs over Middle pairs
    # Bottom pair development should lead Middle pair development
    # -------------------------------------------------------------------------
    if bot_max_count >= 2:
        score += 5.0  # Reward Bottom pair (slightly toned down)
        if bot_has_two_pair:
            score += 4.0  # Extra for two-pair

    # -------------------------------------------------------------------------
    # TWO-PAIR on Middle when Bottom only has one pair
    # -------------------------------------------------------------------------
    if mid_has_two_pair and not mid_full:
        if bot_max_count >= 2 and not bot_has_two_pair:
            bot_slots = 5 - len(bottom)
            # Relax penalty when bottom has a realistic path to beat two-pair class.
            # Flush (5), straight (4), or trips (3) all beat two-pair (2) in OFC ordering.
            bot_realistic_cap = _realistic_class_cap_5(bottom, bot_slots)
            if bot_realistic_cap >= _class_rank_5("two_pair"):
                pass  # Bottom on track to beat two-pair via flush/straight/trips
            elif bot_slots >= 2:
                score -= 5.0  # Bottom might catch up
            elif bot_slots == 1:
                score -= 30.0
            else:
                score -= 60.0  # Bottom is full with one pair, Middle has two-pair

    # -------------------------------------------------------------------------
    # If Middle is locked in, Bottom must still be able to reach at least Middle's hand class.
    # -------------------------------------------------------------------------
    if mid_full and not bot_full and mid_class is not None:
        req_class_rank = _class_rank_5(mid_class)
        bot_max_class = _max_class_possible_5(bottom, 5 - len(bottom))
        if bot_max_class < req_class_rank:
            # This is an inevitable foul path
            score -= 50.0 + 5.0 * float(req_class_rank - bot_max_class)
        elif req_class_rank >= 3:
            # Middle is full with trips (or better). Even though _max_class_possible_5
            # says FH is technically reachable, check realistic trajectory.
            # If Bottom has only ≤ one pair with ≤ 2 slots, actually reaching FH
            # requires very specific draws — penalise proportionally.
            bot_slots_check = 5 - len(bottom)
            bot_rc_check = {}
            for cid in bottom:
                r = card_id_to_card(cid).rank
                bot_rc_check[r] = bot_rc_check.get(r, 0) + 1
            bot_tp_check = sum(1 for c in bot_rc_check.values() if c >= 2) >= 2
            bot_mult_check = max(bot_rc_check.values()) if bot_rc_check else 0
            if not bot_tp_check:
                if bot_slots_check == 0:
                    score -= 90.0   # Full bottom with pair-only, Middle has trips → foul
                elif bot_slots_check == 1:
                    score -= 60.0   # One slot: can only add one card, FH very unlikely
                elif bot_slots_check == 2:
                    score -= 40.0   # Two slots: pair + 2 random → FH needs specific draws

    # -------------------------------------------------------------------------
    # Risk-adjusted guard: don't overbuild Middle into a class Bottom can't beat.
    #
    # IMPORTANT: treat 3-to-a-flush / 3-to-a-straight in Middle as OPTIONALITY,
    # not "already too strong". Only start penalizing once Middle is more committed
    # (>=4 cards) or has a made-ish structure.
    # -------------------------------------------------------------------------
    if not mid_full and not bot_full:
        mid_cap = _realistic_class_cap_5(middle, 5 - len(middle))
        bot_cap = _realistic_class_cap_5(bottom, 5 - len(bottom))

        # Bottom plan strength proxy
        bot_suits_check = {}
        for cid in bottom:
            c = card_id_to_card(cid)
            bot_suits_check[c.suit] = bot_suits_check.get(c.suit, 0) + 1
        bot_flushy = (max(bot_suits_check.values()) if bot_suits_check else 0) >= 3
        uniqb = sorted(bot_pair_ranks.keys())
        bot_straighty = len(uniqb) >= 3 and (uniqb[-1] - uniqb[0]) <= 4
        bot_pairish = bot_max_count >= 2
        bot_plan = 1.0 if (bot_flushy or bot_straighty or bot_pairish) else 0.0

        cap_to_roy = {4: 4, 5: 8, 6: 12, 7: 20, 8: 30}
        mid_potential_roy = float(cap_to_roy.get(mid_cap, 0))

        # Soft-gate the penalty early so we don't destroy flush/straight draw valuation.
        mid_suit_max = 0
        if middle:
            ms: dict[int, int] = {}
            for cid in middle:
                s = card_id_to_card(cid).suit
                ms[s] = ms.get(s, 0) + 1
            mid_suit_max = max(ms.values())

        mid_is_just_draw = (len(middle) <= 3) and (mid_cap in (_class_rank_5("flush"), _class_rank_5("straight"))) and (mid_suit_max <= 3)

        bot_slots_left = 5 - len(bottom)

        # Pivot rule: if Bottom is nearly full and cannot realistically beat what Middle is
        # trending toward, stop "feeding" Middle's high-class plan too early.
        # NOTE: pivot_due_to_bottom_ceiling still fires even for pure draws (bottom has no
        # room left — the draw will complete soon and bottom can't catch up).
        pivot_due_to_bottom_ceiling = (
            (len(middle) == 3)
            and (bot_slots_left <= 1)
            and (stage != "early")
            and (mid_cap > bot_cap)
            and (mid_cap in (_class_rank_5("flush"), _class_rank_5("straight")))
        )

        if mid_cap > bot_cap and (
            ((len(middle) >= 4) and (not mid_is_just_draw))
            or pivot_due_to_bottom_ceiling
        ):
            gap = float(mid_cap - bot_cap)
            reward_discount = 1.0 - min(0.5, mid_potential_roy / 40.0)
            plan_discount = 0.6 if bot_plan > 0 else 1.0
            base_pen = (6.0 * gap) * reward_discount * plan_discount
            if pivot_due_to_bottom_ceiling:
                # Stronger penalty when bottom has almost no room left to catch up.
                base_pen *= 1.6
            score -= base_pen

    # Progress bias: encourage filling bottom/middle before top
    score += 0.08 * len(bottom)
    score += 0.06 * len(middle)
    score += 0.02 * len(top)

    # Suit cohesion: reward keeping suits together ONLY for 5-card rows (middle/bottom).
    # Top can never make a flush, so suit clustering there is noise.
    def suit_counts(ids: List[int]) -> dict:
        counts = {}
        for cid in ids:
            s = card_id_to_card(cid).suit
            counts[s] = counts.get(s, 0) + 1
        return counts

    top_suits = suit_counts(top)
    mid_suits = suit_counts(middle)
    bot_suits = suit_counts(bottom)

    if mid_suits and (max(mid_suits.values()) + (5 - len(middle))) >= 5:
        score += 0.55 * max(mid_suits.values())
    if bot_suits and (max(bot_suits.values()) + (5 - len(bottom))) >= 5:
        score += 0.60 * max(bot_suits.values())

    # Identify any suit with count >=2 in a 5-card row; penalize that suit appearing in other rows
    # (leaking flush potential). Ignore Top as a "dominant suit" source.
    dominant_suits = []
    for row_name, counts in (("middle", mid_suits), ("bottom", bot_suits)):
        for suit, c in counts.items():
            # only if a flush is still possible in that row
            slots_left = (5 - len(middle)) if row_name == "middle" else (5 - len(bottom))
            if c >= 2 and (c + slots_left) >= 5:
                dominant_suits.append((suit, row_name, c))

    for suit, dom_row, c in dominant_suits:
        for row_name, counts in (("top", top_suits), ("middle", mid_suits), ("bottom", bot_suits)):
            if row_name == dom_row:
                continue
            leak = counts.get(suit, 0)
            if leak:
                score -= 0.4 * leak * c  # penalize leaking flush potential

    # ==========================================================================
    # Risk control: building a very strong Top early causes lots of avoidable fouls.
    # We need to penalize BOTH:
    #   (a) Having a pair/trips on Top when complete
    #   (b) CREATING a pair/trips on Top before it's complete (the decision point!)
    # ==========================================================================

    # Compute middle support status (used for all Top risk checks)
    mid_ranks: dict[int, int] = {}
    for cid in middle:
        r = card_id_to_card(cid).rank
        mid_ranks[r] = mid_ranks.get(r, 0) + 1
    mid_has_pairish = (max(mid_ranks.values()) if mid_ranks else 0) >= 2
    mid_max_suit = max(mid_suits.values()) if mid_suits else 0
    mid_flush_draw = mid_max_suit >= 3
    uniq = sorted(set(mid_ranks.keys()))
    mid_straighty = len(uniq) >= 3 and (uniq[-1] - uniq[0]) <= 4
    mid_supported = (
        mid_has_pairish
        or mid_flush_draw
        or (len(middle) >= 3 and mid_straighty)
        or (len(middle) >= 4)
    )

    # Get middle's best pair rank (if any)
    mid_pair_rank = 0
    if mid_ranks:
        mid_pair_rank = max((r for r, c in mid_ranks.items() if c >= 2), default=0)

    # Compute top rank counts (for partial top too!)
    top_rank_counts: dict[int, int] = {}
    for cid in top:
        r = card_id_to_card(cid).rank
        top_rank_counts[r] = top_rank_counts.get(r, 0) + 1

    # Detect pair/trips on Top even if Top isn't full yet
    top_max_count = max(top_rank_counts.values()) if top_rank_counts else 0
    top_has_trips = top_max_count >= 3
    top_has_pair = top_max_count >= 2
    top_pair_rank_partial = 0
    if top_has_pair:
        top_pair_rank_partial = max((r for r, c in top_rank_counts.items() if c >= 2), default=0)

    # ---------------------------------------------------------------------
    # Penalize pair/trips on Top BEFORE Top is complete.
    # Penalties calibrated to be beatable by FL royalty EV (+FL_EV term below)
    # when middle is well-supported. Without this calibration, penalties of
    # -60 to -100 completely overwhelm QQ+ royalty EV of ~7-9 points.
    # ---------------------------------------------------------------------
    if not top_full and len(top) >= 2:
        if top_has_trips:
            # Trips on partial Top: still risky but FL EV can justify it
            if not mid_supported:
                score -= 60.0   # (was 100) Still heavy without support
            elif len(middle) <= 3:
                score -= 25.0   # (was 60) FL EV can overcome this when trips rank is high
            else:
                score -= 12.0   # (was 30) Late-stage mid support — trips can be kept
        elif top_has_pair:
            # FL-grade pairs (Q/K/A) have royalty EV of 7-9 — use much lighter penalties
            fl_pair = top_pair_rank_partial >= 12
            if mid_pair_rank >= top_pair_rank_partial:
                pass  # Middle already has a higher or equal pair — safe
            elif not mid_supported:
                score -= 12.0 if fl_pair else 40.0   # FL: 12 (was 40), non-FL: 40
            elif len(middle) <= 2:
                score -= 8.0 if fl_pair else 25.0    # FL: 8 (was 25), non-FL: 25
            elif len(middle) == 3:
                score -= 4.0 if fl_pair else 15.0    # FL: 4 (was 15), non-FL: 15 — EV ~7 wins
            else:
                score -= 2.0 if fl_pair else 6.0     # FL: 2 (was 6), non-FL: 6

    # ---------------------------------------------------------------------
    # Penalties when Top is complete (3 cards)
    # ---------------------------------------------------------------------
    if top_full:
        if top_cat == 2:  # trips on Top
            trip_rank = int(top_tb // (15**2))
            if trip_rank <= 11:  # <= J
                base = 50.0
            elif trip_rank <= 13:  # Q/K
                base = 35.0
            else:  # A
                base = 25.0

            if not mid_supported:
                score -= base
            elif len(middle) == 3:
                score -= 0.5 * base
            elif len(middle) == 4:
                score -= 0.25 * base

        elif top_cat == 1:  # pair on Top
            pair_rank = int(top_tb // (15**2))
            # FL-grade pairs locked on top: royalty EV justifies lighter ongoing penalties
            fl_pair = pair_rank >= 12

            # Don't lock a Top pair unless Middle can beat it.
            # FL pairs (Q/K/A) use heavily reduced penalties — the royalty payout justifies holding.
            if not mid_full:
                if mid_pair_rank >= pair_rank:
                    pass  # safe
                elif len(middle) <= 2 and not mid_supported:
                    score -= 15.0 if fl_pair else 40.0   # FL: 15 (was 40)
                elif len(middle) == 3 and not mid_supported:
                    score -= 10.0 if fl_pair else 25.0   # FL: 10 (was 25)
                elif len(middle) == 3 and mid_supported:
                    score -= 4.0 if fl_pair else 12.0    # FL: 4 (was 12) — royalty EV ~7 wins
                elif len(middle) == 4 and not mid_supported:
                    score -= 8.0 if fl_pair else 18.0    # FL: 8 (was 18)
                else:
                    score -= 2.0 if fl_pair else 5.0     # FL: 2 (was 5) — developed mid, safe

        # Flexibility rule: avoid locking Top early as weak high-card
        if top_cat == 0:
            if len(middle) <= 2:
                if len(bottom) <= 3:
                    score -= 2.0
                elif len(bottom) == 4:
                    score -= 1.0
                else:
                    score -= 0.5

        # Bottom needs material if Top is strong
        if top_cat >= 1 and len(bottom) < 3:
            score -= 3.0

    return score


# ==============================================================================
# FUTURE-HAND LOOKAHEAD
# Estimates the expected royalty each partial row can still achieve, given the
# remaining unseen deck.  Used in _score_deal_action (synergy.py) as an
# additive term alongside evaluate_board() so the bot thinks about what hands
# it is *building toward*, not just what it has right now.
# ==============================================================================

_TOP_ROY_TABLE: dict[int, int] = {
    7: 2, 8: 3, 9: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9,
}


def _hit_prob(outs: int, deck: int, slots: int) -> float:
    """P(draw ≥1 target card in `slots` draws from `deck` without replacement)."""
    if slots <= 0 or deck <= 0 or outs <= 0:
        return 0.0
    outs = min(outs, deck)
    miss = 1.0
    for i in range(min(slots, deck)):
        miss *= max(0.0, (deck - outs - i) / (deck - i))
    return max(0.0, 1.0 - miss)


def _hit_prob_exact_n(outs: int, deck: int, slots: int, need: int) -> float:
    """P(draw ≥`need` of the `outs` target cards in `slots` draws) — exact hypergeometric."""
    if need <= 0:
        return 1.0
    if need == 1:
        return _hit_prob(outs, deck, slots)
    outs = min(outs, deck)
    if outs < need or slots < need or deck < slots:
        return 0.0
    total = _comb(deck, slots)
    if total == 0:
        return 0.0
    p = sum(
        _comb(outs, k) * _comb(max(0, deck - outs), max(0, slots - k))
        for k in range(need, min(outs, slots) + 1)
    )
    return min(1.0, p / total)


def _flush_prob(cards: Sequence[int], slots: int, all_known: set[int]) -> float:
    """
    P(completing a flush in a 5-card row given the partial cards and known-dead set).

    Delegates suit/deck counting to outs.flush_outs() — the single canonical source
    for live flush outs, eliminating duplicated counting logic.
    """
    fo = _outs_flush(row_ids=list(cards), used=all_known, slots_left=slots, row_size=5)
    if not fo.possible:
        return 0.0 if fo.needed > 0 else 1.0
    deck = 52 - len(all_known)
    return _hit_prob_exact_n(int(fo.outs), deck, slots, int(fo.needed))


def _straight_prob(cards: Sequence[int], slots: int, all_known: set[int]) -> float:
    """
    P(completing a straight in a 5-card row). Returns best P over all 10 windows.

    Uses outs.best_straight_outs_5row() to check which windows have live outs
    (eliminating the duplicated rank-blocking check), then computes the probability
    using the sequential approximation for each reachable window.
    """
    ranks = set(card_id_to_card(cid).rank for cid in cards)
    if 14 in ranks:
        ranks.add(1)  # Ace can be low for wheel

    # Quick feasibility check: does any reachable window have non-zero live outs?
    st_outs = _outs_straight(row_ids=list(cards), used=all_known, slots_left=slots)
    if st_outs.best_outs == 0 and slots > 0 and cards:
        return 0.0  # Every straight window is either unreachable or fully dead

    # Count seen cards per rank for probability estimation.
    seen_per_rank: dict[int, int] = {}
    for cid in all_known:
        r = card_id_to_card(cid).rank
        seen_per_rank[r] = seen_per_rank.get(r, 0) + 1

    deck = 52 - len(all_known)
    best = 0.0

    for start in range(1, 11):
        window = set(range(start, start + 5))
        needed = sorted(window - ranks)
        if len(needed) > slots:
            continue
        if not needed:
            return 1.0

        # Approximate P(all needed ranks drawn) treating each draw as sequential.
        cum = 1.0
        d, s = deck, slots
        for r in needed:
            rr = 14 if r == 1 else r  # rank-1 → Ace
            seen = seen_per_rank.get(rr, 0)
            outs = max(0, 4 - seen)
            if outs == 0:
                cum = 0.0
                break
            cum *= _hit_prob(outs, d, s)
            d -= 1
            s -= 1
        best = max(best, cum)

    return best


def _expected_royalty_top(cards: Sequence[int], all_known: set[int]) -> float:
    """Expected royalty for the Top row (partial or complete)."""
    if not cards:
        return 0.0
    slots = 3 - len(cards)
    if slots < 0:
        return 0.0
    if slots == 0:
        return float(_top_royalty(cards))

    ranks: dict[int, int] = {}
    for cid in cards:
        r = card_id_to_card(cid).rank
        ranks[r] = ranks.get(r, 0) + 1

    seen_per_rank: dict[int, int] = {}
    for cid in all_known:
        r = card_id_to_card(cid).rank
        seen_per_rank[r] = seen_per_rank.get(r, 0) + 1

    deck = 52 - len(all_known)
    pair_ranks = sorted([r for r, c in ranks.items() if c >= 2], reverse=True)

    if pair_ranks:
        # Already have a pair — target trips with remaining slot(s), else keep pair royalty.
        pr = pair_ranks[0]
        trips_outs = max(0, 4 - seen_per_rank.get(pr, 0))
        p_trips = _hit_prob(trips_outs, deck, slots)
        royalty_trips = float(10 + (pr - 2))
        royalty_pair = float(_TOP_ROY_TABLE.get(pr, 0))
        return royalty_trips * p_trips + royalty_pair * (1.0 - p_trips)
    else:
        # No pair yet — weight royalty of each held rank by P(pairing that specific rank).
        held = list(ranks.keys())
        total_pair_outs = sum(max(0, 4 - seen_per_rank.get(r, 0)) for r in held)
        p_any_pair = _hit_prob(total_pair_outs, deck, slots)
        if total_pair_outs == 0:
            return 0.0
        ev = 0.0
        for r in held:
            r_outs = max(0, 4 - seen_per_rank.get(r, 0))
            p_this = (r_outs / total_pair_outs) * p_any_pair
            ev += float(_TOP_ROY_TABLE.get(r, 0)) * p_this
        return ev


_FL_FUTURE_EV: float = 25.0  # Expected additional value from playing the next hand in Fantasy Land


def _fl_future_ev(top_cards: Sequence[int], all_known: set[int]) -> float:
    """
    Expected future-hand bonus for achieving Fantasy Land (QQ+/trips on top, no foul).

    In OFC Pineapple, FL gives 13 cards to build a board from scratch.  A competent
    FL player earns ~18-20 average royalties from that hand.  QQ on top is already
    worth 7 royalty pts (counted elsewhere); the *extra* value from the FL deal itself
    is ~11-12 pts.  This function returns a probability-weighted version of that bonus
    so the decision-making policy properly values FL setups at every stage.

    Unlike `_expected_royalty_top`, which accounts for this-hand royalties, this
    function accounts for the *next-hand* bonus only and should be added on top.
    """
    if not top_cards:
        return 0.0
    slots = 3 - len(top_cards)
    if slots < 0:
        return 0.0

    ranks: dict[int, int] = {}
    for cid in top_cards:
        r = card_id_to_card(cid).rank
        ranks[r] = ranks.get(r, 0) + 1

    seen_per_rank: dict[int, int] = {}
    for cid in all_known:
        r = card_id_to_card(cid).rank
        seen_per_rank[r] = seen_per_rank.get(r, 0) + 1

    deck = 52 - len(all_known)
    max_count = max(ranks.values()) if ranks else 0
    pair_ranks = [r for r, c in ranks.items() if c >= 2]

    if slots == 0:
        # Top is complete — check if FL is achieved
        if max_count >= 3:
            return _FL_FUTURE_EV  # Trips on top — always FL
        if pair_ranks and pair_ranks[0] >= 12:
            return _FL_FUTURE_EV  # QQ/KK/AA pair on top
        return 0.0

    # Partial top row
    if pair_ranks:
        # Already have a pair — FL if it's QQ+
        pr = pair_ranks[0]
        if pr >= 12:
            # Have QQ/KK/AA pair already; just need the last slot to not cause a foul
            # The probability of completing FL is very high (just place any non-rank-conflicting card)
            return _FL_FUTURE_EV * 0.90  # ~90% will succeed (foul risk from bad fill is low)
        # Non-FL pair already on top — no FL bonus
        return 0.0

    # No pair yet — only FL-grade singletons (Q/K/A) matter
    fl_ranks = [r for r in ranks if r >= 12]
    if not fl_ranks:
        return 0.0

    # P(pairing at least one FL-grade rank in remaining slots)
    fl_outs = sum(max(0, 4 - seen_per_rank.get(r, 0)) for r in fl_ranks)
    p_fl = _hit_prob(fl_outs, deck, slots)
    # Weight by probability; discount slightly since pairing also requires foul avoidance
    return p_fl * _FL_FUTURE_EV * 0.80


def _expected_royalty_5(cards: Sequence[int], row: str, all_known: set[int]) -> float:
    """Expected royalty for a partial 5-card row (middle or bottom)."""
    slots = 5 - len(cards)
    if slots < 0:
        return 0.0
    if slots == 0:
        return float(_mid_bot_royalty(cards, row))
    if not cards:
        return 0.0

    deck = 52 - len(all_known)
    ranks: dict[int, int] = {}
    for cid in cards:
        r = card_id_to_card(cid).rank
        ranks[r] = ranks.get(r, 0) + 1

    seen_per_rank: dict[int, int] = {}
    for cid in all_known:
        r = card_id_to_card(cid).rank
        seen_per_rank[r] = seen_per_rank.get(r, 0) + 1

    mid_roy: dict[str, int] = {
        "trips": 2, "straight": 4, "flush": 8,
        "full_house": 12, "quads": 20, "straight_flush": 30,
    }
    bot_roy: dict[str, int] = {
        "straight": 2, "flush": 4, "full_house": 6,
        "quads": 10, "straight_flush": 15,
    }
    roy = mid_roy if row == "middle" else bot_roy

    max_count = max(ranks.values()) if ranks else 0
    pair_ranks = [r for r, c in ranks.items() if c >= 2]
    has_two_pair = len(pair_ranks) >= 2
    has_trips = max_count >= 3

    ev = 0.0

    # Flush EV
    p_flush = _flush_prob(cards, slots, all_known)
    ev = max(ev, p_flush * float(roy.get("flush", 0)))

    # Straight EV
    p_straight = _straight_prob(cards, slots, all_known)
    ev = max(ev, p_straight * float(roy.get("straight", 0)))

    # Trips / quads / full-house track
    if has_trips:
        trip_rank = max(r for r, c in ranks.items() if c >= 3)
        quad_outs = max(0, 4 - seen_per_rank.get(trip_rank, 0))
        p_quads = _hit_prob(quad_outs, deck, slots)
        non_trip_outs = sum(
            max(0, 4 - seen_per_rank.get(r, 0))
            for r, c in ranks.items() if c < 3
        )
        p_fh = _hit_prob(non_trip_outs, deck, slots) if slots >= 1 else 0.0
        p_trips_only = max(0.0, 1.0 - p_quads - p_fh)
        made_ev = (
            p_quads * float(roy.get("quads", 0))
            + p_fh * float(roy.get("full_house", 0))
            + p_trips_only * float(roy.get("trips", 0) if "trips" in roy else 0)
        )
        ev = max(ev, made_ev)

    elif has_two_pair:
        # Two pair → targeting full house
        pr1, pr2 = sorted(pair_ranks, reverse=True)[:2]
        trips_outs = (
            max(0, 4 - seen_per_rank.get(pr1, 0))
            + max(0, 4 - seen_per_rank.get(pr2, 0))
        )
        p_boat = _hit_prob(trips_outs, deck, slots)
        ev = max(ev, p_boat * float(roy.get("full_house", 0)))

    elif pair_ranks:
        # Single pair → targeting trips (middle has royalty; bottom gets it for free if it beats mid)
        pr = pair_ranks[0]
        trips_outs = max(0, 4 - seen_per_rank.get(pr, 0))
        p_trips = _hit_prob(trips_outs, deck, slots)
        ev = max(ev, p_trips * float(roy.get("trips", 0) if "trips" in roy else 0))

    return ev


def lookahead_target_score(
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    dead_ids: Sequence[int],
) -> float:
    """
    Forward-looking expected royalty score for all three rows.

    For each PARTIAL row, computes E[royalty] = P(hit target hand) × royalty(target).
    Only applied to partial rows to avoid double-counting with evaluate_board()
    which already includes royalties for completed rows.

    Includes FL future EV for the top row so that any caller (outer decision
    policy AND rollout inner policy) values Fantasy Land pursuit correctly.
    """
    all_known = set(top) | set(middle) | set(bottom) | set(dead_ids)
    score = 0.0
    if len(top) < 3:
        score += _expected_royalty_top(top, all_known)
        score += _fl_future_ev(top, all_known)
    if len(middle) < 5:
        score += _expected_royalty_5(middle, "middle", all_known)
    if len(bottom) < 5:
        score += _expected_royalty_5(bottom, "bottom", all_known)
    return score
