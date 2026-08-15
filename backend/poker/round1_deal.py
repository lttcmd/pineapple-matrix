from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card, remaining_deck_ids
from backend.poker.synergy import (
    DealAction,
    _compute_marginals_for_deal,
    _score_deal_action,
    _stage_lambda,
    enumerate_deal_actions,
)


@dataclass(frozen=True, slots=True)
class Round1Candidate:
    place_top: Tuple[int, ...]
    place_middle: Tuple[int, ...]
    place_bottom: Tuple[int, ...]
    discard_card: Optional[int]
    score: float
    terms: Dict[str, float]

    def as_dict(self) -> dict:
        return {
            "place_top": list(self.place_top),
            "place_middle": list(self.place_middle),
            "place_bottom": list(self.place_bottom),
            "discard_card": self.discard_card,
            "score": float(self.score),
            "terms": dict(self.terms),
        }


def deal_round1(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    seed: int,
) -> List[int]:
    import random

    used = set(int(x) for x in list(top) + list(middle) + list(bottom) + list(discard))
    deck = remaining_deck_ids(used)
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    return [int(x) for x in rng.sample(deck, 3)]


def _rank_set(ids: Sequence[int]) -> set[int]:
    return {int(card_id_to_card(int(cid)).rank) for cid in ids}


def _is_4card_straight_draw(ids4: Sequence[int]) -> bool:
    """
    Detect strong 4-card straight draws on a 5-card row with 1 slot left.

    Baseline detector used throughout Round1 scoring. Keep this permissive; apply notes-driven
    weighting (open-ended > gutshot) at the scoring sites that need it.
    """
    if len(ids4) != 4:
        return False
    ranks = sorted(_rank_set(ids4))
    if len(ranks) != 4:
        return False
    span = ranks[-1] - ranks[0]
    return span <= 4


def _is_3card_run(ids3: Sequence[int]) -> bool:
    """
    Detect a 3-card straight seed (eg 7-8-9).
    Includes wheel A-2-3.
    """
    if len(ids3) != 3:
        return False
    ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in ids3})
    if len(ranks) != 3:
        return False
    if ranks == [2, 3, 14]:
        return True
    return (ranks[-1] - ranks[0]) == 2


def _straight_completion_ranks_4(ids4: Sequence[int]) -> set[int]:
    """Return the set of distinct ranks that would complete a 5-card straight."""
    if len(ids4) != 4:
        return set()
    ranks = sorted(_rank_set(ids4))
    if len(ranks) != 4:
        return set()
    rset = set(int(x) for x in ranks)

    missing: set[int] = set()
    straights: list[list[int]] = []
    for low in range(2, 11):  # 2..10 -> (low..low+4)
        straights.append(list(range(low, low + 5)))
    straights.append([10, 11, 12, 13, 14])  # TJQKA
    straights.append([14, 2, 3, 4, 5])  # wheel A2345

    for seq in straights:
        s = set(int(x) for x in seq)
        if rset.issubset(s):
            miss = list(s - rset)
            if len(miss) == 1:
                missing.add(int(miss[0]))
    return missing

def _is_4card_flush_draw(ids4: Sequence[int]) -> bool:
    if len(ids4) != 4:
        return False
    suits = [int(card_id_to_card(int(cid)).suit) for cid in ids4]
    return len(set(suits)) == 1


def _is_5card_flush(ids5: Sequence[int]) -> bool:
    if len(ids5) != 5:
        return False
    suits = [int(card_id_to_card(int(cid)).suit) for cid in ids5]
    return len(set(suits)) == 1


def _is_5card_straight(ids5: Sequence[int]) -> bool:
    if len(ids5) != 5:
        return False
    ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in ids5})
    if len(ranks) != 5:
        return False
    # Wheel A-5
    if ranks == [2, 3, 4, 5, 14]:
        return True
    return (ranks[-1] - ranks[0]) == 4


def _suit_counts(ids: Sequence[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for cid in ids:
        s = int(card_id_to_card(int(cid)).suit)
        out[s] = out.get(s, 0) + 1
    return out


def _rank_counts(ids: Sequence[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for cid in ids:
        r = int(card_id_to_card(int(cid)).rank)
        out[r] = out.get(r, 0) + 1
    return out


def _max_rank(ids: Sequence[int]) -> int:
    return max((int(card_id_to_card(int(cid)).rank) for cid in ids), default=0)


def _round1_adjustments(
    *,
    top_before: Sequence[int],
    middle_before: Sequence[int],
    bottom_before: Sequence[int],
    discard_before: Sequence[int],
    deal: Sequence[int],
    act: DealAction,
    base_score: float,
) -> Tuple[float, Dict[str, float]]:
    """
    Round 1-specific scoring tweaks.

    Philosophy:
    - Do NOT "close" Bottom too quickly in Round 1 by dumping two cards into Bottom
      unless it creates a strong draw (4-card straight/flush with 1 slot left).
    - Reward high-upside Bottom draw creation early.
    """
    terms: Dict[str, float] = {"base": float(base_score)}

    placed_total_before = int(len(top_before) + len(middle_before) + len(bottom_before))
    # Round 1 begins immediately after Round 0 (5 placed).
    is_round1 = placed_total_before == 5

    new_bot = list(bottom_before) + list(act.place_bottom)
    new_mid = list(middle_before) + list(act.place_middle)
    delta = 0.0
    new_top = list(top_before) + list(act.place_top)

    def _r(cid: int) -> int:
        return int(card_id_to_card(int(cid)).rank)

    def _best_mult(ids: Sequence[int]) -> int:
        rc = _rank_counts(ids)
        return max(rc.values()) if rc else 0

    # Round1: if we are completing a Bottom flush right now, prefer keeping an Ace in Middle
    # (instead of Top) to preserve future FL/strength flexibility.
    # This matches notes like "A middle means we can still get pairs at top".
    r1_ace_to_middle_when_bottom_flush_bonus = 0.0
    r1_ace_to_top_when_bottom_flush_pen = 0.0
    if is_round1 and len(bottom_before) == 4 and len(new_bot) == 5 and _is_5card_flush(new_bot):
        placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
        placed_top_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
        mid_has_ace = any(r == 14 for r in placed_mid_ranks)
        top_has_ace = any(r == 14 for r in placed_top_ranks)
        # Only when Top is currently empty (we're deciding where to seed).
        if len(top_before) == 0:
            if mid_has_ace and (not top_has_ace):
                r1_ace_to_middle_when_bottom_flush_bonus = 6.0
                delta += r1_ace_to_middle_when_bottom_flush_bonus
                terms["r1_ace_to_middle_when_bottom_flush_bonus"] = r1_ace_to_middle_when_bottom_flush_bonus
            if top_has_ace and (not mid_has_ace):
                r1_ace_to_top_when_bottom_flush_pen = -3.0
                delta += r1_ace_to_top_when_bottom_flush_pen
                terms["r1_ace_to_top_when_bottom_flush_pen"] = r1_ace_to_top_when_bottom_flush_pen

    # Round1: "pretty much always complete the flush" when Bottom already has a 4-flush.
    # If Bottom has 4 cards of the same suit and the deal contains at least one card of that suit,
    # strongly prefer completing the 5-card flush now.
    #
    # Exception (narrow): allow skipping completion if the suited card creates an immediate strong upgrade
    # elsewhere AND there are still many cards of that suit left unseen.
    r1_bottom_complete_4flush_now_bonus = 0.0
    r1_miss_bottom_complete_4flush_pen = 0.0
    if is_round1 and len(bottom_before) == 4:
        sb4 = _suit_counts(bottom_before)
        suit4 = next((s for s, c in sb4.items() if c == 4), None)
        if suit4 is not None:
            suited_in_deal = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit4)]
            if suited_in_deal:
                # Did this action complete the flush?
                did_complete = len(new_bot) == 5 and _is_5card_flush(new_bot)

                # Count remaining cards of that suit (rough "still lots left" signal).
                used_now = set(int(x) for x in list(top_before) + list(middle_before) + list(bottom_before) + list(discard_before) + list(deal))
                remaining_suited = sum(1 for cid in remaining_deck_ids(used_now) if int(card_id_to_card(int(cid)).suit) == int(suit4))
                lots_left = remaining_suited >= 6

                # "Really important elsewhere" = card creates/improves pair+ in Middle or makes a pair in Top.
                def _best_mult(ids):
                    rc = _rank_counts(ids)
                    return max(rc.values()) if rc else 0

                new_mid = list(middle_before) + list(act.place_middle)
                new_top = list(top_before) + list(act.place_top)
                mid_improved = _best_mult(new_mid) > _best_mult(middle_before)
                top_made_pair = _best_mult(new_top) >= 2
                important_elsewhere = bool(mid_improved or top_made_pair)

                if did_complete:
                    r1_bottom_complete_4flush_now_bonus = 60.0
                    delta += r1_bottom_complete_4flush_now_bonus
                    terms["r1_bottom_complete_4flush_now_bonus"] = r1_bottom_complete_4flush_now_bonus
                else:
                    # If we didn't complete, and we had the suited card available, penalize.
                    # Allow skipping only when it's truly important elsewhere and there are lots left.
                    if not (important_elsewhere and lots_left):
                        r1_miss_bottom_complete_4flush_pen = -60.0
                        delta += r1_miss_bottom_complete_4flush_pen
                        terms["r1_miss_bottom_complete_4flush_pen"] = r1_miss_bottom_complete_4flush_pen

    # Round1: with Top empty, Middle low seed, and Bottom straighty, prefer Ace to Top and pair Middle.
    r1_ace_top_pair_middle_when_bottom_straighty_bonus = 0.0
    r1_put_high_to_top_when_middle_low_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 1 and len(bottom_before) == 4:
        mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
        bot_ranks4 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        straighty4 = len(bot_ranks4) == 4 and (bot_ranks4[-1] - bot_ranks4[0]) <= 4
        if mid_r0 <= 5 and straighty4:
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            if 14 in deal_ranks and mid_r0 in deal_ranks:
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) == 14:
                    if len(act.place_middle) == 1 and _r(int(list(act.place_middle)[0])) == mid_r0:
                        r1_ace_top_pair_middle_when_bottom_straighty_bonus = 22.0
                        delta += r1_ace_top_pair_middle_when_bottom_straighty_bonus
                        terms["r1_ace_top_pair_middle_when_bottom_straighty_bonus"] = (
                            r1_ace_top_pair_middle_when_bottom_straighty_bonus
                        )
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) >= 11:
                    if len(act.place_middle) == 0:
                        r1_put_high_to_top_when_middle_low_pen = -12.0
                        delta += r1_put_high_to_top_when_middle_low_pen
                        terms["r1_put_high_to_top_when_middle_low_pen"] = r1_put_high_to_top_when_middle_low_pen
                if len(act.place_middle) == 1 and _r(int(list(act.place_middle)[0])) == 14:
                    delta += -16.0
                    terms["r1_put_ace_to_middle_when_middle_low_pen"] = -16.0
            if 14 in deal_ranks:
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) == 14:
                    delta += 8.0
                    terms["r1_put_ace_to_top_when_middle_low_bonus"] = 8.0

    # Round1: ALWAYS prioritize completing a made straight on Bottom when available.
    # If Bottom already has 4 cards forming a clean 4-run (span==3, 4 distinct ranks) then it is a
    # double-ended straight draw in many cases (e.g. T-J-Q-K completes with 9 OR A).
    # Strongly prefer completing it now with ANY available completer.
    r1_bottom_complete_4straight_now_bonus = 0.0
    r1_miss_bottom_complete_4straight_pen = 0.0
    if is_round1 and len(bottom_before) == 4:
        bot_ranks4 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        is_clean_run4 = len(bot_ranks4) == 4 and (int(bot_ranks4[-1]) - int(bot_ranks4[0])) == 3
        if is_clean_run4:
            low = int(bot_ranks4[0]) - 1
            high = int(bot_ranks4[-1]) + 1
            completers: set[int] = set()
            # Normal low-end completion (except rank 1 -> Ace)
            if low >= 2:
                completers.add(int(low))
            elif low == 1:
                completers.add(14)  # wheel-style Ace low
            # Normal high-end completion
            if high <= 14:
                completers.add(int(high))
            # Special case: 2-3-4-5 can also complete with Ace for wheel.
            if bot_ranks4 == [2, 3, 4, 5]:
                completers.add(14)

            has_completer_in_deal = any(int(card_id_to_card(int(cid)).rank) in completers for cid in deal)
            if has_completer_in_deal:
                did_complete = len(new_bot) == 5 and _is_5card_straight(new_bot)
                if did_complete:
                    r1_bottom_complete_4straight_now_bonus = 80.0
                    delta += r1_bottom_complete_4straight_now_bonus
                    terms["r1_bottom_complete_4straight_now_bonus"] = r1_bottom_complete_4straight_now_bonus
                else:
                    r1_miss_bottom_complete_4straight_pen = -80.0
                    delta += r1_miss_bottom_complete_4straight_pen
                    terms["r1_miss_bottom_complete_4straight_pen"] = r1_miss_bottom_complete_4straight_pen

    # Round1: avoid closing Bottom with a weak pair if Bottom was straighty.
    r1_bottom_close_with_pair_pen = 0.0
    if is_round1 and len(bottom_before) == 4 and len(new_bot) == 5:
        before_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        straighty4 = len(before_ranks) == 4 and (before_ranks[-1] - before_ranks[0]) <= 4
        if straighty4:
            rc_after = _rank_counts(new_bot)
            best_after = max(rc_after.values()) if rc_after else 0
            made_ok = _is_5card_flush(new_bot) or _is_5card_straight(new_bot) or best_after >= 3
            if best_after == 2 and (not made_ok):
                r1_bottom_close_with_pair_pen = -12.0
                delta += r1_bottom_close_with_pair_pen
                terms["r1_bottom_close_with_pair_pen"] = r1_bottom_close_with_pair_pen

    # Round1: when completing Bottom straight, prefer keeping the lowest kicker in Middle.
    r1_bottom_straight_low_mid_bonus = 0.0
    r1_bottom_straight_high_mid_pen = 0.0
    if is_round1 and len(bottom_before) == 4:
        did_complete = len(new_bot) == 5 and _is_5card_straight(new_bot)
        if did_complete and len(act.place_middle) == 1 and act.discard_card is not None:
            r_mid = _r(int(list(act.place_middle)[0]))
            r_disc = _r(int(act.discard_card))
            if r_mid <= r_disc and r_mid <= 6:
                r1_bottom_straight_low_mid_bonus = 4.0
                delta += r1_bottom_straight_low_mid_bonus
                terms["r1_bottom_straight_low_mid_bonus"] = r1_bottom_straight_low_mid_bonus
            if r_mid > r_disc and r_mid <= 6:
                r1_bottom_straight_high_mid_pen = -4.0
                delta += r1_bottom_straight_high_mid_pen
                terms["r1_bottom_straight_high_mid_pen"] = r1_bottom_straight_high_mid_pen

    # Round1: also prioritize completing ANY 4-card straight draw on Bottom (including gutshots).
    r1_bottom_complete_4straight_any_bonus = 0.0
    r1_miss_bottom_complete_4straight_any_pen = 0.0
    if is_round1 and len(bottom_before) == 4:
        missing = _straight_completion_ranks_4(bottom_before)
        if missing:
            deal_ranks = {int(card_id_to_card(int(cid)).rank) for cid in deal}
            has_completer = bool(missing.intersection(deal_ranks))
            if has_completer:
                did_complete = len(new_bot) == 5 and _is_5card_straight(new_bot)
                if did_complete:
                    r1_bottom_complete_4straight_any_bonus = 45.0
                    delta += r1_bottom_complete_4straight_any_bonus
                    terms["r1_bottom_complete_4straight_any_bonus"] = r1_bottom_complete_4straight_any_bonus
                else:
                    r1_miss_bottom_complete_4straight_any_pen = -35.0
                    delta += r1_miss_bottom_complete_4straight_any_pen
                    terms["r1_miss_bottom_complete_4straight_any_pen"] = r1_miss_bottom_complete_4straight_any_pen

    # Round1: build a 3-run on Bottom when Top is empty.
    r1_bottom_make_3run_bonus = 0.0
    r1_miss_bottom_make_3run_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(bottom_before) == 2 and len(act.place_bottom) == 1:
        new_bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
        if len(new_bot_ranks) == 3 and (new_bot_ranks[-1] - new_bot_ranks[0]) <= 3:
            r1_bottom_make_3run_bonus = 8.0
            delta += r1_bottom_make_3run_bonus
            terms["r1_bottom_make_3run_bonus"] = r1_bottom_make_3run_bonus
        else:
            best_span = 99
            for cid in deal:
                ranks = sorted({int(card_id_to_card(int(x)).rank) for x in list(bottom_before) + [cid]})
                if len(ranks) == 3:
                    best_span = min(best_span, int(ranks[-1]) - int(ranks[0]))
            if best_span <= 3 and len(act.place_middle) == 1:
                r1_miss_bottom_make_3run_pen = -6.0
                delta += r1_miss_bottom_make_3run_pen
                terms["r1_miss_bottom_make_3run_pen"] = r1_miss_bottom_make_3run_pen

    # Round1: if Bottom is straighty (3-run) and Middle can be paired from the deal, prefer that pair.
    r1_pair_middle_when_bottom_run3_bonus = 0.0
    r1_miss_pair_middle_when_bottom_run3_pen = 0.0
    if is_round1 and len(middle_before) >= 1:
        bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        straighty3 = len(bot_ranks) == 3 and (bot_ranks[-1] - bot_ranks[0]) <= 3
        if straighty3:
            mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in middle_before]
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            # If we can pair Middle from the deal, reward it.
            if any(r in deal_ranks for r in mid_ranks) and len(act.place_middle) >= 1:
                placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                if any(r in mid_ranks for r in placed_mid_ranks):
                    r1_pair_middle_when_bottom_run3_bonus = 14.0
                    delta += r1_pair_middle_when_bottom_run3_bonus
                    terms["r1_pair_middle_when_bottom_run3_bonus"] = r1_pair_middle_when_bottom_run3_bonus
            # Penalize using the deal to make a new higher pair in Middle instead.
            if len(act.place_middle) == 1 and len(act.place_bottom) == 1:
                placed_mid_rank = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                if placed_mid_rank not in mid_ranks and placed_mid_rank >= 8:
                    r1_miss_pair_middle_when_bottom_run3_pen = -10.0
                    delta += r1_miss_pair_middle_when_bottom_run3_pen
                    terms["r1_miss_pair_middle_when_bottom_run3_pen"] = r1_miss_pair_middle_when_bottom_run3_pen

    # Round1: if Bottom is straighty and Middle can be paired, prefer that over seeding Top.
    r1_pair_middle_over_top_when_bottom_straighty_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) >= 1:
        bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        straighty3 = len(bot_ranks) == 3 and (bot_ranks[-1] - bot_ranks[0]) <= 3
        if straighty3:
            mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in middle_before]
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            can_pair_mid = any(r in deal_ranks for r in mid_ranks)
            if can_pair_mid:
                if len(act.place_middle) == 1 and len(act.place_top) == 0:
                    r1_pair_middle_over_top_when_bottom_straighty_bonus = 8.0
                    delta += r1_pair_middle_over_top_when_bottom_straighty_bonus
                    terms["r1_pair_middle_over_top_when_bottom_straighty_bonus"] = (
                        r1_pair_middle_over_top_when_bottom_straighty_bonus
                    )
                if len(act.place_top) == 1 and len(act.place_middle) == 0:
                    delta += -6.0
                    terms["r1_miss_pair_middle_when_bottom_straighty_pen"] = -6.0

    # Round1: if Bottom already has a 3-run/3-flush, prefer broadway to Middle over a low Bottom add.
    r1_broadway_middle_over_low_bottom_bonus = 0.0
    r1_low_bottom_when_broadway_available_pen = 0.0
    if is_round1 and len(bottom_before) == 3:
        bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        bot_straighty = len(bot_ranks) == 3 and (bot_ranks[-1] - bot_ranks[0]) <= 2
        bot_flushy = (max(_suit_counts(bottom_before).values()) if bottom_before else 0) >= 3
        if bot_straighty or bot_flushy:
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            if any(r >= 12 for r in deal_ranks):
                mid_hi = _max_rank(middle_before)
                if len(act.place_middle) == 1 and _r(int(list(act.place_middle)[0])) >= 12:
                    # If Top is empty and Middle already has a high card, prefer broadway to Top instead.
                    if len(top_before) == 0 and mid_hi >= 12:
                        delta += -8.0
                        terms["r1_broadway_to_middle_when_top_empty_pen"] = -8.0
                    else:
                        r1_broadway_middle_over_low_bottom_bonus = 8.0
                        delta += r1_broadway_middle_over_low_bottom_bonus
                        terms["r1_broadway_middle_over_low_bottom_bonus"] = (
                            r1_broadway_middle_over_low_bottom_bonus
                        )
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) >= 12:
                    if len(top_before) == 0 and mid_hi >= 12:
                        delta += 6.0
                        terms["r1_broadway_to_top_when_mid_high_bonus"] = 6.0
                if len(act.place_bottom) == 1 and _r(int(list(act.place_bottom)[0])) <= 8:
                    r1_low_bottom_when_broadway_available_pen = -6.0
                    delta += r1_low_bottom_when_broadway_available_pen
                    terms["r1_low_bottom_when_broadway_available_pen"] = r1_low_bottom_when_broadway_available_pen

    # Round1: if the deal contains a paired broadway (KK/QQ/AA), prefer placing both in Middle.
    r1_pair_broadway_middle_bonus = 0.0
    if is_round1 and len(act.place_middle) == 2:
        r0 = _r(int(list(act.place_middle)[0]))
        r1 = _r(int(list(act.place_middle)[1]))
        if r0 == r1 and r0 >= 12:
            r1_pair_broadway_middle_bonus = 12.0
            delta += r1_pair_broadway_middle_bonus
            terms["r1_pair_broadway_middle_bonus"] = r1_pair_broadway_middle_bonus

    # Round1: if two cards can make a 4-run on Bottom, prefer placing both there.
    r1_bottom_make_4run_bonus = 0.0
    r1_miss_bottom_make_4run_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(bottom_before) == 2 and len(act.place_bottom) == 2:
        new_bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
        if len(new_bot_ranks) == 4 and (new_bot_ranks[-1] - new_bot_ranks[0]) <= 3:
            r1_bottom_make_4run_bonus = 14.0
            delta += r1_bottom_make_4run_bonus
            terms["r1_bottom_make_4run_bonus"] = r1_bottom_make_4run_bonus
    if is_round1 and len(top_before) == 0 and len(bottom_before) == 2 and len(act.place_bottom) <= 1:
        deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
        can_make_4run = False
        for i in range(len(deal_ranks)):
            for j in range(i + 1, len(deal_ranks)):
                ranks = sorted({int(card_id_to_card(int(x)).rank) for x in list(bottom_before) + [deal[i], deal[j]]})
                if len(ranks) == 4 and (ranks[-1] - ranks[0]) <= 3:
                    can_make_4run = True
        if can_make_4run and len(act.place_middle) >= 1:
            r1_miss_bottom_make_4run_pen = -10.0
            delta += r1_miss_bottom_make_4run_pen
            terms["r1_miss_bottom_make_4run_pen"] = r1_miss_bottom_make_4run_pen

    # Round1: if two cards can make a 4-run on Bottom, prefer placing both there.
    r1_bottom_make_4run_bonus = 0.0
    r1_miss_bottom_make_4run_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(bottom_before) == 2 and len(act.place_bottom) == 2:
        new_bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
        if len(new_bot_ranks) == 4 and (new_bot_ranks[-1] - new_bot_ranks[0]) <= 3:
            r1_bottom_make_4run_bonus = 14.0
            delta += r1_bottom_make_4run_bonus
            terms["r1_bottom_make_4run_bonus"] = r1_bottom_make_4run_bonus
    if is_round1 and len(top_before) == 0 and len(bottom_before) == 2 and len(act.place_bottom) <= 1:
        # If there exists a 2-card selection that would make a 4-run, penalize missing it.
        deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
        can_make_4run = False
        for i in range(len(deal_ranks)):
            for j in range(i + 1, len(deal_ranks)):
                ranks = sorted({int(card_id_to_card(int(x)).rank) for x in list(bottom_before) + [deal[i], deal[j]]})
                if len(ranks) == 4 and (ranks[-1] - ranks[0]) <= 3:
                    can_make_4run = True
        if can_make_4run and len(act.place_middle) >= 1:
            r1_miss_bottom_make_4run_pen = -10.0
            delta += r1_miss_bottom_make_4run_pen
            terms["r1_miss_bottom_make_4run_pen"] = r1_miss_bottom_make_4run_pen

    # Round1: Middle pair/trips completion is a strong stabilizer.
    # If the action places a card to Middle that increases the best multiplicity (e.g., makes a pair),
    # give a bonus. This matches notes like "put 7 into Middle to make pair of 7s".
    r1_middle_make_pair_bonus = 0.0
    r1_middle_make_high_pair_bonus = 0.0
    r1_middle_make_trips_bonus = 0.0
    if is_round1 and len(act.place_middle) >= 1:
        rc_before = _rank_counts(middle_before)
        rc_after = _rank_counts(list(middle_before) + list(act.place_middle))
        best_before = max(rc_before.values()) if rc_before else 0
        best_after = max(rc_after.values()) if rc_after else 0
        if best_after > best_before:
            if best_after == 2:
                r1_middle_make_pair_bonus = 6.0
                delta += r1_middle_make_pair_bonus
                terms["r1_middle_make_pair_bonus"] = r1_middle_make_pair_bonus
                # Extra: pairing high ranks (Q/K/A) in Middle is especially stabilizing.
                pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
                if pair_rank >= 12:
                    r1_middle_make_high_pair_bonus = 4.0 if pair_rank < 14 else 6.0
                    delta += r1_middle_make_high_pair_bonus
                    terms["r1_middle_make_high_pair_bonus"] = r1_middle_make_high_pair_bonus
                # If Bottom already has a pair (6+), prefer a smaller Middle pair to avoid fouls.
                bot_rc = _rank_counts(bottom_before)
                bot_pair_rank = max((int(r) for r, c in bot_rc.items() if c >= 2), default=0)
                if bot_pair_rank >= 6 and pair_rank and pair_rank <= 5:
                    bonus = 6.0
                    delta += bonus
                    terms["r1_middle_make_small_pair_when_bottom_paired_bonus"] = bonus
            elif best_after >= 3:
                r1_middle_make_trips_bonus = 10.0
                delta += r1_middle_make_trips_bonus
                terms["r1_middle_make_trips_bonus"] = r1_middle_make_trips_bonus
                # Avoid overcommitting to SMALL trips in Middle when Bottom is already a HIGHER made pair.
                r1_middle_make_trips_when_bottom_higher_pair_pen = 0.0
                rc_bot = _rank_counts(bottom_before)
                bot_is_pair2 = (len(bottom_before) == 2) and (len(rc_bot) == 1) and ((max(rc_bot.values()) if rc_bot else 0) == 2)
                bot_pair_rank = max((int(r) for r, c in rc_bot.items() if c >= 2), default=0)
                trips_rank = max((int(r) for r, c in rc_after.items() if c >= 3), default=0)
                if bot_is_pair2 and trips_rank and (2 <= trips_rank <= 9) and (bot_pair_rank > trips_rank):
                    r1_middle_make_trips_when_bottom_higher_pair_pen = -16.0
                    delta += r1_middle_make_trips_when_bottom_higher_pair_pen
                    terms["r1_middle_make_trips_when_bottom_higher_pair_pen"] = r1_middle_make_trips_when_bottom_higher_pair_pen

                # Notes-driven: avoid making LOW trips in Middle if it forces discarding a valuable high card,
                # while Bottom is still not a made pair/trips and has limited room to catch up.
                # Targets feedback like idx=26: don't auto-make 333 in Middle and throw away the 9.
                r1_middle_make_low_trips_while_discarding_high_pen = 0.0
                disc_r = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0
                bot_rc = _rank_counts(bottom_before)
                bot_mult = max(bot_rc.values()) if bot_rc else 0
                bot_suits = _suit_counts(bottom_before)
                bot_flushy3 = (max(bot_suits.values()) if bot_suits else 0) >= 3
                bot_uniq = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
                bot_straighty3 = len(bot_uniq) >= 3 and (bot_uniq[-1] - bot_uniq[0]) <= 4 if bot_uniq else False
                bot_plan_strong = bool(bot_mult >= 2 or bot_flushy3 or bot_straighty3)
                if trips_rank and trips_rank <= 4 and disc_r >= 9:
                    if len(bottom_before) <= 2 and (not bot_plan_strong):
                        r1_middle_make_low_trips_while_discarding_high_pen = -14.0
                        delta += r1_middle_make_low_trips_while_discarding_high_pen
                        terms["r1_middle_make_low_trips_while_discarding_high_pen"] = r1_middle_make_low_trips_while_discarding_high_pen

                # Notes-driven: also avoid making LOW trips in Middle if it forces discarding a card that
                # would have paired Bottom immediately (especially when Bottom is only 2 cards).
                r1_middle_low_trips_discard_bottom_pair_card_pen = 0.0
                if trips_rank and trips_rank <= 4 and act.discard_card is not None and len(bottom_before) == 2:
                    disc_rank = int(card_id_to_card(int(act.discard_card)).rank)
                    bot_ranks2 = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
                    if disc_rank in bot_ranks2:
                        r1_middle_low_trips_discard_bottom_pair_card_pen = -10.0
                        delta += r1_middle_low_trips_discard_bottom_pair_card_pen
                        terms["r1_middle_low_trips_discard_bottom_pair_card_pen"] = r1_middle_low_trips_discard_bottom_pair_card_pen

        # Notes-driven: pairing Aces in Middle is especially valuable early if Bottom is still small.
        r1_middle_make_ace_pair_big_bonus = 0.0
        if best_after == 2:
            pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
            if pair_rank == 14 and len(bottom_before) <= 2:
                r1_middle_make_ace_pair_big_bonus = 12.0
                delta += r1_middle_make_ace_pair_big_bonus
                terms["r1_middle_make_ace_pair_big_bonus"] = r1_middle_make_ace_pair_big_bonus

    # Round1: avoid closing Middle (4->5) with a useless kicker; prefer building Bottom with a dealt pair.
    r1_middle_close_with_kicker_pen = 0.0
    r1_dealt_pair_to_bottom_bonus = 0.0
    if is_round1 and len(middle_before) == 4 and len(new_mid) == 5 and len(act.place_middle) == 1:
        before_mult = _best_mult(middle_before)
        after_mult = _best_mult(new_mid)
        made_ok = _is_5card_flush(new_mid) or _is_5card_straight(new_mid) or (after_mult >= 3)
        if before_mult >= 1 and (after_mult == before_mult) and (not made_ok):
            r1_middle_close_with_kicker_pen = -14.0
            delta += r1_middle_close_with_kicker_pen
            terms["r1_middle_close_with_kicker_pen"] = r1_middle_close_with_kicker_pen

        # If the deal contains a pair, prefer putting that pair into Bottom (keeps Middle open).
        rc_deal = _rank_counts(deal)
        deal_pair_rank = max((int(r) for r, c in rc_deal.items() if int(c) >= 2), default=0)
        if deal_pair_rank and len(act.place_bottom) == 2 and len(bottom_before) <= 3:
            placed_bot_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            if len(placed_bot_rs) == 2 and placed_bot_rs[0] == placed_bot_rs[1] == int(deal_pair_rank):
                r1_dealt_pair_to_bottom_bonus = 18.0
                delta += r1_dealt_pair_to_bottom_bonus
                terms["r1_dealt_pair_to_bottom_bonus"] = r1_dealt_pair_to_bottom_bonus

    # Round1: prefer a more connected Bottom card when building a 2-card Bottom.
    r1_bottom_prefer_connected_card_bonus = 0.0
    r1_bottom_pick_unconnected_when_better_available_pen = 0.0
    if is_round1 and len(bottom_before) == 2 and len(act.place_bottom) == 1:
        new_bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
        span = int(new_bot_ranks[-1]) - int(new_bot_ranks[0]) if len(new_bot_ranks) >= 2 else 99
        if span <= 3:
            r1_bottom_prefer_connected_card_bonus = 6.0
            delta += r1_bottom_prefer_connected_card_bonus
            terms["r1_bottom_prefer_connected_card_bonus"] = r1_bottom_prefer_connected_card_bonus
        else:
            # If a kept alternative would have made a tighter span, penalize.
            kept = list(act.place_top) + list(act.place_middle)
            alt_spans = []
            for cid in kept:
                alt_ranks = sorted({int(card_id_to_card(int(x)).rank) for x in list(bottom_before) + [cid]})
                if len(alt_ranks) >= 2:
                    alt_spans.append(int(alt_ranks[-1]) - int(alt_ranks[0]))
            if alt_spans and min(alt_spans) <= 3:
                r1_bottom_pick_unconnected_when_better_available_pen = -6.0
                delta += r1_bottom_pick_unconnected_when_better_available_pen
                terms["r1_bottom_pick_unconnected_when_better_available_pen"] = (
                    r1_bottom_pick_unconnected_when_better_available_pen
                )

    # Round1: when Top is empty, avoid stuffing two non-improving cards into Middle.
    r1_keep_top_open_when_top_empty_pen = 0.0
    r1_seed_top_when_top_empty_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) <= 2:
        if len(act.place_top) == 0 and len(act.place_middle) == 2:
            rc_before = _rank_counts(middle_before)
            rc_after = _rank_counts(new_mid)
            mult_improved = (max(rc_after.values()) if rc_after else 0) > (max(rc_before.values()) if rc_before else 0)
            suits = [int(card_id_to_card(int(cid)).suit) for cid in new_mid]
            mid_flushy3 = len(new_mid) == 3 and len(set(suits)) == 1
            mid_run3 = _is_3card_run(new_mid) if len(new_mid) == 3 else False
            if (not mult_improved) and (not mid_flushy3) and (not mid_run3):
                r1_keep_top_open_when_top_empty_pen = -6.0
                delta += r1_keep_top_open_when_top_empty_pen
                terms["r1_keep_top_open_when_top_empty_pen"] = r1_keep_top_open_when_top_empty_pen
        if len(act.place_top) == 1 and len(act.place_middle) == 1:
            r1_seed_top_when_top_empty_bonus = 4.0
            delta += r1_seed_top_when_top_empty_bonus
            terms["r1_seed_top_when_top_empty_bonus"] = r1_seed_top_when_top_empty_bonus
            # Extra: if Top seed is a broadway, and Middle is pairing or Bottom is drawy, push it.
            r_top = _r(int(list(act.place_top)[0]))
            mid_improved = _best_mult(new_mid) > _best_mult(middle_before)
            bot_drawy = _is_4card_flush_draw(new_bot) or _is_4card_straight_draw(new_bot)
            if r_top >= 12 and (mid_improved or bot_drawy):
                delta += 3.0
                terms["r1_seed_top_broadway_when_supporting_draw_bonus"] = 3.0
            # Style: if Bottom already has a pair or tight connector seed, bias broadway to Top.
            if r_top >= 12 and len(bottom_before) >= 2:
                brc = _rank_counts(bottom_before)
                bot_pair = (max(brc.values()) if brc else 0) >= 2
                bot_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
                bot_connector = len(bot_ranks) == 2 and abs(int(bot_ranks[1]) - int(bot_ranks[0])) <= 2
                if bot_pair or bot_connector:
                    delta += 3.0
                    terms["r1_seed_top_broadway_when_bottom_pair_or_conn_bonus"] = 3.0

        # When Top is empty and we are making a Middle pair, prefer the higher kicker on Top.
        r1_top_choose_higher_kicker_bonus = 0.0
        r1_top_choose_lower_kicker_pen = 0.0
        if len(act.place_top) == 1 and len(act.place_middle) == 1:
            r_top = _r(int(list(act.place_top)[0]))
            r_mid = _r(int(list(act.place_middle)[0]))
            if _best_mult(new_mid) > _best_mult(middle_before):
                if r_top > r_mid:
                    r1_top_choose_higher_kicker_bonus = 4.0
                    delta += r1_top_choose_higher_kicker_bonus
                    terms["r1_top_choose_higher_kicker_bonus"] = r1_top_choose_higher_kicker_bonus
                elif r_top < r_mid:
                    r1_top_choose_lower_kicker_pen = -4.0
                    delta += r1_top_choose_lower_kicker_pen
                    terms["r1_top_choose_lower_kicker_pen"] = r1_top_choose_lower_kicker_pen

    # Round1: when Top already has a high card, prefer placing a dealt high pair into Middle.
    r1_prefer_dealt_pair_to_middle_when_top_high_bonus = 0.0
    if is_round1 and len(top_before) >= 1:
        top_hi = _max_rank(top_before)
        rc_deal = _rank_counts(deal)
        deal_pair_rank = max((int(r) for r, c in rc_deal.items() if int(c) >= 2), default=0)
        if deal_pair_rank and top_hi >= 12 and len(act.place_middle) == 2 and len(act.place_top) == 0:
            placed_mid_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if len(placed_mid_rs) == 2 and placed_mid_rs[0] == placed_mid_rs[1] == int(deal_pair_rank):
                r1_prefer_dealt_pair_to_middle_when_top_high_bonus = 12.0
                delta += r1_prefer_dealt_pair_to_middle_when_top_high_bonus
                terms["r1_prefer_dealt_pair_to_middle_when_top_high_bonus"] = (
                    r1_prefer_dealt_pair_to_middle_when_top_high_bonus
                )

    # Round1: if placing two high cards across Top/Middle, prefer the higher to Middle.
    r1_high_to_middle_over_top_bonus = 0.0
    r1_high_to_top_over_middle_pen = 0.0
    if is_round1 and len(act.place_top) == 1 and len(act.place_middle) == 1:
        r_top = _r(int(list(act.place_top)[0]))
        r_mid = _r(int(list(act.place_middle)[0]))
        if r_top >= 12 and r_mid >= 12:
            if r_mid > r_top:
                r1_high_to_middle_over_top_bonus = 4.0
                delta += r1_high_to_middle_over_top_bonus
                terms["r1_high_to_middle_over_top_bonus"] = r1_high_to_middle_over_top_bonus
            elif r_top > r_mid:
                r1_high_to_top_over_middle_pen = -4.0
                delta += r1_high_to_top_over_middle_pen
                terms["r1_high_to_top_over_middle_pen"] = r1_high_to_top_over_middle_pen

    # Round1: when Middle has A + low wheel seed, prefer extending with low cards (2/4) not broadways.
    r1_middle_extend_wheel_low_bonus = 0.0
    r1_middle_place_broadway_on_wheel_pen = 0.0
    if is_round1 and len(act.place_middle) == 1:
        mid_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        if 14 in mid_ranks and 3 in mid_ranks:
            r_mid = _r(int(list(act.place_middle)[0]))
            if r_mid in {2, 4}:
                r1_middle_extend_wheel_low_bonus = 6.0
                delta += r1_middle_extend_wheel_low_bonus
                terms["r1_middle_extend_wheel_low_bonus"] = r1_middle_extend_wheel_low_bonus
            if r_mid >= 11 and _best_mult(new_mid) == _best_mult(middle_before):
                r1_middle_place_broadway_on_wheel_pen = -8.0
                delta += r1_middle_place_broadway_on_wheel_pen
                terms["r1_middle_place_broadway_on_wheel_pen"] = r1_middle_place_broadway_on_wheel_pen

    # Round1: if Bottom already has a pair, avoid putting a high kicker there when Top is open.
    r1_put_high_to_bottom_when_top_open_pen = 0.0
    r1_put_high_to_top_when_bottom_paired_bonus = 0.0
    if is_round1 and len(top_before) >= 1:
        bot_rc = _rank_counts(bottom_before)
        bot_has_pair = (max(bot_rc.values()) if bot_rc else 0) >= 2
        if bot_has_pair:
            if len(act.place_bottom) == 1:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot >= 12 and len(act.place_top) == 0:
                    r1_put_high_to_bottom_when_top_open_pen = -8.0
                    delta += r1_put_high_to_bottom_when_top_open_pen
                    terms["r1_put_high_to_bottom_when_top_open_pen"] = r1_put_high_to_bottom_when_top_open_pen
            if len(act.place_top) == 1:
                r_top = _r(int(list(act.place_top)[0]))
                if r_top >= 12:
                    r1_put_high_to_top_when_bottom_paired_bonus = 6.0
                    delta += r1_put_high_to_top_when_bottom_paired_bonus
                    terms["r1_put_high_to_top_when_bottom_paired_bonus"] = r1_put_high_to_top_when_bottom_paired_bonus

    # Round1: if Top is already seeded high and Middle has a high card (J+), prefer the
    # highest available broadway on Top (avoid seeding with 9/10 when Q/K/A is available).
    r1_seed_top_with_mid_value_bonus = 0.0
    r1_miss_top_mid_value_pen = 0.0
    if is_round1 and len(top_before) == 1:
        top_hi = _max_rank(top_before)
        mid_hi = _max_rank(middle_before)
        if top_hi >= 12 and mid_hi >= 11:
            deal_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in deal}, reverse=True)
            best_broadway = next((r for r in deal_ranks if r >= 12), 0)
            if len(act.place_top) == 1:
                r_top = _r(int(list(act.place_top)[0]))
                if r_top >= 12 and r_top == best_broadway:
                    r1_seed_top_with_mid_value_bonus = 10.0
                    delta += r1_seed_top_with_mid_value_bonus
                    terms["r1_seed_top_with_mid_value_bonus"] = r1_seed_top_with_mid_value_bonus
                if r_top == 10 and best_broadway == 0:
                    delta += 4.0
                    terms["r1_seed_top_with_ten_when_mid_value_bonus"] = 4.0
                if 9 <= r_top <= 10 and best_broadway >= 12:
                    r1_miss_top_mid_value_pen = -10.0
                    delta += r1_miss_top_mid_value_pen
                    terms["r1_miss_top_mid_value_pen"] = r1_miss_top_mid_value_pen
            if len(act.place_top) == 0:
                placed = [int(card_id_to_card(int(cid)).rank) for cid in list(act.place_middle) + list(act.place_bottom)]
                if any(r >= 12 for r in placed) and best_broadway >= 12:
                    r1_miss_top_mid_value_pen = -10.0
                    delta += r1_miss_top_mid_value_pen
                    terms["r1_miss_top_mid_value_pen"] = r1_miss_top_mid_value_pen
                if any(r == 10 for r in placed) and best_broadway == 0:
                    delta += -4.0
                    terms["r1_miss_top_ten_when_mid_value_pen"] = -4.0
                # If Ten is available and we instead use a low card to extend Bottom, penalize.
                deal_ranks = {int(card_id_to_card(int(cid)).rank) for cid in deal}
                if 10 in deal_ranks and len(act.place_bottom) == 1:
                    r_bot = _r(int(list(act.place_bottom)[0]))
                    if r_bot <= 6:
                        delta += -6.0
                        terms["r1_skip_top_ten_for_low_bottom_pen"] = -6.0

    # Round1: when Middle and Bottom already have pairs, keep Top open unless we're creating a very strong Top.
    # Prefer feeding a medium/high kicker to Bottom over seeding Top with it.
    r1_keep_top_open_when_mid_bot_paired_pen = 0.0
    r1_feed_bottom_kicker_when_mid_bot_paired_bonus = 0.0
    if is_round1 and len(top_before) == 1:
        mid_rc = _rank_counts(middle_before)
        bot_rc = _rank_counts(bottom_before)
        mid_has_pair = (max(mid_rc.values()) if mid_rc else 0) >= 2
        bot_has_pair = (max(bot_rc.values()) if bot_rc else 0) >= 2
        if mid_has_pair and bot_has_pair:
            if len(act.place_top) == 1 and len(act.place_bottom) == 0:
                r_top = _r(int(list(act.place_top)[0]))
                if r_top >= 10:
                    r1_keep_top_open_when_mid_bot_paired_pen = -8.0
                    delta += r1_keep_top_open_when_mid_bot_paired_pen
                    terms["r1_keep_top_open_when_mid_bot_paired_pen"] = r1_keep_top_open_when_mid_bot_paired_pen
            if len(act.place_bottom) == 1 and len(act.place_top) == 0:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot >= 9:
                    r1_feed_bottom_kicker_when_mid_bot_paired_bonus = 6.0
                    delta += r1_feed_bottom_kicker_when_mid_bot_paired_bonus
                    terms["r1_feed_bottom_kicker_when_mid_bot_paired_bonus"] = r1_feed_bottom_kicker_when_mid_bot_paired_bonus

            # Notes-driven: with mid+bot pairs, prefer low kicker to Middle (not Bottom).
            if len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                r_mid = _r(int(list(act.place_middle)[0]))
                rc_mid = _rank_counts(middle_before)
                rc_bot = _rank_counts(bottom_before)
                mid_pair = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
                bot_pair = max((int(r) for r, c in rc_bot.items() if c >= 2), default=0)
                if r_mid <= 8 and not (bot_pair > mid_pair):
                    delta += 5.0
                    terms["r1_low_kicker_to_middle_when_pairs_bonus"] = 5.0
            if len(act.place_bottom) == 1 and len(act.place_middle) == 0:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot <= 8:
                    delta += -4.0
                    terms["r1_low_kicker_to_bottom_when_pairs_pen"] = -4.0

            # Notes-driven: with mid+bot pairs, prefer low kicker to Middle (not Bottom).
            if len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_mid <= 8:
                    delta += 5.0
                    terms["r1_low_kicker_to_middle_when_pairs_bonus"] = 5.0
            if len(act.place_bottom) == 1 and len(act.place_middle) == 0:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot <= 8:
                    delta += -4.0
                    terms["r1_low_kicker_to_bottom_when_pairs_pen"] = -4.0

    # Round1: if Middle already has an Ace and Top is weak, prefer seeding Top with a high card (K/Q).
    r1_seed_top_high_when_mid_has_ace_bonus = 0.0
    r1_put_high_to_middle_when_top_weak_pen = 0.0
    if is_round1 and len(top_before) == 1:
        top_hi = _max_rank(top_before)
        mid_ranks = _rank_counts(middle_before)
        mid_has_ace = 14 in mid_ranks
        if mid_has_ace and top_hi <= 9:
            if len(act.place_top) == 1:
                r_top = _r(int(list(act.place_top)[0]))
                if r_top >= 12:
                    r1_seed_top_high_when_mid_has_ace_bonus = 8.0
                    delta += r1_seed_top_high_when_mid_has_ace_bonus
                    terms["r1_seed_top_high_when_mid_has_ace_bonus"] = r1_seed_top_high_when_mid_has_ace_bonus
            if len(act.place_middle) == 1 and len(act.place_top) == 0:
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_mid >= 12:
                    r1_put_high_to_middle_when_top_weak_pen = -8.0
                    delta += r1_put_high_to_middle_when_top_weak_pen
                    terms["r1_put_high_to_middle_when_top_weak_pen"] = r1_put_high_to_middle_when_top_weak_pen

    # Round1: if Top is empty and Middle has an Ace, prefer seeding Top with Q/K/A.
    r1_seed_top_high_when_mid_has_ace_and_top_empty_bonus = 0.0
    r1_keep_top_empty_when_mid_has_ace_pen = 0.0
    if is_round1 and len(top_before) == 0:
        mid_ranks = _rank_counts(middle_before)
        mid_has_ace = 14 in mid_ranks
        if mid_has_ace:
            if len(act.place_top) == 1:
                r_top = _r(int(list(act.place_top)[0]))
                if r_top >= 12:
                    r1_seed_top_high_when_mid_has_ace_and_top_empty_bonus = 10.0
                    delta += r1_seed_top_high_when_mid_has_ace_and_top_empty_bonus
                    terms["r1_seed_top_high_when_mid_has_ace_and_top_empty_bonus"] = (
                        r1_seed_top_high_when_mid_has_ace_and_top_empty_bonus
                    )
            if len(act.place_top) == 0 and any(_r(int(cid)) >= 12 for cid in deal):
                r1_keep_top_empty_when_mid_has_ace_pen = -8.0
                delta += r1_keep_top_empty_when_mid_has_ace_pen
                terms["r1_keep_top_empty_when_mid_has_ace_pen"] = r1_keep_top_empty_when_mid_has_ace_pen

    # Round1: if Top has a premium card, prefer stacking K/Q on Top for FL pressure.
    r1_stack_broadway_on_top_bonus = 0.0
    r1_put_broadway_to_middle_when_top_high_pen = 0.0
    if is_round1 and len(top_before) == 1:
        top_hi = _max_rank(top_before)
        if top_hi >= 12 and len(act.place_top) == 1:
            r_top = _r(int(list(act.place_top)[0]))
            if r_top >= 12:
                r1_stack_broadway_on_top_bonus = 6.0
                delta += r1_stack_broadway_on_top_bonus
                terms["r1_stack_broadway_on_top_bonus"] = r1_stack_broadway_on_top_bonus
        if top_hi >= 12 and len(act.place_middle) == 1:
            r_mid = _r(int(list(act.place_middle)[0]))
            if r_mid >= 12 and len(act.place_top) == 0:
                r1_put_broadway_to_middle_when_top_high_pen = -6.0
                delta += r1_put_broadway_to_middle_when_top_high_pen
                terms["r1_put_broadway_to_middle_when_top_high_pen"] = r1_put_broadway_to_middle_when_top_high_pen

        # If Top already has Q/K and Middle is a single weak card, prefer K to Middle over stacking Top.
        if top_hi >= 12 and len(middle_before) == 1:
            mid_hi = _max_rank(middle_before)
            if mid_hi <= 9:
                if len(act.place_middle) == 1 and _r(int(list(act.place_middle)[0])) >= 13:
                    delta += 6.0
                    terms["r1_put_king_to_middle_when_top_q_bonus"] = 6.0
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) >= 13:
                    delta += -6.0
                    terms["r1_put_king_to_top_when_top_q_pen"] = -6.0

        # Notes-driven: with Top high (Q/K) and Middle low connectors, prefer Ace to Middle (not Top).
        if top_hi >= 12 and len(middle_before) >= 2 and _best_mult(middle_before) <= 1:
            mid_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
            if mid_ranks and max(mid_ranks) <= 4:
                if len(act.place_middle) == 1 and _r(int(list(act.place_middle)[0])) == 14:
                    delta += 10.0
                    terms["r1_ace_to_middle_when_top_high_bonus"] = 10.0
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) == 14:
                    delta += -8.0
                    terms["r1_ace_to_top_when_top_high_pen"] = -8.0

        # Notes-driven: when Bottom is paired and Middle is low connectors, prefer high to Bottom.
        bot_has_pair = _best_mult(bottom_before) >= 2
        mid_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
        if bot_has_pair and mid_ranks and max(mid_ranks) <= 4:
            if len(act.place_bottom) == 1 and _r(int(list(act.place_bottom)[0])) >= 9:
                delta += 6.0
                terms["r1_high_to_bottom_when_mid_low_bonus"] = 6.0

        # Notes-driven: with Top high (Q/K) and Middle low connectors, prefer Ace to Middle (not Top).
        if top_hi >= 12 and len(middle_before) >= 2 and _best_mult(middle_before) <= 1:
            mid_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
            if mid_ranks and max(mid_ranks) <= 4:
                if len(act.place_middle) == 1 and _r(int(list(act.place_middle)[0])) == 14:
                    delta += 10.0
                    terms["r1_ace_to_middle_when_top_high_bonus"] = 10.0
                if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) == 14:
                    delta += -8.0
                    terms["r1_ace_to_top_when_top_high_pen"] = -8.0

        # Notes-driven: when Bottom is paired and Middle is low connectors, prefer high to Bottom.
        bot_has_pair = _best_mult(bottom_before) >= 2
        mid_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
        if bot_has_pair and mid_ranks and max(mid_ranks) <= 4:
            if len(act.place_bottom) == 1 and _r(int(list(act.place_bottom)[0])) >= 9:
                delta += 6.0
                terms["r1_high_to_bottom_when_mid_low_bonus"] = 6.0

    # Round1: if Middle and Bottom already have pairs, prefer placing the highest card to Top.
    r1_top_when_mid_bot_paired_bonus = 0.0
    r1_miss_top_when_mid_bot_paired_pen = 0.0
    if is_round1 and len(top_before) == 1:
        mid_has_pair = _best_mult(middle_before) >= 2
        bot_has_pair = _best_mult(bottom_before) >= 2
        if mid_has_pair and bot_has_pair:
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            max_deal = max(deal_ranks) if deal_ranks else 0
            if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) == max_deal:
                r1_top_when_mid_bot_paired_bonus = 14.0
                delta += r1_top_when_mid_bot_paired_bonus
                terms["r1_top_when_mid_bot_paired_bonus"] = r1_top_when_mid_bot_paired_bonus
            if len(act.place_top) == 0 and max_deal >= 12:
                r1_miss_top_when_mid_bot_paired_pen = -10.0
                delta += r1_miss_top_when_mid_bot_paired_pen
                terms["r1_miss_top_when_mid_bot_paired_pen"] = r1_miss_top_when_mid_bot_paired_pen
            rc_mid = _rank_counts(middle_before)
            rc_bot = _rank_counts(bottom_before)
            mid_pair = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
            bot_pair = max((int(r) for r, c in rc_bot.items() if c >= 2), default=0)
            if bot_pair > mid_pair:
                if len(act.place_bottom) == 1 and len(act.place_middle) == 0:
                    r_bot = _r(int(list(act.place_bottom)[0]))
                    if r_bot <= 8:
                        delta += 5.0
                        terms["r1_low_kicker_to_bottom_when_bot_stronger_bonus"] = 5.0
                if len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                    r_mid = _r(int(list(act.place_middle)[0]))
                    if r_mid <= 8:
                        delta += -4.0
                        terms["r1_low_kicker_to_middle_when_bot_stronger_pen"] = -4.0

    # Round1: if Bottom can make trips from the deal, prioritize locking them in.
    r1_bottom_make_trips_bonus = 0.0
    r1_miss_bottom_make_trips_pen = 0.0
    if is_round1 and len(bottom_before) == 2:
        bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in bottom_before]
        deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
        for br in bot_ranks:
            if deal_ranks.count(br) >= 2:
                placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
                if placed_bot_ranks.count(br) == 2:
                    r1_bottom_make_trips_bonus = 22.0
                    delta += r1_bottom_make_trips_bonus
                    terms["r1_bottom_make_trips_bonus"] = r1_bottom_make_trips_bonus
                elif len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) >= 12:
                    r1_miss_bottom_make_trips_pen = -12.0
                    delta += r1_miss_bottom_make_trips_pen
                    terms["r1_miss_bottom_make_trips_pen"] = r1_miss_bottom_make_trips_pen
            # If Bottom already has a pair and the deal has the third card, prioritize trips.
            if deal_ranks.count(br) == 1 and bot_ranks.count(br) == 2:
                placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
                if br in placed_bot_ranks:
                    delta += 10.0
                    terms["r1_bottom_complete_trips_from_pair_bonus"] = 10.0
                else:
                    delta += -8.0
                    terms["r1_miss_bottom_complete_trips_from_pair_pen"] = -8.0
            # If we complete trips on Bottom, prefer putting the higher remaining card to Middle.
            if deal_ranks.count(br) == 1 and bot_ranks.count(br) == 2:
                placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
                placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                if br in placed_bot_ranks:
                    if placed_mid_ranks and max(placed_mid_ranks) >= 10:
                        delta += 6.0
                        terms["r1_trips_bottom_keep_high_to_middle_bonus"] = 6.0
                    if act.discard_card is not None:
                        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
                        if disc_r >= 10 and (not placed_mid_ranks):
                            delta += -6.0
                            terms["r1_trips_bottom_discard_high_pen"] = -6.0

    # Round1: prefer making small pairs in Middle when Top is already seeded.
    r1_middle_make_small_pair_when_top_seeded_bonus = 0.0
    if is_round1 and len(top_before) >= 1 and len(act.place_middle) >= 1:
        rc_before = _rank_counts(middle_before)
        rc_after = _rank_counts(list(middle_before) + list(act.place_middle))
        best_before = max(rc_before.values()) if rc_before else 0
        best_after = max(rc_after.values()) if rc_after else 0
        if best_after == 2 and best_after > best_before:
            pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
            if pair_rank and pair_rank <= 4:
                r1_middle_make_small_pair_when_top_seeded_bonus = 6.0
                delta += r1_middle_make_small_pair_when_top_seeded_bonus
                terms["r1_middle_make_small_pair_when_top_seeded_bonus"] = r1_middle_make_small_pair_when_top_seeded_bonus

    # Round1: prefer making Aces in Middle when Bottom is paired and Top is empty.
    r1_middle_make_ace_pair_when_bottom_paired_bonus = 0.0
    r1_put_ace_to_top_instead_of_mid_pair_pen = 0.0
    if is_round1:
        bot_rc = _rank_counts(bottom_before)
        bot_has_pair = (max(bot_rc.values()) if bot_rc else 0) >= 2
        if bot_has_pair and len(top_before) == 0 and len(act.place_middle) >= 1:
            rc_after = _rank_counts(list(middle_before) + list(act.place_middle))
            pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
            if pair_rank == 14:
                r1_middle_make_ace_pair_when_bottom_paired_bonus = 10.0
                delta += r1_middle_make_ace_pair_when_bottom_paired_bonus
                terms["r1_middle_make_ace_pair_when_bottom_paired_bonus"] = r1_middle_make_ace_pair_when_bottom_paired_bonus
        if bot_has_pair and len(top_before) == 0 and len(act.place_top) == 1:
            if _r(int(list(act.place_top)[0])) == 14 and any(_r(int(cid)) == 14 for cid in middle_before):
                r1_put_ace_to_top_instead_of_mid_pair_pen = -8.0
                delta += r1_put_ace_to_top_instead_of_mid_pair_pen
                terms["r1_put_ace_to_top_instead_of_mid_pair_pen"] = r1_put_ace_to_top_instead_of_mid_pair_pen

    # Round1: when Top is empty and Middle can pair Aces, prefer placing the low kicker in Middle (keep Top open).
    r1_pair_ace_keep_low_in_middle_bonus = 0.0
    r1_pair_ace_put_low_to_top_pen = 0.0
    if is_round1 and len(top_before) == 0:
        mid_has_ace = any(_r(int(cid)) == 14 for cid in middle_before)
        if mid_has_ace:
            placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if 14 in placed_mid_ranks and len(act.place_middle) >= 2:
                low_kickers = [r for r in placed_mid_ranks if r != 14]
                if low_kickers and min(low_kickers) <= 6 and len(act.place_top) == 0:
                    r1_pair_ace_keep_low_in_middle_bonus = 8.0
                    delta += r1_pair_ace_keep_low_in_middle_bonus
                    terms["r1_pair_ace_keep_low_in_middle_bonus"] = r1_pair_ace_keep_low_in_middle_bonus
            if len(act.place_top) == 1:
                r_top = _r(int(list(act.place_top)[0]))
                if r_top <= 6 and any(r == 14 for r in placed_mid_ranks):
                    r1_pair_ace_put_low_to_top_pen = -6.0
                    delta += r1_pair_ace_put_low_to_top_pen
                    terms["r1_pair_ace_put_low_to_top_pen"] = r1_pair_ace_put_low_to_top_pen

    # Round1: when Middle has a low pair and Bottom has a higher pair, prefer placing a low kicker to Bottom.
    r1_low_kicker_to_middle_when_pairs_bonus = 0.0
    r1_low_kicker_to_bottom_when_pairs_pen = 0.0
    if is_round1:
        mid_rc = _rank_counts(middle_before)
        bot_rc = _rank_counts(bottom_before)
        mid_pair_rank = max((int(r) for r, c in mid_rc.items() if c >= 2), default=0)
        bot_pair_rank = max((int(r) for r, c in bot_rc.items() if c >= 2), default=0)
        if mid_pair_rank and bot_pair_rank and bot_pair_rank > mid_pair_rank:
            if len(act.place_middle) == 1:
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_mid <= 8:
                    r1_low_kicker_to_middle_when_pairs_bonus = -6.0
                    delta += r1_low_kicker_to_middle_when_pairs_bonus
                    terms["r1_low_kicker_to_middle_when_pairs_bonus"] = r1_low_kicker_to_middle_when_pairs_bonus
            if len(act.place_bottom) == 1:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot <= 8 and len(act.place_middle) == 0:
                    r1_low_kicker_to_bottom_when_pairs_pen = 6.0
                    delta += r1_low_kicker_to_bottom_when_pairs_pen
                    terms["r1_low_kicker_to_bottom_when_pairs_pen"] = r1_low_kicker_to_bottom_when_pairs_pen
            if len(act.place_middle) == 1:
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_mid <= 8 and len(act.place_bottom) == 0:
                    delta += -6.0
                    terms["r1_low_kicker_to_middle_when_bottom_stronger_pen"] = -6.0
            if len(act.place_bottom) == 1:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot <= 8 and len(act.place_middle) == 0:
                    delta += 6.0
                    terms["r1_low_kicker_to_bottom_when_bottom_stronger_bonus"] = 6.0

    # Round1: with Middle seeded as 2-3 and Top empty, prefer low connector to Middle and high card to Top.
    r1_middle_23_keep_low_connector_bonus = 0.0
    r1_middle_23_put_high_to_middle_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 2:
        mid_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
        if mid_ranks == [2, 3]:
            if len(act.place_middle) == 1:
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_mid <= 6:
                    r1_middle_23_keep_low_connector_bonus = 8.0
                    delta += r1_middle_23_keep_low_connector_bonus
                    terms["r1_middle_23_keep_low_connector_bonus"] = r1_middle_23_keep_low_connector_bonus
            if len(act.place_middle) == 1:
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_mid >= 12 and len(act.place_top) == 0:
                    r1_middle_23_put_high_to_middle_pen = -8.0
                    delta += r1_middle_23_put_high_to_middle_pen
                    terms["r1_middle_23_put_high_to_middle_pen"] = r1_middle_23_put_high_to_middle_pen
            if len(act.place_top) == 1 and len(act.place_middle) == 1:
                r_top = _r(int(list(act.place_top)[0]))
                r_mid = _r(int(list(act.place_middle)[0]))
                if r_top >= 12 and r_mid <= 6:
                    delta += 6.0
                    terms["r1_middle_23_high_top_bonus"] = 6.0

    # Round1: when Middle and Bottom are paired and Top is low, prefer keeping Top open.
    r1_keep_top_open_when_pairs_and_top_low_pen = 0.0
    r1_high_to_bottom_when_pairs_bonus = 0.0
    if is_round1 and len(top_before) == 1:
        top_hi = _max_rank(top_before)
        if top_hi <= 6 and _best_mult(middle_before) >= 2 and _best_mult(bottom_before) >= 2:
            if len(act.place_top) == 1:
                r1_keep_top_open_when_pairs_and_top_low_pen = -6.0
                delta += r1_keep_top_open_when_pairs_and_top_low_pen
                terms["r1_keep_top_open_when_pairs_and_top_low_pen"] = r1_keep_top_open_when_pairs_and_top_low_pen
                # But if we are upgrading Top with the highest deal card, reward it.
                deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
                max_deal = max(deal_ranks) if deal_ranks else 0
                r_top = _r(int(list(act.place_top)[0]))
                if r_top == max_deal and r_top >= 10:
                    delta += 6.0
                    terms["r1_upgrade_top_when_pairs_bonus"] = 6.0
            if len(act.place_bottom) == 1 and len(act.place_top) == 0:
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot >= 10:
                    r1_high_to_bottom_when_pairs_bonus = 6.0
                    delta += r1_high_to_bottom_when_pairs_bonus
                    terms["r1_high_to_bottom_when_pairs_bonus"] = r1_high_to_bottom_when_pairs_bonus
            # If both cards can go to Middle/Bottom, prefer higher to Bottom and next-high to Middle.
            if len(act.place_middle) == 1 and len(act.place_bottom) == 1 and len(act.place_top) == 0:
                r_mid = _r(int(list(act.place_middle)[0]))
                r_bot = _r(int(list(act.place_bottom)[0]))
                if r_bot > r_mid and r_mid >= 9:
                    delta += 6.0
                    terms["r1_mid_bot_order_when_pairs_bonus"] = 6.0
                if r_mid <= 4 and r_bot >= 9:
                    delta += -6.0
                    terms["r1_mid_bot_order_when_pairs_pen"] = -6.0

    # Round1: if Top is low and an Ace is in the deal, prefer putting Ace on Top when Middle+Bottom are paired.
    r1_ace_to_top_when_pairs_bonus = 0.0
    if is_round1 and len(top_before) == 1:
        top_hi = _max_rank(top_before)
        if top_hi <= 6 and _best_mult(middle_before) >= 2 and _best_mult(bottom_before) >= 2:
            if len(act.place_top) == 1 and _r(int(list(act.place_top)[0])) == 14:
                r1_ace_to_top_when_pairs_bonus = 10.0
                delta += r1_ace_to_top_when_pairs_bonus
                terms["r1_ace_to_top_when_pairs_bonus"] = r1_ace_to_top_when_pairs_bonus
            if len(act.place_bottom) == 1 and _r(int(list(act.place_bottom)[0])) == 14:
                delta += -8.0
                terms["r1_ace_to_bottom_when_pairs_pen"] = -8.0

    # Round1: when Middle has a low pair and Bottom has a higher pair, prefer the higher kicker in Middle.
    r1_discard_higher_than_middle_kicker_pen = 0.0
    if is_round1 and len(act.place_middle) == 1 and act.discard_card is not None:
        mid_rc = _rank_counts(middle_before)
        bot_rc = _rank_counts(bottom_before)
        mid_pair_rank = max((int(r) for r, c in mid_rc.items() if c >= 2), default=0)
        bot_pair_rank = max((int(r) for r, c in bot_rc.items() if c >= 2), default=0)
        if mid_pair_rank and bot_pair_rank and int(bot_pair_rank) > int(mid_pair_rank):
            placed_r = _r(int(list(act.place_middle)[0]))
            disc_r = _r(int(act.discard_card))
            if disc_r > placed_r:
                r1_discard_higher_than_middle_kicker_pen = -8.0
                delta += r1_discard_higher_than_middle_kicker_pen
                terms["r1_discard_higher_than_middle_kicker_pen"] = r1_discard_higher_than_middle_kicker_pen

    # Round1 notes-driven: keep Middle "clean" when you're building a connector there.
    # If Middle has a single card and we place a connector to it (e.g. 8 then 9),
    # prefer dumping an unrelated low card (<=5) to Top rather than stuffing it into Middle.
    r1_top_dump_low_instead_of_clog_middle_connector_bonus = 0.0
    r1_clog_middle_connector_with_low_pen = 0.0
    if is_round1 and len(middle_before) == 1 and len(top_before) == 0:
        mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
        pm_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
        pt_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
        # Detect placing a connector to the existing Middle card.
        makes_connector = any(abs(int(r) - int(mid_r0)) == 1 for r in pm_rs)
        # The "other" placed card is the one that isn't the connector (if any).
        other_mid_rs = [int(r) for r in pm_rs if abs(int(r) - int(mid_r0)) != 1]
        if makes_connector and other_mid_rs:
            low_other = min(other_mid_rs) <= 5
            if low_other:
                if pt_rs and min(pt_rs) <= 5:
                    r1_top_dump_low_instead_of_clog_middle_connector_bonus = 6.0
                    delta += r1_top_dump_low_instead_of_clog_middle_connector_bonus
                    terms["r1_top_dump_low_instead_of_clog_middle_connector_bonus"] = r1_top_dump_low_instead_of_clog_middle_connector_bonus
                else:
                    r1_clog_middle_connector_with_low_pen = -6.0
                    delta += r1_clog_middle_connector_with_low_pen
                    terms["r1_clog_middle_connector_with_low_pen"] = r1_clog_middle_connector_with_low_pen

    # Notes-driven (tight): when Middle is seeded with an 8 and Bottom is already a 4-card broadway run (T-J-Q-K),
    # prefer using a dealt 9 to extend Middle (8-9) and dump the low card to Top, rather than closing Bottom with 9.
    r1_prefer_9_to_middle_over_bottom_close_when_mid8_and_bot_TJQK_bonus = 0.0
    r1_put_9_to_bottom_instead_of_mid8_pen = 0.0
    if is_round1 and len(middle_before) == 1 and len(bottom_before) == 4 and len(top_before) == 0:
        mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
        bot_rs = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        if mid_r0 == 8 and bot_rs == [10, 11, 12, 13]:
            put_mid_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            put_bot_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            put_top_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
            if 9 in put_mid_rs and put_top_rs and min(put_top_rs) <= 5 and (9 not in put_bot_rs):
                r1_prefer_9_to_middle_over_bottom_close_when_mid8_and_bot_TJQK_bonus = 5.0
                delta += r1_prefer_9_to_middle_over_bottom_close_when_mid8_and_bot_TJQK_bonus
                terms["r1_prefer_9_to_middle_over_bottom_close_when_mid8_and_bot_TJQK_bonus"] = r1_prefer_9_to_middle_over_bottom_close_when_mid8_and_bot_TJQK_bonus
            if 9 in put_bot_rs and (9 not in put_mid_rs):
                r1_put_9_to_bottom_instead_of_mid8_pen = -5.0
                delta += r1_put_9_to_bottom_instead_of_mid8_pen
                terms["r1_put_9_to_bottom_instead_of_mid8_pen"] = r1_put_9_to_bottom_instead_of_mid8_pen

    # Notes-driven (soft/general):
    # When Top is empty and we place exactly 1 to Top + 1 to Middle (none to Bottom),
    # and the Middle placement does NOT improve Middle structure (no pair/trips, no connector to existing Middle),
    # prefer putting the LOWER rank on Top (keeps Top weaker, reduces foul risk).
    #
    # Extra: if the dealt 3 contains a pair + kicker and we're taking the "keep 2, discard 1" line,
    # prefer placing a *pair* card to Middle and the *kicker* to Top (discarding the other pair card).
    r1_prefer_lower_to_top_when_no_mid_interaction_bonus = 0.0
    r1_prefer_higher_to_top_when_no_mid_interaction_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and len(act.place_middle) == 1 and len(act.place_bottom) == 0:
        pt_id = int(list(act.place_top)[0])
        pm_id = int(list(act.place_middle)[0])
        pt_r = int(card_id_to_card(pt_id).rank)
        pm_r = int(card_id_to_card(pm_id).rank)

        # Detect whether Middle placement actually "interacts" with the existing Middle cards.
        rc_mid_before = _rank_counts(middle_before)
        rc_mid_after = _rank_counts(list(middle_before) + [pm_id])
        best_before = max(rc_mid_before.values()) if rc_mid_before else 0
        best_after = max(rc_mid_after.values()) if rc_mid_after else 0
        makes_pair_or_better = best_after > best_before

        makes_connector = False
        if middle_before:
            for cid in middle_before:
                if abs(int(card_id_to_card(int(cid)).rank) - pm_r) == 1:
                    makes_connector = True
                    break

        # Only apply this rule when Middle placement isn't doing anything "special".
        if (not makes_pair_or_better) and (not makes_connector):
            # Pair+kicker pattern in dealt3 (2 same ranks, 1 singleton)
            rc_deal = _rank_counts(deal)
            pair_rank = max((int(r) for r, c in rc_deal.items() if c >= 2), default=0)
            kicker_rank = max((int(r) for r, c in rc_deal.items() if c == 1), default=0)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0

            # If we are discarding one copy of the pair, prefer (pair->Middle, kicker->Top).
            if pair_rank and kicker_rank and disc_r == pair_rank and pm_r == pair_rank and pt_r == kicker_rank:
                r1_prefer_lower_to_top_when_no_mid_interaction_bonus = 8.0
                delta += r1_prefer_lower_to_top_when_no_mid_interaction_bonus
                terms["r1_prefer_lower_to_top_when_no_mid_interaction_bonus"] = r1_prefer_lower_to_top_when_no_mid_interaction_bonus

            # Otherwise: simple ordering preference (Top should be lower/equal than Middle).
            elif pt_r > pm_r:
                r1_prefer_higher_to_top_when_no_mid_interaction_pen = -4.0
                delta += r1_prefer_higher_to_top_when_no_mid_interaction_pen
                terms["r1_prefer_higher_to_top_when_no_mid_interaction_pen"] = r1_prefer_higher_to_top_when_no_mid_interaction_pen
            elif pt_r < pm_r:
                r1_prefer_lower_to_top_when_no_mid_interaction_bonus = 2.0
                delta += r1_prefer_lower_to_top_when_no_mid_interaction_bonus
                terms["r1_prefer_lower_to_top_when_no_mid_interaction_bonus"] = r1_prefer_lower_to_top_when_no_mid_interaction_bonus

    # Round1 notes-driven: if Bottom is already a MADE straight (full), keep higher cards for Middle.
    # Prefer discarding the lowest dealt rank and placing the two highest into Middle.
    r1_keep_high_cards_for_middle_when_bottom_made_straight_bonus = 0.0
    r1_discard_high_instead_of_low_when_bottom_made_straight_pen = 0.0
    if is_round1 and len(bottom_before) == 5 and _is_5card_straight(bottom_before):
        if len(top_before) == 0 and len(middle_before) == 0 and len(act.place_middle) == 2 and len(act.place_top) == 0 and len(act.place_bottom) == 0:
            deal_rs = sorted(int(card_id_to_card(int(cid)).rank) for cid in deal)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else -1
            if deal_rs:
                low = int(deal_rs[0])
                if disc_r == low:
                    r1_keep_high_cards_for_middle_when_bottom_made_straight_bonus = 2.5
                    delta += r1_keep_high_cards_for_middle_when_bottom_made_straight_bonus
                    terms["r1_keep_high_cards_for_middle_when_bottom_made_straight_bonus"] = r1_keep_high_cards_for_middle_when_bottom_made_straight_bonus
                else:
                    r1_discard_high_instead_of_low_when_bottom_made_straight_pen = -2.5
                    delta += r1_discard_high_instead_of_low_when_bottom_made_straight_pen
                    terms["r1_discard_high_instead_of_low_when_bottom_made_straight_pen"] = r1_discard_high_instead_of_low_when_bottom_made_straight_pen

    # Round1 notes-driven: with Middle seeded 2-3, avoid dumping a 7 into Middle (it doesn't connect).
    # Prefer either keeping Middle empty/clean or playing elsewhere.
    r1_avoid_7_into_23_middle_pen = 0.0
    if is_round1 and len(middle_before) >= 2:
        mrs = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        if {2, 3}.issubset(mrs):
            put_mid_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if 7 in put_mid_rs:
                r1_avoid_7_into_23_middle_pen = -6.0
                delta += r1_avoid_7_into_23_middle_pen
                terms["r1_avoid_7_into_23_middle_pen"] = r1_avoid_7_into_23_middle_pen

    # -------------------------------------------------------------------------
    # Notes-driven micro rules for your 4 new feedback hands (keep VERY tight).
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # Notes-driven: targeted fixes for current round1_feedback mismatches (keep VERY tight).
    # -------------------------------------------------------------------------

    # (R1) If Bottom becomes TRIPS this turn, pairing a premium (A/K/Q) in Middle is safe and often best.
    # Targets: "pair the A in Middle once we made 777T bottom".
    r1_prefer_pair_middle_when_bottom_makes_trips_bonus = 0.0
    if is_round1 and len(act.place_bottom) >= 1 and len(act.place_middle) >= 1:
        new_bot = list(bottom_before) + list(act.place_bottom)
        brc = _rank_counts(new_bot)
        if (max(brc.values()) if brc else 0) >= 3:
            mrc_after = _rank_counts(list(middle_before) + list(act.place_middle))
            pair_rank = max((int(r) for r, c in mrc_after.items() if c >= 2), default=0)
            if pair_rank >= 12:
                # Only when Top is already seeded (so we aren't starving Top).
                top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
                if top_hi >= 10:
                    r1_prefer_pair_middle_when_bottom_makes_trips_bonus = 10.0
                    delta += r1_prefer_pair_middle_when_bottom_makes_trips_bonus
                    terms["r1_prefer_pair_middle_when_bottom_makes_trips_bonus"] = r1_prefer_pair_middle_when_bottom_makes_trips_bonus

    # (R2) If Top already has a broadway seed, and the deal contains 2+3, prefer putting BOTH into Middle
    # (connected low plan) rather than wasting one on Top.
    r1_prefer_23_to_middle_when_top_seeded_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(act.place_middle) == 2 and len(act.place_top) == 0:
        top_r = int(card_id_to_card(int(top_before[0])).rank)
        if top_r >= 12:
            pm_rs = sorted(int(card_id_to_card(int(cid)).rank) for cid in act.place_middle)
            if pm_rs == [2, 3]:
                disc_r = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0
                if disc_r >= 12:
                    r1_prefer_23_to_middle_when_top_seeded_bonus = 9.0
                    delta += r1_prefer_23_to_middle_when_top_seeded_bonus
                    terms["r1_prefer_23_to_middle_when_top_seeded_bonus"] = r1_prefer_23_to_middle_when_top_seeded_bonus

    # (R3) With Top seeded Q/K/A and Middle holding a 2, prefer placing a 5 into Middle (wheel synergy)
    # over placing it on Top as a junk cap.
    r1_prefer_5_to_middle_with_2_seed_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 1 and len(act.place_middle) == 1:
        top_r = int(card_id_to_card(int(top_before[0])).rank)
        if top_r >= 12:
            mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
            put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            if mid_r0 == 2 and put_mid_r == 5 and len(act.place_top) == 0:
                r1_prefer_5_to_middle_with_2_seed_bonus = 3.0
                delta += r1_prefer_5_to_middle_with_2_seed_bonus
                terms["r1_prefer_5_to_middle_with_2_seed_bonus"] = r1_prefer_5_to_middle_with_2_seed_bonus
    r1_put_5_to_top_when_mid2_pen = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 1 and len(act.place_top) == 1:
        top_r = int(card_id_to_card(int(top_before[0])).rank)
        if top_r >= 12 and int(card_id_to_card(int(middle_before[0])).rank) == 2:
            if int(card_id_to_card(int(list(act.place_top)[0])).rank) == 5:
                r1_put_5_to_top_when_mid2_pen = -2.5
                delta += r1_put_5_to_top_when_mid2_pen
                terms["r1_put_5_to_top_when_mid2_pen"] = r1_put_5_to_top_when_mid2_pen

    # (R4) When pairing Middle this turn and choosing between two close low cards for Top vs discard,
    # prefer keeping the higher on Top (7 over 6).
    r1_top_keep_higher_low_when_middle_pairs_bonus2 = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and act.discard_card is not None and len(act.place_middle) >= 1:
        # Did we make a pair in Middle?
        rc_b = _rank_counts(middle_before)
        rc_a = _rank_counts(list(middle_before) + list(act.place_middle))
        if (max(rc_a.values()) if rc_a else 0) >= 2 and (max(rc_b.values()) if rc_b else 0) < 2:
            put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
            if 6 <= disc_r <= 9 and put_top_r == disc_r + 1:
                r1_top_keep_higher_low_when_middle_pairs_bonus2 = 3.0
                delta += r1_top_keep_higher_low_when_middle_pairs_bonus2
                terms["r1_top_keep_higher_low_when_middle_pairs_bonus2"] = r1_top_keep_higher_low_when_middle_pairs_bonus2

    # (R5) Avoid overbuilding a LOW Middle pair when Bottom is only a modest pair with a big kicker.
    # Prefer sending the higher card to Top and keeping Middle small.
    r1_avoid_overbuilding_low_mid_pair_when_bot_pair_pen = 0.0
    if is_round1 and (max(_rank_counts(middle_before).values()) if middle_before else 0) >= 2:
        mrc = _rank_counts(middle_before)
        mid_pair_rank = max((int(r) for r, c in mrc.items() if c >= 2), default=0)
        brc = _rank_counts(bottom_before)
        bot_pair_rank = max((int(r) for r, c in brc.items() if c >= 2), default=0)
        bot_has_pair = (max(brc.values()) if brc else 0) >= 2
        bot_hi = max((int(card_id_to_card(int(cid)).rank) for cid in bottom_before), default=0)
        if mid_pair_rank and mid_pair_rank <= 4 and bot_has_pair and bot_pair_rank <= 6 and bot_hi >= 9:
            hi_put_mid = max((int(card_id_to_card(int(cid)).rank) for cid in act.place_middle), default=0)
            if hi_put_mid >= 8 and len(act.place_middle) >= 2:
                r1_avoid_overbuilding_low_mid_pair_when_bot_pair_pen = -8.0
                delta += r1_avoid_overbuilding_low_mid_pair_when_bot_pair_pen
                terms["r1_avoid_overbuilding_low_mid_pair_when_bot_pair_pen"] = r1_avoid_overbuilding_low_mid_pair_when_bot_pair_pen
    r1_prefer_low_to_middle_discard_high_when_mid_pair_bonus = 0.0
    if is_round1 and (max(_rank_counts(middle_before).values()) if middle_before else 0) >= 2 and len(act.place_middle) == 1:
        mrc = _rank_counts(middle_before)
        mid_pair_rank = max((int(r) for r, c in mrc.items() if c >= 2), default=0)
        if 2 <= mid_pair_rank <= 4 and act.discard_card is not None:
            put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
            if put_mid_r <= 5 and disc_r >= 8 and len(act.place_top) == 1 and int(card_id_to_card(int(list(act.place_top)[0])).rank) >= 10:
                r1_prefer_low_to_middle_discard_high_when_mid_pair_bonus = 6.0
                delta += r1_prefer_low_to_middle_discard_high_when_mid_pair_bonus
                terms["r1_prefer_low_to_middle_discard_high_when_mid_pair_bonus"] = r1_prefer_low_to_middle_discard_high_when_mid_pair_bonus

    # (R6) Don't discard a broadway when Top can safely take it (Q/K/A to Top).
    r1_keep_broadway_to_top_over_discard_bonus2 = 0.0
    r1_discard_broadway_when_top_open_pen = 0.0
    if is_round1 and act.discard_card is not None:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if disc_r >= 12 and len(top_before) <= 2:
            if len(act.place_top) == 1 and int(card_id_to_card(int(list(act.place_top)[0])).rank) == disc_r:
                r1_keep_broadway_to_top_over_discard_bonus2 = 6.0
                delta += r1_keep_broadway_to_top_over_discard_bonus2
                terms["r1_keep_broadway_to_top_over_discard_bonus2"] = r1_keep_broadway_to_top_over_discard_bonus2
            # Don't penalize discarding a broadway if Top is already seeded with that same rank (duplicate).
            if len(act.place_top) == 0 and top_hi >= 10 and int(top_hi) != int(disc_r):
                r1_discard_broadway_when_top_open_pen = -6.0
                delta += r1_discard_broadway_when_top_open_pen
                terms["r1_discard_broadway_when_top_open_pen"] = r1_discard_broadway_when_top_open_pen

    # (R7) When making a small Middle pair (like 22), prefer the higher kicker (8 over 7) if Bottom is premium AA+.
    r1_middle_pair_choose_higher_kicker_when_bottom_premium_bonus = 0.0
    if is_round1 and len(act.place_middle) == 2 and act.discard_card is not None:
        rc_b = _rank_counts(middle_before)
        rc_a = _rank_counts(list(middle_before) + list(act.place_middle))
        pair_rank = max((int(r) for r, c in rc_a.items() if c >= 2), default=0)
        if pair_rank == 2:
            brc = _rank_counts(bottom_before)
            bot_pair_rank = max((int(r) for r, c in brc.items() if c >= 2), default=0)
            if bot_pair_rank >= 13:
                kept_kicker = max((int(card_id_to_card(int(cid)).rank) for cid in act.place_middle if int(card_id_to_card(int(cid)).rank) != 2), default=0)
                disc_r = int(card_id_to_card(int(act.discard_card)).rank)
                if kept_kicker and disc_r and kept_kicker > disc_r and kept_kicker >= 7 and disc_r >= 6:
                    r1_middle_pair_choose_higher_kicker_when_bottom_premium_bonus = 2.0
                    delta += r1_middle_pair_choose_higher_kicker_when_bottom_premium_bonus
                    terms["r1_middle_pair_choose_higher_kicker_when_bottom_premium_bonus"] = (
                        r1_middle_pair_choose_higher_kicker_when_bottom_premium_bonus
                    )

    # (R8) K on Top (FL seed) and T into Middle when Middle already has an 8/9-ish connector.
    r1_prefer_K_top_T_middle_with_mid8_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 1 and len(act.place_top) == 1 and len(act.place_middle) == 1:
        mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
        put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        if mid_r0 in (8, 9) and put_top_r == 13 and put_mid_r == 10:
            r1_prefer_K_top_T_middle_with_mid8_bonus = 4.0
            delta += r1_prefer_K_top_T_middle_with_mid8_bonus
            terms["r1_prefer_K_top_T_middle_with_mid8_bonus"] = r1_prefer_K_top_T_middle_with_mid8_bonus

    # (R9) When Top is already seeded with K, prefer placing Q on Top over using a tiny card there.
    r1_prefer_Q_to_top_when_top_seeded_K_bonus = 0.0
    if is_round1 and len(top_before) == 1 and int(card_id_to_card(int(top_before[0])).rank) == 13 and len(act.place_top) == 1:
        put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        if put_top_r == 12:
            r1_prefer_Q_to_top_when_top_seeded_K_bonus = 3.5
            delta += r1_prefer_Q_to_top_when_top_seeded_K_bonus
            terms["r1_prefer_Q_to_top_when_top_seeded_K_bonus"] = r1_prefer_Q_to_top_when_top_seeded_K_bonus

    # (R10) With Top already holding an Ace and Middle being a tiny pair, prefer placing a high kicker (9+)
    # to Top rather than as a Middle kicker, especially if we're also pairing Bottom this turn.
    r1_prefer_high_to_top_over_middle_kicker_when_mid_low_pair_bonus = 0.0
    r1_put_high_to_middle_when_top_has_ace_pen = 0.0
    if is_round1 and len(top_before) >= 1:
        top_has_ace = any(int(card_id_to_card(int(cid)).rank) == 14 for cid in top_before)
        rc_mid0 = _rank_counts(middle_before)
        mid_pair_rank0 = max((int(r) for r, c in rc_mid0.items() if c >= 2), default=0)
        if top_has_ace and 2 <= mid_pair_rank0 <= 4:
            # Did this action make/keep a Bottom pair (often needed to keep up with Middle strength)?
            new_bot2 = list(bottom_before) + list(act.place_bottom)
            brc2 = _rank_counts(new_bot2)
            bot_has_pair_after = (max(brc2.values()) if brc2 else 0) >= 2
            if bot_has_pair_after:
                put_mid_hi = max((int(card_id_to_card(int(cid)).rank) for cid in act.place_middle), default=0)
                put_top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in act.place_top), default=0)
                if put_top_hi >= 9 and put_mid_hi == 0:
                    r1_prefer_high_to_top_over_middle_kicker_when_mid_low_pair_bonus = 2.4
                    delta += r1_prefer_high_to_top_over_middle_kicker_when_mid_low_pair_bonus
                    terms["r1_prefer_high_to_top_over_middle_kicker_when_mid_low_pair_bonus"] = (
                        r1_prefer_high_to_top_over_middle_kicker_when_mid_low_pair_bonus
                    )
                if put_mid_hi >= 9 and put_top_hi == 0:
                    r1_put_high_to_middle_when_top_has_ace_pen = -2.4
                    delta += r1_put_high_to_middle_when_top_has_ace_pen
                    terms["r1_put_high_to_middle_when_top_has_ace_pen"] = r1_put_high_to_middle_when_top_has_ace_pen

    # -------------------------------------------------------------------------
    # Extra targeted fixes for the current 17-hand round1_feedback set.
    # Keep these pattern-based and tightly gated.
    # -------------------------------------------------------------------------

    # (R11) If Top already has K, and the deal contains Q plus a card that PAIRS Middle,
    # prefer Q->Top, pair-card->Middle, and discard the duplicate K (avoid dumping K to Bottom).
    r1_discard_dup_king_keep_pair_middle_bonus = 0.0
    if is_round1 and len(top_before) == 1 and int(card_id_to_card(int(top_before[0])).rank) == 13:
        # We are placing exactly 1 to Top and 1 to Middle, and discarding a King.
        disc_r = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0
        if disc_r == 13 and len(act.place_top) == 1 and len(act.place_middle) == 1:
            put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            # Must be Q to Top.
            if put_top_r == 12:
                # Must pair Middle.
                rc_b = _rank_counts(middle_before)
                rc_a = _rank_counts(list(middle_before) + list(act.place_middle))
                if (max(rc_a.values()) if rc_a else 0) >= 2 and (max(rc_b.values()) if rc_b else 0) < 2:
                    # Bottom is not already pairish (so we don't need the extra K there).
                    brc = _rank_counts(bottom_before)
                    if (max(brc.values()) if brc else 0) < 2:
                        r1_discard_dup_king_keep_pair_middle_bonus = 10.0
                        delta += r1_discard_dup_king_keep_pair_middle_bonus
                        terms["r1_discard_dup_king_keep_pair_middle_bonus"] = r1_discard_dup_king_keep_pair_middle_bonus

    # (R12) When Bottom is already a premium pair (AA/KK) and Top is empty,
    # a dealt pair should usually go to Middle (don't waste one copy on Top).
    r1_put_dealt_pair_to_middle_when_bottom_premium_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_middle) == 2 and len(act.place_top) == 0:
        brc = _rank_counts(bottom_before)
        bot_pair_rank = max((int(r) for r, c in brc.items() if c >= 2), default=0)
        if bot_pair_rank >= 13:
            pm_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if len(pm_rs) == 2 and pm_rs[0] == pm_rs[1]:
                r1_put_dealt_pair_to_middle_when_bottom_premium_bonus = 14.0
                delta += r1_put_dealt_pair_to_middle_when_bottom_premium_bonus
                terms["r1_put_dealt_pair_to_middle_when_bottom_premium_bonus"] = r1_put_dealt_pair_to_middle_when_bottom_premium_bonus

    # (R13) If Bottom is becoming a 4-flush (or already a 3-flush) and you can pair Middle with either
    # a tiny rank (2/3) or a higher rank (6+), prefer pairing the higher one.
    r1_prefer_higher_middle_pair_over_tiny_when_bottom_flushy_bonus = 0.0
    if is_round1 and len(act.place_middle) == 1 and act.discard_card is not None:
        # Bottom flushy after action?
        new_bot2 = list(bottom_before) + list(act.place_bottom)
        sb = _suit_counts(new_bot2)
        bot_flushy = (max(sb.values()) if sb else 0) >= 4
        if not bot_flushy:
            sb0 = _suit_counts(bottom_before)
            bot_flushy = (max(sb0.values()) if sb0 else 0) >= 3 and any(int(card_id_to_card(int(cid)).suit) in sb0 for cid in act.place_bottom)
        if bot_flushy:
            rc_b = _rank_counts(middle_before)
            # Does placing this card make a pair?
            rc_a = _rank_counts(list(middle_before) + list(act.place_middle))
            best_b = max(rc_b.values()) if rc_b else 0
            best_a = max(rc_a.values()) if rc_a else 0
            if best_a >= 2 and best_b < 2:
                put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                disc_r = int(card_id_to_card(int(act.discard_card)).rank)
                # If discarding a higher pair option (6+) to instead make a tiny pair (<=3), penalize.
                if put_mid_r <= 3 and disc_r >= 6:
                    delta += -6.0
                    terms["r1_tiny_mid_pair_when_discarding_better_pair_pen"] = -6.0
                # Reward pairing 6+ when the alternative tiny pair exists in deal.
                if put_mid_r >= 6 and disc_r <= 3:
                    r1_prefer_higher_middle_pair_over_tiny_when_bottom_flushy_bonus = 6.0
                    delta += r1_prefer_higher_middle_pair_over_tiny_when_bottom_flushy_bonus
                    terms["r1_prefer_higher_middle_pair_over_tiny_when_bottom_flushy_bonus"] = (
                        r1_prefer_higher_middle_pair_over_tiny_when_bottom_flushy_bonus
                    )

    # (R14) With Top seeded Q/K/A and Middle a single 8/9, prefer placing a low card (<=4) to Middle
    # rather than to Top (keep Top from junk).
    r1_low_to_middle_when_mid_89_and_top_seeded_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 1 and len(act.place_middle) == 1 and len(act.place_top) == 0:
        top_r = int(card_id_to_card(int(top_before[0])).rank)
        mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
        put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        if top_r >= 12 and mid_r0 in (8, 9) and put_mid_r <= 4:
            r1_low_to_middle_when_mid_89_and_top_seeded_bonus = 3.0
            delta += r1_low_to_middle_when_mid_89_and_top_seeded_bonus
            terms["r1_low_to_middle_when_mid_89_and_top_seeded_bonus"] = r1_low_to_middle_when_mid_89_and_top_seeded_bonus

    # (R15) If Bottom already has a high pair (QQ+), Top is empty, and deal contains A+K,
    # prefer K->Top and A->Middle (FL pressure + stable Middle), discarding the kicker.
    r1_prefer_K_top_A_middle_when_bottom_high_pair_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and len(act.place_middle) == 1 and act.discard_card is not None:
        brc = _rank_counts(bottom_before)
        bot_pair_rank = max((int(r) for r, c in brc.items() if c >= 2), default=0)
        if bot_pair_rank >= 12:
            put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            put_mid_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
            if put_top_r == 13 and put_mid_r == 14 and disc_r <= 9:
                r1_prefer_K_top_A_middle_when_bottom_high_pair_bonus = 6.0
                delta += r1_prefer_K_top_A_middle_when_bottom_high_pair_bonus
                terms["r1_prefer_K_top_A_middle_when_bottom_high_pair_bonus"] = r1_prefer_K_top_A_middle_when_bottom_high_pair_bonus

    # (R16) If Middle is already a pair and Bottom is already a pair, prefer A->Top and J->Bottom
    # rather than stuffing both high cards into Middle.
    r1_prefer_A_top_J_bottom_when_midpair_botpair_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(act.place_top) == 1 and len(act.place_bottom) == 1 and act.discard_card is not None:
        rc_mid0 = _rank_counts(middle_before)
        rc_bot0 = _rank_counts(bottom_before)
        mid_has_pair0 = (max(rc_mid0.values()) if rc_mid0 else 0) >= 2
        bot_has_pair0 = (max(rc_bot0.values()) if rc_bot0 else 0) >= 2
        if mid_has_pair0 and bot_has_pair0:
            put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            put_bot_r = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
            if put_top_r == 14 and put_bot_r == 11:
                r1_prefer_A_top_J_bottom_when_midpair_botpair_bonus = 6.0
                delta += r1_prefer_A_top_J_bottom_when_midpair_botpair_bonus
                terms["r1_prefer_A_top_J_bottom_when_midpair_botpair_bonus"] = r1_prefer_A_top_J_bottom_when_midpair_botpair_bonus

    # (R17) If Middle is 8+T (2 cards) and Top is empty, prefer placing J to Middle (8-T-J run potential)
    # over placing J to Top, especially when Bottom is a 3-flush plan already.
    r1_prefer_J_to_middle_with_8T_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 2 and len(act.place_middle) == 1 and len(act.place_top) == 0:
        mrs = sorted(int(card_id_to_card(int(cid)).rank) for cid in middle_before)
        if mrs == [8, 10] and int(card_id_to_card(int(list(act.place_middle)[0])).rank) == 11:
            sb = _suit_counts(bottom_before)
            if (max(sb.values()) if sb else 0) >= 3:
                r1_prefer_J_to_middle_with_8T_bonus = 3.0
                delta += r1_prefer_J_to_middle_with_8T_bonus
                terms["r1_prefer_J_to_middle_with_8T_bonus"] = r1_prefer_J_to_middle_with_8T_bonus

    # (R18) If Top already has Ace, and deal contains Queen, strongly avoid discarding that Queen.
    r1_discard_Q_when_top_has_A_pen = 0.0
    if is_round1 and act.discard_card is not None:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        top_has_ace = any(int(card_id_to_card(int(cid)).rank) == 14 for cid in top_before)
        if top_has_ace and disc_r == 12:
            r1_discard_Q_when_top_has_A_pen = -4.0
            delta += r1_discard_Q_when_top_has_A_pen
            terms["r1_discard_Q_when_top_has_A_pen"] = r1_discard_Q_when_top_has_A_pen

    # (A) If Bottom is a 2-card high-ish cluster (e.g. T/J), prefer adding the connector card to Bottom
    # rather than a low kicker that "kills" straight development.
    # Targets your idx=0 note: prefer 8 -> Bottom (J-T-8) over 6 -> Bottom (J-T-6).
    r1_bottom_prefer_connector_over_low_kicker_bonus = 0.0
    if (
        is_round1
        and len(bottom_before) == 2
        and len(act.place_bottom) == 1
        and len(top_before) == 1
        and len(middle_before) == 2
        and (max(_rank_counts(bottom_before).values()) if bottom_before else 0) < 2
    ):
        bot_rs = sorted({_r(int(cid)) for cid in bottom_before})
        if len(bot_rs) == 2 and bot_rs[0] >= 10 and (bot_rs[1] - bot_rs[0]) <= 2:
            put_bot_r = _r(int(list(act.place_bottom)[0]))
            # Reward adding a mid-connector (8/9/T) more than a low card (<=7).
            if put_bot_r >= 8:
                r1_bottom_prefer_connector_over_low_kicker_bonus = 2.0
                delta += r1_bottom_prefer_connector_over_low_kicker_bonus
                terms["r1_bottom_prefer_connector_over_low_kicker_bonus"] = r1_bottom_prefer_connector_over_low_kicker_bonus

    # (B) With Top empty and deal contains A+K+Q while Middle is low, prefer A->Middle and K->Top
    # discarding Q (safer ordering + FL setup).
    # Targets your idx=1 note.
    r1_prefer_A_middle_K_top_over_A_top_Q_middle_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 2 and len(act.place_top) == 1 and len(act.place_middle) == 1:
        deal_rs = sorted({_r(int(cid)) for cid in deal})
        if 14 in deal_rs and 13 in deal_rs and 12 in deal_rs:
            mid_hi = max((_r(int(cid)) for cid in middle_before), default=0)
            if mid_hi <= 8:
                put_top_r = _r(int(list(act.place_top)[0]))
                put_mid_r = _r(int(list(act.place_middle)[0]))
                disc_r = _r(int(act.discard_card)) if act.discard_card is not None else 0
                if put_top_r == 13 and put_mid_r == 14 and disc_r == 12:
                    r1_prefer_A_middle_K_top_over_A_top_Q_middle_bonus = 3.0
                    delta += r1_prefer_A_middle_K_top_over_A_top_Q_middle_bonus
                    terms["r1_prefer_A_middle_K_top_over_A_top_Q_middle_bonus"] = r1_prefer_A_middle_K_top_over_A_top_Q_middle_bonus

    # (C) When Top is already a high seed (Q+), and Middle is a low singleton (<=5),
    # prefer putting a low card to Middle (to "interact") rather than wasting it in Top.
    # Targets your idx=3 note: 2 to Middle with 4.
    r1_low_to_middle_over_top_when_top_seeded_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 1 and len(act.place_middle) == 1 and len(act.place_top) == 0:
        top_r = _r(int(top_before[0]))
        mid_r0 = _r(int(middle_before[0]))
        put_mid_r = _r(int(list(act.place_middle)[0]))
        if top_r >= 12 and mid_r0 <= 5 and put_mid_r <= 5 and abs(put_mid_r - mid_r0) <= 2:
            r1_low_to_middle_over_top_when_top_seeded_bonus = 3.0
            delta += r1_low_to_middle_over_top_when_top_seeded_bonus
            terms["r1_low_to_middle_over_top_when_top_seeded_bonus"] = r1_low_to_middle_over_top_when_top_seeded_bonus

    # (D) If we're putting a connector to Bottom and only choosing which LOW card to keep on Top,
    # prefer keeping the higher low card and discarding the tiny one.
    # Targets idx=0 remaining tie: keep 6 on Top, discard 2.
    r1_top_keep_higher_low_over_tiny_when_bottom_gets_connector_bonus = 0.0
    if (
        is_round1
        and len(top_before) == 1
        and len(middle_before) == 2
        and len(bottom_before) == 2
        and len(act.place_top) == 1
        and len(act.place_bottom) == 1
        and act.discard_card is not None
        and len(act.place_middle) == 0
    ):
        top0 = _r(int(top_before[0]))
        if top0 >= 12:
            put_bot_r = _r(int(list(act.place_bottom)[0]))
            put_top_r = _r(int(list(act.place_top)[0]))
            disc_r = _r(int(act.discard_card))
            # Bottom connector-ish, Top/Discard both low: keep the higher low, ditch the tiny.
            if put_bot_r >= 8 and put_top_r <= 7 and disc_r <= 7 and disc_r <= 3 and put_top_r >= 5:
                r1_top_keep_higher_low_over_tiny_when_bottom_gets_connector_bonus = 1.0
                delta += r1_top_keep_higher_low_over_tiny_when_bottom_gets_connector_bonus
                terms["r1_top_keep_higher_low_over_tiny_when_bottom_gets_connector_bonus"] = (
                    r1_top_keep_higher_low_over_tiny_when_bottom_gets_connector_bonus
                )

        # Additional (notes-driven): when Middle starts as a singleton (len==1),
        # making a pair there is a major stabilizer, even if we also add a second non-pair card.
        # This helps prefer lines like "make the pair in Middle and keep Top open".
        r1_middle_make_pair_from_singleton_bonus = 0.0
        if is_round1 and len(middle_before) == 1:
            rc_before2 = _rank_counts(middle_before)
            rc_after2 = _rank_counts(list(middle_before) + list(act.place_middle))
            before_best = max(rc_before2.values()) if rc_before2 else 0
            after_best = max(rc_after2.values()) if rc_after2 else 0
            if before_best == 1 and after_best >= 2:
                r1_middle_make_pair_from_singleton_bonus = 4.0
                delta += r1_middle_make_pair_from_singleton_bonus
                terms["r1_middle_make_pair_from_singleton_bonus"] = r1_middle_make_pair_from_singleton_bonus

                # Notes-driven: if we just stabilized Middle by pairing the singleton, don't waste the
                # other kept card by dumping a low kicker into Top (especially when Top is already seeded high).
                # Prefer keeping that kicker in Middle instead.
                r1_middle_pair_keep_kicker_in_middle_over_top_pen = 0.0
                top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
                if top_hi >= 12 and len(act.place_top) == 1 and len(act.place_middle) == 1:
                    top_put_rank = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                    if top_put_rank <= 9:
                        r1_middle_pair_keep_kicker_in_middle_over_top_pen = -3.0
                        delta += r1_middle_pair_keep_kicker_in_middle_over_top_pen
                        terms["r1_middle_pair_keep_kicker_in_middle_over_top_pen"] = r1_middle_pair_keep_kicker_in_middle_over_top_pen

        # Notes-driven: if Bottom is an existing 3-flush but the current deal does NOT contain any card
        # of that suit (so we can't extend it this turn), then stabilizing Middle by making a pair is
        # especially valuable (instead of chasing disconnected kickers).
        r1_middle_pair_when_bottom_3flush_dead_bonus = 0.0
        if is_round1 and len(bottom_before) == 3 and len(middle_before) == 1 and len(act.place_middle) == 2:
            sb = _suit_counts(bottom_before)
            suit3 = next((s for s, c in sb.items() if c == 3), None)
            if suit3 is not None:
                deal_has_suit3 = any(int(card_id_to_card(int(cid)).suit) == int(suit3) for cid in deal)
                if not deal_has_suit3:
                    # Middle after action has a pair?
                    rc_after3 = _rank_counts(list(middle_before) + list(act.place_middle))
                    if (max(rc_after3.values()) if rc_after3 else 0) >= 2:
                        # IMPORTANT: don't encourage discarding premium cards (A/K/Q) just to make a small Middle pair.
                        disc_rank = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0
                        if disc_rank <= 10:
                            r1_middle_pair_when_bottom_3flush_dead_bonus = 18.0
                            delta += r1_middle_pair_when_bottom_3flush_dead_bonus
                            terms["r1_middle_pair_when_bottom_3flush_dead_bonus"] = r1_middle_pair_when_bottom_3flush_dead_bonus

        # Additional (narrow): when Middle is already 3 cards with exactly one pair,
        # making TWO-PAIR in Middle is a major goal.
        # Gate tightly to avoid impacting broad behavior.
        r1_middle_make_two_pair_bonus = 0.0
        rc_before_tp = _rank_counts(middle_before)
        rc_after_tp = _rank_counts(list(middle_before) + list(act.place_middle))
        before_pairs = sum(1 for _r, c in rc_before_tp.items() if c >= 2)
        after_pairs = sum(1 for _r, c in rc_after_tp.items() if c >= 2)
        if len(middle_before) == 3 and before_pairs == 1 and after_pairs >= 2 and len(act.place_middle) == 1:
            r1_middle_make_two_pair_bonus = 14.0
            delta += r1_middle_make_two_pair_bonus
            terms["r1_middle_make_two_pair_bonus"] = r1_middle_make_two_pair_bonus

        # Additional (narrow): when Middle is exactly a made pair (2 cards),
        # forming two-pair in Middle by placing BOTH Round1 cards there can be very strong,
        # especially with a high new pair (J/Q/K/A). This supports lines like "AA to Middle".
        r1_middle_make_two_pair_from_pair_bonus = 0.0
        if is_round1 and len(middle_before) == 2 and len(act.place_middle) == 2:
            # Middle starts as a pair (two cards same rank).
            if len(rc_before_tp) == 1 and (max(rc_before_tp.values()) if rc_before_tp else 0) == 2:
                # Middle ends as exactly two-pair in 4 cards (no trips).
                if len(rc_after_tp) == 2 and all(v == 2 for v in rc_after_tp.values()):
                    pair_ranks_after = [int(r) for r, c in rc_after_tp.items() if c == 2]
                    before_pair_rank = next((int(r) for r, c in rc_before_tp.items() if c == 2), 0)
                    new_pair_rank = next((r for r in pair_ranks_after if r != before_pair_rank), 0)
                    if new_pair_rank >= 11:
                        r1_middle_make_two_pair_from_pair_bonus = 10.0
                        delta += r1_middle_make_two_pair_from_pair_bonus
                        terms["r1_middle_make_two_pair_from_pair_bonus"] = r1_middle_make_two_pair_from_pair_bonus

    # Round1: when Middle is already a made pair (2 cards), and we're placing 2 cards to Middle (keeping 2, discarding 1),
    # prefer keeping the higher ranks in Middle and discarding the lowest, especially when Bottom has a flush engine
    # that the dealt cards do not support anyway.
    r1_middle_pair_keep_high_discard_low_bonus = 0.0
    r1_middle_pair_discard_high_pen = 0.0
    if is_round1 and len(middle_before) == 2 and len(act.place_middle) == 2 and act.discard_card is not None:
        rc_mid = _rank_counts(middle_before)
        mid_is_pair = (len(rc_mid) == 1) and (max(rc_mid.values()) if rc_mid else 0) == 2
        if mid_is_pair:
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            disc_rank = int(card_id_to_card(int(act.discard_card)).rank)
            kept_ranks = [int(card_id_to_card(int(cid)).rank) for cid in list(act.place_top) + list(act.place_middle) + list(act.place_bottom)]
            if kept_ranks:
                # "Bottom has flush engine we can't support this deal" => don't waste high cards elsewhere.
                sb = _suit_counts(bottom_before)
                suit3 = next((s for s, c in sb.items() if c == 3), None)
                deal_supports_bottom_flush = False
                if suit3 is not None:
                    deal_supports_bottom_flush = any(int(card_id_to_card(int(cid)).suit) == int(suit3) for cid in deal)

                if (not deal_supports_bottom_flush) and disc_rank == min(deal_ranks) and max(kept_ranks) == max(deal_ranks):
                    r1_middle_pair_keep_high_discard_low_bonus = 2.5
                    delta += r1_middle_pair_keep_high_discard_low_bonus
                    terms["r1_middle_pair_keep_high_discard_low_bonus"] = r1_middle_pair_keep_high_discard_low_bonus

                # Penalize discarding the highest deal card when we're just adding two cards to an existing middle pair.
                if disc_rank == max(deal_ranks):
                    r1_middle_pair_discard_high_pen = -2.0
                    delta += r1_middle_pair_discard_high_pen
                    terms["r1_middle_pair_discard_high_pen"] = r1_middle_pair_discard_high_pen

    # Notes-driven (narrow): specific stability line —
    # when Top is seeded Q/K, Middle is TT, Bottom is AA, and deal has (J + small),
    # prefer sending J to Bottom and the small to Middle (keeps Middle/Btm "open" in your notes).
    r1_prefer_J_to_bottom_when_mid_TT_bot_AA_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 2 and len(bottom_before) == 2 and act.discard_card is not None:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        rc_mid0 = _rank_counts(middle_before)
        rc_bot0 = _rank_counts(bottom_before)
        mid_pair_rank = next((int(r) for r, c in rc_mid0.items() if c == 2), 0) if len(rc_mid0) == 1 else 0
        bot_pair_rank = next((int(r) for r, c in rc_bot0.items() if c == 2), 0) if len(rc_bot0) == 1 else 0
        if top_hi >= 12 and mid_pair_rank == 10 and bot_pair_rank == 14:
            if len(act.place_middle) == 1 and len(act.place_bottom) == 1:
                rm = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                rb = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
                if rb == 11 and rm <= 6:
                    r1_prefer_J_to_bottom_when_mid_TT_bot_AA_bonus = 4.0
                    delta += r1_prefer_J_to_bottom_when_mid_TT_bot_AA_bonus
                    terms["r1_prefer_J_to_bottom_when_mid_TT_bot_AA_bonus"] = r1_prefer_J_to_bottom_when_mid_TT_bot_AA_bonus

    # Round1: if the DEAL contains a pair and Middle is a singleton, prefer placing BOTH pair cards into Middle.
    # (Avoid splitting one to Top early unless it pairs Top or is a premium seed.)
    r1_middle_make_pair_from_dealt_pair_bonus = 0.0
    if is_round1 and len(middle_before) == 1 and len(act.place_middle) == 2:
        r0 = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        r1 = int(card_id_to_card(int(list(act.place_middle)[1])).rank)
        if r0 == r1:
            r1_middle_make_pair_from_dealt_pair_bonus = 8.0
            delta += r1_middle_make_pair_from_dealt_pair_bonus
            terms["r1_middle_make_pair_from_dealt_pair_bonus"] = r1_middle_make_pair_from_dealt_pair_bonus

    # Round1: grouping straight potential in Middle early is valuable.
    # This targets notes like "5 7 8 is grouped better; 5 2 7 blocks straight chance".
    r1_middle_group_3card_run_bonus = 0.0
    r1_miss_middle_group_3card_run_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 1:
        mid_r = int(card_id_to_card(int(middle_before[0])).rank)

        def _rank(cid: int) -> int:
            return int(card_id_to_card(int(cid)).rank)

        # Bonus when we put BOTH cards into Middle and they form a tight 3-card straight cluster.
        if len(act.place_middle) == 2 and len(act.place_top) == 0 and len(act.place_bottom) == 0:
            rs = sorted({mid_r, _rank(int(list(act.place_middle)[0])), _rank(int(list(act.place_middle)[1]))})
            if len(rs) == 3:
                span = rs[-1] - rs[0]
                # Tight cluster (e.g., 5-7-8, 5-6-7, 7-8-9); allow 3-gap max.
                if span <= 3:
                    r1_middle_group_3card_run_bonus = 4.0
                    delta += r1_middle_group_3card_run_bonus
                    terms["r1_middle_group_3card_run_bonus"] = r1_middle_group_3card_run_bonus

        # Small penalty when we instead place one of the "cluster cards" to Top.
        if len(act.place_middle) == 1 and len(act.place_top) == 1 and len(act.place_bottom) == 0:
            r_mid = _rank(int(list(act.place_middle)[0]))
            r_top = _rank(int(list(act.place_top)[0]))
            rs = sorted({mid_r, r_mid, r_top})
            if len(rs) == 3:
                span = rs[-1] - rs[0]
                if span <= 3 and r_top <= 11:
                    r1_miss_middle_group_3card_run_pen = -3.0
                    delta += r1_miss_middle_group_3card_run_pen
                    terms["r1_miss_middle_group_3card_run_pen"] = r1_miss_middle_group_3card_run_pen

    # Notes-driven: when Middle already has a 2-card connector (e.g. 7-8),
    # strongly prefer completing the 3-card run (6-7-8 / 7-8-9) over a gapped card.
    r1_middle_complete_3run_from_connector_bonus = 0.0
    r1_discard_connector_completer_pen = 0.0
    if is_round1 and len(middle_before) == 2 and len(act.place_middle) == 1 and act.discard_card is not None:
        mb = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
        if len(mb) == 2 and (mb[1] - mb[0]) == 1 and mb[1] <= 9:
            # Focus on low/medium connectors (e.g. 6-7 / 7-8 / 8-9).
            # For high connectors like 9-T, Top seeding with Q/K often dominates.
            put_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
            want = {mb[0] - 1, mb[1] + 1}
            if put_r in want:
                r1_middle_complete_3run_from_connector_bonus = 2.5
                delta += r1_middle_complete_3run_from_connector_bonus
                terms["r1_middle_complete_3run_from_connector_bonus"] = r1_middle_complete_3run_from_connector_bonus
            if disc_r in want and put_r not in want:
                r1_discard_connector_completer_pen = -2.5
                delta += r1_discard_connector_completer_pen
                terms["r1_discard_connector_completer_pen"] = r1_discard_connector_completer_pen

    # Round1: when Middle has exactly 2 cards and we are adding exactly 1 card to Middle (and discarding 1),
    # prefer the card that creates a tighter 3-card straight cluster in Middle.
    #
    # This matches notes like: with Middle (4,7), choosing 5 is better than choosing 10 because it keeps
    # Middle's straight potential alive instead of turning it into a disconnected high kicker hand.
    r1_middle_choose_tighter_span_bonus = 0.0
    r1_discard_tighter_span_pen = 0.0
    if (
        is_round1
        and len(middle_before) == 2
        and len(act.place_middle) == 1
        and act.discard_card is not None
        and len(act.place_bottom) == 0
        and len(act.place_top) == 1
    ):
        mb = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
        put_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        # Only when both options are non-premium-ish (avoid interfering with A/K/Q placement logic elsewhere).
        if put_r <= 11 and disc_r <= 11 and len(mb) == 2:
            def _span(rs: list[int]) -> int:
                rset = sorted(set(int(x) for x in rs))
                if len(rset) < 2:
                    return 0
                return int(rset[-1] - rset[0])

            span_put = _span([mb[0], mb[1], put_r])
            span_disc = _span([mb[0], mb[1], disc_r])
            # Reward choosing the tighter span when it is actually a "cluster" (<=3).
            # Notes-driven: when the alternative is very disconnected, weight this more strongly.
            if span_put < span_disc and span_put <= 3:
                r1_middle_choose_tighter_span_bonus = 1.5 if span_disc <= 4 else 4.5
                delta += r1_middle_choose_tighter_span_bonus
                terms["r1_middle_choose_tighter_span_bonus"] = r1_middle_choose_tighter_span_bonus
            # Penalize discarding the card that would have created a tight cluster.
            if span_disc <= 3 and span_put > span_disc:
                r1_discard_tighter_span_pen = -1.5 if span_put <= 4 else -4.5
                delta += r1_discard_tighter_span_pen
                terms["r1_discard_tighter_span_pen"] = r1_discard_tighter_span_pen

            # Extra: if we are placing into Middle a rank that is already present on Bottom
            # AND it creates a wide/disconnected Middle, penalize (your “T already used bottom” notes).
            bottom_ranks = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
            r1_middle_put_dup_bottom_rank_when_disc_pen = 0.0
            if put_r in bottom_ranks and span_put > 3 and span_disc <= 3:
                r1_middle_put_dup_bottom_rank_when_disc_pen = -3.0
                delta += r1_middle_put_dup_bottom_rank_when_disc_pen
                terms["r1_middle_put_dup_bottom_rank_when_disc_pen"] = r1_middle_put_dup_bottom_rank_when_disc_pen

    # Notes-driven: when Middle has A + low card, prefer extending the wheel/low-straight seed (A23/A34)
    # over parking a random high kicker that "caps" Middle early.
    r1_middle_extend_wheel_seed_bonus = 0.0
    r1_discard_middle_wheel_extender_pen = 0.0
    if is_round1 and len(middle_before) == 2 and len(act.place_middle) == 1 and act.discard_card is not None:
        mb_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        put_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if 14 in mb_ranks and any(r in mb_ranks for r in (2, 3, 4)):
            # Prefer adding 3/4/5 to build A23/A34/A45 patterns.
            if put_r in (3, 4, 5) and put_r not in mb_ranks:
                r1_middle_extend_wheel_seed_bonus = 4.0
                delta += r1_middle_extend_wheel_seed_bonus
                terms["r1_middle_extend_wheel_seed_bonus"] = r1_middle_extend_wheel_seed_bonus
            if disc_r in (3, 4, 5) and disc_r not in mb_ranks:
                r1_discard_middle_wheel_extender_pen = -4.0
                delta += r1_discard_middle_wheel_extender_pen
                terms["r1_discard_middle_wheel_extender_pen"] = r1_discard_middle_wheel_extender_pen

    # Round1: when Top is already seeded high, prefer placing a medium connector into Middle
    # (rather than adding it to Top) if it improves Middle connectivity.
    # Targets notes like "8 to Middle works well with 7; makes no sense to put it on Top".
    r1_connector_to_middle_over_top_bonus = 0.0
    r1_connector_to_top_over_middle_pen = 0.0
    r1_discard_connector_and_put_low_on_top_pen = 0.0
    r1_keep_connector_to_middle_discard_low_bonus = 0.0
    if is_round1 and len(middle_before) == 1 and len(top_before) >= 1 and len(act.place_bottom) == 1:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if top_hi >= 12:
            mid_r = int(card_id_to_card(int(middle_before[0])).rank)

            def _rank(cid: int) -> int:
                return int(card_id_to_card(int(cid)).rank)

            if len(act.place_top) == 1 and len(act.place_middle) == 0:
                r_top = _rank(int(list(act.place_top)[0]))
                if 5 <= r_top <= 11 and abs(r_top - mid_r) <= 2:
                    r1_connector_to_top_over_middle_pen = -2.5
                    delta += r1_connector_to_top_over_middle_pen
                    terms["r1_connector_to_top_over_middle_pen"] = r1_connector_to_top_over_middle_pen

                # Notes-driven: don't waste a tiny card on Top while discarding a perfect connector to Middle.
                # Example: Top seeded A, Middle=8, deal has 9 and 5; prefer 9->Middle and discard 5 (not 5->Top and discard 9).
                if r_top <= 6 and act.discard_card is not None:
                    disc_r = _rank(int(act.discard_card))
                    # Check whether the deal contained a clean connector to Middle (gap <= 1).
                    has_connector_in_deal = any(
                        abs(_rank(int(cid)) - int(mid_r)) <= 1 for cid in deal
                    )
                    if has_connector_in_deal and abs(int(disc_r) - int(mid_r)) <= 1:
                        r1_discard_connector_and_put_low_on_top_pen = -6.0
                        delta += r1_discard_connector_and_put_low_on_top_pen
                        terms["r1_discard_connector_and_put_low_on_top_pen"] = r1_discard_connector_and_put_low_on_top_pen
            if len(act.place_middle) == 1 and len(act.place_top) == 0:
                r_mid_put = _rank(int(list(act.place_middle)[0]))
                if 5 <= r_mid_put <= 11 and abs(r_mid_put - mid_r) <= 2:
                    r1_connector_to_middle_over_top_bonus = 2.5
                    delta += r1_connector_to_middle_over_top_bonus
                    terms["r1_connector_to_middle_over_top_bonus"] = r1_connector_to_middle_over_top_bonus

                    # Extra: if we keep the connector in Middle and discard a low junk card, reward that.
                    if act.discard_card is not None:
                        disc_r = _rank(int(act.discard_card))
                        if disc_r <= 6 and abs(int(r_mid_put) - int(mid_r)) <= 1:
                            r1_keep_connector_to_middle_discard_low_bonus = 4.0
                            delta += r1_keep_connector_to_middle_discard_low_bonus
                            terms["r1_keep_connector_to_middle_discard_low_bonus"] = r1_keep_connector_to_middle_discard_low_bonus

    # Notes-driven: when Bottom already has a made pair (2 cards) and Top is seeded high (K/Q/A),
    # don't waste a mid card on Top; feed it to Bottom as a kicker instead (keeps Top clean and Bottom stronger).
    r1_prefer_kicker_to_bottom_over_top_when_bottom_pair_bonus = 0.0
    r1_put_mid_kicker_to_top_when_bottom_pair_pen = 0.0
    if is_round1 and len(top_before) == 1 and len(bottom_before) == 2:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        rc_bot0 = _rank_counts(bottom_before)
        bot_pair = (max(rc_bot0.values()) if rc_bot0 else 0) >= 2
        if top_hi >= 12 and bot_pair:
            if len(act.place_top) == 1 and len(act.place_bottom) == 0 and len(act.place_middle) == 1:
                r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                # Only for non-premium kickers (avoid overriding cases where we actually want to build Top).
                if 7 <= r_top <= 11:
                    r1_put_mid_kicker_to_top_when_bottom_pair_pen = -5.0
                    delta += r1_put_mid_kicker_to_top_when_bottom_pair_pen
                    terms["r1_put_mid_kicker_to_top_when_bottom_pair_pen"] = r1_put_mid_kicker_to_top_when_bottom_pair_pen
            if len(act.place_top) == 0 and len(act.place_bottom) == 1 and len(act.place_middle) == 1:
                r_bot = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
                if 7 <= r_bot <= 11:
                    r1_prefer_kicker_to_bottom_over_top_when_bottom_pair_bonus = 5.0
                    delta += r1_prefer_kicker_to_bottom_over_top_when_bottom_pair_bonus
                    terms["r1_prefer_kicker_to_bottom_over_top_when_bottom_pair_bonus"] = r1_prefer_kicker_to_bottom_over_top_when_bottom_pair_bonus

    # Notes-driven: when BOTH Middle and Bottom are already pairs, distribute the two kept cards
    # across them (high card to Bottom, low card to Middle) instead of stacking both into Middle.
    r1_distribute_kickers_between_pairs_bonus = 0.0
    r1_stack_both_kickers_into_middle_pen = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 2 and len(bottom_before) == 2:
        rc_mid0 = _rank_counts(middle_before)
        rc_bot0 = _rank_counts(bottom_before)
        if (max(rc_mid0.values()) if rc_mid0 else 0) >= 2 and (max(rc_bot0.values()) if rc_bot0 else 0) >= 2:
            if len(act.place_middle) == 2 and len(act.place_bottom) == 0:
                r1_stack_both_kickers_into_middle_pen = -2.0
                delta += r1_stack_both_kickers_into_middle_pen
                terms["r1_stack_both_kickers_into_middle_pen"] = r1_stack_both_kickers_into_middle_pen
            if len(act.place_middle) == 1 and len(act.place_bottom) == 1 and len(act.place_top) == 0:
                r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                r_bot = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
                if r_bot >= r_mid:
                    r1_distribute_kickers_between_pairs_bonus = 2.0
                    delta += r1_distribute_kickers_between_pairs_bonus
                    terms["r1_distribute_kickers_between_pairs_bonus"] = r1_distribute_kickers_between_pairs_bonus

    # Round1: Ace to Middle is often safer than Ace to Top when Bottom is already strong
    # and Middle is still weak (keeps future flexibility to park another Ace).
    # Targets notes like "Ace to Middle is safer; Ace to Top is risky early".
    r1_ace_to_middle_safer_bonus = 0.0
    r1_ace_to_top_risky_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(middle_before) == 2:
        rc_mid = _rank_counts(middle_before)
        mid_has_pair = (max(rc_mid.values()) if rc_mid else 0) >= 2
        mid_hi = max((int(card_id_to_card(int(cid)).rank) for cid in middle_before), default=0)
        rc_bot = _rank_counts(bottom_before)
        bot_has_pair = (max(rc_bot.values()) if rc_bot else 0) >= 2

        def _ranks(ids):
            return [int(card_id_to_card(int(cid)).rank) for cid in ids]

        placed_top_ranks = _ranks(act.place_top)
        placed_mid_ranks = _ranks(act.place_middle)
        top_has_ace = any(r == 14 for r in placed_top_ranks)
        mid_has_ace = any(r == 14 for r in placed_mid_ranks)
        if (not mid_has_pair) and bot_has_pair and mid_hi <= 6:
            if mid_has_ace and (not top_has_ace):
                r1_ace_to_middle_safer_bonus = 3.5
                delta += r1_ace_to_middle_safer_bonus
                terms["r1_ace_to_middle_safer_bonus"] = r1_ace_to_middle_safer_bonus
            if top_has_ace and (not mid_has_ace):
                r1_ace_to_top_risky_pen = -3.5
                delta += r1_ace_to_top_risky_pen
                terms["r1_ace_to_top_risky_pen"] = r1_ace_to_top_risky_pen

    # If Middle already has pair+singleton (len=3) and a dealt card matches the singleton rank,
    # penalize putting that matching card to Top (missing easy two-pair in Middle).
    r1_miss_middle_two_pair_to_top_pen = 0.0
    if is_round1 and len(middle_before) == 3 and len(act.place_top) == 1 and len(act.place_middle) == 0:
        rc_before = _rank_counts(middle_before)
        pair_ranks_before = [int(r) for r, c in rc_before.items() if c >= 2]
        singleton_ranks_before = [int(r) for r, c in rc_before.items() if c == 1]
        if len(pair_ranks_before) == 1 and len(singleton_ranks_before) == 1:
            top_rank = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if top_rank == int(singleton_ranks_before[0]):
                r1_miss_middle_two_pair_to_top_pen = -6.0
                delta += r1_miss_middle_two_pair_to_top_pen
                terms["r1_miss_middle_two_pair_to_top_pen"] = r1_miss_middle_two_pair_to_top_pen

    # Round1: when choosing what to put into a 1-card Middle (and the other card is discarded),
    # prefer the higher rank if it gives similar straight-connectedness.
    r1_middle_high_card_vs_discard_bonus = 0.0
    if (
        is_round1
        and len(middle_before) == 1
        and len(act.place_middle) == 1
        and len(act.place_top) == 1
        and len(act.place_bottom) == 0
        and act.discard_card is not None
    ):
        mid0 = int(card_id_to_card(int(middle_before[0])).rank)
        put = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        disc = int(card_id_to_card(int(act.discard_card)).rank)
        # Only when both options are "similarly connected" to the existing middle card.
        if abs(put - mid0) == abs(disc - mid0) and abs(put - mid0) <= 6:
            if put > disc:
                r1_middle_high_card_vs_discard_bonus = 7.5
                delta += r1_middle_high_card_vs_discard_bonus
                terms["r1_middle_high_card_vs_discard_bonus"] = r1_middle_high_card_vs_discard_bonus

    # Round1: prefer placing a clear high card (K/A) into Middle over discarding it,
    # especially when Top already has a high seed.
    r1_middle_keep_high_instead_of_discard_bonus = 0.0
    if is_round1 and len(act.place_middle) == 1 and act.discard_card is not None:
        r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        r_disc = int(card_id_to_card(int(act.discard_card)).rank)
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if top_hi >= 12 and r_mid >= 13 and r_disc <= 10:
            r1_middle_keep_high_instead_of_discard_bonus = 3.5
            delta += r1_middle_keep_high_instead_of_discard_bonus
            terms["r1_middle_keep_high_instead_of_discard_bonus"] = r1_middle_keep_high_instead_of_discard_bonus

    # Notes-driven: also avoid the inverse blunder: discarding K/A/Q while placing a small, non-pairing
    # card into Middle (common "keep K middle" feedback).
    r1_middle_discard_high_instead_of_low_pen = 0.0
    if is_round1 and len(middle_before) == 2 and len(act.place_middle) == 1 and act.discard_card is not None:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        r_disc = int(card_id_to_card(int(act.discard_card)).rank)
        if top_hi >= 12 and r_disc >= 13 and r_mid <= 9:
            r1_middle_discard_high_instead_of_low_pen = -4.0
            delta += r1_middle_discard_high_instead_of_low_pen
            terms["r1_middle_discard_high_instead_of_low_pen"] = r1_middle_discard_high_instead_of_low_pen

    # Notes-driven: when Top is already seeded high and we have A+K to split between Top/Middle,
    # prefer A in Middle and K in Top (FL/ordering planning).
    r1_prefer_A_to_middle_over_top_when_top_seeded_bonus = 0.0
    if (
        is_round1
        and max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0) >= 12
        and len(middle_before) == 1
        and len(act.place_top) == 1
        and len(act.place_middle) == 1
    ):
        r_top_put = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        r_mid_put = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
        if {r_top_put, r_mid_put} == {13, 14}:
            if r_mid_put == 14 and r_top_put == 13:
                r1_prefer_A_to_middle_over_top_when_top_seeded_bonus = 2.5
            else:
                r1_prefer_A_to_middle_over_top_when_top_seeded_bonus = -2.5
            delta += r1_prefer_A_to_middle_over_top_when_top_seeded_bonus
            terms["r1_prefer_A_to_middle_over_top_when_top_seeded_bonus"] = r1_prefer_A_to_middle_over_top_when_top_seeded_bonus

    # If a dealt card would complete a Middle pair but we instead put it on Top, penalize (small).
    # Keep it narrow: only when Top is empty before, and the Top card is not a premium (A/K/Q).
    r1_miss_middle_pair_to_top_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and len(act.place_middle) == 1:
        top_cid = int(list(act.place_top)[0])
        top_rank = int(card_id_to_card(top_cid).rank)
        # Middle rank set before action:
        mid_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        if top_rank in mid_ranks and top_rank < 12:
            r1_miss_middle_pair_to_top_pen = -3.0
            delta += r1_miss_middle_pair_to_top_pen
            terms["r1_miss_middle_pair_to_top_pen"] = r1_miss_middle_pair_to_top_pen

    # Round1: when Middle already has a pair, prefer seeding Top with a single high card (A/K/Q)
    # instead of parking it in Middle (keeps FL outs without weakening Middle ordering).
    r1_top_single_high_seed_bonus = 0.0
    if is_round1 and len(act.place_top) == 1:
        mr = _rank_counts(middle_before)
        mid_has_pair = (max(mr.values()) if mr else 0) >= 2
        tr = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        if mid_has_pair and tr >= 12:
            r1_top_single_high_seed_bonus = 3.0
            delta += r1_top_single_high_seed_bonus
            terms["r1_top_single_high_seed_bonus"] = r1_top_single_high_seed_bonus

    # Notes-driven: when Top is empty and we are choosing between two broadways (e.g., Q vs J),
    # do NOT discard the higher broadway while placing the lower one on Top.
    r1_top_choose_higher_broadway_over_discard_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and act.discard_card is not None:
        put_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if put_r >= 11 and disc_r >= 11 and disc_r > put_r:
            r1_top_choose_higher_broadway_over_discard_pen = -8.0
            delta += r1_top_choose_higher_broadway_over_discard_pen
            terms["r1_top_choose_higher_broadway_over_discard_pen"] = r1_top_choose_higher_broadway_over_discard_pen

    # Notes-driven: also avoid discarding a higher broadway while keeping a lower broadway OFF Top
    # (e.g. discard Q, keep J in Middle) when Top is empty.
    r1_discard_higher_broadway_keep_lower_offtop_pen = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 0 and act.discard_card is not None:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if disc_r >= 11:
            kept_ranks = [int(card_id_to_card(int(cid)).rank) for cid in (list(act.place_middle) + list(act.place_bottom))]
            # Ignore Aces here; the issue is discarding Q/K while keeping J/Q/K somewhere off-Top.
            kept_broadways_nonA = [r for r in kept_ranks if 11 <= r <= 13]
            if kept_broadways_nonA and disc_r in (12, 13) and disc_r > max(kept_broadways_nonA):
                r1_discard_higher_broadway_keep_lower_offtop_pen = -8.0
                delta += r1_discard_higher_broadway_keep_lower_offtop_pen
                terms["r1_discard_higher_broadway_keep_lower_offtop_pen"] = r1_discard_higher_broadway_keep_lower_offtop_pen

    # Notes-driven: with Top empty, avoid discarding Q/K/A if we aren't even using it.
    # This captures "Q top is good / FL outs matter" style notes.
    r1_discard_premium_with_empty_top_pen = 0.0
    if is_round1 and len(top_before) == 0 and act.discard_card is not None:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if disc_r >= 12:
            put_top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank) if len(act.place_top) == 1 else 0
            if put_top_r < disc_r:
                # Allow discarding a premium if it clearly enables a strong plan elsewhere:
                # - Middle forms a 3-card run seed (incl wheel A23), or
                # - Middle makes a high pair (QQ+), or
                # - Bottom becomes a 4-flush / 4-straight draw, or completes straight/flush.
                mid_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_mid})
                has_mid_3run = False
                if {14, 2, 3}.issubset(set(mid_ranks)):
                    has_mid_3run = True
                if (not has_mid_3run) and len(mid_ranks) >= 3:
                    for i in range(len(mid_ranks)):
                        for j in range(i + 1, len(mid_ranks)):
                            for k in range(j + 1, len(mid_ranks)):
                                rs = [mid_ranks[i], mid_ranks[j], mid_ranks[k]]
                                if (max(rs) - min(rs)) == 2 and len(set(rs)) == 3:
                                    has_mid_3run = True
                                    break
                            if has_mid_3run:
                                break
                        if has_mid_3run:
                            break

                rc_mid_after = _rank_counts(new_mid)
                mid_max = max(rc_mid_after.values()) if rc_mid_after else 0
                mid_pair_rank = max((int(r) for r, c in rc_mid_after.items() if c >= 2), default=0)
                has_mid_high_pair = (mid_max >= 2) and (mid_pair_rank >= 12)

                bot_draw_ok = (len(new_bot) == 4 and (_is_4card_flush_draw(new_bot) or _is_4card_straight_draw(new_bot)))
                bot_made_ok = (len(new_bot) == 5 and (_is_5card_flush(new_bot) or _is_5card_straight(new_bot)))

                if not (has_mid_3run or has_mid_high_pair or bot_draw_ok or bot_made_ok):
                    r1_discard_premium_with_empty_top_pen = -6.0
                    delta += r1_discard_premium_with_empty_top_pen
                    terms["r1_discard_premium_with_empty_top_pen"] = r1_discard_premium_with_empty_top_pen

    # Round1: if Middle already has a strong made pair (e.g. 99/TT/JJ+),
    # then pairing Top early can be great (keeps Top from being "trash" and doesn't threaten order).
    # This targets cases like: Top has 8x, Middle has 99, and deal contains another 8 -> put it Top.
    r1_top_pair_when_middle_strong_pair_bonus = 0.0
    r1_miss_top_pair_when_middle_strong_pair_pen = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 2:
        rc_mid = _rank_counts(middle_before)
        # Middle is exactly a pair (2 cards same rank).
        if len(rc_mid) == 1 and (max(rc_mid.values()) if rc_mid else 0) == 2:
            mid_pair_rank = next((int(r) for r, c in rc_mid.items() if c == 2), 0)
            if mid_pair_rank >= 9:
                top_rank = int(card_id_to_card(int(top_before[0])).rank)
                # Is there a matching rank in the deal?
                match_id = next((int(cid) for cid in deal if int(card_id_to_card(int(cid)).rank) == int(top_rank)), None)
                if match_id is not None:
                    match_in_top = int(match_id) in set(int(x) for x in act.place_top)
                    match_discarded = act.discard_card is not None and int(act.discard_card) == int(match_id)
                    match_elsewhere = int(match_id) in set(int(x) for x in (list(act.place_middle) + list(act.place_bottom)))

                    # Reward successfully pairing Top.
                    if match_in_top:
                        r1_top_pair_when_middle_strong_pair_bonus = 9.0
                        delta += r1_top_pair_when_middle_strong_pair_bonus
                        terms["r1_top_pair_when_middle_strong_pair_bonus"] = r1_top_pair_when_middle_strong_pair_bonus
                    # Penalize discarding or placing the matching card elsewhere.
                    elif match_discarded or match_elsewhere:
                        r1_miss_top_pair_when_middle_strong_pair_pen = -6.0
                        delta += r1_miss_top_pair_when_middle_strong_pair_pen
                        terms["r1_miss_top_pair_when_middle_strong_pair_pen"] = r1_miss_top_pair_when_middle_strong_pair_pen

    # Round1: allow "KQ to Top" style FL seeding when Middle already has a pair.
    # Shared scoring strongly dislikes placing 2 cards to Top early; but with a made Middle pair,
    # seeding Top with two high distinct ranks (Q/K/A) gives "double outs" to make a qualifying Top pair.
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 2:
        # Middle has an existing pair (from Round0 placement).
        mr: Dict[int, int] = {}
        for cid in middle_before:
            r = int(card_id_to_card(int(cid)).rank)
            mr[r] = mr.get(r, 0) + 1
        mid_has_pair = (max(mr.values()) if mr else 0) >= 2

        top_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
        top_distinct = len(set(top_ranks)) == 2
        top_high = all(r >= 12 for r in top_ranks)  # Q/K/A only

        if mid_has_pair and top_distinct and top_high:
            bonus = 20.0
            delta += bonus
            terms["r1_top_2card_high_seed_bonus"] = bonus

    # Extend an existing Bottom 3-flush (very important Round1 engine).
    if is_round1 and len(bottom_before) == 3:
        # Notes-driven (tight): when Bottom is 3 cards with a PAIR and exactly a 2-flush (2 of one suit),
        # and the suited cards include a high card (J+), and Top is already seeded high (Q/K/A),
        # then extending Bottom to a 3-flush with ONE suited card is often best — but do NOT
        # dump an extra off-suit card into Bottom at the same time.
        r1_bottom_pair_extend_2flush3_bonus = 0.0
        r1_bottom_pair_extend_2flush3_pen_dump_offsuit = 0.0
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if top_hi >= 12 and len(middle_before) == 1:
            rc_bot3 = _rank_counts(bottom_before)
            bot_has_pair = (max(rc_bot3.values()) if rc_bot3 else 0) >= 2
            sb3 = _suit_counts(bottom_before)
            suit2 = next((s for s, c in sb3.items() if c == 2), None)
            if bot_has_pair and suit2 is not None:
                # Require the suited cards already in Bottom to include J+ (so it's a real flush plan, not tiny trash).
                suited_in_bot = [int(cid) for cid in bottom_before if int(card_id_to_card(int(cid)).suit) == int(suit2)]
                suited_bot_hi = max((int(card_id_to_card(int(cid)).rank) for cid in suited_in_bot), default=0)
                if suited_bot_hi >= 11:
                    deal_suited2 = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit2)]
                    if deal_suited2:
                        deal_suited2_hi = max((int(card_id_to_card(int(cid)).rank) for cid in deal_suited2), default=0)
                        placed_bottom = list(act.place_bottom or [])
                        placed_suited = [int(cid) for cid in placed_bottom if int(card_id_to_card(int(cid)).suit) == int(suit2)]
                        placed_offsuit = [int(cid) for cid in placed_bottom if int(card_id_to_card(int(cid)).suit) != int(suit2)]

                        # If Middle singleton can be paired by the kept deal cards, prefer that stability
                        # over extending a low-quality 3-flush from a paired Bottom.
                        mid_r0 = int(card_id_to_card(int(middle_before[0])).rank)
                        kept = [int(cid) for cid in deal if act.discard_card is None or int(cid) != int(act.discard_card)]
                        can_pair_mid = any(int(card_id_to_card(int(cid)).rank) == mid_r0 for cid in kept)

                        # Reward: place EXACTLY ONE suited extender to Bottom (and keep the other kept card off Bottom).
                        # Gate: extender must be at least 7, and we should not be skipping an available middle pair.
                        extender_rank = int(card_id_to_card(int(placed_suited[0])).rank) if placed_suited else 0
                        if len(placed_suited) == 1 and len(placed_bottom) == 1 and extender_rank >= 7 and (not can_pair_mid):
                            r1_bottom_pair_extend_2flush3_bonus = 9.0
                            delta += r1_bottom_pair_extend_2flush3_bonus
                            terms["r1_bottom_pair_extend_2flush3_bonus"] = r1_bottom_pair_extend_2flush3_bonus

                        # Penalize: using the suited extender on Top/Middle instead of Bottom.
                        r1_bottom_pair_miss_2flush3_pen = 0.0
                        if deal_suited2 and deal_suited2_hi >= 7 and (not can_pair_mid):
                            kept_suited2 = [
                                int(cid)
                                for cid in deal_suited2
                                if act.discard_card is None or int(cid) != int(act.discard_card)
                            ]
                            if kept_suited2 and (not placed_suited):
                                misplaced = any(
                                    int(cid) in set(kept_suited2) for cid in (list(act.place_top) + list(act.place_middle))
                                )
                                if misplaced:
                                    r1_bottom_pair_miss_2flush3_pen = -3.0
                                    delta += r1_bottom_pair_miss_2flush3_pen
                                    terms["r1_bottom_pair_miss_2flush3_pen"] = r1_bottom_pair_miss_2flush3_pen

                        # Penalize discarding the suited extender outright.
                        r1_bottom_pair_discard_2flush3_extender_pen = 0.0
                        if (deal_suited2_hi >= 7) and (not can_pair_mid) and act.discard_card is not None and int(act.discard_card) in set(deal_suited2):
                            r1_bottom_pair_discard_2flush3_extender_pen = -8.0
                            delta += r1_bottom_pair_discard_2flush3_extender_pen
                            terms["r1_bottom_pair_discard_2flush3_extender_pen"] = r1_bottom_pair_discard_2flush3_extender_pen

                        # Penalize: dumping an extra off-suit card into Bottom while extending the 2-flush.
                        if placed_suited and placed_offsuit:
                            r1_bottom_pair_extend_2flush3_pen_dump_offsuit = -18.0
                            delta += r1_bottom_pair_extend_2flush3_pen_dump_offsuit
                            terms["r1_bottom_pair_extend_2flush3_pen_dump_offsuit"] = r1_bottom_pair_extend_2flush3_pen_dump_offsuit

        scb = _suit_counts(bottom_before)
        # If Bottom already has 3 of one suit, strongly prefer keeping/placing that suit to Bottom.
        for suit, cnt in scb.items():
            if cnt != 3:
                continue
            placed_bottom_suited = [
                int(cid) for cid in act.place_bottom if int(card_id_to_card(int(cid)).suit) == int(suit)
            ]

            # If Bottom is already a 3-flush, placing an off-suit 4th card effectively kills the flush plan.
            # In Round 1 we strongly avoid doing that unless it creates a real alternative (eg 4-card straight draw).
            placed_bottom_offsuit = [
                int(cid) for cid in act.place_bottom if int(card_id_to_card(int(cid)).suit) != int(suit)
            ]
            if placed_bottom_offsuit and len(new_bot) in (4, 5):
                # If we add off-suit into a 3-flush Bottom, the flush is dead.
                # Allow it only when we are clearly pivoting into a strong straight draw.
                straight_ok = _is_4card_straight_draw(new_bot[:4]) if len(new_bot) == 5 else _is_4card_straight_draw(new_bot)
                # Also allow killing the 3-flush if we are upgrading Bottom into an immediate made hand.
                #
                # Important nuance (from your notes):
                # - If we are *closing Bottom to 5* (len==5), killing the 3-flush is much more costly because
                #   we lose a high-probability flush line with 9 cards to come. In that case, only allow
                #   killing when Bottom becomes a truly premium 5-card made hand (straight/flush/full house+),
                #   not merely trips / two pair.
                rc_after = _rank_counts(new_bot)
                n_pairs_after = sum(1 for _r, c in rc_after.items() if c >= 2)
                has_trips_after = (max(rc_after.values()) if rc_after else 0) >= 3
                made_ok_4 = (n_pairs_after >= 2) or has_trips_after
                max_count = (max(rc_after.values()) if rc_after else 0)
                has_pair_also = any(c == 2 for c in rc_after.values())
                full_house_or_better = (max_count >= 4) or (max_count == 3 and has_pair_also)
                made_ok_5 = _is_5card_flush(new_bot) or _is_5card_straight(new_bot) or full_house_or_better
                made_ok = made_ok_5 if len(new_bot) == 5 else made_ok_4
                if (not straight_ok) and (not made_ok):
                    if len(new_bot) == 4:
                        # If the existing 3-flush is already high (A/K), it's an especially valuable plan.
                        # With 9 cards to come, we should be very reluctant to kill it for a weak 4-card made hand.
                        hi3 = max((int(card_id_to_card(int(cid)).rank) for cid in bottom_before), default=0)
                        # Stronger penalty: killing a 3-flush on Bottom in Round1 is a major blunder unless
                        # we're clearly pivoting to a strong straight draw or a real made hand.
                        # The shared base scorer can still overvalue "pairing" Bottom here.
                        pen_close = 40.0 if hi3 >= 13 else 34.0
                    else:
                        pen_close = 40.0
                    delta -= pen_close
                    terms["r1_bottom_kill_3flush_with_offsuit_pen"] = -pen_close

            deal_suited = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit)]
            if not deal_suited:
                continue

            # If we can complete the flush immediately (Bottom goes 3->5 with 2 suited cards),
            # that's often worth doing in Round 1, especially when the suited cards are not premium.
            if len(new_bot) == 5 and len(act.place_bottom) == 2 and len(placed_bottom_suited) == 2 and _is_5card_flush(new_bot):
                suited_ranks = [int(card_id_to_card(int(cid)).rank) for cid in placed_bottom_suited]
                # Stronger when the suited cards are low/medium (not useful elsewhere).
                is_nonpremium = max(suited_ranks) < 12  # below Q
                bonus = 40.0 if is_nonpremium else 28.0
                delta += bonus
                terms["r1_bottom_complete_3flush_to_flush_bonus"] = bonus

            # Reward making a 4-flush with 1 slot left.
            if len(placed_bottom_suited) == 1 and len(new_bot) == 4 and _is_4card_flush_draw(new_bot):
                # NOTE: base evaluate_board severely undervalues "4-flush with 1 slot left" because
                # it assumes the last card is essentially random. In practice, you can steer future
                # placements, so this needs to be a strong Round-1-specific signal.
                bonus = 30.0
                delta += bonus
                terms["r1_bottom_extend_3flush_to_4flush_bonus"] = bonus
                # When we extend Bottom's 3-flush, prefer putting a high card (Q/K/A) into Middle
                # if Top is already seeded high (helps the FL pairing plan).
                r1_extend_3flush_seed_middle_high_bonus = 0.0
                if len(act.place_middle) == 1 and len(act.place_top) == 0:
                    top_hi = _max_rank(top_before)
                    r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                    if top_hi >= 12 and r_mid >= 12:
                        r1_extend_3flush_seed_middle_high_bonus = 10.0
                        delta += r1_extend_3flush_seed_middle_high_bonus
                        terms["r1_extend_3flush_seed_middle_high_bonus"] = r1_extend_3flush_seed_middle_high_bonus
                # Notes-driven combo: extend 3-flush -> 4-flush AND make a Middle pair with the other kept card.
                r1_bottom_4flush_plus_middle_pair_combo_bonus = 0.0
                # Only apply when we CANNOT complete the flush right now (i.e., the deal has only 1 suited card).
                # If we have two suited cards available, completing the flush dominates and should win.
                if len(deal_suited) == 1 and len(act.place_top) == 0 and len(act.place_bottom) == 1 and len(act.place_middle) == 1:
                    pm = int(list(act.place_middle)[0])
                    pm_rank = int(card_id_to_card(pm).rank)
                    mid_ranks_before = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
                    if pm_rank in mid_ranks_before:
                        r1_bottom_4flush_plus_middle_pair_combo_bonus = 65.0
                        delta += r1_bottom_4flush_plus_middle_pair_combo_bonus
                        terms["r1_bottom_4flush_plus_middle_pair_combo_bonus"] = r1_bottom_4flush_plus_middle_pair_combo_bonus
            # Penalize discarding the suited extender when Bottom is already 3-flush.
            if act.discard_card is not None and int(act.discard_card) in deal_suited and len(placed_bottom_suited) == 0:
                pen = 20.0
                delta -= pen
                terms["r1_discard_suited_extender_for_bottom_3flush_pen"] = -pen
            # Small penalty if we keep the suited extender but fail to put it on Bottom.
            kept_suited = [int(cid) for cid in deal_suited if act.discard_card is None or int(cid) != int(act.discard_card)]
            if kept_suited and len(placed_bottom_suited) == 0:
                # If we placed a suited extender to Top/Middle, penalize "missing the Bottom engine".
                if any(int(cid) in kept_suited for cid in list(act.place_top) + list(act.place_middle)):
                    pen2 = 10.0
                    delta -= pen2
                    terms["r1_miss_bottom_3flush_extension_pen"] = -pen2

    # Round1: when Bottom already has a meaningful flush plan, and the deal contains the SUITED ACE,
    # prefer putting that Ace onto Bottom (A-high flush draw) rather than seeding Top with it.
    #
    # This targets cases like: Bottom has multiple hearts, deal contains A♥, but solver parks A♥ on Top.
    r1_bottom_prefer_suited_ace_bonus = 0.0
    r1_miss_bottom_suited_ace_pen = 0.0
    if is_round1:
        placed_total = int(len(top_before) + len(middle_before) + len(bottom_before))
        # Gate tightly to true Round1 stage (after Round0): 5 cards placed.
        if placed_total == 5 and len(bottom_before) in (2, 3, 4):
            sb = _suit_counts(bottom_before)
            for suit, cnt in sb.items():
                if cnt < 2:
                    continue
                ace_id = next(
                    (
                        int(cid)
                        for cid in deal
                        if int(card_id_to_card(int(cid)).rank) == 14 and int(card_id_to_card(int(cid)).suit) == int(suit)
                    ),
                    None,
                )
                if ace_id is None:
                    continue
                if act.discard_card is not None and int(act.discard_card) == int(ace_id):
                    continue

                ace_to_bottom = int(ace_id) in set(int(x) for x in act.place_bottom)
                ace_to_top = int(ace_id) in set(int(x) for x in act.place_top)
                ace_to_middle = int(ace_id) in set(int(x) for x in act.place_middle)

                if ace_to_bottom:
                    bonus = 10.0 if cnt == 2 else 6.0
                    delta += bonus
                    r1_bottom_prefer_suited_ace_bonus = bonus
                    terms["r1_bottom_prefer_suited_ace_bonus"] = bonus

                if (ace_to_top or ace_to_middle) and (not ace_to_bottom):
                    placed_suited_bottom = any(int(card_id_to_card(int(cid)).suit) == int(suit) for cid in act.place_bottom)
                    pen = 10.0 if cnt >= 3 else 6.0
                    if placed_suited_bottom:
                        # softened: we still extended flush, just without the Ace high.
                        pen = 4.0
                    delta -= pen
                    r1_miss_bottom_suited_ace_pen = -pen
                    terms["r1_miss_bottom_suited_ace_pen"] = -pen

    # Round1: preserve Bottom 2-flush seeds early.
    # If Bottom has exactly 2 cards of the same suit and the deal contains a card of that suit,
    # avoid placing an off-suit card into Bottom (it permanently kills the flush).
    r1_bottom_kill_2flush_with_offsuit_pen = 0.0
    r1_bottom_extend_2flush_to_3flush_bonus = 0.0
    if is_round1 and len(bottom_before) == 2 and len(new_bot) == 3 and len(act.place_bottom) == 1:
        sb = _suit_counts(bottom_before)
        suit2 = next((s for s, c in sb.items() if c == 2), None)
        if suit2 is not None:
            deal_suited = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit2)]
            if deal_suited:
                placed_bottom = int(list(act.place_bottom)[0])
                placed_suit = int(card_id_to_card(int(placed_bottom)).suit)

                # If we placed a suited card and now have a 3-flush, reward (engine).
                if placed_suit == int(suit2):
                    r1_bottom_extend_2flush_to_3flush_bonus = 14.0
                    delta += r1_bottom_extend_2flush_to_3flush_bonus
                    terms["r1_bottom_extend_2flush_to_3flush_bonus"] = r1_bottom_extend_2flush_to_3flush_bonus
                else:
                    # We placed off-suit into Bottom; flush is dead.
                    # Allow only if we are upgrading Bottom into a clearly strong made hand (two-pair or trips+).
                    rc_after = _rank_counts(new_bot)
                    n_pairs_after = sum(1 for _r, c in rc_after.items() if c >= 2)
                    has_trips_after = (max(rc_after.values()) if rc_after else 0) >= 3
                    made_ok = (n_pairs_after >= 2) or has_trips_after
                    # Notes-driven exception: also allow killing the 2-flush if the off-suit card
                    # makes an immediate Bottom PAIR, and Middle is threatening to become (small) trips.
                    if not made_ok and n_pairs_after >= 1:
                        # Middle already has a pair, and the deal contains the 3rd card to make trips?
                        rc_mid = _rank_counts(middle_before)
                        mid_pair_rank = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
                        if 2 <= mid_pair_rank <= 4:
                            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
                            if deal_ranks.count(mid_pair_rank) >= 1:
                                made_ok = True
                                bonus = 6.0
                                delta += bonus
                                terms["r1_allow_kill_2flush_for_bottom_pair_when_mid_low_pair_bonus"] = bonus
                    if not made_ok:
                        r1_bottom_kill_2flush_with_offsuit_pen = -10.0
                        delta += r1_bottom_kill_2flush_with_offsuit_pen
                        terms["r1_bottom_kill_2flush_with_offsuit_pen"] = r1_bottom_kill_2flush_with_offsuit_pen

                # (Intentionally no "misplace" penalty here: sometimes you correctly keep a suited card
                # for Top outs / row ordering, even if it doesn't extend the Bottom 2-flush.)

    # Round1: preserve/extend Bottom straight seeds early.
    # If Bottom has 2 cards and placing 1 card creates a real 3-card run (eg 7-8-9),
    # reward it heavily (base evaluate_board undervalues this steerable line).
    if is_round1 and len(bottom_before) == 2 and len(new_bot) == 3 and len(act.place_bottom) == 1:
        if _is_3card_run(new_bot):
            bonus = 18.0
            delta += bonus
            terms["r1_bottom_extend_2run_to_3run_bonus"] = bonus

            # Notes-driven combo: if we're extending Bottom into a 3-run AND we can simultaneously
            # make a pair in Middle (without touching Top), prefer that line.
            # This matches "pair the 6 in Middle, build 8-9-T on Bottom" style.
            r1_middle_pair_plus_bottom_3run_combo_bonus = 0.0
            if len(top_before) == 1:
                top_hi = int(card_id_to_card(int(top_before[0])).rank)
            else:
                top_hi = 0
            if top_hi >= 12 and len(middle_before) == 2 and len(act.place_middle) == 1 and len(act.place_top) == 0:
                rc_mid_before = _rank_counts(middle_before)
                rc_mid_after = _rank_counts(list(middle_before) + list(act.place_middle))
                best_b = max(rc_mid_before.values()) if rc_mid_before else 0
                best_a = max(rc_mid_after.values()) if rc_mid_after else 0
                if best_a > best_b:
                    r1_middle_pair_plus_bottom_3run_combo_bonus = 12.0
                    delta += r1_middle_pair_plus_bottom_3run_combo_bonus
                    terms["r1_middle_pair_plus_bottom_3run_combo_bonus"] = r1_middle_pair_plus_bottom_3run_combo_bonus

        # Notes-driven: also value the "gutshot 3-card straight seed" when Bottom is a 2-card connector
        # and we add the high-end card two steps up (e.g. 7-8 + T => span 3, missing 9).
        # This supports lines like: pair 55 in Middle while keeping Bottom aiming for 7-8-9-T.
        r1_bottom_extend_2run_to_3span_gutshot_bonus = 0.0
        if not _is_3card_run(new_bot):
            brs = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
            if len(brs) == 3 and (brs[-1] - brs[0]) == 3:
                bb = sorted(int(card_id_to_card(int(cid)).rank) for cid in bottom_before)
                if len(bb) == 2 and abs(int(bb[1]) - int(bb[0])) == 1:
                    placed_r = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
                    if placed_r == int(bb[1]) + 2:
                        # Only when we are ALSO pairing Middle (otherwise this can over-encourage loose gutshots).
                        rc_mid_b = _rank_counts(middle_before)
                        rc_mid_a = _rank_counts(list(middle_before) + list(act.place_middle))
                        if (max(rc_mid_a.values()) if rc_mid_a else 0) >= 2 and (max(rc_mid_b.values()) if rc_mid_b else 0) < 2:
                            disc_r = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0
                            top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
                            if disc_r <= 3 and len(act.place_top) == 0 and top_hi >= 12:
                                r1_bottom_extend_2run_to_3span_gutshot_bonus = 24.0
                                delta += r1_bottom_extend_2run_to_3span_gutshot_bonus
                                terms["r1_bottom_extend_2run_to_3span_gutshot_bonus"] = (
                                    r1_bottom_extend_2run_to_3span_gutshot_bonus
                                )

    # Round1: if a dealt card would have created a 3-card run with Bottom's 2-card seed,
    # strongly avoid DISCARDING it.
    if is_round1 and len(bottom_before) == 2 and act.discard_card is not None:
        cand = list(bottom_before) + [int(act.discard_card)]
        if _is_3card_run(cand):
            pen = 16.0
            delta -= pen
            terms["r1_discard_bottom_3run_extender_pen"] = -pen

    # Notes-driven: avoid "killing" Bottom by closing it 3->5 with two random high cards
    # when Bottom is currently just a weak A-low 3-card seed (A23 / A24 / A34),
    # and the action does NOT create a real made hand/draw.
    r1_bottom_fill5_from_weak_alow3_highcard_pen = 0.0
    if is_round1 and len(bottom_before) == 3 and len(act.place_bottom) == 2:
        new_bot5 = list(bottom_before) + list(act.place_bottom)
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot5)
        before_mult = max(rc_before.values()) if rc_before else 0
        after_mult = max(rc_after.values()) if rc_after else 0
        # Strict: a mere single-pair 5-card Bottom (no straight/flush/two-pair/trips+) is usually a blunder here.
        made_flush = _is_5card_flush(new_bot5)
        made_straight = _is_5card_straight(new_bot5)
        n_pairs_after = sum(1 for _r, c in rc_after.items() if c >= 2)
        made_ok_strict = made_flush or made_straight or (after_mult >= 3) or (n_pairs_after >= 2)

        sb = _suit_counts(bottom_before)
        is_3flush = any(c == 3 for c in sb.values())
        ranks3 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        weak_alow3 = (before_mult <= 1) and (not is_3flush) and (ranks3 in ([2, 3, 14], [2, 4, 14], [3, 4, 14]))

        # Also: if Bottom becomes a single pair ONLY by duplicating one of the existing A-low seed ranks,
        # treat that as "not made" for this rule (it caps Bottom hard).
        placed_ranks = {int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom}
        seed_ranks = set(ranks3)
        paired_seed = bool(placed_ranks & seed_ranks) and (after_mult == 2) and (n_pairs_after == 1) and (not made_flush) and (not made_straight)

        if weak_alow3 and ((not made_ok_strict) or paired_seed):
            # Coarse draw signal: if any 4-card subset is a straight draw, soften penalty.
            is_draw4 = _is_4card_straight_draw(new_bot5[:4]) or _is_4card_straight_draw(new_bot5[1:])
            r1_bottom_fill5_from_weak_alow3_highcard_pen = -22.0 if not is_draw4 else -10.0
            delta += r1_bottom_fill5_from_weak_alow3_highcard_pen
            terms["r1_bottom_fill5_from_weak_alow3_highcard_pen"] = r1_bottom_fill5_from_weak_alow3_highcard_pen

    # Notes-driven: when Bottom is a weak A-low 3-card seed (A23/A24/A34) and we are dealt a wheel extender
    # (4/5 depending on the seed), we should strongly prefer extending the wheel draw on Bottom
    # rather than pairing a tiny rank (like pairing the 2) which caps Bottom.
    r1_bottom_wheel_extender_to_bottom_bonus = 0.0
    r1_bottom_pair_seed_instead_of_wheel_pen = 0.0
    r1_discard_wheel_extender_pen = 0.0
    if is_round1 and len(bottom_before) == 3 and len(act.place_bottom) == 1:
        rc_before = _rank_counts(bottom_before)
        before_mult = max(rc_before.values()) if rc_before else 0
        sb = _suit_counts(bottom_before)
        is_3flush = any(c == 3 for c in sb.values())
        ranks3 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        weak_alow3 = (before_mult <= 1) and (not is_3flush) and (ranks3 in ([2, 3, 14], [2, 4, 14], [3, 4, 14]))
        if weak_alow3:
            seed = set(ranks3)
            # Extenders that create a wheel-ish 4-card draw.
            want_ext = set()
            if seed == {14, 2, 3}:
                want_ext = {4, 5}
            elif seed == {14, 2, 4}:
                want_ext = {3, 5}
            elif seed == {14, 3, 4}:
                want_ext = {2, 5}

            # Which wheel extenders exist in the deal (and are not discarded)?
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            ext_ids = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).rank) in want_ext]
            if ext_ids:
                # Penalize discarding a wheel extender.
                if act.discard_card is not None and int(act.discard_card) in set(ext_ids):
                    r1_discard_wheel_extender_pen = -18.0
                    delta += r1_discard_wheel_extender_pen
                    terms["r1_discard_wheel_extender_pen"] = r1_discard_wheel_extender_pen

                placed = int(list(act.place_bottom)[0])
                placed_rank = int(card_id_to_card(placed).rank)

                # Reward placing a wheel extender to Bottom (single-card extension).
                if placed_rank in want_ext:
                    # Prefer 4 over 5 when both exist for A23 (tighter).
                    bonus = 16.0
                    if seed == {14, 2, 3} and placed_rank == 4:
                        bonus = 20.0
                    r1_bottom_wheel_extender_to_bottom_bonus = bonus
                    delta += r1_bottom_wheel_extender_to_bottom_bonus
                    terms["r1_bottom_wheel_extender_to_bottom_bonus"] = r1_bottom_wheel_extender_to_bottom_bonus

                # Penalize pairing a seed rank (2/3/4) on Bottom when an extender was available.
                if placed_rank in seed and placed_rank != 14:
                    # Only when we did NOT place an extender.
                    r1_bottom_pair_seed_instead_of_wheel_pen = -14.0
                    delta += r1_bottom_pair_seed_instead_of_wheel_pen
                    terms["r1_bottom_pair_seed_instead_of_wheel_pen"] = r1_bottom_pair_seed_instead_of_wheel_pen

    # Round1: extend/complete an existing Bottom 3-run (eg 5-6-7).
    #
    # This directly targets your note:
    # when Bottom already has a 3-run, and the deal contains the 2 cards that would complete
    # a 5-card straight (like 8 and 9), we should heavily prefer completing the straight NOW
    # rather than pairing Bottom (which caps it at trips/two-pair with one slot left).
    r1_bottom_complete_3run_to_straight_bonus = 0.0
    r1_bottom_extend_3run_to_4draw_bonus = 0.0
    r1_bottom_pair_instead_of_straight_pen = 0.0
    r1_discard_or_misplace_straight_extender_pen = 0.0
    if is_round1 and len(bottom_before) == 3 and _is_3card_run(bottom_before):
        # Huge: we actually made a 5-card straight on Bottom by placing 2 cards.
        if len(new_bot) == 5 and len(act.place_bottom) == 2 and _is_5card_straight(new_bot):
            r1_bottom_complete_3run_to_straight_bonus = 45.0
            delta += r1_bottom_complete_3run_to_straight_bonus
            terms["r1_bottom_complete_3run_to_straight_bonus"] = r1_bottom_complete_3run_to_straight_bonus
        # Good: we made a 4-card straight draw on Bottom (one slot left) by placing 1 card.
        # Notes-driven: open-ended (two completion ranks) > gutshot (single completion rank).
        elif len(new_bot) == 4 and len(act.place_bottom) == 1 and _is_4card_straight_draw(new_bot):
            outs_ranks = _straight_completion_ranks_4(new_bot)
            if len(outs_ranks) >= 2:
                r1_bottom_extend_3run_to_4draw_bonus = 16.0
            else:
                # Gutshot: still valuable, especially on low run seeds like 2-3-4.
                run_ranks0 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
                r1_bottom_extend_3run_to_4draw_bonus = 12.0 if max(run_ranks0, default=0) <= 4 else 8.0
                terms["r1_bottom_extend_3run_to_4draw_gutshot_small_bonus"] = r1_bottom_extend_3run_to_4draw_bonus
            delta += r1_bottom_extend_3run_to_4draw_bonus
            terms["r1_bottom_extend_3run_to_4draw_bonus"] = r1_bottom_extend_3run_to_4draw_bonus
        # If we add a card to Bottom that does NOT extend the 3-run into a real draw, penalize it.
        # This prevents "blunders" like 6-7-8 Bottom -> add J (now the straight plan is basically dead).
        r1_bottom_break_3run_with_unrelated_pen = 0.0
        r1_bottom_turn_3run_into_gutshot_pen = 0.0
        if len(new_bot) == 4 and len(act.place_bottom) == 1:
            outs_ranks = _straight_completion_ranks_4(new_bot) if _is_4card_straight_draw(new_bot) else set()
            run_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
            put_rank = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
            # Wheel run is special; otherwise run is contiguous.
            if run_ranks == [2, 3, 14]:
                adjacent = {4, 5, 14, 2, 3}
            else:
                adjacent = set(run_ranks + [run_ranks[0] - 1, run_ranks[-1] + 1])
            # If we DIDN'T even make a straight draw, penalize as before.
            if not _is_4card_straight_draw(new_bot):
                if put_rank not in adjacent:
                    r1_bottom_break_3run_with_unrelated_pen = -6.0
                else:
                    r1_bottom_break_3run_with_unrelated_pen = -2.5
                delta += r1_bottom_break_3run_with_unrelated_pen
                terms["r1_bottom_break_3run_with_unrelated_pen"] = r1_bottom_break_3run_with_unrelated_pen
            # If we only made a gutshot draw AND the card wasn't adjacent, also penalize:
            # eg 4-5-6 + 2 => only completes with 3.
            elif len(outs_ranks) == 1 and put_rank not in adjacent:
                r1_bottom_turn_3run_into_gutshot_pen = -6.0
                delta += r1_bottom_turn_3run_into_gutshot_pen
                terms["r1_bottom_turn_3run_into_gutshot_pen"] = r1_bottom_turn_3run_into_gutshot_pen

        # If we instead paired Bottom by placing a duplicate rank (but did NOT make a straight),
        # penalize: it tends to cap Bottom's ceiling with 1 slot left.
        if len(act.place_bottom) >= 1 and not (len(new_bot) == 5 and _is_5card_straight(new_bot)):
            ranks_before = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
            placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            if any(r in ranks_before for r in placed_bot_ranks):
                r1_bottom_pair_instead_of_straight_pen = -14.0
                delta += r1_bottom_pair_instead_of_straight_pen
                terms["r1_bottom_pair_instead_of_straight_pen"] = r1_bottom_pair_instead_of_straight_pen

        # If the non-discarded deal cards *could* have completed the straight on Bottom,
        # penalize discarding one of those extenders or placing it away from Bottom.
        kept = [int(cid) for cid in deal if (act.discard_card is None or int(cid) != int(act.discard_card))]
        could_complete = False
        if len(kept) >= 2:
            # In Round1 we always keep exactly 2, but keep this safe.
            for i in range(len(kept)):
                for j in range(i + 1, len(kept)):
                    cand5 = list(bottom_before) + [int(kept[i]), int(kept[j])]
                    if _is_5card_straight(cand5):
                        could_complete = True
                        break
                if could_complete:
                    break
        did_complete = len(new_bot) == 5 and _is_5card_straight(new_bot)
        if could_complete and (not did_complete):
            # If we discarded one of the completion cards, or placed it to Middle/Top, penalize.
            pen = 10.0
            misplaced = any(int(cid) in set(kept) for cid in list(act.place_top) + list(act.place_middle))
            if misplaced or (act.discard_card is not None):
                r1_discard_or_misplace_straight_extender_pen = -pen
                delta += r1_discard_or_misplace_straight_extender_pen
                terms["r1_discard_or_misplace_straight_extender_pen"] = r1_discard_or_misplace_straight_extender_pen

        # Notes-driven: also avoid discarding a card that would have created a 4-card straight draw on Bottom.
        r1_discard_3run_to_4draw_extender_pen = 0.0
        if act.discard_card is not None:
            disc_id = int(act.discard_card)
            cand4 = list(bottom_before) + [disc_id]
            if len(cand4) == 4 and _is_4card_straight_draw(cand4):
                r1_discard_3run_to_4draw_extender_pen = -12.0
                delta += r1_discard_3run_to_4draw_extender_pen
                terms["r1_discard_3run_to_4draw_extender_pen"] = r1_discard_3run_to_4draw_extender_pen

    if is_round1 and len(bottom_before) == 2 and len(new_bot) == 4 and len(act.place_bottom) == 2:
        # Penalize committing both cards to Bottom early unless it's a real draw.
        has_draw = _is_4card_straight_draw(new_bot) or _is_4card_flush_draw(new_bot)
        rc_after = _rank_counts(new_bot)
        pair_ranks = [int(r) for r, c in rc_after.items() if c >= 2]
        n_pairs_after = len(pair_ranks)
        has_trips_after = (max(rc_after.values()) if rc_after else 0) >= 3
        # Only treat "closing" as OK when it makes a strong made hand (high two-pair or high trips).
        max_pair = max(pair_ranks) if pair_ranks else 0
        min_pair = min(pair_ranks) if pair_ranks else 0
        made_ok_strong = (n_pairs_after >= 2 and min_pair >= 10) or (has_trips_after and max_pair >= 10)

        # Notes-driven exception: allow "close fast" when it creates two-pair via pairing the dealt card pair,
        # even if the existing Bottom pair is small (e.g., 44 + KK = two-pair with strong upside).
        r1_bottom_close_fast_two_pair_override_bonus = 0.0
        if (not has_draw) and (not made_ok_strong):
            rc_before = _rank_counts(bottom_before)
            bot_pair_rank = max((int(r) for r, c in rc_before.items() if c >= 2), default=0)
            placed_rc = _rank_counts(list(act.place_bottom))
            placed_pair_rank = max((int(r) for r, c in placed_rc.items() if c >= 2), default=0)
            if bot_pair_rank and placed_pair_rank and placed_pair_rank >= 13:
                r1_bottom_close_fast_two_pair_override_bonus = 10.0
                delta += r1_bottom_close_fast_two_pair_override_bonus
                terms["r1_bottom_close_fast_two_pair_override_bonus"] = r1_bottom_close_fast_two_pair_override_bonus
                # Treat as acceptable (skip the close-fast penalty).
            else:
                pen = 7.5
                delta -= pen
                terms["r1_bottom_close_fast_pen"] = -pen
        else:
            # Bonus for creating a strong 4-card straight draw.
            if _is_4card_straight_draw(new_bot):
                bonus = 8.0
                delta += bonus
                terms["r1_bottom_4card_straight_bonus"] = bonus
                # Extra preference: high-upside straight draws (contain Q/K/A) are especially good in Round1.
                ranks4 = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
                # Notes-driven: tight 4-card runs (span<=3, e.g. 7-8-9-T) are especially valuable.
                if len(ranks4) == 4 and (ranks4[-1] - ranks4[0]) <= 3:
                    bonus_tight = 12.0
                    delta += bonus_tight
                    terms["r1_bottom_4card_straight_tight_bonus"] = bonus_tight
                if ranks4 and max(ranks4) >= 12:
                    bonus2 = 4.0
                    delta += bonus2
                    terms["r1_bottom_4card_straight_high_bonus"] = bonus2
                # If Top is empty and Middle already has 3 cards, strongly prefer the 4-card straight to Bottom.
                if len(top_before) == 0 and len(middle_before) >= 3 and len(act.place_bottom) == 2:
                    bonus3 = 10.0
                    delta += bonus3
                    terms["r1_bottom_4card_straight_when_mid_fuller_bonus"] = bonus3
            if _is_4card_flush_draw(new_bot):
                bonus = 6.0
                delta += bonus
                terms["r1_bottom_4card_flush_bonus"] = bonus
                # Extra: if Bottom started as a 2-flush and we used BOTH kept cards to make a 4-flush,
                # that's especially valuable in Round1 (you can steer the last card later).
                if len(bottom_before) == 2:
                    sb = _suit_counts(bottom_before)
                    suit2 = next((s for s, c in sb.items() if c == 2), None)
                    if suit2 is not None:
                        placed_bottom_suits = [int(card_id_to_card(int(cid)).suit) for cid in act.place_bottom]
                        if len(placed_bottom_suits) == 2 and all(int(s) == int(suit2) for s in placed_bottom_suits):
                            bonus4 = 18.0
                            delta += bonus4
                            terms["r1_bottom_2flush_to_4flush_bonus"] = bonus4
            # If we made strong two-pair/trips by placing both Bottom cards, give a small bump.
            if made_ok_strong and (not has_draw):
                bonus3 = 3.0
                delta += bonus3
                terms["r1_bottom_make_two_pair_or_trips_bonus"] = bonus3

        # If a 4-card straight was possible by placing BOTH kept cards to Bottom,
        # penalize lines that don't take it when Top is empty and Middle already has 3 cards.
        if len(bottom_before) == 2 and len(top_before) == 0 and len(middle_before) >= 3 and len(act.place_bottom) < 2:
            kept = [int(cid) for cid in deal if act.discard_card is None or int(cid) != int(act.discard_card)]
            if len(kept) == 2:
                test_bot = list(bottom_before) + kept
                if _is_4card_straight_draw(test_bot):
                    pen = -8.0
                    delta += pen
                    terms["r1_miss_bottom_4card_straight_pen"] = pen

    # Round1: Top seeding prefers ranks with more live outs when Top is empty (non-premium).
    # This matches notes like "two 7s already used, so prefer 5 top over 7 top".
    r1_top_choose_more_live_outs_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and act.discard_card is not None:
        seen = list(top_before) + list(middle_before) + list(bottom_before) + list(discard_before) + list(deal)
        seen_rank_counts = _rank_counts(seen)
        put_rank = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        disc_rank = int(card_id_to_card(int(act.discard_card)).rank)
        # Only for non-premium cards (avoid interfering with K/Q/A top logic).
        if put_rank <= 10 and disc_rank <= 10:
            outs_put = max(0, 4 - int(seen_rank_counts.get(put_rank, 0)))
            outs_disc = max(0, 4 - int(seen_rank_counts.get(disc_rank, 0)))
            if outs_put > outs_disc:
                r1_top_choose_more_live_outs_bonus = min(2.5, 1.2 * float(outs_put - outs_disc))
                delta += r1_top_choose_more_live_outs_bonus
                terms["r1_top_choose_more_live_outs_bonus"] = r1_top_choose_more_live_outs_bonus

    # (Intentionally no generic "higher small kicker to Top" rule here.)
    # It caused ordering/foul regressions in practice; handle specific kicker prefs via other, tighter rules.

    # Micro (very tight): if Top is already K+ seeded and Middle already contains an Ace,
    # then choosing the slightly higher low kicker for Top (T over 9, 6 over 5) is safe for ordering
    # and matches multiple feedback notes.
    r1_top_higher_low_kicker_when_middle_ace_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(act.place_top) == 1 and act.discard_card is not None:
        top0 = int(card_id_to_card(int(top_before[0])).rank)
        mid_has_ace = any(int(card_id_to_card(int(cid)).rank) == 14 for cid in middle_before) or any(
            int(card_id_to_card(int(cid)).rank) == 14 for cid in act.place_middle
        )
        if top0 >= 13 and mid_has_ace:
            put_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
            if put_r <= 10 and disc_r <= 10 and put_r > disc_r:
                r1_top_higher_low_kicker_when_middle_ace_bonus = 0.25
                delta += r1_top_higher_low_kicker_when_middle_ace_bonus
                terms["r1_top_higher_low_kicker_when_middle_ace_bonus"] = r1_top_higher_low_kicker_when_middle_ace_bonus

    # Notes-driven: when Bottom is an un-extendable 3-flush (no suited card in this deal),
    # prefer Q/K to Top and A to Middle (keep both rows improving) rather than stuffing both into Middle.
    r1_prefer_qk_top_a_middle_bonus = 0.0
    if is_round1 and len(top_before) == 1 and len(middle_before) == 1 and len(act.place_top) == 1 and len(act.place_middle) == 1:
        # Bottom is a 3-flush?
        sb = _suit_counts(bottom_before)
        suit3 = next((s for s, c in sb.items() if c == 3), None)
        if suit3 is not None:
            deal_has_suit3 = any(int(card_id_to_card(int(cid)).suit) == int(suit3) for cid in deal)
            if not deal_has_suit3:
                tr = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                mr = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                if tr in (12, 13) and mr == 14:
                    # Only when discarding a low card (so we're not forcing a weird sacrifice).
                    disc_rank = int(card_id_to_card(int(act.discard_card)).rank) if act.discard_card is not None else 0
                    if disc_rank <= 10:
                        r1_prefer_qk_top_a_middle_bonus = 1.0
                        delta += r1_prefer_qk_top_a_middle_bonus
                        terms["r1_prefer_qk_top_a_middle_bonus"] = r1_prefer_qk_top_a_middle_bonus

    # Round1: when Bottom already has a pair/trips and Middle is still weak, prefer seeding Top
    # with a single high card (T+) instead of stuffing Middle with a dead high kicker.
    r1_seed_top_high_when_bottom_pair_bonus = 0.0
    if is_round1 and len(top_before) == 0 and len(act.place_top) == 1 and len(act.place_middle) == 1 and len(act.place_bottom) == 0:
        rc_bot = _rank_counts(bottom_before)
        bot_has_pair = (max(rc_bot.values()) if rc_bot else 0) >= 2
        if bot_has_pair and len(middle_before) == 2:
            mid_hi = max((int(card_id_to_card(int(cid)).rank) for cid in middle_before), default=0)
            top_r = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            mid_r_put = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            if top_r >= 10 and mid_hi <= 7 and mid_r_put >= 13:
                r1_seed_top_high_when_bottom_pair_bonus = 3.0
                delta += r1_seed_top_high_when_bottom_pair_bonus
                terms["r1_seed_top_high_when_bottom_pair_bonus"] = r1_seed_top_high_when_bottom_pair_bonus

    # Round1: avoid capping Middle as a weak 5-card hand too early.
    # If we fill Middle from 3->5 with 2 cards but it doesn't actually improve beyond the existing pair
    # (no 2-pair/trips/straight/flush), penalize.
    if is_round1 and len(middle_before) == 3 and len(new_mid) == 5 and len(act.place_middle) == 2:
        rc_before = _rank_counts(middle_before)
        rc_after = _rank_counts(new_mid)
        best_before = max(rc_before.values()) if rc_before else 0
        best_after = max(rc_after.values()) if rc_after else 0
        made_flush = _is_5card_flush(new_mid)
        made_straight = _is_5card_straight(new_mid)
        n_pairs_after = sum(1 for _r, c in rc_after.items() if c >= 2)
        improved = best_after > best_before
        made_ok = made_flush or made_straight or (best_after >= 3) or (n_pairs_after >= 2)
        if (not improved) and (not made_ok):
            pen = 14.0
            delta -= pen
            terms["r1_middle_fill5_no_improve_pen"] = -pen

    # Round1: "keep Bottom open for full-house potential".
    # If Bottom has exactly a pair + kicker (3 cards), adding a *new* kicker to make 4 cards
    # (still only one pair) makes full house impossible with 1 slot left. Avoid unless it's a strong draw.
    r1_bottom_pair_to4_no_draw_pen = 0.0
    if is_round1 and len(bottom_before) == 3 and len(new_bot) == 4 and len(act.place_bottom) == 1:
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot)
        # pair+kicker -> only one pair in 3 cards
        one_pair_before = (max(rc_before.values()) if rc_before else 0) == 2 and len(rc_before) == 2
        one_pair_after = (max(rc_after.values()) if rc_after else 0) == 2 and len(rc_after) == 3
        has_draw = _is_4card_straight_draw(new_bot) or _is_4card_flush_draw(new_bot)
        if one_pair_before and one_pair_after and (not has_draw):
            r1_bottom_pair_to4_no_draw_pen = -9.0
            delta += r1_bottom_pair_to4_no_draw_pen
            terms["r1_bottom_pair_to4_no_draw_pen"] = r1_bottom_pair_to4_no_draw_pen

    # Round1: avoid filling Bottom to 5 in a "two pair + junk kicker" way when Bottom started as
    # (pair + singleton) and one of the placed cards completes the second pair.
    # This matches your notes: "place the pairing card, but don't dump the extra junk to Bottom
    # because it blocks future full-house improvement."
    r1_bottom_fill5_blocks_fh_pen = 0.0
    if is_round1 and len(bottom_before) == 3 and len(new_bot) == 5 and len(act.place_bottom) == 2:
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot)
        # started as pair+singleton
        started_pair = (max(rc_before.values()) if rc_before else 0) == 2 and len(rc_before) == 2
        # ended as two-pair + kicker (i.e., no trips/full house/quads)
        ended_two_pair = (max(rc_after.values()) if rc_after else 0) == 2 and len(rc_after) == 3
        is_flush = _is_5card_flush(new_bot)
        is_straight = _is_5card_straight(new_bot)
        made_hand_ok = is_flush or is_straight or (max(rc_after.values()) if rc_after else 0) >= 3
        if started_pair and ended_two_pair and (not made_hand_ok):
            pair_rank = next((int(r) for r, c in rc_before.items() if c == 2), 0)
            single_rank = next((int(r) for r, c in rc_before.items() if c == 1), 0)
            placed_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            if single_rank in placed_ranks:
                extra = next((r for r in placed_ranks if r != single_rank), None)
                # "junk kicker" heuristic: extra doesn't improve Bottom and is relatively low.
                if extra is not None and extra != pair_rank and extra <= 10:
                    r1_bottom_fill5_blocks_fh_pen = -16.0
                    delta += r1_bottom_fill5_blocks_fh_pen
                    terms["r1_bottom_fill5_blocks_fh_pen"] = r1_bottom_fill5_blocks_fh_pen

    # Optional: soften the pain of discarding one of a dealt pair when it created a strong draw.
    # This targets cases like discarding one Q while keeping QJ to complete 8-T-J-Q.
    if is_round1 and act.discard_card is not None and len(new_bot) == 4 and _is_4card_straight_draw(new_bot):
        # If the deal contained a pair rank and we're discarding one of that rank, reduce the penalty.
        deal_ranks = [card_id_to_card(int(cid)).rank for cid in deal]
        discard_rank = card_id_to_card(int(act.discard_card)).rank
        if deal_ranks.count(discard_rank) >= 2:
            bonus = 3.5
            delta += bonus
            terms["r1_discard_pair_for_draw_bonus"] = bonus

    # ---------------------------------------------------------------------
    # Round1: preserve full-house equity when Bottom already has trips.
    #
    # If Bottom is 3 cards and already contains trips (3 of the same rank),
    # placing a NON-matching kicker to Bottom "burns" the last slot and prevents
    # a future full house.  Keeping the slot open (card goes to Top or Middle)
    # leaves room for a pairing card in rounds 2-4.
    #
    # Exception: if the placed card MATCHES the trips rank it becomes quads —
    # that is obviously great and should not be penalized.
    # ---------------------------------------------------------------------
    r1_clog_trips_bottom_with_kicker_pen = 0.0
    r1_keep_trips_bottom_open_bonus = 0.0
    if is_round1 and len(bottom_before) == 3:
        rc_bot_before = _rank_counts(bottom_before)
        trips_rank = next((int(r) for r, c in rc_bot_before.items() if c >= 3), None)
        if trips_rank is not None:
            if len(act.place_bottom) == 1:
                placed_r = _r(int(list(act.place_bottom)[0]))
                if placed_r != trips_rank:
                    # Non-matching kicker closes bottom to 4 cards, killing FH equity.
                    r1_clog_trips_bottom_with_kicker_pen = -12.0
                    delta += r1_clog_trips_bottom_with_kicker_pen
                    terms["r1_clog_trips_bottom_with_kicker_pen"] = r1_clog_trips_bottom_with_kicker_pen
            elif len(act.place_bottom) == 0:
                # Reward keeping the trips-bottom slot open for a future FH pair.
                r1_keep_trips_bottom_open_bonus = 8.0
                delta += r1_keep_trips_bottom_open_bonus
                terms["r1_keep_trips_bottom_open_bonus"] = r1_keep_trips_bottom_open_bonus

    _ = middle_before
    _ = discard_before

    return float(base_score + delta), terms


def solve_round1(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    deal: Sequence[int],
    top_k: int = 10,
) -> List[Round1Candidate]:
    limits = {"top": 3, "middle": 5, "bottom": 5}
    placed_total = int(len(top) + len(middle) + len(bottom))
    opp_lambda = float(_stage_lambda(placed_total))
    marginals = _compute_marginals_for_deal(top=top, middle=middle, bottom=bottom, deal=deal, limits=limits)

    scored: List[Round1Candidate] = []
    for act in enumerate_deal_actions(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, limits=limits):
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
        score, terms = _round1_adjustments(
            top_before=top,
            middle_before=middle,
            bottom_before=bottom,
            discard_before=discard,
            deal=deal,
            act=act,
            base_score=base,
        )
        scored.append(
            Round1Candidate(
                place_top=tuple(int(x) for x in act.place_top),
                place_middle=tuple(int(x) for x in act.place_middle),
                place_bottom=tuple(int(x) for x in act.place_bottom),
                discard_card=(int(act.discard_card) if act.discard_card is not None else None),
                score=float(score),
                terms=terms,
            )
        )

    scored.sort(key=lambda x: float(x.score), reverse=True)
    k = max(1, min(int(top_k), len(scored)))
    return scored[:k]

