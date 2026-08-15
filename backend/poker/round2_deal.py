from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card, remaining_deck_ids
from backend.poker.synergy import (
    _compute_marginals_for_deal,
    _score_deal_action,
    _stage_lambda,
    enumerate_deal_actions,
)
from backend.poker.outs import best_pair_outs, best_straight_outs_5row, used_set


@dataclass(frozen=True, slots=True)
class Round2Candidate:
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


def deal_round2(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    seed: int,
) -> List[int]:
    """
    Deal 3 cards for Round 2 from the remaining deck given the current board state.
    (Round 2 is another 3-card deal where we place 2 and discard 1.)
    """
    import random

    used = set(int(x) for x in list(top) + list(middle) + list(bottom) + list(discard))
    deck = remaining_deck_ids(used)
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    return [int(x) for x in rng.sample(deck, 3)]


def _rank_counts(ids: Sequence[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for cid in ids:
        r = int(card_id_to_card(int(cid)).rank)
        out[r] = out.get(r, 0) + 1
    return out


def _is_4card_flush_draw(ids4: Sequence[int]) -> bool:
    if len(ids4) != 4:
        return False
    suits = [int(card_id_to_card(int(cid)).suit) for cid in ids4]
    return len(set(suits)) == 1


def _is_4card_straight_draw(ids4: Sequence[int]) -> bool:
    if len(ids4) != 4:
        return False
    ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in ids4})
    if len(ranks) != 4:
        return False
    span = ranks[-1] - ranks[0]
    return span <= 4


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


def _straight_completion_ranks_4(ids4: Sequence[int]) -> set[int]:
    """Return the set of distinct ranks that would complete a 5-card straight."""
    if len(ids4) != 4:
        return set()
    ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in ids4})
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


def _max_rank(ids: Sequence[int]) -> int:
    return max((int(card_id_to_card(int(cid)).rank) for cid in ids), default=0)


def _round2_adjustments(
    *,
    top_before: Sequence[int],
    middle_before: Sequence[int],
    bottom_before: Sequence[int],
    discard_before: Sequence[int],
    deal: Sequence[int],
    act,
    base_score: float,
) -> Tuple[float, Dict[str, float]]:
    """
    Round 2-specific tweak hook.
    Start minimal and add Round2-only heuristics here.
    """
    _ = deal
    _ = bottom_before
    _ = discard_before

    terms: Dict[str, float] = {"base": float(base_score)}
    delta = 0.0

    placed_total_before = int(len(top_before) + len(middle_before) + len(bottom_before))
    # Round2 stage (after Round1 has placed 2): 7 cards placed.
    is_round2 = placed_total_before == 7

    new_top = list(top_before) + list(act.place_top)
    new_mid = list(middle_before) + list(act.place_middle)
    new_bot = list(bottom_before) + list(act.place_bottom)

    def _best_mult(ids: Sequence[int]) -> int:
        rc = _rank_counts(ids)
        return max(rc.values()) if rc else 0

    mid_has_pair = _best_mult(middle_before) >= 2

    # Round2: discarding an Ace is almost always too expensive when Top still has room.
    # Keep this fairly tight: only apply when Top is not full.
    r2_discard_ace_pen = 0.0
    if is_round2 and act.discard_card is not None and len(top_before) < 3:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if disc_r == 14:
            r2_discard_ace_pen = -10.0
            delta += r2_discard_ace_pen
            terms["r2_discard_ace_pen"] = r2_discard_ace_pen

    # Round2: avoid discarding a broadway when Top still has room.
    r2_discard_broadway_pen = 0.0
    if is_round2 and act.discard_card is not None and len(top_before) < 3:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if disc_r >= 12:
            r2_discard_broadway_pen = -6.0
            delta += r2_discard_broadway_pen
            terms["r2_discard_broadway_pen"] = r2_discard_broadway_pen

    # Round2: prefer seeding Top with a broadway when Top is empty.
    r2_seed_top_broadway_when_top_empty_bonus = 0.0
    if is_round2 and len(top_before) == 0 and len(act.place_top) == 1:
        r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        if r_top >= 12:
            r2_seed_top_broadway_when_top_empty_bonus = 7.0
            # Extra if Middle already has a pair or Bottom is drawy.
            if _best_mult(middle_before) >= 2 or _is_4card_flush_draw(new_bot) or _is_4card_straight_draw(new_bot):
                r2_seed_top_broadway_when_top_empty_bonus += 4.0
            delta += r2_seed_top_broadway_when_top_empty_bonus
            terms["r2_seed_top_broadway_when_top_empty_bonus"] = r2_seed_top_broadway_when_top_empty_bonus

    # -------------------------------------------------------------------------
    # Round2 (soft): outs-aware middle development
    #
    # Goal: when Middle is still incomplete and not yet paired, prefer actions that increase
    # *live* straight/pair outs in Middle, using the remaining deck (i.e., respecting dead cards).
    #
    # This is intentionally small compared to hard rules like "complete 4-flush now".
    # -------------------------------------------------------------------------
    r2_middle_straight_outs_bonus = 0.0
    r2_middle_pair_outs_bonus = 0.0
    if is_round2 and len(new_mid) >= 2 and (5 - len(new_mid)) >= 1:
        # Only apply before Middle is already committed to a pair/trips line.
        if _best_mult(new_mid) <= 1:
            used = used_set(
                top=top_before,
                middle=middle_before,
                bottom=bottom_before,
                discard=discard_before,
                deal=deal,
            )
            slots_left = 5 - len(new_mid)
            so = best_straight_outs_5row(row_ids=new_mid, used=used, slots_left=slots_left)
            po = best_pair_outs(row_ids=new_mid, used=used)
            # Weights are small: we only want to break ties between "reasonable" lines.
            r2_middle_straight_outs_bonus = 0.20 * float(so.best_outs)
            r2_middle_pair_outs_bonus = 0.35 * float(po)
            delta += r2_middle_straight_outs_bonus + r2_middle_pair_outs_bonus
            terms["r2_middle_straight_outs_bonus"] = r2_middle_straight_outs_bonus
            terms["r2_middle_pair_outs_bonus"] = r2_middle_pair_outs_bonus

    # Round2: if Top is empty and Middle is a low straight seed, avoid clogging Middle with a high card.
    # Prefer putting the high card to Top unless it meaningfully improves Middle.
    r2_avoid_high_in_middle_when_top_empty_pen = 0.0
    r2_prefer_high_to_top_when_top_empty_bonus = 0.0
    if is_round2 and len(top_before) == 0 and len(middle_before) >= 3:
        mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in middle_before]
        mid_hi = max(mid_ranks) if mid_ranks else 0
        mid_lo = min(mid_ranks) if mid_ranks else 99
        ace_low_seed = (14 in mid_ranks) and sum(1 for r in mid_ranks if r <= 5) >= 2
        low_seed = (mid_hi <= 6 and mid_lo <= 4) or ace_low_seed
        if low_seed and len(act.place_middle) == 1:
            placed_mid_rank = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            makes_pair = _best_mult(new_mid) >= 2
            makes_draw = len(new_mid) == 4 and (_is_4card_straight_draw(new_mid) or _is_4card_flush_draw(new_mid))
            if placed_mid_rank >= 11 and (not makes_pair) and (not makes_draw):
                r2_avoid_high_in_middle_when_top_empty_pen = -24.0
                delta += r2_avoid_high_in_middle_when_top_empty_pen
                terms["r2_avoid_high_in_middle_when_top_empty_pen"] = r2_avoid_high_in_middle_when_top_empty_pen
        if low_seed and len(act.place_top) == 1:
            placed_top_rank = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if placed_top_rank >= 11:
                r2_prefer_high_to_top_when_top_empty_bonus = 16.0
                delta += r2_prefer_high_to_top_when_top_empty_bonus
                terms["r2_prefer_high_to_top_when_top_empty_bonus"] = r2_prefer_high_to_top_when_top_empty_bonus

    # Round2: prefer creating a 4-card straight draw in Middle when placing two cards.
    r2_middle_make_4straight_bonus = 0.0
    r2_miss_middle_4straight_pen = 0.0
    if is_round2 and len(middle_before) == 2 and len(act.place_middle) == 2:
        if len(new_mid) == 4 and _is_4card_straight_draw(new_mid):
            r2_middle_make_4straight_bonus = 22.0
            delta += r2_middle_make_4straight_bonus
            terms["r2_middle_make_4straight_bonus"] = r2_middle_make_4straight_bonus
    if is_round2 and len(middle_before) == 2 and len(act.place_middle) == 0:
        # If the deal itself could have made a Middle 4-straight draw, don't dump both to Bottom.
        deal_ids = [int(cid) for cid in deal]
        if len(deal_ids) == 3:
            mid_candidates = [
                list(middle_before) + [deal_ids[0], deal_ids[1]],
                list(middle_before) + [deal_ids[0], deal_ids[2]],
                list(middle_before) + [deal_ids[1], deal_ids[2]],
            ]
            if any(len(c) == 4 and _is_4card_straight_draw(c) for c in mid_candidates):
                if len(act.place_bottom) == 2:
                    r2_miss_middle_4straight_pen = -10.0
                    delta += r2_miss_middle_4straight_pen
                    terms["r2_miss_middle_4straight_pen"] = r2_miss_middle_4straight_pen

    # Round2: if Middle already has a 3-flush, prefer extending it with a suited card.
    r2_middle_extend_3flush_bonus = 0.0
    r2_middle_miss_3flush_extension_pen = 0.0
    if is_round2 and len(middle_before) == 3 and len(act.place_middle) == 1:
        mid_suits = [int(card_id_to_card(int(cid)).suit) for cid in middle_before]
        suit3 = mid_suits[0] if len(set(mid_suits)) == 1 else None
        if suit3 is not None:
            placed_mid = int(list(act.place_middle)[0])
            placed_suit = int(card_id_to_card(int(placed_mid)).suit)
            if placed_suit == int(suit3):
                r2_middle_extend_3flush_bonus = 18.0
                delta += r2_middle_extend_3flush_bonus
                terms["r2_middle_extend_3flush_bonus"] = r2_middle_extend_3flush_bonus
            else:
                suited_in_deal = any(int(card_id_to_card(int(cid)).suit) == int(suit3) for cid in deal)
                if suited_in_deal:
                    r2_middle_miss_3flush_extension_pen = -12.0
                    delta += r2_middle_miss_3flush_extension_pen
                    terms["r2_middle_miss_3flush_extension_pen"] = r2_middle_miss_3flush_extension_pen

    # -------------------------------------------------------------------------
    # Round2 (notes-driven, still general): when Bottom is already TRIPS+ (very stable),
    # prioritize using a dealt PAIR to create a Middle pair instead of throwing the pair into Top/Bottom.
    #
    # Rationale: Bottom already has strength; Middle pairing improves foul safety and still leaves Bottom
    # flexible (one slot can be used later for flush/straight/pair kicker decisions).
    # -------------------------------------------------------------------------
    r2_prefer_middle_pair_when_bottom_trips_bonus = 0.0
    r2_split_dealt_pair_across_top_bottom_when_bottom_trips_pen = 0.0
    if is_round2:
        bot_mult_before = _best_mult(bottom_before)
        if bot_mult_before >= 3:
            # Detect "dealt pair"
            rc_deal = _rank_counts(deal)
            deal_pair_rank = max((int(r) for r, c in rc_deal.items() if int(c) >= 2), default=0)

            # If we can make a Middle pair by placing both copies into Middle, reward it.
            rc_mid_before = _rank_counts(middle_before)
            rc_mid_after = _rank_counts(new_mid)
            mid_mult_before = max(rc_mid_before.values()) if rc_mid_before else 0
            mid_mult_after = max(rc_mid_after.values()) if rc_mid_after else 0

            placed_mid = list(act.place_middle or [])
            if deal_pair_rank and len(placed_mid) == 2:
                r0 = int(card_id_to_card(int(placed_mid[0])).rank)
                r1 = int(card_id_to_card(int(placed_mid[1])).rank)
                makes_pair_in_middle_now = (r0 == r1 == int(deal_pair_rank)) and (mid_mult_after > mid_mult_before) and (mid_mult_after >= 2)
                if makes_pair_in_middle_now and len(act.place_bottom or []) == 0:
                    # Strongest when Top is still weak (so pairing Middle won't foul).
                    top_hi = _max_rank(top_before)
                    if top_hi <= 9:
                        # Needs to be strong enough to beat "finish Bottom" style heuristics,
                        # but still far below flush/straight completion bonuses.
                        r2_prefer_middle_pair_when_bottom_trips_bonus = 30.0
                    else:
                        r2_prefer_middle_pair_when_bottom_trips_bonus = 18.0
                    delta += r2_prefer_middle_pair_when_bottom_trips_bonus
                    terms["r2_prefer_middle_pair_when_bottom_trips_bonus"] = r2_prefer_middle_pair_when_bottom_trips_bonus

    # Round2: if Bottom is already a made flush, treat it as locked and push a dealt pair into Middle.
    r2_middle_pair_from_deal_when_bottom_flush_bonus = 0.0
    r2_split_dealt_pair_when_bottom_flush_pen = 0.0
    if is_round2 and len(bottom_before) == 5 and _is_5card_flush(bottom_before):
        rc_deal = _rank_counts(deal)
        deal_pair_rank = max((int(r) for r, c in rc_deal.items() if int(c) >= 2), default=0)
        if deal_pair_rank and len(middle_before) <= 3:
            placed_mid = list(act.place_middle or [])
            placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in placed_mid]
            placed_has_pair = len(placed_mid_ranks) == 2 and placed_mid_ranks[0] == placed_mid_ranks[1] == deal_pair_rank
            if placed_has_pair:
                # Strong: Bottom is locked, and pairing Middle is the only move that adds equity.
                r2_middle_pair_from_deal_when_bottom_flush_bonus = 180.0
                delta += r2_middle_pair_from_deal_when_bottom_flush_bonus
                terms["r2_middle_pair_from_deal_when_bottom_flush_bonus"] = (
                    r2_middle_pair_from_deal_when_bottom_flush_bonus
                )
            else:
                # If we split a dealt pair away from Middle, penalize it (Bottom is already safe).
                placed_all = list(act.place_top or []) + list(act.place_middle or []) + list(act.place_bottom or [])
                placed_pair_cards = [
                    int(cid)
                    for cid in placed_all
                    if int(card_id_to_card(int(cid)).rank) == deal_pair_rank
                ]
                if placed_pair_cards:
                    r2_split_dealt_pair_when_bottom_flush_pen = -60.0
                    delta += r2_split_dealt_pair_when_bottom_flush_pen
                    terms["r2_split_dealt_pair_when_bottom_flush_pen"] = (
                        r2_split_dealt_pair_when_bottom_flush_pen
                    )

            # If the deal contains a pair and we split those pair cards across Top/Bottom while Bottom is trips,
            # lightly penalize (we're giving up a clean Middle pair for no real reason).
            if deal_pair_rank:
                placed_top_rs = [int(card_id_to_card(int(cid)).rank) for cid in (act.place_top or [])]
                placed_bot_rs = [int(card_id_to_card(int(cid)).rank) for cid in (act.place_bottom or [])]
                if any(int(r) == int(deal_pair_rank) for r in placed_top_rs) and any(int(r) == int(deal_pair_rank) for r in placed_bot_rs):
                    r2_split_dealt_pair_across_top_bottom_when_bottom_trips_pen = -10.0
                    delta += r2_split_dealt_pair_across_top_bottom_when_bottom_trips_pen
                    terms["r2_split_dealt_pair_across_top_bottom_when_bottom_trips_pen"] = r2_split_dealt_pair_across_top_bottom_when_bottom_trips_pen

        # Notes-driven: if Bottom is already trips+ and Middle can be paired while completing
        # a QQ+/KK+/AA pair on Top, take the FL shot (Middle still has runway).
        r2_fl_shot_pair_top_and_middle_when_bottom_trips_bonus = 0.0
        if bot_mult_before >= 3:
            mid_mult_before = _best_mult(middle_before)
            mid_mult_after = _best_mult(new_mid)
            if len(top_before) == 2 and len(act.place_top) == 1 and len(act.place_middle) == 1:
                top_pair_after = _best_mult(new_top) >= 2
                top_pair_rank = 0
                if top_pair_after:
                    rc_top = _rank_counts(new_top)
                    top_pair_rank = max((r for r, c in rc_top.items() if c >= 2), default=0)
                mid_paired_now = mid_mult_after > mid_mult_before
                middle_slots_left = 5 - len(new_mid)
                if top_pair_after and int(top_pair_rank) >= 12 and mid_paired_now and middle_slots_left >= 2:
                    r2_fl_shot_pair_top_and_middle_when_bottom_trips_bonus = 230.0
                    delta += r2_fl_shot_pair_top_and_middle_when_bottom_trips_bonus
                    terms["r2_fl_shot_pair_top_and_middle_when_bottom_trips_bonus"] = (
                        r2_fl_shot_pair_top_and_middle_when_bottom_trips_bonus
                    )

    # Round2: foul-avoidance dominates.
    # If we are creating/strengthening Top while leaving Middle as a pure high-card line,
    # that's a major foul-risk move late. Penalize it.
    r2_foul_risk_top_over_mid_pen = 0.0
    if is_round2:
        top_mult_after = _best_mult(new_top)
        mid_mult_after = _best_mult(new_mid)
        if top_mult_after >= 2 and mid_mult_after <= 1 and len(new_mid) >= 4:
            r2_foul_risk_top_over_mid_pen = -18.0
            delta += r2_foul_risk_top_over_mid_pen
            terms["r2_foul_risk_top_over_mid_pen"] = r2_foul_risk_top_over_mid_pen

    # Round2: foul-risk even without a Top pair.
    # If Top has strong high-card structure (Q/K/A) and Middle remains a low high-card line,
    # you called this out repeatedly as "we will foul". Penalize those moves.
    r2_foul_risk_mid_weak_high_pen = 0.0
    if is_round2:
        top_hi = _max_rank(new_top)
        mid_hi = _max_rank(new_mid)
        top_mult_after = _best_mult(new_top)
        mid_mult_after = _best_mult(new_mid)
        # Only apply this when Middle is getting "locked in" (4+ cards) as a low high-card line.
        # If Middle is still only 3 cards, your notes often treat it as flexible enough to recover.
        if len(new_mid) >= 4:
            if top_mult_after <= 1 and mid_mult_after <= 1 and top_hi >= 12 and mid_hi <= 9:
                r2_foul_risk_mid_weak_high_pen = -12.0
                delta += r2_foul_risk_mid_weak_high_pen
                terms["r2_foul_risk_mid_weak_high_pen"] = r2_foul_risk_mid_weak_high_pen

    # Round2: preserve Bottom 3-flush potential aggressively.
    # If Bottom has 3 cards all same suit, we still have two future placements into Bottom.
    # Placing ANY off-suit into Bottom here permanently kills the flush line and matches your
    # "this blocks the bottom hard" complaint.
    r2_bottom_extend_3flush_to_4flush_bonus = 0.0
    r2_bottom_kill_3flush_with_offsuit_pen = 0.0
    r2_miss_bottom_3flush_extension_pen = 0.0
    if is_round2 and len(bottom_before) == 3:
        suits3 = [int(card_id_to_card(int(cid)).suit) for cid in bottom_before]
        suit3 = suits3[0] if len(set(suits3)) == 1 else None
        if suit3 is not None:
            placed_bot = list(act.place_bottom or [])
            placed_bot_suits = [int(card_id_to_card(int(cid)).suit) for cid in placed_bot]
            placed_bot_has_offsuit = any(s != int(suit3) for s in placed_bot_suits)

            suited_in_deal = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit3)]
            placed_suited_to_bot = any(int(card_id_to_card(int(cid)).suit) == int(suit3) for cid in placed_bot)

            # Hard penalty: putting any off-suit into Bottom kills the 5-flush plan.
            if placed_bot_has_offsuit:
                r2_bottom_kill_3flush_with_offsuit_pen = -120.0
                delta += r2_bottom_kill_3flush_with_offsuit_pen
                terms["r2_bottom_kill_3flush_with_offsuit_pen"] = r2_bottom_kill_3flush_with_offsuit_pen

            # Bonus for extending the 3-flush to a 4-flush now (ONLY if we didn't add any off-suit).
            if suited_in_deal and placed_suited_to_bot and (not placed_bot_has_offsuit):
                r2_bottom_extend_3flush_to_4flush_bonus = 55.0
                delta += r2_bottom_extend_3flush_to_4flush_bonus
                terms["r2_bottom_extend_3flush_to_4flush_bonus"] = r2_bottom_extend_3flush_to_4flush_bonus

                # Notes-driven: when we extend Bottom's flush engine, prefer ALSO making a Middle pair if available.
                # (Avoid "dumping a random 8" to Middle when you could pair J, etc.)
                r2_make_middle_pair_when_extending_flush_bonus = 0.0
                if len(act.place_middle) == 1:
                    best_before = _best_mult(middle_before)
                    best_after = _best_mult(new_mid)
                    if best_after > best_before and best_after >= 2:
                        r2_make_middle_pair_when_extending_flush_bonus = 3.0
                        delta += r2_make_middle_pair_when_extending_flush_bonus
                        terms["r2_make_middle_pair_when_extending_flush_bonus"] = r2_make_middle_pair_when_extending_flush_bonus

            # If we had a suited card available but didn't place it to Bottom, penalize (unless we
            # were forced to put an off-suit to Bottom, which is already penalized heavily).
            if suited_in_deal and (not placed_suited_to_bot) and (len(placed_bot) == 0):
                r2_miss_bottom_3flush_extension_pen = -65.0
                delta += r2_miss_bottom_3flush_extension_pen
                terms["r2_miss_bottom_3flush_extension_pen"] = r2_miss_bottom_3flush_extension_pen

    # Round2: almost always complete a Bottom 4-flush immediately when we have the suited card in the deal.
    # This is extremely high EV and matches your guidance.
    #
    # Exception (narrow): allow skipping completion if the suited card makes an immediate strong upgrade elsewhere
    # AND there are still lots of that suit left unseen.
    r2_bottom_complete_4flush_now_bonus = 0.0
    r2_bottom_complete_4flush_seed_top_bonus = 0.0
    r2_miss_bottom_complete_4flush_pen = 0.0
    if len(bottom_before) == 4:
        suits = [int(card_id_to_card(int(cid)).suit) for cid in bottom_before]
        suit4 = suits[0] if len(set(suits)) == 1 else None
        if suit4 is not None:
            suited_in_deal = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit4)]
            if suited_in_deal:
                did_complete = len(new_bot) == 5 and _is_5card_flush(new_bot)

                used_now = set(int(x) for x in list(top_before) + list(middle_before) + list(bottom_before) + list(discard_before) + list(deal))
                remaining_suited = sum(1 for cid in remaining_deck_ids(used_now) if int(card_id_to_card(int(cid)).suit) == int(suit4))
                lots_left = remaining_suited >= 6

                new_mid = list(middle_before) + list(act.place_middle)
                new_top = list(top_before) + list(act.place_top)
                mid_improved = _best_mult(new_mid) > _best_mult(middle_before)
                top_made_pair = _best_mult(new_top) >= 2
                important_elsewhere = bool(mid_improved or top_made_pair)

                if did_complete:
                    # This needs to overpower the generic opportunity-cost terms: completing a 4-flush is
                    # almost always correct in Round2.
                    r2_bottom_complete_4flush_now_bonus = 350.0
                    delta += r2_bottom_complete_4flush_now_bonus
                    terms["r2_bottom_complete_4flush_now_bonus"] = r2_bottom_complete_4flush_now_bonus

                    # Prefer also seeding Top with a high card (Q/K/A) when Top is empty.
                    if len(top_before) == 0 and len(act.place_top) == 1:
                        r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                        if r_top >= 12:
                            r2_bottom_complete_4flush_seed_top_bonus = 20.0
                            delta += r2_bottom_complete_4flush_seed_top_bonus
                            terms["r2_bottom_complete_4flush_seed_top_bonus"] = r2_bottom_complete_4flush_seed_top_bonus

                    # Notes-driven: if we complete Bottom's 4-flush into a made flush *now*,
                    # strongly prefer ALSO pairing Middle when available (stabilizes structure, avoids fouls).
                    #
                    # This fixes cases like: Bottom completes flush, and we can pair J in Middle,
                    # but the base score overvalues seeding Top.
                    r2_make_middle_pair_when_completing_flush_big_bonus = 0.0
                    if len(act.place_middle) == 1:
                        best_before = _best_mult(middle_before)
                        best_after = _best_mult(new_mid)
                        if best_after > best_before and best_after >= 2:
                            r2_make_middle_pair_when_completing_flush_big_bonus = 180.0
                            delta += r2_make_middle_pair_when_completing_flush_big_bonus
                            terms["r2_make_middle_pair_when_completing_flush_big_bonus"] = r2_make_middle_pair_when_completing_flush_big_bonus
                else:
                    if not (important_elsewhere and lots_left):
                        r2_miss_bottom_complete_4flush_pen = -200.0
                        delta += r2_miss_bottom_complete_4flush_pen
                        terms["r2_miss_bottom_complete_4flush_pen"] = r2_miss_bottom_complete_4flush_pen

    # Notes-driven: when Middle has a 2-card connector (like 8-9), prefer adding the straight extender
    # (7 or T) instead of a random disconnected low card.
    r2_middle_complete_3run_from_connector_bonus = 0.0
    r2_discard_connector_completer_pen = 0.0
    if is_round2 and len(middle_before) == 2 and len(act.place_middle) == 1 and act.discard_card is not None:
        mb = sorted({int(card_id_to_card(int(cid)).rank) for cid in middle_before})
        if len(mb) == 2 and (mb[1] - mb[0]) == 1 and mb[1] <= 10:
            put_r = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
            want = {mb[0] - 1, mb[1] + 1}
            if put_r in want:
                r2_middle_complete_3run_from_connector_bonus = 8.0
                delta += r2_middle_complete_3run_from_connector_bonus
                terms["r2_middle_complete_3run_from_connector_bonus"] = r2_middle_complete_3run_from_connector_bonus
            if disc_r in want and put_r not in want:
                r2_discard_connector_completer_pen = -8.0
                delta += r2_discard_connector_completer_pen
                terms["r2_discard_connector_completer_pen"] = r2_discard_connector_completer_pen

    # Round2: prioritize completing a made straight on Bottom when available.
    # Handles both open-ended and gutshot (single-missing-rank) 4-card draws.
    r2_bottom_complete_4straight_now_bonus = 0.0
    r2_miss_bottom_complete_4straight_pen = 0.0
    if is_round2 and len(bottom_before) == 4:
        bot_ranks4 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        is_clean_run4 = len(bot_ranks4) == 4 and (int(bot_ranks4[-1]) - int(bot_ranks4[0])) == 3
        completers = _straight_completion_ranks_4(bottom_before)
        if completers:
            has_completer_in_deal = any(int(card_id_to_card(int(cid)).rank) in completers for cid in deal)
            if has_completer_in_deal:
                did_complete = len(new_bot) == 5 and _is_5card_straight(new_bot)
                bonus = 250.0 if is_clean_run4 else 180.0
                if did_complete:
                    r2_bottom_complete_4straight_now_bonus = float(bonus)
                    delta += r2_bottom_complete_4straight_now_bonus
                    terms["r2_bottom_complete_4straight_now_bonus"] = r2_bottom_complete_4straight_now_bonus
                else:
                    r2_miss_bottom_complete_4straight_pen = -float(bonus)
                    delta += r2_miss_bottom_complete_4straight_pen
                    terms["r2_miss_bottom_complete_4straight_pen"] = r2_miss_bottom_complete_4straight_pen

                # When we DO complete the straight, prefer keeping Top weaker by placing an Ace into Middle
                # (if Top already has a high seed) rather than upgrading Top to A-high.
                r2_prefer_ace_to_middle_after_bottom_straight_bonus = 0.0
                r2_ace_to_top_after_bottom_straight_pen = 0.0
                if did_complete:
                    top_hi_before = _max_rank(top_before)
                    put_top_rs = [int(card_id_to_card(int(cid)).rank) for cid in (act.place_top or [])]
                    put_mid_rs = [int(card_id_to_card(int(cid)).rank) for cid in (act.place_middle or [])]
                    if top_hi_before >= 11:
                        if 14 in put_mid_rs and 14 not in put_top_rs:
                            r2_prefer_ace_to_middle_after_bottom_straight_bonus = 2.0
                            delta += r2_prefer_ace_to_middle_after_bottom_straight_bonus
                            terms["r2_prefer_ace_to_middle_after_bottom_straight_bonus"] = r2_prefer_ace_to_middle_after_bottom_straight_bonus
                        if 14 in put_top_rs and 14 not in put_mid_rs:
                            r2_ace_to_top_after_bottom_straight_pen = -2.0
                            delta += r2_ace_to_top_after_bottom_straight_pen
                            terms["r2_ace_to_top_after_bottom_straight_pen"] = r2_ace_to_top_after_bottom_straight_pen

    # Round2: if Bottom is already a strong 4-card straight draw (with 1 slot left),
    # avoid placing a "breaking" card into Bottom that destroys the straight potential
    # (most commonly by duplicating a rank).
    r2_bottom_kill_4straight_pen = 0.0
    if len(bottom_before) == 4 and len(new_bot) == 5 and len(act.place_bottom) == 1:
        was_draw = _is_4card_straight_draw(bottom_before)
        is_straight_now = _is_5card_straight(new_bot)
        if was_draw and (not is_straight_now):
            before_ranks = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
            placed_rank = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
            # Duplicating a rank is especially harmful (can no longer complete a 5-card straight).
            if placed_rank in before_ranks:
                r2_bottom_kill_4straight_pen = -28.0
            else:
                r2_bottom_kill_4straight_pen = -14.0
            delta += r2_bottom_kill_4straight_pen
            terms["r2_bottom_kill_4straight_pen"] = r2_bottom_kill_4straight_pen

    # Round2: reward creating a 4-card straight draw on Bottom (very valuable with 1 slot left).
    # This targets notes like "placing 6-7 to Bottom with 8-9 is open-ended" and similar.
    r2_bottom_create_4straight_draw_bonus = 0.0
    if is_round2:
        bonus = 0.0
        # Case A: Bottom had 2 cards; we placed both kept cards to Bottom -> now 4 cards.
        if len(bottom_before) == 2 and len(new_bot) == 4 and len(act.place_bottom) == 2:
            if _is_4card_straight_draw(new_bot):
                brs = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
                tight = len(brs) == 4 and (int(brs[-1]) - int(brs[0])) == 3
                bonus = 22.0 if tight else 10.0
        # Case B: Bottom had 3 cards; we placed 1 to Bottom -> now 4 cards.
        if len(bottom_before) == 3 and len(new_bot) == 4 and len(act.place_bottom) == 1:
            if _is_4card_straight_draw(new_bot) and (not _is_4card_straight_draw(bottom_before)):
                brs = sorted({int(card_id_to_card(int(cid)).rank) for cid in new_bot})
                tight = len(brs) == 4 and (int(brs[-1]) - int(brs[0])) == 3
                bonus = max(bonus, 20.0 if tight else 9.0)

        if bonus > 0.0:
            r2_bottom_create_4straight_draw_bonus = float(bonus)
            delta += float(r2_bottom_create_4straight_draw_bonus)
            terms["r2_bottom_create_4straight_draw_bonus"] = float(r2_bottom_create_4straight_draw_bonus)

    # Round2: Middle is the structural backbone. Reward making pair/trips in Middle late.
    # This should help notes like "make 55 in middle so we aren't fouling".
    r2_middle_make_pair_bonus = 0.0
    r2_middle_make_trips_bonus = 0.0
    if is_round2 and len(act.place_middle) >= 1:
        best_before = _best_mult(middle_before)
        best_after = _best_mult(new_mid)
        if best_after > best_before:
            if best_after == 2:
                # Ordering guard: skip if new Middle pair rank outranks a near-full Bottom.
                rc_bot_g2 = _rank_counts(new_bot)
                bot_pr_g2 = max((r for r, c in rc_bot_g2.items() if c >= 2), default=0)
                bot_slots_g2 = 5 - len(new_bot)
                new_mid_pr2 = max((r for r, c in _rank_counts(new_mid).items() if c >= 2), default=0)
                pair_safe2 = (bot_pr_g2 >= new_mid_pr2) or (bot_slots_g2 >= 2)
                if pair_safe2:
                    r2_middle_make_pair_bonus = 10.0
                    delta += r2_middle_make_pair_bonus
                    terms["r2_middle_make_pair_bonus"] = r2_middle_make_pair_bonus
                    # Extra: pairing Aces in Middle is especially stabilizing in Round2.
                    rc_after = _rank_counts(new_mid)
                    pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
                    if pair_rank == 14:
                        bonus_aa = 4.0
                        delta += bonus_aa
                        terms["r2_middle_make_ace_pair_bonus"] = bonus_aa
            elif best_after >= 3:
                # Ordering guard: trips in Middle requires Bottom to reach FH or better.
                rc_bot_g2 = _rank_counts(new_bot)
                bot_mult_g2 = max(rc_bot_g2.values()) if rc_bot_g2 else 0
                bot_slots_g2 = 5 - len(new_bot)
                trips_safe2 = not (bot_slots_g2 == 0 and bot_mult_g2 < 3)
                if trips_safe2 and not (bot_slots_g2 <= 1 and bot_mult_g2 < 2):
                    r2_middle_make_trips_bonus = 16.0
                    delta += r2_middle_make_trips_bonus
                    terms["r2_middle_make_trips_bonus"] = r2_middle_make_trips_bonus
                else:
                    pen = -30.0
                    delta += pen
                    terms["r2_middle_make_trips_bonus"] = pen

    # Round2: when Middle already has a pair, prefer the higher kicker if it doesn't change structure.
    r2_middle_pair_prefer_high_kicker_bonus = 0.0
    r2_middle_pair_keep_low_kicker_pen = 0.0
    if is_round2 and len(act.place_middle) == 1:
        rc_mid_before = _rank_counts(middle_before)
        pair_rank = max((int(r) for r, c in rc_mid_before.items() if c >= 2), default=0)
        if pair_rank:
            best_before = _best_mult(middle_before)
            best_after = _best_mult(new_mid)
            if best_before == 2 and best_after == 2:
                placed_mid_rank = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
                kicker_ranks = [r for r in deal_ranks if r != pair_rank]
                singleton_rank = max((int(r) for r, c in rc_mid_before.items() if c == 1), default=0)
                if kicker_ranks:
                    max_kicker = max(kicker_ranks)
                    placed_top_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
                    top_ranks = {int(card_id_to_card(int(cid)).rank) for cid in top_before}
                    top_pairs_with_max = max_kicker in top_ranks and max_kicker in placed_top_ranks
                    if placed_mid_rank == max_kicker:
                        r2_middle_pair_prefer_high_kicker_bonus = 6.0
                        delta += r2_middle_pair_prefer_high_kicker_bonus
                        terms["r2_middle_pair_prefer_high_kicker_bonus"] = (
                            r2_middle_pair_prefer_high_kicker_bonus
                        )
                    if placed_mid_rank < max_kicker and (not top_pairs_with_max):
                        r2_middle_pair_keep_low_kicker_pen = -6.0
                        delta += r2_middle_pair_keep_low_kicker_pen
                        terms["r2_middle_pair_keep_low_kicker_pen"] = r2_middle_pair_keep_low_kicker_pen

                # If we can complete Middle two-pair by matching the singleton, prefer that over kickers.
                if singleton_rank and singleton_rank in deal_ranks:
                    if placed_mid_rank == singleton_rank:
                        bonus = 50.0
                        delta += bonus
                        terms["r2_middle_complete_two_pair_bonus"] = bonus
                        # If Top is empty, reward seeding it with a high card alongside the two-pair.
                        if len(top_before) == 0 and len(act.place_top) == 1:
                            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                            if r_top >= 11:
                                bonus2 = 12.0
                                delta += bonus2
                                terms["r2_top_high_with_mid_two_pair_bonus"] = bonus2
                    else:
                        pen = -30.0
                        delta += pen
                        terms["r2_middle_miss_two_pair_pen"] = pen

    # Round2: if Top pairs and Middle makes two-pair, reward that structure.
    r2_top_pair_middle_two_pair_bonus = 0.0
    if is_round2 and len(act.place_top) == 1:
        top_ranks_before = [int(card_id_to_card(int(cid)).rank) for cid in top_before]
        placed_top_rank = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        if placed_top_rank in top_ranks_before:
            rc_mid_after = _rank_counts(new_mid)
            pair_count = sum(1 for c in rc_mid_after.values() if c >= 2)
            if pair_count >= 2:
                r2_top_pair_middle_two_pair_bonus = 12.0
                delta += r2_top_pair_middle_two_pair_bonus
                terms["r2_top_pair_middle_two_pair_bonus"] = r2_top_pair_middle_two_pair_bonus

    # Round2: if Top is already high and Bottom is paired, favor a high stabilizer in Middle.
    r2_high_to_middle_when_top_high_bottom_pair_bonus = 0.0
    r2_high_to_bottom_when_top_high_bottom_pair_pen = 0.0
    if is_round2:
        bot_mult_before = _best_mult(bottom_before)
        top_hi = _max_rank(top_before)
        mid_hi = _max_rank(middle_before)
        if bot_mult_before == 2 and top_hi >= 12 and mid_hi <= 6:
            placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            if any(r >= 12 for r in placed_mid_ranks):
                r2_high_to_middle_when_top_high_bottom_pair_bonus = 12.0
                delta += r2_high_to_middle_when_top_high_bottom_pair_bonus
                terms["r2_high_to_middle_when_top_high_bottom_pair_bonus"] = (
                    r2_high_to_middle_when_top_high_bottom_pair_bonus
                )
            if any(r >= 12 for r in placed_bot_ranks) and len(placed_mid_ranks) == 0:
                r2_high_to_bottom_when_top_high_bottom_pair_pen = -10.0
                delta += r2_high_to_bottom_when_top_high_bottom_pair_pen
                terms["r2_high_to_bottom_when_top_high_bottom_pair_pen"] = (
                    r2_high_to_bottom_when_top_high_bottom_pair_pen
                )

    # Round2: when Middle already has an Ace, prefer the highest available card as its kicker.
    r2_middle_ace_take_highest_bonus = 0.0
    r2_middle_ace_miss_highest_pen = 0.0
    if is_round2 and len(act.place_middle) == 1:
        mid_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        top_ranks = {int(card_id_to_card(int(cid)).rank) for cid in top_before}
        if 14 in mid_ranks and 14 in top_ranks:
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            max_deal_rank = max(deal_ranks) if deal_ranks else 0
            placed_mid_rank = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            if max_deal_rank >= 12 and placed_mid_rank == max_deal_rank:
                r2_middle_ace_take_highest_bonus = 10.0
                delta += r2_middle_ace_take_highest_bonus
                terms["r2_middle_ace_take_highest_bonus"] = r2_middle_ace_take_highest_bonus
            if max_deal_rank >= 12 and placed_mid_rank < max_deal_rank:
                r2_middle_ace_miss_highest_pen = -10.0
                delta += r2_middle_ace_miss_highest_pen
                terms["r2_middle_ace_miss_highest_pen"] = r2_middle_ace_miss_highest_pen

    # Round2: if Top is low and Middle has Ace high, prefer placing a high card to Top when Bottom improves.
    r2_high_to_top_when_middle_ace_bonus = 0.0
    r2_high_to_middle_when_middle_ace_pen = 0.0
    if is_round2 and len(top_before) == 1:
        top_hi = _max_rank(top_before)
        mid_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        if top_hi <= 9 and 14 in mid_ranks:
            bottom_ranks = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
            placed_bottom_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            bottom_improved = any(r in bottom_ranks for r in placed_bottom_ranks)
            if bottom_improved:
                placed_top_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
                placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                if any(r >= 12 for r in placed_top_ranks):
                    r2_high_to_top_when_middle_ace_bonus = 10.0
                    delta += r2_high_to_top_when_middle_ace_bonus
                    terms["r2_high_to_top_when_middle_ace_bonus"] = r2_high_to_top_when_middle_ace_bonus
                if any(r >= 12 for r in placed_mid_ranks) and len(placed_top_ranks) == 0:
                    r2_high_to_middle_when_middle_ace_pen = -10.0
                    delta += r2_high_to_middle_when_middle_ace_pen
                    terms["r2_high_to_middle_when_middle_ace_pen"] = r2_high_to_middle_when_middle_ace_pen

    # Round2: close a high Top (K/Q) with a decent kicker when Bottom is paired and Middle is weak.
    r2_close_top_with_kicker_bonus = 0.0
    r2_put_kicker_middle_when_top_ready_pen = 0.0
    if is_round2 and len(top_before) == 2:
        top_hi = _max_rank(top_before)
        top_lo = min((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        bot_mult_before = _best_mult(bottom_before)
        mid_hi = _max_rank(middle_before)
        if top_hi >= 12 and top_lo >= 11 and bot_mult_before == 2 and mid_hi <= 8:
            placed_top_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
            placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if any(r >= 10 for r in placed_top_ranks):
                r2_close_top_with_kicker_bonus = 8.0
                delta += r2_close_top_with_kicker_bonus
                terms["r2_close_top_with_kicker_bonus"] = r2_close_top_with_kicker_bonus
            if any(r >= 10 for r in placed_mid_ranks) and len(placed_top_ranks) == 0:
                r2_put_kicker_middle_when_top_ready_pen = -8.0
                delta += r2_put_kicker_middle_when_top_ready_pen
                terms["r2_put_kicker_middle_when_top_ready_pen"] = r2_put_kicker_middle_when_top_ready_pen

    # Notes-driven: if Bottom is already a made flush, prioritize pairing Middle (no foul risk).
    r2_middle_pair_when_bottom_made_flush_bonus = 0.0
    r2_miss_middle_pair_when_bottom_made_flush_pen = 0.0
    if is_round2 and len(bottom_before) == 5 and _is_5card_flush(bottom_before):
        if len(middle_before) == 2 and len(act.place_middle) == 2:
            rc_after = _rank_counts(new_mid)
            pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
            if pair_rank:
                r2_middle_pair_when_bottom_made_flush_bonus = 18.0
                delta += r2_middle_pair_when_bottom_made_flush_bonus
                terms["r2_middle_pair_when_bottom_made_flush_bonus"] = r2_middle_pair_when_bottom_made_flush_bonus
        if len(middle_before) == 2 and len(act.place_middle) < 2:
            deal_ranks = [int(card_id_to_card(int(cid)).rank) for cid in deal]
            if len(deal_ranks) == 3 and len(set(deal_ranks)) == 2:
                r2_miss_middle_pair_when_bottom_made_flush_pen = -10.0
                delta += r2_miss_middle_pair_when_bottom_made_flush_pen
                terms["r2_miss_middle_pair_when_bottom_made_flush_pen"] = r2_miss_middle_pair_when_bottom_made_flush_pen

    # Round2: avoid making Middle trips when Bottom is only a pair; prefer Top+Middle two-pair structure.
    r2_avoid_middle_trips_when_bottom_pair_pen = 0.0
    r2_top_middle_two_pair_when_bottom_pair_bonus = 0.0
    if is_round2:
        bot_mult_before = _best_mult(bottom_before)
        if bot_mult_before == 2:
            mid_mult_after = _best_mult(new_mid)
            if mid_mult_after >= 3:
                r2_avoid_middle_trips_when_bottom_pair_pen = -60.0
                delta += r2_avoid_middle_trips_when_bottom_pair_pen
                terms["r2_avoid_middle_trips_when_bottom_pair_pen"] = r2_avoid_middle_trips_when_bottom_pair_pen
                # Extra penalty if the trips come from the existing Middle pair (full house risk).
                mid_rc_before = _rank_counts(middle_before)
                mid_pair_rank = max((int(r) for r, c in mid_rc_before.items() if c >= 2), default=0)
                placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                if mid_pair_rank and any(r == mid_pair_rank for r in placed_mid_ranks):
                    extra_pen = -20.0
                    delta += extra_pen
                    terms["r2_middle_trips_from_pair_when_bottom_pair_pen"] = extra_pen
            # If Middle has a low pair + medium singleton, prefer making two-pair over trips.
            mid_rc_before = _rank_counts(middle_before)
            mid_pair_rank = max((int(r) for r, c in mid_rc_before.items() if c >= 2), default=0)
            mid_singletons = [int(r) for r, c in mid_rc_before.items() if c == 1]
            if mid_pair_rank and mid_pair_rank <= 4 and mid_singletons:
                singleton_rank = int(mid_singletons[0])
                if 7 <= singleton_rank <= 9:
                    placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                    if placed_mid_ranks:
                        if placed_mid_ranks[0] == singleton_rank:
                            bonus7 = 30.0
                            delta += bonus7
                            terms["r2_middle_two_pair_with_singleton_bonus"] = bonus7
                        if placed_mid_ranks[0] == mid_pair_rank:
                            pen3 = -30.0
                            delta += pen3
                            terms["r2_middle_trips_instead_two_pair_pen"] = pen3
            if len(act.place_top) == 1 and len(act.place_middle) == 1:
                top_pair_after = _best_mult(new_top) >= 2
                mid_pair_after = _best_mult(new_mid) >= 2
                if top_pair_after and mid_pair_after and _best_mult(new_mid) == 2:
                    r2_top_middle_two_pair_when_bottom_pair_bonus = 50.0
                    delta += r2_top_middle_two_pair_when_bottom_pair_bonus
                    terms["r2_top_middle_two_pair_when_bottom_pair_bonus"] = r2_top_middle_two_pair_when_bottom_pair_bonus
                    # Extra: if both pairs are made directly from existing ranks, emphasize the structure.
                    top_before_ranks = {int(card_id_to_card(int(cid)).rank) for cid in top_before}
                    mid_before_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
                    r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                    r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                    if r_top in top_before_ranks and r_mid in mid_before_ranks:
                        bonus2 = 20.0
                        delta += bonus2
                        terms["r2_top_middle_two_pair_direct_bonus"] = bonus2
                        if act.discard_card is not None:
                            disc_r = int(card_id_to_card(int(act.discard_card)).rank)
                            if disc_r <= 6:
                                bonus3 = 6.0
                                delta += bonus3
                                terms["r2_top_middle_two_pair_discard_low_bonus"] = bonus3
                    # If Top pair is QQ+ or we are pairing the existing Top card, push hard for this line.
                    if r_top in top_before_ranks:
                        bonus4 = 20.0
                        delta += bonus4
                        terms["r2_top_middle_two_pair_top_pair_bonus"] = bonus4
                # If Bottom is only a pair and we're pairing Middle, prefer keeping Top small.
                if mid_pair_after and (not top_pair_after):
                    r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                    # If we just completed Middle two-pair from its singleton, don't penalize a high Top.
                    mid_two_pair_from_singleton = False
                    if _best_mult(new_mid) == 2 and len(act.place_middle) == 1:
                        rc_mid_before = _rank_counts(middle_before)
                        mid_pair_rank_before = max((r for r, c in rc_mid_before.items() if c >= 2), default=0)
                        mid_singleton_before = max((r for r, c in rc_mid_before.items() if c == 1), default=0)
                        r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                        if mid_pair_rank_before and mid_singleton_before and r_mid == int(mid_singleton_before):
                            mid_two_pair_from_singleton = True
                    if r_top <= 5:
                        bonus5 = 12.0
                        delta += bonus5
                        terms["r2_keep_top_small_when_bottom_pair_bonus"] = bonus5
                    elif r_top >= 8 and (not mid_two_pair_from_singleton):
                        pen = -12.0
                        delta += pen
                        terms["r2_avoid_high_top_when_bottom_pair_pen"] = pen
                # If Top pair would end up higher than the Middle pair while Bottom is only a pair,
                # avoid making that Top pair (foul risk).
                if top_pair_after and mid_pair_after:
                    rc_top = _rank_counts(new_top)
                    rc_mid = _rank_counts(new_mid)
                    top_pair_rank = max((r for r, c in rc_top.items() if c >= 2), default=0)
                    mid_pair_rank = max((r for r, c in rc_mid.items() if c >= 2), default=0)
                    if top_pair_rank and mid_pair_rank and int(top_pair_rank) > int(mid_pair_rank):
                        pen2 = -80.0
                        delta += pen2
                        terms["r2_avoid_top_pair_over_mid_pair_pen"] = pen2
                # If Middle already has a pair, reward making two-pair (not trips) in Middle.
                if mid_pair_after and _best_mult(new_mid) == 2:
                    rc_mid_before = _rank_counts(middle_before)
                    mid_pair_rank_before = max((r for r, c in rc_mid_before.items() if c >= 2), default=0)
                    rc_bot_before = _rank_counts(bottom_before)
                    bot_pair_rank = max((r for r, c in rc_bot_before.items() if c >= 2), default=0)
                    placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                    if (
                        mid_pair_rank_before
                        and placed_mid_ranks
                        and placed_mid_ranks[0] != mid_pair_rank_before
                        and bot_pair_rank >= 13
                        and mid_pair_rank_before <= 4
                        and 7 <= int(placed_mid_ranks[0]) <= 9
                        and len(top_before) == 1
                    ):
                        bonus6 = 40.0
                        delta += bonus6
                        terms["r2_middle_two_pair_over_trips_bonus"] = bonus6

    # Round2: if Top is already nearly set (2 cards), strongly prefer pairing Middle when possible.
    r2_pair_middle_when_top_two_bonus = 0.0
    r2_put_pairing_card_to_top_pen = 0.0
    if is_round2 and len(top_before) == 2:
        mid_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        if mid_ranks:
            placed_mid = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if any(r in mid_ranks for r in placed_mid) and _best_mult(new_mid) > _best_mult(middle_before):
                r2_pair_middle_when_top_two_bonus = 18.0
                delta += r2_pair_middle_when_top_two_bonus
                terms["r2_pair_middle_when_top_two_bonus"] = r2_pair_middle_when_top_two_bonus
            placed_top = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
            if any(r in mid_ranks for r in placed_top) and _best_mult(new_mid) == _best_mult(middle_before):
                r2_put_pairing_card_to_top_pen = -14.0
                delta += r2_put_pairing_card_to_top_pen
                terms["r2_put_pairing_card_to_top_pen"] = r2_put_pairing_card_to_top_pen

    # Round2: if Middle can be paired with one card, prefer using the other high card
    # (Q/K/A) to seed Top when Top is still open, rather than dumping it into Middle as a kicker.
    r2_pair_middle_seed_top_high_bonus = 0.0
    r2_pair_middle_keep_top_open_pen = 0.0
    if is_round2 and len(top_before) <= 1 and len(middle_before) == 3:
        best_before = _best_mult(middle_before)
        best_after = _best_mult(new_mid)
        paired_middle = best_after > best_before and best_after >= 2

        if len(act.place_middle) == 1 and len(act.place_top) == 1 and paired_middle:
            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if r_top >= 12:
                r2_pair_middle_seed_top_high_bonus = 8.0
                delta += r2_pair_middle_seed_top_high_bonus
                terms["r2_pair_middle_seed_top_high_bonus"] = r2_pair_middle_seed_top_high_bonus

        if len(act.place_middle) == 2 and len(act.place_top) == 0 and paired_middle:
            rc_after = _rank_counts(new_mid)
            pair_rank = max((int(r) for r, c in rc_after.items() if c >= 2), default=0)
            placed_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            has_high_kicker = any(r >= 12 and r != int(pair_rank) for r in placed_rs)
            if has_high_kicker:
                r2_pair_middle_keep_top_open_pen = -10.0
                delta += r2_pair_middle_keep_top_open_pen
                terms["r2_pair_middle_keep_top_open_pen"] = r2_pair_middle_keep_top_open_pen

    # Round2: when Top is empty, prefer seeding it with a high card (Q/K/A)
    # instead of "wasting" that high card in Middle when it doesn't improve Middle's made-value.
    #
    # This targets patterns like: Middle makes a pair with the small card, and the high card should seed Top.
    r2_seed_top_with_high_when_empty_bonus = 0.0
    r2_put_high_to_middle_when_top_empty_pen = 0.0
    if is_round2 and len(top_before) == 0 and len(top_before) < 3:
        # Bonus if we place a high card on Top.
        if len(act.place_top) == 1:
            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if r_top >= 12:
                r2_seed_top_with_high_when_empty_bonus = 14.0
                delta += r2_seed_top_with_high_when_empty_bonus
                terms["r2_seed_top_with_high_when_empty_bonus"] = r2_seed_top_with_high_when_empty_bonus

        # Penalty if we place a Q/K/A into Middle while leaving Top empty AND that high card does not
        # increase Middle's multiplicity (pair/trips) nor complete Middle into a made 5-card row.
        if len(act.place_top) == 0 and len(act.place_middle) >= 1:
            best_before = _best_mult(middle_before)
            best_after = _best_mult(new_mid)
            mid_mult_improved = best_after > best_before
            for cid in act.place_middle:
                r = int(card_id_to_card(int(cid)).rank)
                if r >= 12 and (not mid_mult_improved):
                    r2_put_high_to_middle_when_top_empty_pen = -16.0
                    delta += r2_put_high_to_middle_when_top_empty_pen
                    terms["r2_put_high_to_middle_when_top_empty_pen"] = r2_put_high_to_middle_when_top_empty_pen
                    break

    # Round2: when Top is empty and Middle already has a pair, be stricter about keeping high kickers out of Middle.
    r2_seed_top_high_when_mid_paired_bonus = 0.0
    r2_high_to_middle_when_mid_paired_pen = 0.0
    if is_round2 and len(top_before) == 0 and _best_mult(middle_before) >= 2:
        if len(act.place_top) == 1:
            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if r_top >= 11:
                r2_seed_top_high_when_mid_paired_bonus = 8.0
                delta += r2_seed_top_high_when_mid_paired_bonus
                terms["r2_seed_top_high_when_mid_paired_bonus"] = r2_seed_top_high_when_mid_paired_bonus
        if len(act.place_middle) == 1 and len(act.place_top) == 0:
            r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            if r_mid >= 11:
                r2_high_to_middle_when_mid_paired_pen = -12.0
                delta += r2_high_to_middle_when_mid_paired_pen
                terms["r2_high_to_middle_when_mid_paired_pen"] = r2_high_to_middle_when_mid_paired_pen

    # Round2: if Middle is 3 cards with exactly one pair, completing TWO-PAIR in Middle is valuable.
    # This matches patterns like holding (33 + 4) and placing the 4 to Middle.
    if len(middle_before) == 3 and len(act.place_middle) == 1:
        rc_before = _rank_counts(middle_before)
        rc_after = _rank_counts(new_mid)
        before_pairs = sum(1 for _r, c in rc_before.items() if c >= 2)
        after_pairs = sum(1 for _r, c in rc_after.items() if c >= 2)
        if before_pairs == 1 and after_pairs >= 2:
            bonus = 12.0
            delta += bonus
            terms["r2_middle_make_two_pair_bonus"] = bonus

    # Round2: preserve Bottom full-house potential (like Round1).
    # If Bottom has exactly pair+kicker (3 cards), adding a new kicker to make 4 cards (still only one pair)
    # blocks full house improvement with 1 slot left. Avoid unless it creates a real draw.
    r2_bottom_pair_to4_no_draw_pen = 0.0
    if len(bottom_before) == 3 and len(new_bot) == 4 and len(act.place_bottom) == 1:
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot)
        one_pair_before = (max(rc_before.values()) if rc_before else 0) == 2 and len(rc_before) == 2
        one_pair_after = (max(rc_after.values()) if rc_after else 0) == 2 and len(rc_after) == 3
        has_draw = _is_4card_flush_draw(new_bot) or _is_4card_straight_draw(new_bot)
        if one_pair_before and one_pair_after and (not has_draw):
            r2_bottom_pair_to4_no_draw_pen = -18.0
            delta += r2_bottom_pair_to4_no_draw_pen
            terms["r2_bottom_pair_to4_no_draw_pen"] = r2_bottom_pair_to4_no_draw_pen

    # Round2: also avoid *closing* Bottom from (pair+kicker) to 5 cards in a way that leaves
    # only one-pair (no straight/flush/full house+). This permanently caps Bottom and is usually bad.
    r2_bottom_fill5_from_pair_pen = 0.0
    if len(bottom_before) == 3 and len(new_bot) == 5 and len(act.place_bottom) == 2:
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot)
        one_pair_before = (max(rc_before.values()) if rc_before else 0) == 2 and len(rc_before) == 2
        # one pair + 3 kickers in 5 cards -> 4 distinct ranks
        one_pair_after = (max(rc_after.values()) if rc_after else 0) == 2 and len(rc_after) == 4
        made_ok = _is_5card_flush(new_bot) or _is_5card_straight(new_bot) or (max(rc_after.values()) if rc_after else 0) >= 3
        if one_pair_before and one_pair_after and (not made_ok):
            r2_bottom_fill5_from_pair_pen = -30.0
            delta += r2_bottom_fill5_from_pair_pen
            terms["r2_bottom_fill5_from_pair_pen"] = r2_bottom_fill5_from_pair_pen

    # Round2: avoid closing Bottom to a flat two-pair when it started as a 3-card pair.
    # Keep Bottom open for FH/trips unless the close actually makes trips+ or a made hand.
    r2_bottom_close_two_pair_from_pair_pen = 0.0
    if len(bottom_before) == 3 and len(new_bot) == 5 and len(act.place_bottom) == 2:
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot)
        bot_pair_before = (max(rc_before.values()) if rc_before else 0) == 2
        two_pair_after = sum(1 for _r, c in rc_after.items() if c >= 2) == 2
        made_ok = _is_5card_flush(new_bot) or _is_5card_straight(new_bot) or (max(rc_after.values()) if rc_after else 0) >= 3
        if bot_pair_before and two_pair_after and (not made_ok):
            r2_bottom_close_two_pair_from_pair_pen = -18.0
            delta += r2_bottom_close_two_pair_from_pair_pen
            terms["r2_bottom_close_two_pair_from_pair_pen"] = r2_bottom_close_two_pair_from_pair_pen

    # Round2: when Top already has a high seed (A/K/Q/J),
    # avoid dumping a small offsuit card to Top that doesn't make a pair.
    if len(top_before) == 1 and len(act.place_top) == 1:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if top_hi >= 11:
            r_put = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            top_ranks = {int(card_id_to_card(int(cid)).rank) for cid in top_before}
            # If Middle already has a pair, putting a low card on Top can be totally fine
            # (it keeps Top "small" while Middle carries strength).
            if (not mid_has_pair) and r_put <= 6 and r_put not in top_ranks:
                pen = -6.0
                delta += pen
                terms["r2_put_low_to_top_with_hi_seed_pen"] = pen

    # Round2: if we can pair Top (single card on Top), prefer taking that pair now.
    r2_make_top_pair_now_bonus = 0.0
    r2_miss_top_pair_now_pen = 0.0
    if is_round2 and len(top_before) == 1:
        top_r0 = int(card_id_to_card(int(top_before[0])).rank)
        deal_rank_list = [int(card_id_to_card(int(cid)).rank) for cid in deal]
        deal_ranks = set(deal_rank_list)
        top_rank_count = sum(1 for r in deal_rank_list if r == top_r0)
        if top_r0 in deal_ranks:
            if len(act.place_top) == 1:
                r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                if r_top == top_r0:
                    r2_make_top_pair_now_bonus = 20.0
                    delta += r2_make_top_pair_now_bonus
                    terms["r2_make_top_pair_now_bonus"] = r2_make_top_pair_now_bonus
            if len(act.place_top) == 0:
                if top_rank_count < 2:
                    r2_miss_top_pair_now_pen = -12.0
                    delta += r2_miss_top_pair_now_pen
                    terms["r2_miss_top_pair_now_pen"] = r2_miss_top_pair_now_pen
            if act.discard_card is not None:
                disc_r = int(card_id_to_card(int(act.discard_card)).rank)
                r_top = 0
                if len(act.place_top) == 1:
                    r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                if disc_r == top_r0 and r_top != top_r0 and top_rank_count < 2:
                    pen = -20.0
                    delta += pen
                    terms["r2_discard_top_pair_rank_pen"] = pen

    # Round2: with an existing Middle pair and a high seed already on Top,
    # a very common good line is to keep Top "small" (put a low card there)
    # and feed a medium card (8-J) into Middle as a strong kicker / straight helper.
    # This matches your note: "put 5 top ... and bring the 9 down to the middle".
    r2_mid_pair_move_medium_to_middle_bonus = 0.0
    r2_mid_pair_miss_medium_to_top_pen = 0.0
    if len(middle_before) == 3 and mid_has_pair and len(top_before) >= 1:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if top_hi >= 12:
            bottom_ranks = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
            bottom_improver_in_deal = any(
                int(card_id_to_card(int(cid)).rank) in bottom_ranks for cid in deal
            )
            if len(act.place_top) == 1 and len(act.place_middle) == 1:
                r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                # Important: do NOT close the final Top slot with junk if we're still chasing QQ+/KK+ for FL.
                closes_top = (len(top_before) == 2 and len(new_top) == 3)
                top_pair_after = _best_mult(new_top) >= 2
                makes_fl_pair = top_pair_after and _max_rank(new_top) >= 12
                blocks_fl = closes_top and (not makes_fl_pair)
                if r_top <= 6 and 8 <= r_mid <= 11 and (not blocks_fl) and (not bottom_improver_in_deal):
                    r2_mid_pair_move_medium_to_middle_bonus = 12.0
                    delta += r2_mid_pair_move_medium_to_middle_bonus
                    terms["r2_mid_pair_move_medium_to_middle_bonus"] = r2_mid_pair_move_medium_to_middle_bonus

            if len(act.place_top) == 1 and len(act.place_middle) == 0:
                r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                if 8 <= r_top <= 11:
                    r2_mid_pair_miss_medium_to_top_pen = -10.0
                    delta += r2_mid_pair_miss_medium_to_top_pen
                    terms["r2_mid_pair_miss_medium_to_top_pen"] = r2_mid_pair_miss_medium_to_top_pen

    # Round2: if Top already has a high seed, adding a second high card to Top can be a good stabilizer
    # (keeps Top playable without forcing weird Middle/Bottom).
    if len(top_before) == 1 and len(act.place_top) == 1 and len(act.place_bottom) == 0:
        top_hi = max((int(card_id_to_card(int(cid)).rank) for cid in top_before), default=0)
        if top_hi >= 12:
            r_put = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if r_put >= 11:
                bonus = 4.0
                delta += bonus
                terms["r2_top_add_high_support_bonus"] = bonus

    # Round2: Fantasy Land is opportunistic.
    # - Reward completing QQ+/KK+/AA pair on Top (big strategic goal).
    # - Penalize closing the final Top slot with a non-FL card when Top already contains Q/K/A,
    #   because it removes the chance to pair and reach FL.
    r2_top_make_fl_pair_bonus = 0.0
    r2_top_close_slot_blocks_fl_pen = 0.0
    if is_round2:
        closes_top = (len(top_before) == 2 and len(new_top) == 3)
        top_pair_after = _best_mult(new_top) >= 2
        top_pair_rank = 0
        if top_pair_after:
            # Find the paired rank (only need rough; if trips, still counts).
            rc = _rank_counts(new_top)
            top_pair_rank = max((r for r, c in rc.items() if c >= 2), default=0)

        if top_pair_after and top_pair_rank >= 12:
            # Big bump, but still not infinite (keep it balanced).
            # Also: only do this when it doesn't look immediately foul-prone from a structural POV.
            # If Middle is still a tiny high-card line, we still prefer stabilizing Middle first.
            mid_mult_after = _best_mult(new_mid)
            mid_hi = _max_rank(new_mid)
            safe_enough = (mid_mult_after >= 2) or (mid_hi >= 11)
            if safe_enough:
                # If we're *completing* a QQ+/KK+/AA pair on a nearly-filled Top (2 cards already),
                # and Middle already has a pair, you often want to take the FL shot.
                # This is intentionally strong to outweigh generic EV that overvalues Bottom early.
                if len(top_before) == 2 and _best_mult(top_before) <= 1 and mid_has_pair:
                    r2_top_make_fl_pair_bonus = 80.0
                else:
                    r2_top_make_fl_pair_bonus = 18.0
            delta += r2_top_make_fl_pair_bonus
            terms["r2_top_make_fl_pair_bonus"] = r2_top_make_fl_pair_bonus

        # If we *close* Top without making FL pair, and Top already had Q/K/A present, penalize.
        if closes_top and (not (top_pair_after and top_pair_rank >= 12)):
            top_before_hi = _max_rank(top_before)
            if top_before_hi >= 12:
                r2_top_close_slot_blocks_fl_pen = -10.0
                delta += r2_top_close_slot_blocks_fl_pen
                terms["r2_top_close_slot_blocks_fl_pen"] = r2_top_close_slot_blocks_fl_pen

        # Notes-driven: when Top is already two cards and Middle is two cards, and we can
        # create a QQ+/KK+/AA pair on Top *and* a high pair in Middle while keeping Bottom open,
        # take the FL shot. This matches "pair A in Middle, pair Q on Top" lines.
        r2_double_high_pair_fl_shot_bonus = 0.0
        if len(top_before) == 2 and len(middle_before) == 2 and len(bottom_before) == 3:
            if len(act.place_top) == 1 and len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                mid_pair_after = _best_mult(new_mid) >= 2
                mid_pair_rank = 0
                if mid_pair_after:
                    rc_mid = _rank_counts(new_mid)
                    mid_pair_rank = max((r for r, c in rc_mid.items() if c >= 2), default=0)
                bottom_is_open = _best_mult(bottom_before) <= 1
                if top_pair_after and top_pair_rank >= 12 and mid_pair_after and mid_pair_rank >= 13 and bottom_is_open:
                    r2_double_high_pair_fl_shot_bonus = 140.0
                    delta += r2_double_high_pair_fl_shot_bonus
                    terms["r2_double_high_pair_fl_shot_bonus"] = r2_double_high_pair_fl_shot_bonus

        # Notes-driven: if Bottom already has a strong pair with two slots left, we can still
        # take an aggressive FL shot by pairing Top and Middle (QQ+ on Top, KK+/AA on Middle).
        # This is a narrow late-R2 exception to the foul-risk bias.
        r2_double_high_pair_fl_shot_with_bottom_pair_bonus = 0.0
        if len(top_before) == 1 and len(middle_before) == 3 and len(bottom_before) == 3:
            if len(act.place_top) == 1 and len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                rc_bot = _rank_counts(bottom_before)
                bot_pair_rank = max((int(r) for r, c in rc_bot.items() if c >= 2), default=0)
                bot_is_one_pair = (max(rc_bot.values()) if rc_bot else 0) == 2 and len(rc_bot) == 2

                mid_pair_after = _best_mult(new_mid) >= 2
                mid_pair_rank = 0
                if mid_pair_after:
                    rc_mid = _rank_counts(new_mid)
                    mid_pair_rank = max((r for r, c in rc_mid.items() if c >= 2), default=0)

                if bot_is_one_pair and bot_pair_rank >= 12:
                    if top_pair_after and top_pair_rank >= 12 and mid_pair_after and mid_pair_rank >= 13:
                        r2_double_high_pair_fl_shot_with_bottom_pair_bonus = 140.0
                        delta += r2_double_high_pair_fl_shot_with_bottom_pair_bonus
                        terms["r2_double_high_pair_fl_shot_with_bottom_pair_bonus"] = (
                            r2_double_high_pair_fl_shot_with_bottom_pair_bonus
                        )

        # Notes-driven: when Bottom is already complete (5 cards) and Top/Middle are seeded
        # with high cards, aggressively pair both (QQ+ on Top and KK+ on Middle).
        r2_pair_top_mid_when_bottom_made_bonus = 0.0
        if len(top_before) == 1 and len(middle_before) == 1 and len(bottom_before) == 5:
            if len(act.place_top) == 1 and len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                top_pair_after = _best_mult(new_top) >= 2
                mid_pair_after = _best_mult(new_mid) >= 2
                top_pair_rank = 0
                mid_pair_rank = 0
                if top_pair_after:
                    rc_top = _rank_counts(new_top)
                    top_pair_rank = max((r for r, c in rc_top.items() if c >= 2), default=0)
                if mid_pair_after:
                    rc_mid = _rank_counts(new_mid)
                    mid_pair_rank = max((r for r, c in rc_mid.items() if c >= 2), default=0)
                if top_pair_rank >= 12 and mid_pair_rank >= 13:
                    r2_pair_top_mid_when_bottom_made_bonus = 520.0
                    delta += r2_pair_top_mid_when_bottom_made_bonus
                    terms["r2_pair_top_mid_when_bottom_made_bonus"] = (
                        r2_pair_top_mid_when_bottom_made_bonus
                    )

        # Notes-driven: even without a made Bottom, prioritize pairing Top QQ+ and Middle KK+.
        r2_pair_top_mid_high_seed_bonus = 0.0
        if len(top_before) == 1 and len(middle_before) == 1:
            if len(act.place_top) == 1 and len(act.place_middle) == 1 and len(act.place_bottom) == 0:
                top_pair_after = _best_mult(new_top) >= 2
                mid_pair_after = _best_mult(new_mid) >= 2
                top_pair_rank = 0
                mid_pair_rank = 0
                if top_pair_after:
                    rc_top = _rank_counts(new_top)
                    top_pair_rank = max((r for r, c in rc_top.items() if c >= 2), default=0)
                if mid_pair_after:
                    rc_mid = _rank_counts(new_mid)
                    mid_pair_rank = max((r for r, c in rc_mid.items() if c >= 2), default=0)
                if top_pair_rank >= 12 and mid_pair_rank >= 13:
                    r2_pair_top_mid_high_seed_bonus = 240.0
                    delta += r2_pair_top_mid_high_seed_bonus
                    terms["r2_pair_top_mid_high_seed_bonus"] = r2_pair_top_mid_high_seed_bonus

    # Round2: keep the final Top slot open for QQ+/KK+/AA when Top is already seeded with Q/K/A.
    # This matches notes like: "don't close Top; we might still hit QQ for FL".
    r2_keep_top_slot_open_for_fl_bonus = 0.0
    if is_round2 and len(top_before) == 2 and len(act.place_top) == 0:
        top_before_mult = _best_mult(top_before)
        if top_before_mult <= 1 and _max_rank(top_before) >= 12:
            if len(act.place_middle) == 1:
                r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
                if r_mid <= 5:
                    r2_keep_top_slot_open_for_fl_bonus = 1.5
                    delta += r2_keep_top_slot_open_for_fl_bonus
                    terms["r2_keep_top_slot_open_for_fl_bonus"] = r2_keep_top_slot_open_for_fl_bonus

    # Round2: option preservation (Bottom ceiling).
    # If Bottom has a pair and only 1 slot remains (4 cards already), and we place a second kicker
    # that doesn't complete straight/flush/trips+, we are "capping" Bottom to at best two-pair/trips.
    r2_bottom_cap_pair_two_kickers_pen = 0.0
    if is_round2 and len(bottom_before) == 4 and len(new_bot) == 5 and len(act.place_bottom) == 1:
        rc_before = _rank_counts(bottom_before)
        rc_after = _rank_counts(new_bot)
        one_pair_before = (max(rc_before.values()) if rc_before else 0) == 2
        # After placement: still just one pair (no trips+) and not a made straight/flush.
        still_one_pair = (max(rc_after.values()) if rc_after else 0) == 2
        made_ok = _is_5card_flush(new_bot) or _is_5card_straight(new_bot) or (max(rc_after.values()) if rc_after else 0) >= 3
        if one_pair_before and still_one_pair and (not made_ok):
            r2_bottom_cap_pair_two_kickers_pen = -14.0
            delta += r2_bottom_cap_pair_two_kickers_pen
            terms["r2_bottom_cap_pair_two_kickers_pen"] = r2_bottom_cap_pair_two_kickers_pen

    # Round2: if we can improve Bottom by pairing an existing rank, prefer doing so.
    r2_bottom_take_pair_improver_bonus = 0.0
    r2_bottom_miss_pair_improver_pen = 0.0
    if is_round2 and len(bottom_before) == 3:
        bottom_ranks = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
        improver_in_deal = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).rank) in bottom_ranks]
        if improver_in_deal:
            placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            if any(r in bottom_ranks for r in placed_bot_ranks):
                r2_bottom_take_pair_improver_bonus = 12.0
                delta += r2_bottom_take_pair_improver_bonus
                terms["r2_bottom_take_pair_improver_bonus"] = r2_bottom_take_pair_improver_bonus
            elif len(act.place_bottom) == 0:
                r2_bottom_miss_pair_improver_pen = -12.0
                delta += r2_bottom_miss_pair_improver_pen
                terms["r2_bottom_miss_pair_improver_pen"] = r2_bottom_miss_pair_improver_pen

    # Round2: if Bottom is already trips+, keep high cards for Top (FL shot) instead of Bottom kickers.
    r2_keep_high_for_top_when_bottom_trips_bonus = 0.0
    r2_put_high_to_bottom_when_top_open_pen = 0.0
    if is_round2:
        bot_mult_before = _best_mult(bottom_before)
        if bot_mult_before >= 3 and len(top_before) < 3:
            placed_top = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
            placed_bottom = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            if any(r >= 12 for r in placed_top):
                r2_keep_high_for_top_when_bottom_trips_bonus = 12.0
                delta += r2_keep_high_for_top_when_bottom_trips_bonus
                terms["r2_keep_high_for_top_when_bottom_trips_bonus"] = r2_keep_high_for_top_when_bottom_trips_bonus
            if len(act.place_top) == 0 and any(r >= 12 for r in placed_bottom):
                r2_put_high_to_bottom_when_top_open_pen = -12.0
                delta += r2_put_high_to_bottom_when_top_open_pen
                terms["r2_put_high_to_bottom_when_top_open_pen"] = r2_put_high_to_bottom_when_top_open_pen

    # Round2: avoid discarding a high card while stuffing a low card into Middle
    # when Middle already has a pair and Top still has room.
    r2_discard_high_keep_low_middle_pen = 0.0
    if is_round2 and len(top_before) < 3 and _best_mult(middle_before) >= 2:
        if len(act.place_middle) == 1 and len(act.place_top) == 0 and act.discard_card is not None:
            r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            r_disc = int(card_id_to_card(int(act.discard_card)).rank)
            if r_mid <= 6 and r_disc >= 11:
                r2_discard_high_keep_low_middle_pen = -10.0
                delta += r2_discard_high_keep_low_middle_pen
                terms["r2_discard_high_keep_low_middle_pen"] = r2_discard_high_keep_low_middle_pen

    # Round2: when pairing A in Middle, prefer keeping the kicker low if Top is already strong.
    r2_pair_ace_keep_low_kicker_bonus = 0.0
    r2_pair_ace_keep_high_kicker_pen = 0.0
    if is_round2 and len(top_before) == 2:
        mid_ranks = {int(card_id_to_card(int(cid)).rank) for cid in middle_before}
        if 14 in mid_ranks and len(act.place_middle) == 2 and act.discard_card is not None:
            placed_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if 14 in placed_rs:
                other_rs = [r for r in placed_rs if r != 14]
                other_r = int(other_rs[0]) if other_rs else 0
                disc_r = int(card_id_to_card(int(act.discard_card)).rank)
                if other_r >= 10 and disc_r <= 6:
                    r2_pair_ace_keep_high_kicker_pen = -6.0
                    delta += r2_pair_ace_keep_high_kicker_pen
                    terms["r2_pair_ace_keep_high_kicker_pen"] = r2_pair_ace_keep_high_kicker_pen
                if other_r <= 6 and disc_r >= 10:
                    r2_pair_ace_keep_low_kicker_bonus = 6.0
                    delta += r2_pair_ace_keep_low_kicker_bonus
                    terms["r2_pair_ace_keep_low_kicker_bonus"] = r2_pair_ace_keep_low_kicker_bonus

    # Round2: if we improve Bottom, try to support Top with a high card when Top is seeded.
    r2_top_support_high_when_bottom_improves_bonus = 0.0
    if is_round2 and len(top_before) >= 1 and len(act.place_top) == 1 and len(act.place_bottom) >= 1:
        top_hi = _max_rank(top_before)
        if top_hi >= 12:
            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            bottom_ranks = {int(card_id_to_card(int(cid)).rank) for cid in bottom_before}
            placed_bot_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_bottom]
            bottom_improved = any(r in bottom_ranks for r in placed_bot_ranks)
            if r_top >= 12 and bottom_improved:
                r2_top_support_high_when_bottom_improves_bonus = 6.0
                delta += r2_top_support_high_when_bottom_improves_bonus
                terms["r2_top_support_high_when_bottom_improves_bonus"] = r2_top_support_high_when_bottom_improves_bonus

    return float(base_score + delta), terms


def solve_round2(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    deal: Sequence[int],
    top_k: int = 10,
) -> List[Round2Candidate]:
    limits = {"top": 3, "middle": 5, "bottom": 5}
    placed_total = int(len(top) + len(middle) + len(bottom))
    opp_lambda = float(_stage_lambda(placed_total))
    marginals = _compute_marginals_for_deal(top=top, middle=middle, bottom=bottom, deal=deal, limits=limits)

    scored: List[Round2Candidate] = []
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
        score, terms = _round2_adjustments(
            top_before=top,
            middle_before=middle,
            bottom_before=bottom,
            discard_before=discard,
            deal=deal,
            act=act,
            base_score=base,
        )
        scored.append(
            Round2Candidate(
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

