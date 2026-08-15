from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card, remaining_deck_ids
from backend.poker.outs import best_pair_outs, best_straight_outs_5row, used_set
from backend.poker.synergy import (
    _compute_marginals_for_deal,
    _score_deal_action,
    _stage_lambda,
    enumerate_deal_actions,
)


@dataclass(frozen=True, slots=True)
class Round3Candidate:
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


def deal_round3(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    seed: int,
) -> List[int]:
    """
    Deal 3 cards for Round 3 from the remaining deck given the current board state.
    (Round 3 is another 3-card deal where we place 2 and discard 1.)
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


def _round3_adjustments(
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
    Round 3-specific tweak hook.

    Round 3 is late enough that:
    - foul avoidance matters a lot
    - completing obvious made hands (4-flush/4-straight) is very high priority
    - remaining deck is smaller, so "outs awareness" starts to matter more
    """
    terms: Dict[str, float] = {"base": float(base_score)}
    delta = 0.0

    placed_total_before = int(len(top_before) + len(middle_before) + len(bottom_before))
    # Round3 stage (after Round2 has placed 2): 9 cards placed.
    is_round3 = placed_total_before == 9

    new_top = list(top_before) + list(act.place_top)
    new_mid = list(middle_before) + list(act.place_middle)
    new_bot = list(bottom_before) + list(act.place_bottom)

    def _best_mult(ids: Sequence[int]) -> int:
        rc = _rank_counts(ids)
        return max(rc.values()) if rc else 0

    # ---------------------------------------------------------------------
    # Basic outs-aware Middle development (soft, tie-breaker)
    # ---------------------------------------------------------------------
    r3_middle_straight_outs_bonus = 0.0
    r3_middle_pair_outs_bonus = 0.0
    if is_round3 and len(new_mid) >= 2 and (5 - len(new_mid)) >= 1:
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
            r3_middle_straight_outs_bonus = 0.22 * float(so.best_outs)
            r3_middle_pair_outs_bonus = 0.40 * float(po)
            delta += r3_middle_straight_outs_bonus + r3_middle_pair_outs_bonus
            terms["r3_middle_straight_outs_bonus"] = r3_middle_straight_outs_bonus
            terms["r3_middle_pair_outs_bonus"] = r3_middle_pair_outs_bonus

    # ---------------------------------------------------------------------
    # Don't discard A late unless absolutely necessary
    # ---------------------------------------------------------------------
    # Note: we sometimes *want* to discard an Ace in Round3 when it would extend a Middle flush
    # that risks overtaking a just-completed Bottom flush (foul risk). We compute that exception
    # later (after flush-completion detection), then apply the discard penalty if still needed.
    would_discard_ace = bool(
        is_round3
        and act.discard_card is not None
        and len(top_before) < 3
        and int(card_id_to_card(int(act.discard_card)).rank) == 14
    )
    allow_discard_ace_due_to_flush_conflict = False
    r3_discard_ace_pen = 0.0

    # ---------------------------------------------------------------------
    # Bottom flush/straight completions are extremely high EV late
    # ---------------------------------------------------------------------
    r3_bottom_complete_4flush_now_bonus = 0.0
    r3_miss_bottom_complete_4flush_pen = 0.0
    if is_round3 and len(bottom_before) == 4:
        suits = [int(card_id_to_card(int(cid)).suit) for cid in bottom_before]
        suit4 = suits[0] if len(set(suits)) == 1 else None
        if suit4 is not None:
            suited_in_deal = [int(cid) for cid in deal if int(card_id_to_card(int(cid)).suit) == int(suit4)]
            if suited_in_deal:
                did_complete = len(new_bot) == 5 and _is_5card_flush(new_bot)
                if did_complete:
                    r3_bottom_complete_4flush_now_bonus = 350.0
                    delta += r3_bottom_complete_4flush_now_bonus
                    terms["r3_bottom_complete_4flush_now_bonus"] = r3_bottom_complete_4flush_now_bonus
                else:
                    r3_miss_bottom_complete_4flush_pen = -200.0
                    delta += r3_miss_bottom_complete_4flush_pen
                    terms["r3_miss_bottom_complete_4flush_pen"] = r3_miss_bottom_complete_4flush_pen

                # If we're completing a Bottom flush (suit4), avoid extending a *different-suit* Middle flush draw
                # with a very high card (especially Ace). Middle flush completing above Bottom flush is a foul risk.
                if did_complete and len(middle_before) >= 3:
                    mid_suits = [int(card_id_to_card(int(cid)).suit) for cid in middle_before]
                    mid_suit3 = None
                    for s in set(mid_suits):
                        if sum(1 for x in mid_suits if x == s) >= 3:
                            mid_suit3 = int(s)
                            break
                    if mid_suit3 is not None and int(mid_suit3) != int(suit4):
                        placed_mid_suits = [int(card_id_to_card(int(cid)).suit) for cid in act.place_middle]
                        placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                        # Penalize adding cards to that Middle flush suit at all (conflict risk),
                        # and penalize Q/K/A even more.
                        did_complete_mid = len(new_mid) == 5 and _is_5card_flush(new_mid)
                        if any((s == mid_suit3) for s in placed_mid_suits) and (not did_complete_mid):
                            pen = -85.0
                            if any((s == mid_suit3 and r >= 12) for s, r in zip(placed_mid_suits, placed_mid_ranks)):
                                pen += -60.0
                            delta += pen
                            terms["r3_avoid_extending_middle_flush_when_bottom_flush_completed_pen"] = pen

                        # If we discarded an Ace of that Middle suit, we *don't* want to penalize that discard.
                        if act.discard_card is not None:
                            dr = int(card_id_to_card(int(act.discard_card)).rank)
                            ds = int(card_id_to_card(int(act.discard_card)).suit)
                            if dr == 14 and ds == mid_suit3:
                                allow_discard_ace_due_to_flush_conflict = True
                                # (optional small positive nudge)
                                bonus = 8.0
                                delta += bonus
                                terms["r3_discard_ace_to_avoid_middle_flush_conflict_bonus"] = bonus

                # If Bottom completed a flush and Middle has a 4-flush of a different suit,
                # prefer completing Middle flush too (Bottom stays stronger).
                r3_middle_complete_flush_when_bottom_flush_bonus = 0.0
                r3_miss_middle_flush_when_bottom_flush_pen = 0.0
                if did_complete and len(middle_before) == 4:
                    mid_suits = [int(card_id_to_card(int(cid)).suit) for cid in middle_before]
                    mid_suit4 = mid_suits[0] if len(set(mid_suits)) == 1 else None
                    if mid_suit4 is not None and int(mid_suit4) != int(suit4):
                        suited_mid_in_deal = [
                            int(cid)
                            for cid in deal
                            if int(card_id_to_card(int(cid)).suit) == int(mid_suit4)
                        ]
                        if suited_mid_in_deal:
                            did_complete_mid = len(new_mid) == 5 and _is_5card_flush(new_mid)
                            if did_complete_mid:
                                r3_middle_complete_flush_when_bottom_flush_bonus = 120.0
                                delta += r3_middle_complete_flush_when_bottom_flush_bonus
                                terms["r3_middle_complete_flush_when_bottom_flush_bonus"] = (
                                    r3_middle_complete_flush_when_bottom_flush_bonus
                                )
                            else:
                                r3_miss_middle_flush_when_bottom_flush_pen = -60.0
                                delta += r3_miss_middle_flush_when_bottom_flush_pen
                                terms["r3_miss_middle_flush_when_bottom_flush_pen"] = (
                                    r3_miss_middle_flush_when_bottom_flush_pen
                                )

            # If Middle also has a 4-flush of a different suit and the deal can complete both,
            # strongly prefer completing BOTH flushes (one to Middle, one to Bottom).
            if len(middle_before) == 4:
                mid_suits = [int(card_id_to_card(int(cid)).suit) for cid in middle_before]
                mid_suit4 = mid_suits[0] if len(set(mid_suits)) == 1 else None
                if mid_suit4 is not None and int(mid_suit4) != int(suit4):
                    suited_mid_in_deal = [
                        int(cid)
                        for cid in deal
                        if int(card_id_to_card(int(cid)).suit) == int(mid_suit4)
                    ]
                    if suited_in_deal and suited_mid_in_deal:
                        did_complete_mid = len(new_mid) == 5 and _is_5card_flush(new_mid)
                        did_complete_bot = len(new_bot) == 5 and _is_5card_flush(new_bot)
                        if did_complete_mid and did_complete_bot:
                            bonus = 140.0
                            delta += bonus
                            terms["r3_complete_both_flushes_bonus"] = bonus
                        if (not did_complete_mid) and did_complete_bot:
                            pen = -80.0
                            delta += pen
                            terms["r3_miss_middle_flush_when_both_possible_pen"] = pen

            # If Bottom has a 4-flush but no suited card in the deal, avoid dumping a low off-suit to Bottom.
            if len(suited_in_deal) == 0:
                if len(act.place_bottom) == 1:
                    r_bot = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
                    s_bot = int(card_id_to_card(int(list(act.place_bottom)[0])).suit)
                    if r_bot <= 7 and s_bot != int(suit4):
                        delta += -6.0
                        terms["r3_offsuit_low_to_bottom_when_flush_missed_pen"] = -6.0
                    # Any off-suit card completing bottom burns the flush draw — stronger penalty.
                    elif s_bot != int(suit4):
                        delta += -20.0
                        terms["r3_offsuit_to_bottom_kills_4flush_pen"] = -20.0
                elif len(act.place_bottom) == 0 and len(bottom_before) == 4:
                    # Deliberately skipping bottom keeps the 4-flush alive for round 4.
                    bonus = 30.0
                    delta += bonus
                    terms["r3_skip_bottom_to_keep_4flush_alive_bonus"] = bonus

    r3_bottom_complete_4straight_now_bonus = 0.0
    r3_miss_bottom_complete_4straight_pen = 0.0
    if is_round3 and len(bottom_before) == 4:
        bot_ranks4 = sorted({int(card_id_to_card(int(cid)).rank) for cid in bottom_before})
        is_clean_run4 = len(bot_ranks4) == 4 and (int(bot_ranks4[-1]) - int(bot_ranks4[0])) == 3
        completers = _straight_completion_ranks_4(bottom_before)
        if completers:
            has_completer_in_deal = any(int(card_id_to_card(int(cid)).rank) in completers for cid in deal)
            if has_completer_in_deal:
                did_complete = len(new_bot) == 5 and _is_5card_straight(new_bot)
                bonus = 250.0 if is_clean_run4 else 180.0
                if did_complete:
                    r3_bottom_complete_4straight_now_bonus = float(bonus)
                    delta += r3_bottom_complete_4straight_now_bonus
                    terms["r3_bottom_complete_4straight_now_bonus"] = r3_bottom_complete_4straight_now_bonus
                else:
                    r3_miss_bottom_complete_4straight_pen = -float(bonus)
                    delta += r3_miss_bottom_complete_4straight_pen
                    terms["r3_miss_bottom_complete_4straight_pen"] = r3_miss_bottom_complete_4straight_pen

    # Apply Ace-discard penalty *after* we’ve had a chance to whitelist the flush-conflict exception.
    if would_discard_ace and (not allow_discard_ace_due_to_flush_conflict):
        r3_discard_ace_pen = -12.0
        delta += r3_discard_ace_pen
        terms["r3_discard_ace_pen"] = r3_discard_ace_pen

    # Round3: avoid discarding other broadways when Top still has room.
    r3_discard_broadway_pen = 0.0
    if is_round3 and act.discard_card is not None and len(top_before) < 3:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if disc_r >= 12 and disc_r != 14:
            r3_discard_broadway_pen = -6.0
            delta += r3_discard_broadway_pen
            terms["r3_discard_broadway_pen"] = r3_discard_broadway_pen

    # Round3: prefer seeding Top with a broadway when Top is open and it doesn't create a pair.
    r3_seed_top_broadway_when_open_bonus = 0.0
    if is_round3 and len(top_before) < 3 and len(act.place_top) == 1:
        r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        if r_top >= 12:
            # Extra when Middle already has a pair or Bottom is drawy.
            mid_pair = _best_mult(middle_before) >= 2
            bot_draw = _is_4card_flush_draw(new_bot) or _is_4card_straight_draw(new_bot)
            r3_seed_top_broadway_when_open_bonus = 7.0 + (4.0 if (mid_pair or bot_draw) else 0.0)
            delta += r3_seed_top_broadway_when_open_bonus
            terms["r3_seed_top_broadway_when_open_bonus"] = r3_seed_top_broadway_when_open_bonus

    # Round3: allow discarding Ace if we create a Middle pair to avoid foul risk.
    if is_round3 and act.discard_card is not None:
        disc_r = int(card_id_to_card(int(act.discard_card)).rank)
        if disc_r == 14 and _best_mult(new_mid) >= 2:
            bonus = 12.0
            delta += bonus
            terms["r3_discard_ace_when_making_mid_pair_bonus"] = bonus

    # ---------------------------------------------------------------------
    # Middle is backbone: reward making a pair/trips in Middle
    # ---------------------------------------------------------------------
    r3_middle_make_pair_bonus = 0.0
    r3_middle_make_trips_bonus = 0.0
    if is_round3 and len(act.place_middle) >= 1:
        best_before = _best_mult(middle_before)
        best_after = _best_mult(new_mid)
        if best_after > best_before:
            if best_after == 2:
                # Guard: don't reward a Middle pair that outranks a near-full Bottom.
                new_mid_pr = max((r for r, c in _rank_counts(new_mid).items() if c >= 2), default=0)
                rc_bot_g = _rank_counts(new_bot)
                bot_pr_g = max((r for r, c in rc_bot_g.items() if c >= 2), default=0)
                bot_slots_g = 5 - len(new_bot)
                pair_safe = (bot_pr_g >= new_mid_pr) or (bot_slots_g >= 2)
                if pair_safe:
                    r3_middle_make_pair_bonus = 12.0
                    delta += r3_middle_make_pair_bonus
                    terms["r3_middle_make_pair_bonus"] = r3_middle_make_pair_bonus
                else:
                    terms["r3_middle_make_pair_bonus"] = 0.0
            elif best_after >= 3:
                # Guard: trips in Middle requires Bottom to realistically reach FH.
                # "Realistic" means Bottom already has TWO PAIR (one more card → FH),
                # OR has trips of its own, OR still has 3+ open slots.
                # A single pair with ≤ 2 slots is NOT realistic (needs J+specific pair).
                rc_bot_g = _rank_counts(new_bot)
                bot_mult_g = max(rc_bot_g.values()) if rc_bot_g else 0
                bot_slots_g = 5 - len(new_bot)
                bot_two_pair_g = sum(1 for c in rc_bot_g.values() if c >= 2) >= 2
                trips_safe = (
                    bot_mult_g >= 3          # bottom has trips/quads
                    or bot_two_pair_g        # bottom has two pair → one draw = FH
                    or bot_slots_g >= 3      # very early, plenty of room
                )
                if trips_safe:
                    r3_middle_make_trips_bonus = 18.0
                    delta += r3_middle_make_trips_bonus
                    terms["r3_middle_make_trips_bonus"] = r3_middle_make_trips_bonus
                else:
                    # Penalise: trips in Middle while Bottom can't reach FH = near-certain foul.
                    pen = -40.0
                    delta += pen
                    terms["r3_middle_make_trips_bonus"] = pen

    # Round3: if Top is already strong high-card and Middle would become a weak high-card 5,
    # avoid closing Middle (foul risk). Prefer keeping Middle open or pairing it.
    r3_close_middle_to_highcard_under_top_pen = 0.0
    r3_put_low_to_top_keep_mid_open_bonus = 0.0
    if is_round3 and len(middle_before) == 3 and len(new_mid) == 5:
        mid_mult_after = _best_mult(new_mid)
        made_ok = _is_5card_flush(new_mid) or _is_5card_straight(new_mid) or (mid_mult_after >= 2)
        if not made_ok:
            top_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in top_before})
            if len(top_ranks) >= 2:
                top_hi = int(top_ranks[-1])
                top_hi2 = int(top_ranks[-2])
                mid_hi = _max_rank(new_mid)
                strong_top = top_hi >= 12 and top_hi2 >= 10
                if strong_top and mid_hi <= top_hi:
                    r3_close_middle_to_highcard_under_top_pen = -22.0
                    delta += r3_close_middle_to_highcard_under_top_pen
                    terms["r3_close_middle_to_highcard_under_top_pen"] = r3_close_middle_to_highcard_under_top_pen

    if is_round3 and len(top_before) == 2 and len(new_mid) == 4 and len(act.place_top) == 1:
        top_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in top_before})
        if len(top_ranks) >= 2:
            top_hi = int(top_ranks[-1])
            top_hi2 = int(top_ranks[-2])
            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            strong_top = top_hi >= 12 and top_hi2 >= 10
            if strong_top and r_top <= 5:
                r3_put_low_to_top_keep_mid_open_bonus = 8.0
                delta += r3_put_low_to_top_keep_mid_open_bonus
                terms["r3_put_low_to_top_keep_mid_open_bonus"] = r3_put_low_to_top_keep_mid_open_bonus

    # Round3: if Top already has a high pair (QQ+) and Middle has a higher pair (KK+),
    # keep Top open for a possible trips upgrade by putting low cards into Middle instead.
    r3_keep_top_open_when_top_pair_mid_pair_bonus = 0.0
    r3_close_top_with_low_when_pairs_pen = 0.0
    if is_round3 and len(top_before) == 2 and len(middle_before) == 2 and len(bottom_before) == 5:
        top_pair = _best_mult(top_before) >= 2
        mid_pair = _best_mult(middle_before) >= 2
        top_hi = _max_rank(top_before)
        mid_hi = _max_rank(middle_before)
        if top_pair and mid_pair and top_hi >= 12 and mid_hi >= 13 and mid_hi > top_hi:
            placed_top = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
            placed_mid = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            if len(act.place_top) == 0 and any(r <= 5 for r in placed_mid):
                r3_keep_top_open_when_top_pair_mid_pair_bonus = 24.0
                delta += r3_keep_top_open_when_top_pair_mid_pair_bonus
                terms["r3_keep_top_open_when_top_pair_mid_pair_bonus"] = (
                    r3_keep_top_open_when_top_pair_mid_pair_bonus
                )
            if any(r <= 5 for r in placed_top):
                r3_close_top_with_low_when_pairs_pen = -18.0
                delta += r3_close_top_with_low_when_pairs_pen
                terms["r3_close_top_with_low_when_pairs_pen"] = r3_close_top_with_low_when_pairs_pen

    # Round3: if Top is two broadways, prefer adding the highest remaining broadway to Top
    # instead of stuffing it into Middle.
    r3_top_add_broadway_over_middle_bonus = 0.0
    r3_put_broadway_to_middle_when_top_strong_pen = 0.0
    if is_round3 and len(top_before) == 2:
        top_ranks = sorted({int(card_id_to_card(int(cid)).rank) for cid in top_before})
        strong_top = len(top_ranks) == 2 and top_ranks[0] >= 10 and top_ranks[1] >= 12
        if strong_top:
            if len(act.place_top) == 1:
                r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                if r_top >= 12:
                    r3_top_add_broadway_over_middle_bonus = 8.0
                    delta += r3_top_add_broadway_over_middle_bonus
                    terms["r3_top_add_broadway_over_middle_bonus"] = r3_top_add_broadway_over_middle_bonus
            if len(act.place_middle) >= 1:
                placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                if any(r >= 12 for r in placed_mid_ranks):
                    r3_put_broadway_to_middle_when_top_strong_pen = -8.0
                    delta += r3_put_broadway_to_middle_when_top_strong_pen
                    terms["r3_put_broadway_to_middle_when_top_strong_pen"] = (
                        r3_put_broadway_to_middle_when_top_strong_pen
                    )

            # Extra: if Middle already has a pair and Bottom is a 4-flush, prefer broadway to Top.
            mid_has_pair = _best_mult(middle_before) >= 2
            bottom_suits = [int(card_id_to_card(int(cid)).suit) for cid in bottom_before]
            bottom_has_4flush = len(bottom_before) == 4 and len(set(bottom_suits)) == 1
            if mid_has_pair and bottom_has_4flush:
                if len(act.place_top) == 1 and int(card_id_to_card(int(list(act.place_top)[0])).rank) >= 12:
                    delta += 14.0
                    terms["r3_top_broadway_when_mid_pair_bonus"] = 14.0
                if len(act.place_middle) >= 1:
                    placed_mid_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                    if any(r >= 12 for r in placed_mid_ranks):
                        delta += -12.0
                        terms["r3_mid_broadway_when_mid_pair_pen"] = -12.0

    # Round3: when Bottom flush completes, prefer the higher non-bottom card for Middle.
    r3_middle_choose_higher_when_bottom_flush_bonus = 0.0
    r3_discard_higher_when_bottom_flush_pen = 0.0
    if is_round3 and len(bottom_before) == 4 and len(new_bot) == 5 and _is_5card_flush(new_bot):
        if len(act.place_middle) == 1 and act.discard_card is not None:
            r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            r_disc = int(card_id_to_card(int(act.discard_card)).rank)
            # Only when Middle does not improve structure by this placement.
            if _best_mult(new_mid) == _best_mult(middle_before) and not _is_5card_straight(new_mid):
                if r_mid > r_disc:
                    r3_middle_choose_higher_when_bottom_flush_bonus = 4.0
                    delta += r3_middle_choose_higher_when_bottom_flush_bonus
                    terms["r3_middle_choose_higher_when_bottom_flush_bonus"] = (
                        r3_middle_choose_higher_when_bottom_flush_bonus
                    )
                elif r_mid < r_disc:
                    r3_discard_higher_when_bottom_flush_pen = -4.0
                    delta += r3_discard_higher_when_bottom_flush_pen
                    terms["r3_discard_higher_when_bottom_flush_pen"] = (
                        r3_discard_higher_when_bottom_flush_pen
                    )

    # ---------------------------------------------------------------------
    # Round3: when Middle already has a pair (3 cards), completing TWO-PAIR in Middle is huge.
    # This is a common "lock structure" play: Bottom is already strong, and we avoid fouling by
    # making Middle unambiguously stronger than Top.
    # ---------------------------------------------------------------------
    r3_middle_make_two_pair_bonus = 0.0
    if is_round3 and len(middle_before) == 3 and len(new_mid) == 5 and len(act.place_middle) == 2:
        rc_before = _rank_counts(middle_before)
        before_pairs = sum(1 for _r, c in rc_before.items() if c >= 2)
        rc_after = _rank_counts(new_mid)
        after_pairs = sum(1 for _r, c in rc_after.items() if c >= 2)
        # specifically: 1 pair -> 2+ pairs (i.e., two-pair / full house / quads).
        if before_pairs == 1 and after_pairs >= 2:
            # ORDERING GUARD: Bottom (full or near-full) must be able to beat the resulting
            # Middle two-pair.  If Bottom's best two-pair rank is lower than Middle's,
            # making Middle two-pair here directly causes a foul.
            rc_bot_tp = _rank_counts(bottom_before)
            bot_tp_ranks = sorted([r for r, c in rc_bot_tp.items() if c >= 2], reverse=True)
            mid_tp_ranks = sorted([r for r, c in _rank_counts(new_mid).items() if c >= 2], reverse=True)
            bot_mult_tp = max(rc_bot_tp.values()) if rc_bot_tp else 0
            bot_slots_tp = 5 - len(bottom_before)
            # Bottom must have two pair (and beat middle's two pair) OR have enough room to develop.
            ordering_safe_tp = False
            if bot_slots_tp >= 2:
                ordering_safe_tp = True  # Still early enough to adjust
            elif bot_tp_ranks and mid_tp_ranks:
                ordering_safe_tp = tuple(bot_tp_ranks) > tuple(mid_tp_ranks)
            elif bot_mult_tp >= 3:
                ordering_safe_tp = True  # Trips/quads in bottom always safe
            if ordering_safe_tp:
                # If the two cards we placed into Middle were themselves a pair, it's even cleaner.
                placed_ranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
                placed_is_pair = len(placed_ranks) == 2 and placed_ranks[0] == placed_ranks[1]
                r3_middle_make_two_pair_bonus = 80.0 if placed_is_pair else 45.0
                delta += float(r3_middle_make_two_pair_bonus)
                terms["r3_middle_make_two_pair_bonus"] = float(r3_middle_make_two_pair_bonus)
            else:
                # Middle two-pair outranks Bottom — this is a foul.
                r3_middle_make_two_pair_bonus = -80.0
                delta += r3_middle_make_two_pair_bonus
                terms["r3_middle_make_two_pair_bonus"] = r3_middle_make_two_pair_bonus

        # Extra: if Bottom is already a made straight, lock Middle two-pair aggressively.
        if len(bottom_before) == 5 and _is_5card_straight(bottom_before) and after_pairs >= 2:
            bonus = 160.0
            delta += bonus
            terms["r3_middle_two_pair_when_bottom_straight_bonus"] = bonus

    # Round3: also reward completing two-pair in Middle when Middle already has 4 cards
    # (one pair + two singletons) and we can add a 5th card to make the second pair.
    r3_middle_make_two_pair_fill5_bonus = 0.0
    if is_round3 and len(middle_before) == 4 and len(new_mid) == 5 and len(act.place_middle) == 1:
        rc_before = _rank_counts(middle_before)
        before_pairs = sum(1 for _r, c in rc_before.items() if c >= 2)
        rc_after = _rank_counts(new_mid)
        after_pairs = sum(1 for _r, c in rc_after.items() if c >= 2)
        if before_pairs == 1 and after_pairs >= 2:
            r3_middle_make_two_pair_fill5_bonus = 60.0
            delta += r3_middle_make_two_pair_fill5_bonus
            terms["r3_middle_make_two_pair_fill5_bonus"] = r3_middle_make_two_pair_fill5_bonus

    # ---------------------------------------------------------------------
    # Round3: preserve Bottom full-house / improvement equity when Bottom is 4 cards with TWO-PAIR.
    # If we "close" Bottom to 5 cards with a random kicker, we permanently give up FH/quads.
    # ---------------------------------------------------------------------
    r3_bottom_close_two_pair_with_kicker_pen = 0.0
    if is_round3 and len(bottom_before) == 4 and len(new_bot) == 5 and len(act.place_bottom) == 1:
        rc_before = _rank_counts(bottom_before)
        pair_ranks = [r for r, c in rc_before.items() if c == 2]
        is_two_pair4 = len(pair_ranks) == 2 and sum(rc_before.values()) == 4
        if is_two_pair4:
            placed_rank = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
            # If the placed card doesn't match an existing pair rank, it cannot be FH/quads.
            if placed_rank not in set(int(r) for r in pair_ranks):
                r3_bottom_close_two_pair_with_kicker_pen = -110.0
                delta += r3_bottom_close_two_pair_with_kicker_pen
                terms["r3_bottom_close_two_pair_with_kicker_pen"] = r3_bottom_close_two_pair_with_kicker_pen

    # Round3: avoid closing Bottom (3->5) with two cards when it only has a pair
    # and the close doesn't make trips/straight/flush. Keep Bottom open for FH/trips.
    r3_bottom_close_pair_with_two_cards_pen = 0.0
    r3_seed_top_high_when_bottom_open_bonus = 0.0
    if is_round3 and len(bottom_before) == 3:
        rc_before = _rank_counts(bottom_before)
        one_pair_before = (max(rc_before.values()) if rc_before else 0) == 2
        if one_pair_before and len(act.place_bottom) == 2 and len(new_bot) == 5:
            rc_after = _rank_counts(new_bot)
            made_ok = _is_5card_flush(new_bot) or _is_5card_straight(new_bot) or (max(rc_after.values()) if rc_after else 0) >= 3
            if not made_ok:
                r3_bottom_close_pair_with_two_cards_pen = -60.0
                delta += r3_bottom_close_pair_with_two_cards_pen
                terms["r3_bottom_close_pair_with_two_cards_pen"] = r3_bottom_close_pair_with_two_cards_pen

        # If we keep Bottom open and Top/Middle are strong, seed Top with a high card.
        if len(act.place_bottom) == 1 and len(act.place_top) == 1:
            top_hi = _max_rank(top_before)
            mid_has_pair = _best_mult(middle_before) >= 2
            r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
            if top_hi >= 12 and mid_has_pair and r_top >= 12:
                r3_seed_top_high_when_bottom_open_bonus = 12.0
                delta += r3_seed_top_high_when_bottom_open_bonus
                terms["r3_seed_top_high_when_bottom_open_bonus"] = r3_seed_top_high_when_bottom_open_bonus

    # ---------------------------------------------------------------------
    # Round3: if Middle is already very strong (two-pair+) and Bottom is strong, making a Top pair
    # (or keeping Top as a pair) is a clean way to avoid fouling and lock points.
    # ---------------------------------------------------------------------
    r3_top_make_pair_when_mid_strong_bonus = 0.0
    if is_round3 and len(top_before) <= 1 and len(act.place_top) == 2:
        pranks = [int(card_id_to_card(int(cid)).rank) for cid in act.place_top]
        if len(pranks) == 2 and pranks[0] == pranks[1]:
            # Middle strength: count pairs in full Middle.
            mid_strong = False
            if len(middle_before) == 5:
                rc_mid = _rank_counts(middle_before)
                mid_pairs = sum(1 for _r, c in rc_mid.items() if c >= 2)
                mid_strong = mid_pairs >= 2 or (max(rc_mid.values()) if rc_mid else 0) >= 3
            # Bottom strength: two-pair in 4 cards, or already 5-card made hand.
            bot_strong = False
            if len(bottom_before) == 5:
                bot_strong = True
            elif len(bottom_before) == 4:
                rc_bot = _rank_counts(bottom_before)
                bot_pairs = sum(1 for _r, c in rc_bot.items() if c >= 2)
                bot_strong = bot_pairs >= 2
            if mid_strong and bot_strong:
                r3_top_make_pair_when_mid_strong_bonus = 140.0
                delta += r3_top_make_pair_when_mid_strong_bonus
                terms["r3_top_make_pair_when_mid_strong_bonus"] = r3_top_make_pair_when_mid_strong_bonus

    # Round3: when choosing a single Top card, prefer the higher kicker over the discarded card.
    r3_top_choose_higher_kicker_bonus = 0.0
    r3_top_choose_lower_kicker_pen = 0.0
    if is_round3 and len(act.place_top) == 1 and act.discard_card is not None:
        r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        r_disc = int(card_id_to_card(int(act.discard_card)).rank)
        if r_top > r_disc:
            r3_top_choose_higher_kicker_bonus = 2.0
            delta += r3_top_choose_higher_kicker_bonus
            terms["r3_top_choose_higher_kicker_bonus"] = r3_top_choose_higher_kicker_bonus
        elif r_top < r_disc:
            r3_top_choose_lower_kicker_pen = -2.0
            delta += r3_top_choose_lower_kicker_pen
            terms["r3_top_choose_lower_kicker_pen"] = r3_top_choose_lower_kicker_pen

    # Round3: when Middle is two-pair and Bottom already has a pair+, prefer pairing Top with QQ+/KK+/AA.
    r3_top_pair_when_mid_two_pair_bonus = 0.0
    r3_miss_top_pair_when_mid_two_pair_pen = 0.0
    if is_round3 and len(top_before) == 2:
        rc_mid_after = _rank_counts(new_mid)
        mid_pairs_after = sum(1 for _r, c in rc_mid_after.items() if c >= 2)
        bot_mult_before = _best_mult(bottom_before)
        if mid_pairs_after >= 2 and bot_mult_before >= 2:
            top_pair_after = _best_mult(new_top) >= 2
            top_pair_rank = 0
            if top_pair_after:
                rc_top = _rank_counts(new_top)
                top_pair_rank = max((r for r, c in rc_top.items() if c >= 2), default=0)
            if top_pair_after and int(top_pair_rank) >= 12:
                r3_top_pair_when_mid_two_pair_bonus = 120.0
                delta += r3_top_pair_when_mid_two_pair_bonus
                terms["r3_top_pair_when_mid_two_pair_bonus"] = r3_top_pair_when_mid_two_pair_bonus
            else:
                # If a Top pair was available but we didn't take it, penalize.
                top_ranks = {int(card_id_to_card(int(cid)).rank) for cid in top_before}
                deal_ranks = {int(card_id_to_card(int(cid)).rank) for cid in deal}
                if any(r in deal_ranks for r in top_ranks):
                    r3_miss_top_pair_when_mid_two_pair_pen = -35.0
                    delta += r3_miss_top_pair_when_mid_two_pair_pen
                    terms["r3_miss_top_pair_when_mid_two_pair_pen"] = r3_miss_top_pair_when_mid_two_pair_pen

    # ---------------------------------------------------------------------
    # Round3: keep the final Top slot open for a Fantasy Land pair when Top is seeded with K/Q/A.
    # (We DON'T hard-force FL, but we avoid closing Top with junk that blocks the shot.)
    # ---------------------------------------------------------------------
    r3_top_close_slot_blocks_fl_pen = 0.0
    r3_keep_top_slot_open_for_fl_bonus = 0.0
    if is_round3 and len(top_before) == 2:
        top_hi = _max_rank(top_before)
        top_pair_before = _best_mult(top_before) >= 2
        if (not top_pair_before) and top_hi >= 12:
            # If Top can no longer pair (no live cards of those ranks), stop protecting the slot.
            top_ranks = {int(card_id_to_card(int(cid)).rank) for cid in top_before}
            used = used_set(
                top=top_before,
                middle=middle_before,
                bottom=bottom_before,
                discard=discard_before,
                deal=deal,
            )
            remaining = remaining_deck_ids(used)
            live_top_pairs = any(int(card_id_to_card(int(cid)).rank) in top_ranks for cid in remaining)
            top_pair_impossible = not live_top_pairs

            closes_top = len(new_top) == 3 and len(act.place_top) == 1
            if closes_top:
                top_pair_after = _best_mult(new_top) >= 2
                top_pair_rank = 0
                if top_pair_after:
                    rc = _rank_counts(new_top)
                    top_pair_rank = max((r for r, c in rc.items() if c >= 2), default=0)
                # If we close Top but do NOT make a QQ+/KK+/AA pair, penalize
                # unless the Top pair is no longer possible.
                if (not top_pair_impossible) and (not (top_pair_after and int(top_pair_rank) >= 12)):
                    rc_mid = _rank_counts(middle_before)
                    mid_pair_rank = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
                    bot_rc = _rank_counts(bottom_before)
                    bot_mult = max(bot_rc.values()) if bot_rc else 0
                    bot_strong = bot_mult >= 3

                    # Exception: closing Top is specifically keeping a 4-card bottom flush
                    # alive for round 4 (deal had no suited card for the flush, so the only
                    # way to preserve the draw is to NOT place to bottom this round).
                    close_top_keeps_bot_4flush = False
                    if _is_4card_flush_draw(bottom_before) and len(act.place_bottom) == 0:
                        bot_flush_suit = int(card_id_to_card(int(bottom_before[0])).suit)
                        suited_for_bot_in_deal = [
                            cid for cid in deal
                            if int(card_id_to_card(int(cid)).suit) == bot_flush_suit
                        ]
                        if len(suited_for_bot_in_deal) == 0:
                            close_top_keeps_bot_4flush = True

                    if close_top_keeps_bot_4flush:
                        # Keeping the bottom flush draw alive is worth more than FL-slot
                        # protection: waive the penalty and reward the draw preservation.
                        bonus = 50.0
                        delta += bonus
                        terms["r3_close_top_to_keep_bottom_4flush_alive_bonus"] = bonus
                    # If Middle is only a low pair and Bottom is strong, don't punish closing Top.
                    elif not (bot_strong and mid_pair_rank and mid_pair_rank <= 4):
                        r3_top_close_slot_blocks_fl_pen = -35.0
                        delta += r3_top_close_slot_blocks_fl_pen
                        terms["r3_top_close_slot_blocks_fl_pen"] = r3_top_close_slot_blocks_fl_pen
                # If Top can't pair anymore, prefer locking in the highest available card.
                if top_pair_impossible:
                    r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                    if r_top >= 11:
                        bonus = 10.0
                        delta += bonus
                        terms["r3_close_top_when_no_pair_outs_bonus"] = bonus
            else:
                # Small preference for leaving Top open (push value into Middle instead).
                if len(act.place_top) == 0 and (not top_pair_impossible):
                    r3_keep_top_slot_open_for_fl_bonus = 3.0
                    delta += r3_keep_top_slot_open_for_fl_bonus
                    terms["r3_keep_top_slot_open_for_fl_bonus"] = r3_keep_top_slot_open_for_fl_bonus

    # Round3: if Middle is only a low pair and Bottom is already strong (trips+),
    # prefer locking a high Top (A/K/Q/J) and feeding the other card to Middle.
    r3_close_top_high_when_mid_low_pair_bonus = 0.0
    r3_keep_top_open_with_mid_low_pair_pen = 0.0
    if is_round3 and len(top_before) == 2 and len(act.place_top) == 1 and len(act.place_middle) == 1:
        rc_mid = _rank_counts(middle_before)
        mid_pair_rank = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
        bot_rc = _rank_counts(bottom_before)
        bot_mult = max(bot_rc.values()) if bot_rc else 0
        bot_strong = bot_mult >= 3 or (len(bottom_before) == 5 and (_is_5card_flush(bottom_before) or _is_5card_straight(bottom_before)))
        r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        if bot_strong and mid_pair_rank and mid_pair_rank <= 4 and r_top >= 11:
            r3_close_top_high_when_mid_low_pair_bonus = 60.0
            delta += r3_close_top_high_when_mid_low_pair_bonus
            terms["r3_close_top_high_when_mid_low_pair_bonus"] = r3_close_top_high_when_mid_low_pair_bonus
            if r_top == 14:
                bonus = 8.0
                delta += bonus
                terms["r3_close_top_ace_when_mid_low_pair_bonus"] = bonus
    if is_round3 and len(top_before) == 2 and len(act.place_top) == 0:
        rc_mid = _rank_counts(middle_before)
        mid_pair_rank = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
        bot_rc = _rank_counts(bottom_before)
        bot_mult = max(bot_rc.values()) if bot_rc else 0
        bot_strong = bot_mult >= 3
        if bot_strong and mid_pair_rank and mid_pair_rank <= 4:
            r3_keep_top_open_with_mid_low_pair_pen = -12.0
            delta += r3_keep_top_open_with_mid_low_pair_pen
            terms["r3_keep_top_open_with_mid_low_pair_pen"] = r3_keep_top_open_with_mid_low_pair_pen

    # Extra: discourage placing Ace into Middle when we want to lock Top high.
    r3_put_ace_to_middle_when_mid_low_pair_pen = 0.0
    if is_round3 and len(top_before) == 2 and len(act.place_middle) == 1 and len(act.place_top) == 0:
        rc_mid = _rank_counts(middle_before)
        mid_pair_rank = max((int(r) for r, c in rc_mid.items() if c >= 2), default=0)
        bot_rc = _rank_counts(bottom_before)
        bot_mult = max(bot_rc.values()) if bot_rc else 0
        if bot_mult >= 3 and mid_pair_rank and mid_pair_rank <= 4:
            r_mid = int(card_id_to_card(int(list(act.place_middle)[0])).rank)
            if r_mid == 14:
                r3_put_ace_to_middle_when_mid_low_pair_pen = -18.0
                delta += r3_put_ace_to_middle_when_mid_low_pair_pen
                terms["r3_put_ace_to_middle_when_mid_low_pair_pen"] = r3_put_ace_to_middle_when_mid_low_pair_pen

    # Round3: if Top already has A+K/Q and Bottom is only a pair, avoid pairing A on Top
    # unless Middle is already strong. Prefer AKQ Top + Ace to Bottom to keep structure safe.
    r3_avoid_top_ace_pair_when_mid_weak_pen = 0.0
    r3_prefer_akq_top_with_ace_bottom_bonus = 0.0
    if is_round3 and len(top_before) == 2:
        top_ranks = [int(card_id_to_card(int(cid)).rank) for cid in top_before]
        top_has_ace = 14 in top_ranks
        mid_mult = _best_mult(middle_before)
        bot_mult = _best_mult(bottom_before)
        if top_has_ace and len(bottom_before) == 3 and bot_mult == 2:
            if len(act.place_top) == 1:
                r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                makes_ace_pair = r_top == 14 and top_ranks.count(14) == 1
                if makes_ace_pair and mid_mult <= 2:
                    r3_avoid_top_ace_pair_when_mid_weak_pen = -18.0
                    delta += r3_avoid_top_ace_pair_when_mid_weak_pen
                    terms["r3_avoid_top_ace_pair_when_mid_weak_pen"] = r3_avoid_top_ace_pair_when_mid_weak_pen
                if r_top >= 12 and r_top != 14 and len(act.place_bottom) == 1:
                    r_bot = int(card_id_to_card(int(list(act.place_bottom)[0])).rank)
                    if r_bot == 14:
                        r3_prefer_akq_top_with_ace_bottom_bonus = 12.0
                        delta += r3_prefer_akq_top_with_ace_bottom_bonus
                        terms["r3_prefer_akq_top_with_ace_bottom_bonus"] = r3_prefer_akq_top_with_ace_bottom_bonus

    # ---------------------------------------------------------------------
    # Round3: sometimes it is worth "taking the FL shot" by pairing QQ+/KK+/AA on Top,
    # *if* Bottom is already a monster and Middle has a clear runway to end stronger than Top.
    #
    # This targets notes like: "maybe gamble for QQ top... if we can still make trips/two-pair in middle".
    # ---------------------------------------------------------------------
    r3_top_make_fl_pair_when_bottom_monster_bonus = 0.0
    if is_round3 and len(top_before) == 1 and len(act.place_top) == 1:
        top_r0 = int(card_id_to_card(int(top_before[0])).rank)
        top_r1 = int(card_id_to_card(int(list(act.place_top)[0])).rank)
        makes_top_pair = top_r0 == top_r1
        if makes_top_pair and top_r1 >= 12:
            # Bottom must already be very strong (trips+ or made 5-card hand).
            bot_rc = _rank_counts(bottom_before)
            bot_best = max(bot_rc.values()) if bot_rc else 0
            bot_strong = (len(bottom_before) == 5) and (
                _is_5card_flush(bottom_before) or _is_5card_straight(bottom_before) or bot_best >= 3
            )
            # Middle must already have a pair and still have runway after this action.
            mid_rc = _rank_counts(middle_before)
            mid_best = max(mid_rc.values()) if mid_rc else 0
            mid_has_pair = mid_best >= 2
            mid_slots_left_after = 5 - len(new_mid)
            if bot_strong and mid_has_pair and mid_slots_left_after >= 1:
                r3_top_make_fl_pair_when_bottom_monster_bonus = 120.0
                delta += r3_top_make_fl_pair_when_bottom_monster_bonus
                terms["r3_top_make_fl_pair_when_bottom_monster_bonus"] = r3_top_make_fl_pair_when_bottom_monster_bonus

                # Small preference to also feed a non-top card into Middle (helps the "runway").
                if len(act.place_middle) == 1:
                    bonus = 8.0
                    delta += bonus
                    terms["r3_top_make_fl_pair_feed_middle_bonus"] = bonus

    # Round3: if Bottom is already trips+ (very stable) and we can pair Middle while
    # completing a QQ+/KK+/AA pair on Top, take the FL shot.
    r3_fl_shot_pair_top_and_middle_when_bottom_trips_bonus = 0.0
    if is_round3:
        bot_rc = _rank_counts(bottom_before)
        bot_mult_before = max(bot_rc.values()) if bot_rc else 0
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
                if top_pair_after and int(top_pair_rank) >= 12 and mid_paired_now and middle_slots_left >= 1:
                    r3_fl_shot_pair_top_and_middle_when_bottom_trips_bonus = 160.0
                    delta += r3_fl_shot_pair_top_and_middle_when_bottom_trips_bonus
                    terms["r3_fl_shot_pair_top_and_middle_when_bottom_trips_bonus"] = (
                        r3_fl_shot_pair_top_and_middle_when_bottom_trips_bonus
                    )

    # ---------------------------------------------------------------------
    # Round3: don't throw away an obvious Middle pair
    #
    # This targets situations like:
    # - Top has a single high card (e.g. K♦),
    # - Bottom is already made / structurally safe,
    # - and the deal contains a card that pairs Middle (e.g. T♥ pairing T♦ in Middle).
    #
    # The shared base score can be overly conservative here (fear of future foul),
    # so we add a strong late-stage override.
    # ---------------------------------------------------------------------
    if is_round3:
        mid_rc = _rank_counts(middle_before)
        mid_ranks = set(mid_rc.keys())

        # Penalty: discarding a card that would have paired an existing Middle rank.
        r3_discard_middle_pairing_card_pen = 0.0
        if act.discard_card is not None:
            dr = int(card_id_to_card(int(act.discard_card)).rank)
            if dr in mid_ranks:
                # Big because this is often the cleanest way to stabilize Middle.
                r3_discard_middle_pairing_card_pen = -220.0
                delta += r3_discard_middle_pairing_card_pen
                terms["r3_discard_middle_pairing_card_pen"] = r3_discard_middle_pairing_card_pen

        # Bonus: actually making that Middle pair now.
        r3_make_middle_pair_now_bonus = 0.0
        if len(act.place_middle) >= 1:
            placed_rs = [int(card_id_to_card(int(cid)).rank) for cid in act.place_middle]
            paired_rs = [int(r) for r in placed_rs if int(r) in mid_ranks]
            pr = int(paired_rs[0]) if paired_rs else 0
            # Only trigger if we actually increased multiplicity in Middle (i.e., created/improved a pair/trips).
            if pr and (_best_mult(new_mid) > _best_mult(middle_before)):
                # If Bottom is complete and already "made", we can safely build Middle.
                bot_made = False
                if len(bottom_before) == 5:
                    bot_rc = _rank_counts(bottom_before)
                    bot_made = _is_5card_flush(bottom_before) or _is_5card_straight(bottom_before) or (
                        max(bot_rc.values()) if bot_rc else 0
                    ) >= 2

                if bot_made:
                    # ORDERING GUARD: making a Middle pair/trips is only safe when Bottom
                    # can realistically beat the resulting Middle hand.
                    #
                    # Without this check, the bot gives +260-320 for pairing KK in Middle
                    # while Bottom has only pair-3 (full) = certain foul.
                    new_mid_mult = _best_mult(new_mid)
                    rc_bot_c = _rank_counts(bottom_before)
                    bot_mult_c = max(rc_bot_c.values()) if rc_bot_c else 0
                    bot_pr_c = max((r for r, c in rc_bot_c.items() if c >= 2), default=0)
                    mid_pr_new = max((r for r, c in _rank_counts(new_mid).items() if c >= 2), default=0)
                    bot_slots_c = 5 - len(bottom_before)  # bottom_before is full (len==5) when bot_made

                    ordering_risk = False
                    if new_mid_mult >= 3:
                        # Trips in Middle: bottom must be able to make FH or better.
                        # Full bottom with class < two-pair cannot make FH → certain foul.
                        if bot_mult_c < 2:
                            ordering_risk = True  # bottom pair-or-less can't reach FH from here
                        elif bot_mult_c == 2 and not (
                            sum(1 for c in rc_bot_c.values() if c >= 2) >= 2
                        ):
                            # bottom has exactly one pair: needs one more to become two-pair/FH
                            # but slots=0 (full). Can't improve.
                            ordering_risk = True
                    else:
                        # Pair in Middle: bottom must have at least the same pair rank or two-pair.
                        bot_two_pair = sum(1 for c in rc_bot_c.values() if c >= 2) >= 2
                        if not bot_two_pair and bot_pr_c < mid_pr_new:
                            # Bottom only has a lower pair than Middle's new pair → foul.
                            ordering_risk = True
                        elif bot_mult_c < 2:
                            # Bottom has no pair at all (shouldn't happen with bot_made, but safety).
                            ordering_risk = True

                    if ordering_risk:
                        # Flip: penalise rather than reward — this line fouls.
                        r3_make_middle_pair_now_bonus = -80.0
                        delta += r3_make_middle_pair_now_bonus
                        terms["r3_make_middle_pair_now_bonus"] = r3_make_middle_pair_now_bonus
                    else:
                        # Scale a bit with pair rank: pairing T/J/Q/K/A is more stabilizing late.
                        base_b = 260.0
                        if pr >= 10:
                            base_b += 40.0
                        if pr >= 12:
                            base_b += 20.0
                        r3_make_middle_pair_now_bonus = float(base_b)
                        delta += r3_make_middle_pair_now_bonus
                        terms["r3_make_middle_pair_now_bonus"] = r3_make_middle_pair_now_bonus

                    # Tie-break: if we're taking the Middle-pair line, don't discard the higher of the
                    # two "other" cards (keep it for Top stability / pairing chances).
                    if len(act.place_top) == 1 and act.discard_card is not None:
                        r_top = int(card_id_to_card(int(list(act.place_top)[0])).rank)
                        r_disc = int(card_id_to_card(int(act.discard_card)).rank)
                        if r_disc > r_top:
                            pen = -35.0
                            delta += pen
                            terms["r3_pair_middle_discarded_higher_than_top_pen"] = pen

    # ---------------------------------------------------------------------
    # Round3: don't close Middle (4->5) with a useless kicker when Middle already has a pair.
    # If the placed card doesn't improve multiplicity and doesn't complete a made straight/flush,
    # keep Middle open (put the kicker on Top instead).
    #
    # This targets notes like: "if we close Middle with the 8 we can't put it on Top and still have room".
    # ---------------------------------------------------------------------
    r3_middle_close_with_kicker_pen = 0.0
    if is_round3 and len(middle_before) == 4 and len(new_mid) == 5 and len(act.place_middle) == 1:
        before_mult = _best_mult(middle_before)
        after_mult = _best_mult(new_mid)
        rc_b = _rank_counts(middle_before)
        rc_a = _rank_counts(new_mid)
        before_pairs = sum(1 for _r, c in rc_b.items() if c >= 2)
        after_pairs = sum(1 for _r, c in rc_a.items() if c >= 2)
        made_ok = _is_5card_flush(new_mid) or _is_5card_straight(new_mid) or (after_mult >= 3)
        # Only penalize if we didn't actually improve Middle (no new pair/two-pair) and just burned the slot.
        if before_mult >= 2 and (after_mult == before_mult) and (after_pairs == before_pairs) and (not made_ok):
            r3_middle_close_with_kicker_pen = -95.0
            delta += r3_middle_close_with_kicker_pen
            terms["r3_middle_close_with_kicker_pen"] = r3_middle_close_with_kicker_pen

    return float(base_score + delta), terms


def solve_round3(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    deal: Sequence[int],
    top_k: int = 10,
) -> List[Round3Candidate]:
    limits = {"top": 3, "middle": 5, "bottom": 5}
    placed_total = int(len(top) + len(middle) + len(bottom))
    opp_lambda = float(_stage_lambda(placed_total))
    marginals = _compute_marginals_for_deal(top=top, middle=middle, bottom=bottom, deal=deal, limits=limits)

    scored: List[Round3Candidate] = []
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
        score, terms = _round3_adjustments(
            top_before=top,
            middle_before=middle,
            bottom_before=bottom,
            discard_before=discard,
            deal=deal,
            act=act,
            base_score=base,
        )
        scored.append(
            Round3Candidate(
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

