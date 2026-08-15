from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from backend.poker.cards import remaining_deck_ids
from backend.poker.eval5 import rank5_ids
from backend.poker.ofc_scoring import (
    _rank3_category_and_tb5,
    _tb_scalar,
    score_hand,
    score_vs,
)
from backend.poker.synergy import enumerate_deal_actions


@dataclass(frozen=True, slots=True)
class Round4Candidate:
    place_top: Tuple[int, ...]
    place_middle: Tuple[int, ...]
    place_bottom: Tuple[int, ...]
    discard_card: Optional[int]
    score: int
    foul: bool
    total_royalties: int
    top_royalty: int
    middle_royalty: int
    bottom_royalty: int
    top_desc: str
    middle_desc: str
    bottom_desc: str
    top_strength: int
    middle_strength: int
    bottom_strength: int
    # GTO fields: 1v1 net score vs the opponent board (None when no opponent provided)
    net_vs_opponent: Optional[int]

    def as_dict(self) -> dict:
        d = {
            "place_top": list(self.place_top),
            "place_middle": list(self.place_middle),
            "place_bottom": list(self.place_bottom),
            "discard_card": self.discard_card,
            "score": int(self.score),
            "foul": bool(self.foul),
            "total_royalties": int(self.total_royalties),
            "top_royalty": int(self.top_royalty),
            "middle_royalty": int(self.middle_royalty),
            "bottom_royalty": int(self.bottom_royalty),
            "top_desc": str(self.top_desc),
            "middle_desc": str(self.middle_desc),
            "bottom_desc": str(self.bottom_desc),
            "top_strength": int(self.top_strength),
            "middle_strength": int(self.middle_strength),
            "bottom_strength": int(self.bottom_strength),
        }
        if self.net_vs_opponent is not None:
            d["net_vs_opponent"] = int(self.net_vs_opponent)
        return d


def deal_round4(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    seed: int,
) -> List[int]:
    """
    Deal 3 cards for Round 4 from the remaining deck given the current board state.
    (Round 4 is the final 3-card deal where we place 2 and discard 1.)
    """
    import random

    used = set(int(x) for x in list(top) + list(middle) + list(bottom) + list(discard))
    deck = remaining_deck_ids(used)
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    return [int(x) for x in rng.sample(deck, 3)]


def _compute_net(
    my_top: List[int],
    my_mid: List[int],
    my_bot: List[int],
    opp_top: Sequence[int],
    opp_mid: Sequence[int],
    opp_bot: Sequence[int],
) -> int:
    """
    Compute the 1v1 net score (rows + scoop + royalty_delta) for my board vs opponent.
    Used as the primary sort key when the opponent board is provided (GTO exact R4).
    """
    p_score = score_hand(my_top, my_mid, my_bot)
    o_score = score_hand(list(opp_top), list(opp_mid), list(opp_bot))

    vs = score_vs(
        player_top=my_top,
        player_middle=my_mid,
        player_bottom=my_bot,
        bot_top=list(opp_top),
        bot_middle=list(opp_mid),
        bot_bottom=list(opp_bot),
    )

    p_foul = vs["detail"]["player_foul"]
    b_foul = vs["detail"]["bot_foul"]
    if p_foul and b_foul:
        return 0

    p1_roy = float(p_score.score) if not p_foul else 0.0
    p2_roy = float(o_score.score) if not b_foul else 0.0
    p1_row_pts = float(vs["player"]["total"])
    p2_row_pts = float(vs["bot"]["total"])
    return int(round((p1_row_pts - p2_row_pts) + (p1_roy - p2_roy)))


def solve_round4(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    deal: Sequence[int],
    top_k: int | None = None,
    opp_top: Sequence[int] = (),
    opp_middle: Sequence[int] = (),
    opp_bottom: Sequence[int] = (),
) -> List[Round4Candidate]:
    """
    Enumerate and score all legal Round 4 placements.

    When opp_top / opp_middle / opp_bottom are provided (all three rows of the
    opponent's complete board), the sort key switches from solo royalties to the
    true 1v1 net score (rows + scoop + royalty_delta), which is the GTO-correct
    objective for the final round where both boards are fully determined.

    If any opponent row is missing or incomplete, falls back to the solo sort.
    """
    limits = {"top": 3, "middle": 5, "bottom": 5}
    scored: List[Round4Candidate] = []

    # Determine whether a valid opponent board was supplied.
    opp_available = (
        len(opp_top) == 3
        and len(opp_middle) == 5
        and len(opp_bottom) == 5
    )

    for act in enumerate_deal_actions(
        top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, limits=limits
    ):
        new_top = list(top) + list(act.place_top)
        new_mid = list(middle) + list(act.place_middle)
        new_bot = list(bottom) + list(act.place_bottom)

        # Round4 must end in a complete board.
        if len(new_top) != 3 or len(new_mid) != 5 or len(new_bot) != 5:
            continue

        sb = score_hand(new_top, new_mid, new_bot)
        top_cat, top_tb5, _ = _rank3_category_and_tb5(new_top)
        top_like_scalar = top_cat * (15**5) + _tb_scalar(top_tb5)
        _, mid_hr = rank5_ids(new_mid)
        _, bot_hr = rank5_ids(new_bot)
        total_royalties = int(sb.top_royalty + sb.middle_royalty + sb.bottom_royalty)

        net_score: Optional[int] = None
        if opp_available:
            net_score = _compute_net(
                new_top, new_mid, new_bot,
                opp_top, opp_middle, opp_bottom,
            )

        scored.append(
            Round4Candidate(
                place_top=tuple(int(x) for x in act.place_top),
                place_middle=tuple(int(x) for x in act.place_middle),
                place_bottom=tuple(int(x) for x in act.place_bottom),
                discard_card=(int(act.discard_card) if act.discard_card is not None else None),
                score=int(sb.score),
                foul=bool(sb.foul),
                total_royalties=int(total_royalties),
                top_royalty=int(sb.top_royalty),
                middle_royalty=int(sb.middle_royalty),
                bottom_royalty=int(sb.bottom_royalty),
                top_desc=sb.top_desc,
                middle_desc=sb.middle_desc,
                bottom_desc=sb.bottom_desc,
                top_strength=int(top_like_scalar),
                middle_strength=int(mid_hr.scalar),
                bottom_strength=int(bot_hr.scalar),
                net_vs_opponent=net_score,
            )
        )

    if opp_available:
        # GTO sort: primary key is 1v1 net score vs opponent.
        # Non-foul always beats foul (safety), then maximise net, then royalties as tie-break.
        scored.sort(
            key=lambda x: (
                0 if x.foul else 1,
                int(x.net_vs_opponent) if x.net_vs_opponent is not None else 0,
                int(x.score),
                int(x.total_royalties),
                int(x.bottom_strength),
                int(x.middle_strength),
                int(x.top_strength),
            ),
            reverse=True,
        )
    else:
        # Fallback (no opponent info): maximise own solo royalties.
        scored.sort(
            key=lambda x: (
                0 if x.foul else 1,
                int(x.score),
                int(x.total_royalties),
                int(x.bottom_royalty),
                int(x.middle_royalty),
                int(x.top_royalty),
                int(x.bottom_strength),
                int(x.middle_strength),
                int(x.top_strength),
            ),
            reverse=True,
        )

    if top_k is None or int(top_k) <= 0:
        return scored
    k = max(1, min(int(top_k), len(scored)))
    return scored[:k]
