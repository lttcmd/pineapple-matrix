"""Bot utilities: model status, Fantasy Land solve and deal setup."""
from __future__ import annotations

import random as _random
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.poker.fantasy_land import solve_fantasy_land
from backend.poker.cards import full_deck_ids

router = APIRouter()


@router.get("/model_status")
def model_status() -> dict:
    """Return whether the value net checkpoint is loaded and its basic stats."""
    try:
        from backend.poker.value_net import BoardValueNet, CKPT_PATH
        if BoardValueNet.exists():
            net = BoardValueNet.load()
            return {
                "loaded": True,
                "score_mean": round(float(net.score_mean), 3),
                "score_std": round(float(net.score_std), 3),
                "checkpoint": CKPT_PATH.name,
            }
    except Exception:
        pass
    return {"loaded": False}


# ---------------------------------------------------------------------------
# Fantasy Land
# ---------------------------------------------------------------------------

class FantasyLandSolveRequest(BaseModel):
    cards: list[int] = Field(..., description="Exactly 14 unique card ids (0..51)")
    pairs_start_at_77: bool = True


class FantasyLandSolveResponse(BaseModel):
    top: list[int]
    middle: list[int]
    bottom: list[int]
    discard: int
    total_royalties: int
    top_royalty: int
    middle_royalty: int
    bottom_royalty: int
    top_desc: str
    middle_desc: str
    bottom_desc: str


@router.post("/fl/solve", response_model=FantasyLandSolveResponse)
def fantasy_land_solve(req: FantasyLandSolveRequest) -> FantasyLandSolveResponse:
    sol = solve_fantasy_land(req.cards, pairs_start_at_77=req.pairs_start_at_77)
    return FantasyLandSolveResponse(
        top=list(sol.top), middle=list(sol.middle), bottom=list(sol.bottom),
        discard=int(sol.discard), total_royalties=int(sol.total_royalties),
        top_royalty=int(sol.top_royalty), middle_royalty=int(sol.middle_royalty),
        bottom_royalty=int(sol.bottom_royalty),
        top_desc=sol.top_desc, middle_desc=sol.middle_desc, bottom_desc=sol.bottom_desc,
    )


class FLDealSetupRequest(BaseModel):
    seed: int = Field(default=123)
    player_has_fl: bool = Field(default=False)
    bot_has_fl: bool = Field(default=False)
    shared_fl: bool = Field(default=True,
        description="If both have FL, give them the same 14 cards (fair comparison). "
                    "Set False for real-rules separate cards.")


class FLDealSetupResponse(BaseModel):
    player_fl_cards: list[int]
    bot_fl_cards: list[int]
    player_initial5: list[int]
    bot_initial5: list[int]
    remaining_deck: list[int]


@router.post("/fl/deal_setup", response_model=FLDealSetupResponse)
def fl_deal_setup(req: FLDealSetupRequest) -> FLDealSetupResponse:
    """
    Deal cards for a Fantasy Land hand, ensuring no card overlaps.
    When both players have FL and shared_fl=True, they receive the same 14 cards.
    """
    rng = _random.Random(req.seed)
    deck = list(full_deck_ids())
    rng.shuffle(deck)
    pos = 0

    player_fl_cards: list[int] = []
    bot_fl_cards: list[int] = []
    player_initial5: list[int] = []
    bot_initial5: list[int] = []

    both_fl = req.player_has_fl and req.bot_has_fl

    if req.player_has_fl:
        player_fl_cards = deck[pos:pos + 14]
        pos += 14

    if req.bot_has_fl:
        if both_fl and req.shared_fl:
            bot_fl_cards = player_fl_cards[:]
        else:
            bot_fl_cards = deck[pos:pos + 14]
            pos += 14

    if not req.player_has_fl:
        player_initial5 = deck[pos:pos + 5]
        pos += 5
    if not req.bot_has_fl:
        bot_initial5 = deck[pos:pos + 5]
        pos += 5

    return FLDealSetupResponse(
        player_fl_cards=player_fl_cards, bot_fl_cards=bot_fl_cards,
        player_initial5=player_initial5, bot_initial5=bot_initial5,
        remaining_deck=deck[pos:],
    )
