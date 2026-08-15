"""Board scoring endpoints."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.poker.ofc_scoring import score_hand, score_vs

router = APIRouter()


class ScoreBoardRequest(BaseModel):
    top: list[int] = Field(default_factory=list, min_length=3, max_length=3)
    middle: list[int] = Field(default_factory=list, min_length=5, max_length=5)
    bottom: list[int] = Field(default_factory=list, min_length=5, max_length=5)


class ScoreBoardResponse(BaseModel):
    foul: bool
    score: int
    top_royalty: int
    middle_royalty: int
    bottom_royalty: int
    top_desc: str
    middle_desc: str
    bottom_desc: str


class ScoreVsRequest(BaseModel):
    player_top: list[int] = Field(..., min_length=3, max_length=3)
    player_middle: list[int] = Field(..., min_length=5, max_length=5)
    player_bottom: list[int] = Field(..., min_length=5, max_length=5)
    bot_top: list[int] = Field(..., min_length=3, max_length=3)
    bot_middle: list[int] = Field(..., min_length=5, max_length=5)
    bot_bottom: list[int] = Field(..., min_length=5, max_length=5)


class ScoreVsResponse(BaseModel):
    player: dict
    bot: dict
    detail: dict


@router.post("/score", response_model=ScoreBoardResponse)
def score_board(req: ScoreBoardRequest) -> ScoreBoardResponse:
    b = score_hand(req.top, req.middle, req.bottom)
    return ScoreBoardResponse(
        foul=bool(b.foul), score=int(b.score),
        top_royalty=int(b.top_royalty), middle_royalty=int(b.middle_royalty),
        bottom_royalty=int(b.bottom_royalty),
        top_desc=b.top_desc, middle_desc=b.middle_desc, bottom_desc=b.bottom_desc,
    )


@router.post("/score_vs", response_model=ScoreVsResponse)
def score_vs_board(req: ScoreVsRequest) -> ScoreVsResponse:
    res = score_vs(
        player_top=req.player_top, player_middle=req.player_middle,
        player_bottom=req.player_bottom, bot_top=req.bot_top,
        bot_middle=req.bot_middle, bot_bottom=req.bot_bottom,
    )
    return ScoreVsResponse(player=res["player"], bot=res["bot"], detail=res["detail"])
