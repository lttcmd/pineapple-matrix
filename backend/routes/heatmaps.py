"""Heatmap, autoplace, and outs endpoints."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.poker.synergy import (
    HeatmapRequest,
    HeatmapResponse,
    HeatmapTripleRequest,
    HeatmapTripleResponse,
    AutoPlaceRequest,
    AutoPlaceResponse,
    compute_heatmap,
    compute_heatmap_triple,
    compute_auto_place,
)
from backend.poker.outs import compute_board_outs

router = APIRouter()


# ---------------------------------------------------------------------------
# Heatmap and autoplace
# ---------------------------------------------------------------------------

@router.post("/heatmap", response_model=HeatmapResponse)
def heatmap(req: HeatmapRequest) -> HeatmapResponse:
    return compute_heatmap(req)


@router.post("/heatmap3", response_model=HeatmapTripleResponse)
def heatmap3(req: HeatmapTripleRequest) -> HeatmapTripleResponse:
    return compute_heatmap_triple(req)


@router.post("/autoplace", response_model=AutoPlaceResponse)
def autoplace(req: AutoPlaceRequest) -> AutoPlaceResponse:
    return compute_auto_place(req)


# ---------------------------------------------------------------------------
# Outs
# ---------------------------------------------------------------------------

class OutsRequest(BaseModel):
    top: list[int] = Field(default_factory=list, max_length=3)
    middle: list[int] = Field(default_factory=list, max_length=5)
    bottom: list[int] = Field(default_factory=list, max_length=5)
    discard: list[int] = Field(default_factory=list)
    deal: list[int] = Field(default_factory=list, max_length=3,
                            description="Cards currently being decided (counted as seen for deck purposes)")


class RowOutsResponse(BaseModel):
    cards_placed: int
    slots_left: int
    best_draw: str
    best_draw_outs: int
    impossible: list[str]
    flush_outs: int
    flush_suit: int
    flush_have: int
    flush_needed: int
    flush_possible: bool
    straight_outs: int
    straight_missing_ranks: list[int]
    pair_outs: int
    trips_outs: int
    trips_has_pair: bool
    trips_has_trips: bool
    full_house_outs: int
    full_house_note: str
    quads_outs: int


class OutsResponse(BaseModel):
    top: RowOutsResponse
    middle: RowOutsResponse
    bottom: RowOutsResponse
    cards_in_deck: int
    total_known: int


def _row_outs_to_response(r) -> RowOutsResponse:
    return RowOutsResponse(
        cards_placed=r.cards_placed, slots_left=r.slots_left,
        best_draw=r.best_draw, best_draw_outs=r.best_draw_outs,
        impossible=list(r.impossible),
        flush_outs=r.flush.outs, flush_suit=r.flush.suit,
        flush_have=r.flush.have, flush_needed=r.flush.needed,
        flush_possible=r.flush.possible,
        straight_outs=r.straight.best_outs,
        straight_missing_ranks=list(r.straight.missing_ranks),
        pair_outs=r.pair,
        trips_outs=r.trips.outs, trips_has_pair=r.trips.has_pair,
        trips_has_trips=r.trips.has_trips,
        full_house_outs=r.full_house.outs, full_house_note=r.full_house.note,
        quads_outs=r.quads.outs,
    )


@router.post("/outs", response_model=OutsResponse)
def outs_endpoint(req: OutsRequest) -> OutsResponse:
    """
    Compute live outs for each row. Returns how many cards remain in the deck
    that can complete each draw (flush, straight, trips, full house, quads).
    """
    board = compute_board_outs(
        top=req.top, middle=req.middle, bottom=req.bottom,
        discard=req.discard, deal=req.deal,
    )
    return OutsResponse(
        top=_row_outs_to_response(board.top),
        middle=_row_outs_to_response(board.middle),
        bottom=_row_outs_to_response(board.bottom),
        cards_in_deck=board.cards_in_deck,
        total_known=board.total_known,
    )
