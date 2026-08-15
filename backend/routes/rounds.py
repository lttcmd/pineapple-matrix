"""Round 0–4 deal, solve, and per-round feedback endpoints."""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.poker.cards import full_deck_ids
from backend.poker.simulate import choose_initial5_fast, choose_initial5_with_rollouts
from backend.poker.round0_deal import solve_round0
from backend.poker.round1_deal import deal_round1, solve_round1
from backend.poker.round2_deal import deal_round2, solve_round2
from backend.poker.round3_deal import deal_round3, solve_round3
from backend.poker.round4_deal import deal_round4, solve_round4

router = APIRouter()

ROOT_DIR = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Round 0
# ---------------------------------------------------------------------------

class Initial5DealRequest(BaseModel):
    n_rollouts: int = Field(default=0, ge=0, le=2000)
    rollout_top_k: int = Field(default=16, ge=1, le=232)
    seed: int = Field(default=123)
    foul_lambda: float = Field(default=0.0, ge=0.0, le=50.0)


class Initial5DealResponse(BaseModel):
    dealt5: list[int]
    place_top: list[int]
    place_middle: list[int]
    place_bottom: list[int]
    exp_score: float
    foul_rate: float
    utility: float
    foul_lambda: float
    n_rollouts: int


class Round0SolveRequest(BaseModel):
    cards: list[int] = Field(..., min_length=5, max_length=5)
    top_k: int = Field(default=10, ge=1, le=232)
    n_rollouts: int = Field(default=0, ge=0, le=500)
    rollout_top_k: int = Field(default=6, ge=1, le=30)
    foul_lambda: float = Field(default=12.0, ge=0.0, le=50.0)
    seed: int = Field(default=42)


class Round0SolveResponse(BaseModel):
    dealt5: list[int]
    place_top: list[int]
    place_middle: list[int]
    place_bottom: list[int]
    score_total: float
    terms: dict
    hard_flags: list[str]
    order: dict
    plans: dict
    alloc: dict
    shape: dict
    top_candidates: list[dict]


class Round0FeedbackRequest(BaseModel):
    dealt5: list[int] = Field(..., min_length=5, max_length=5)
    chosen: dict | None = Field(default=None)
    acceptable: list[dict] | None = Field(default=None)
    none_in_top9: bool = Field(default=False)
    note: str = Field(default="")


class Round0FeedbackResponse(BaseModel):
    ok: bool
    path: str


def _build_round0_solve_response(res, place_top, place_middle, place_bottom) -> Round0SolveResponse:
    b = res.best_breakdown
    return Round0SolveResponse(
        dealt5=list(res.dealt5),
        place_top=place_top,
        place_middle=place_middle,
        place_bottom=place_bottom,
        score_total=float(b.total),
        terms={
            "s_hard": float(b.s_hard),
            "s_shape": float(b.s_shape),
            "s_bottom_plan": float(b.s_bottom_plan),
            "s_middle_plan": float(b.s_middle_plan),
            "s_top_trash": float(b.s_top_trash),
            "s_steal": float(b.s_steal),
            "s_order": float(b.s_order),
        },
        hard_flags=list(b.hard_flags),
        order={
            "strength_top": float(b.strength_top),
            "strength_middle": float(b.strength_middle),
            "strength_bottom": float(b.strength_bottom),
            "v1_top_over_mid": float(b.v1_top_over_mid),
            "v2_mid_over_bot": float(b.v2_mid_over_bot),
        },
        plans={**dict(b.plans), "detail": dict(b.plan_detail)},
        alloc={},
        shape={"counts": list(res.best.counts)},
        top_candidates=list(res.top_candidates),
    )


@router.post("/round0/deal", response_model=Initial5DealResponse)
def round0_deal(req: Initial5DealRequest) -> Initial5DealResponse:
    rng = random.Random(req.seed & 0xFFFFFFFF)
    deck = full_deck_ids()
    rng.shuffle(deck)
    dealt5 = deck[:5]
    if req.n_rollouts <= 0:
        act = choose_initial5_fast(dealt5)
        return Initial5DealResponse(
            dealt5=list(dealt5),
            place_top=list(act.place_top),
            place_middle=list(act.place_middle),
            place_bottom=list(act.place_bottom),
            exp_score=0.0, foul_rate=0.0, utility=0.0,
            foul_lambda=float(req.foul_lambda), n_rollouts=0,
        )
    res = choose_initial5_with_rollouts(
        dealt5, n_rollouts=req.n_rollouts, seed=req.seed,
        foul_lambda=req.foul_lambda, rollout_top_k=req.rollout_top_k,
    )
    return Initial5DealResponse(
        dealt5=list(res.dealt5),
        place_top=list(res.chosen.place_top),
        place_middle=list(res.chosen.place_middle),
        place_bottom=list(res.chosen.place_bottom),
        exp_score=float(res.exp_score), foul_rate=float(res.foul_rate),
        utility=float(res.utility), foul_lambda=float(res.foul_lambda),
        n_rollouts=int(res.n_rollouts),
    )


@router.post("/round0/solve", response_model=Round0SolveResponse)
def round0_solve(req: Round0SolveRequest) -> Round0SolveResponse:
    """
    Solve the initial 5-card placement.
    The value net evaluates all ~232 candidates and re-ranks them.
    If n_rollouts > 0, additionally runs Monte Carlo rollouts on the top-K.
    """
    res = solve_round0(req.cards, top_k=req.top_k)
    if req.n_rollouts > 0:
        rr = choose_initial5_with_rollouts(
            req.cards, n_rollouts=req.n_rollouts, seed=req.seed,
            foul_lambda=req.foul_lambda, rollout_top_k=req.rollout_top_k,
        )
        place_top = list(rr.chosen.place_top)
        place_middle = list(rr.chosen.place_middle)
        place_bottom = list(rr.chosen.place_bottom)
    else:
        best_act = choose_initial5_fast(req.cards)
        place_top = list(best_act.place_top)
        place_middle = list(best_act.place_middle)
        place_bottom = list(best_act.place_bottom)
    return _build_round0_solve_response(res, place_top, place_middle, place_bottom)


@router.post("/round0/random", response_model=Round0SolveResponse)
def round0_random(req: Initial5DealRequest) -> Round0SolveResponse:
    """Deal 5 random cards (seeded) and solve using the Round-0 model."""
    rng = random.Random(req.seed & 0xFFFFFFFF)
    deck = full_deck_ids()
    rng.shuffle(deck)
    dealt5 = deck[:5]
    res = solve_round0(dealt5, top_k=10)
    b = res.best_breakdown
    return _build_round0_solve_response(
        res, list(res.best.top), list(res.best.middle), list(res.best.bottom)
    )


@router.post("/round0/feedback", response_model=Round0FeedbackResponse)
def round0_feedback(req: Round0FeedbackRequest) -> Round0FeedbackResponse:
    """Append user feedback for Round-0 placement to runs/round0_feedback.jsonl."""
    out_path = ROOT_DIR / "runs" / "feedback" / "round0_feedback.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if bool(req.none_in_top9):
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "dealt5": [int(x) for x in req.dealt5],
            "chosen": None, "acceptable": [], "none_in_top9": True,
            "note": str(req.note or ""),
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return Round0FeedbackResponse(ok=True, path=str(out_path))

    acceptable = req.acceptable or []
    if not acceptable:
        c = req.chosen or {}
        acceptable = [c]
    acc_norm = [
        {
            "top": [int(x) for x in (a.get("top") or [])],
            "middle": [int(x) for x in (a.get("middle") or [])],
            "bottom": [int(x) for x in (a.get("bottom") or [])],
        }
        for a in acceptable
    ]
    chosen0 = acc_norm[0] if acc_norm else {"top": [], "middle": [], "bottom": []}
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "dealt5": [int(x) for x in req.dealt5],
        "chosen": chosen0, "acceptable": acc_norm,
        "none_in_top9": False, "note": str(req.note or ""),
    }
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return Round0FeedbackResponse(ok=True, path=str(out_path))


# ---------------------------------------------------------------------------
# Rounds 1–3 (shared deal/solve/feedback pattern)
# ---------------------------------------------------------------------------

class RoundDealRequest(BaseModel):
    top: list[int] = Field(default_factory=list, max_length=3)
    middle: list[int] = Field(default_factory=list, max_length=5)
    bottom: list[int] = Field(default_factory=list, max_length=5)
    discard: list[int] = Field(default_factory=list, max_length=52)
    seed: int = Field(default=123)


class RoundDealResponse(BaseModel):
    deal3: list[int]
    seed: int


class RoundSolveRequest(BaseModel):
    top: list[int] = Field(default_factory=list, max_length=3)
    middle: list[int] = Field(default_factory=list, max_length=5)
    bottom: list[int] = Field(default_factory=list, max_length=5)
    discard: list[int] = Field(default_factory=list, max_length=52)
    deal: list[int] = Field(..., min_length=3, max_length=3)
    top_k: int = Field(default=10, ge=1, le=60)


class RoundSolveResponse(BaseModel):
    top: list[int]
    middle: list[int]
    bottom: list[int]
    discard: list[int]
    deal3: list[int]
    top_candidates: list[dict]


class RoundFeedbackRequest(BaseModel):
    board: dict = Field(...)
    deal: list[int] = Field(..., min_length=3, max_length=3)
    acceptable: list[dict] = Field(default_factory=list, max_length=3)
    none_in_top9: bool = Field(default=False)
    note: str = Field(default="")


class RoundFeedbackResponse(BaseModel):
    ok: bool
    path: str


def _solve_response(req: RoundSolveRequest, cand) -> RoundSolveResponse:
    return RoundSolveResponse(
        top=list(req.top), middle=list(req.middle),
        bottom=list(req.bottom), discard=list(req.discard),
        deal3=list(req.deal), top_candidates=[c.as_dict() for c in cand],
    )


def _feedback_record(req: RoundFeedbackRequest) -> dict:
    b = req.board or {}
    board_norm = {
        "top": [int(x) for x in (b.get("top") or [])],
        "middle": [int(x) for x in (b.get("middle") or [])],
        "bottom": [int(x) for x in (b.get("bottom") or [])],
        "discard": [int(x) for x in (b.get("discard") or [])],
    }
    acc_norm = [
        {
            "place_top": [int(x) for x in (a.get("place_top") or [])],
            "place_middle": [int(x) for x in (a.get("place_middle") or [])],
            "place_bottom": [int(x) for x in (a.get("place_bottom") or [])],
            "discard_card": (int(a["discard_card"]) if a.get("discard_card") is not None else None),
            "score": (float(a["score"]) if a.get("score") is not None else None),
            "idx": (int(a["idx"]) if a.get("idx") is not None else None),
        }
        for a in req.acceptable
    ]
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "board": board_norm,
        "deal3": [int(x) for x in req.deal],
        "chosen": acc_norm[0] if acc_norm else None,
        "acceptable": acc_norm,
        "none_in_top9": bool(req.none_in_top9),
        "note": str(req.note or ""),
    }


@router.post("/round1/deal", response_model=RoundDealResponse)
def round1_deal(req: RoundDealRequest) -> RoundDealResponse:
    deal3 = deal_round1(top=req.top, middle=req.middle, bottom=req.bottom, discard=req.discard, seed=req.seed)
    return RoundDealResponse(deal3=list(deal3), seed=int(req.seed))


@router.post("/round1/solve", response_model=RoundSolveResponse)
def round1_solve(req: RoundSolveRequest) -> RoundSolveResponse:
    """Enumerate and rank deal actions for a Round-1 3-card deal."""
    cand = solve_round1(top=req.top, middle=req.middle, bottom=req.bottom,
                        discard=req.discard, deal=req.deal, top_k=req.top_k)
    return _solve_response(req, cand)


@router.post("/round1/feedback", response_model=RoundFeedbackResponse)
def round1_feedback(req: RoundFeedbackRequest) -> RoundFeedbackResponse:
    out_path = ROOT_DIR / "runs" / "feedback" / "round1_feedback.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_feedback_record(req)) + "\n")
    return RoundFeedbackResponse(ok=True, path=str(out_path))


@router.post("/round2/deal", response_model=RoundDealResponse)
def round2_deal(req: RoundDealRequest) -> RoundDealResponse:
    deal3 = deal_round2(top=req.top, middle=req.middle, bottom=req.bottom, discard=req.discard, seed=req.seed)
    return RoundDealResponse(deal3=list(deal3), seed=int(req.seed))


@router.post("/round2/solve", response_model=RoundSolveResponse)
def round2_solve(req: RoundSolveRequest) -> RoundSolveResponse:
    """Enumerate and rank deal actions for a Round-2 3-card deal."""
    cand = solve_round2(top=req.top, middle=req.middle, bottom=req.bottom,
                        discard=req.discard, deal=req.deal, top_k=req.top_k)
    return _solve_response(req, cand)


@router.post("/round2/feedback", response_model=RoundFeedbackResponse)
def round2_feedback(req: RoundFeedbackRequest) -> RoundFeedbackResponse:
    out_path = ROOT_DIR / "runs" / "feedback" / "round2_feedback.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_feedback_record(req)) + "\n")
    return RoundFeedbackResponse(ok=True, path=str(out_path))


@router.post("/round3/deal", response_model=RoundDealResponse)
def round3_deal(req: RoundDealRequest) -> RoundDealResponse:
    deal3 = deal_round3(top=req.top, middle=req.middle, bottom=req.bottom, discard=req.discard, seed=req.seed)
    return RoundDealResponse(deal3=list(deal3), seed=int(req.seed))


@router.post("/round3/solve", response_model=RoundSolveResponse)
def round3_solve(req: RoundSolveRequest) -> RoundSolveResponse:
    """Enumerate and rank deal actions for a Round-3 3-card deal."""
    cand = solve_round3(top=req.top, middle=req.middle, bottom=req.bottom,
                        discard=req.discard, deal=req.deal, top_k=req.top_k)
    return _solve_response(req, cand)


@router.post("/round3/feedback", response_model=RoundFeedbackResponse)
def round3_feedback(req: RoundFeedbackRequest) -> RoundFeedbackResponse:
    out_path = ROOT_DIR / "runs" / "feedback" / "round3_feedback.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_feedback_record(req)) + "\n")
    return RoundFeedbackResponse(ok=True, path=str(out_path))


# ---------------------------------------------------------------------------
# Round 4
# ---------------------------------------------------------------------------

class Round4SolveRequest(BaseModel):
    top: list[int] = Field(default_factory=list, max_length=3)
    middle: list[int] = Field(default_factory=list, max_length=5)
    bottom: list[int] = Field(default_factory=list, max_length=5)
    discard: list[int] = Field(default_factory=list, max_length=52)
    deal: list[int] = Field(..., min_length=3, max_length=3)
    top_k: int = Field(default=0, ge=0, le=1000)
    opp_top: list[int] = Field(default_factory=list, max_length=3)
    opp_middle: list[int] = Field(default_factory=list, max_length=5)
    opp_bottom: list[int] = Field(default_factory=list, max_length=5)


class Round4SolveResponse(BaseModel):
    top: list[int]
    middle: list[int]
    bottom: list[int]
    discard: list[int]
    deal3: list[int]
    top_candidates: list[dict]


@router.post("/round4/deal", response_model=RoundDealResponse)
def round4_deal(req: RoundDealRequest) -> RoundDealResponse:
    deal3 = deal_round4(top=req.top, middle=req.middle, bottom=req.bottom, discard=req.discard, seed=req.seed)
    return RoundDealResponse(deal3=list(deal3), seed=int(req.seed))


@router.post("/round4/solve", response_model=Round4SolveResponse)
def round4_solve(req: Round4SolveRequest) -> Round4SolveResponse:
    """
    Enumerate and score all legal actions for the final round.
    When opp_top/opp_middle/opp_bottom are complete, uses GTO-exact 1v1 net scoring.
    """
    cand = solve_round4(
        top=req.top, middle=req.middle, bottom=req.bottom,
        discard=req.discard, deal=req.deal, top_k=req.top_k,
        opp_top=req.opp_top, opp_middle=req.opp_middle, opp_bottom=req.opp_bottom,
    )
    return Round4SolveResponse(
        top=list(req.top), middle=list(req.middle), bottom=list(req.bottom),
        discard=list(req.discard), deal3=list(req.deal),
        top_candidates=[c.as_dict() for c in cand],
    )


# ---------------------------------------------------------------------------
# Live play feedback
# ---------------------------------------------------------------------------

class LivePlayFeedbackRequest(BaseModel):
    hand_id: str
    hand_index: int
    round: int
    seed: int | None = None
    deal: list[int]
    player_before: dict
    player_action: dict
    player_after: dict
    bot_before: dict
    bot_action: dict
    bot_after: dict
    bot_candidates: dict | None = None
    player_score: dict | None = None
    bot_score: dict | None = None
    match_score: dict | None = None


class LivePlayFeedbackResponse(BaseModel):
    ok: bool
    path: str


@router.post("/live_play/feedback", response_model=LivePlayFeedbackResponse)
def live_play_feedback(req: LivePlayFeedbackRequest) -> LivePlayFeedbackResponse:
    """Append per-round live play state to runs/live_play_feedback.jsonl."""
    out_path = ROOT_DIR / "runs" / "feedback" / "live_play_feedback.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "hand_id": str(req.hand_id),
        "hand_index": int(req.hand_index),
        "round": int(req.round),
        "seed": int(req.seed) if req.seed is not None else None,
        "deal": [int(x) for x in (req.deal or [])],
        "player_before": req.player_before or {},
        "player_action": req.player_action or {},
        "player_after": req.player_after or {},
        "bot_before": req.bot_before or {},
        "bot_action": req.bot_action or {},
        "bot_after": req.bot_after or {},
        "bot_candidates": req.bot_candidates,
        "player_score": req.player_score,
        "bot_score": req.bot_score,
        "match_score": req.match_score,
    }
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return LivePlayFeedbackResponse(ok=True, path=str(out_path))
