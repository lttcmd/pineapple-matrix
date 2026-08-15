"""Human feedback endpoints — candidate ratings and hand notes feed into value-net training."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()

ROOT_DIR = Path(__file__).resolve().parents[2]
_HUMAN_FEEDBACK_PATH = ROOT_DIR / "runs" / "feedback" / "human_feedback_training.jsonl"
_HAND_NOTES_PATH = ROOT_DIR / "runs" / "feedback" / "hand_notes.jsonl"

_RATING_TARGETS = {
    "great":    12.0,
    "good":      6.0,
    "ok":        1.0,
    "bad":      -6.0,
    "terrible": -12.0,
}


class RateCandidateRequest(BaseModel):
    """
    Rate one of the bot's candidate actions so the rating is injected into
    value-net training data. Ratings map to the 1v1 net score scale:
      great (+12), good (+6), ok (+1), bad (-6), terrible (-12)
    Weight = 5x normal self-play weight for immediate training influence.
    """
    top: list[int] = Field(default_factory=list)
    middle: list[int] = Field(default_factory=list)
    bottom: list[int] = Field(default_factory=list)
    discard: list[int] = Field(default_factory=list)
    round_idx: int = Field(default=1, ge=0, le=4)
    place_top: list[int] = Field(default_factory=list)
    place_middle: list[int] = Field(default_factory=list)
    place_bottom: list[int] = Field(default_factory=list)
    discard_card: int | None = Field(default=None)
    opp_top: list[int] = Field(default_factory=list)
    opp_middle: list[int] = Field(default_factory=list)
    opp_bottom: list[int] = Field(default_factory=list)
    rating: str = Field(default="ok", description="great/good/ok/bad/terrible")
    comment: str = Field(default="")
    hand_id: str = Field(default="")


class RateCandidateResponse(BaseModel):
    ok: bool
    target: float
    message: str


@router.post("/feedback/rate_candidate", response_model=RateCandidateResponse)
def rate_candidate(req: RateCandidateRequest) -> RateCandidateResponse:
    """
    Save a human-rated board position as a training data point for the value net.
    The resulting board state (after applying the rated action) is encoded to
    the full 160-dim GTO feature vector and saved to runs/human_feedback_training.jsonl.
    """
    from backend.poker.features import encode_board_patterns

    target = _RATING_TARGETS.get(req.rating, 1.0)

    new_top    = list(req.top)    + list(req.place_top)
    new_middle = list(req.middle) + list(req.place_middle)
    new_bottom = list(req.bottom) + list(req.place_bottom)
    new_discard = list(req.discard)
    if req.discard_card is not None:
        new_discard.append(int(req.discard_card))

    vec = encode_board_patterns(
        top=new_top, middle=new_middle, bottom=new_bottom, discard=new_discard,
        round_idx=req.round_idx,
        opp_top=req.opp_top, opp_middle=req.opp_middle, opp_bottom=req.opp_bottom,
    )

    record = {
        "feature_vec": vec.tolist(),
        "target": float(target),
        "weight": 5.0,
        "rating": req.rating,
        "comment": req.comment,
        "hand_id": req.hand_id,
        "round_idx": req.round_idx,
    }

    try:
        _HUMAN_FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _HUMAN_FEEDBACK_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        return RateCandidateResponse(ok=False, target=target, message=str(e))

    return RateCandidateResponse(
        ok=True, target=target,
        message=f"Saved rating '{req.rating}' (target={target:+.0f}) for round {req.round_idx}",
    )


class SaveNoteRequest(BaseModel):
    """Free-form text note about a round/hand state, stored with a board snapshot."""
    hand_id:   str = Field(default="")
    round_idx: int = Field(default=0, ge=0, le=4)
    deal:      list[int] = Field(default_factory=list)
    bot_top:    list[int] = Field(default_factory=list)
    bot_middle: list[int] = Field(default_factory=list)
    bot_bottom: list[int] = Field(default_factory=list)
    player_top:    list[int] = Field(default_factory=list)
    player_middle: list[int] = Field(default_factory=list)
    player_bottom: list[int] = Field(default_factory=list)
    comment: str = Field(default="")


@router.post("/feedback/save_note")
def save_note(req: SaveNoteRequest) -> dict:
    """
    Save a free-form note about a round without rating a specific candidate.
    Stored in runs/hand_notes.jsonl for later review and heuristic rule extraction.
    """
    record = {
        "hand_id":      req.hand_id,
        "round_idx":    req.round_idx,
        "deal":         req.deal,
        "bot_board":    {"top": req.bot_top, "middle": req.bot_middle, "bottom": req.bot_bottom},
        "player_board": {"top": req.player_top, "middle": req.player_middle, "bottom": req.player_bottom},
        "comment":      req.comment,
    }
    try:
        _HAND_NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _HAND_NOTES_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        return {"ok": False, "message": str(e)}
    return {"ok": True, "message": "Note saved"}


@router.get("/feedback/stats")
def feedback_stats() -> dict:
    """Return count and rating breakdown of saved human feedback and notes."""
    counts: dict[str, int] = {}
    total = 0
    if _HUMAN_FEEDBACK_PATH.exists():
        try:
            for line in _HUMAN_FEEDBACK_PATH.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                r = rec.get("rating", "?")
                counts[r] = counts.get(r, 0) + 1
                total += 1
        except Exception:
            pass
    notes_total = 0
    if _HAND_NOTES_PATH.exists():
        try:
            notes_total = sum(
                1 for ln in _HAND_NOTES_PATH.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            )
        except Exception:
            pass
    return {"total_ratings": total, "by_rating": counts, "total_notes": notes_total}
