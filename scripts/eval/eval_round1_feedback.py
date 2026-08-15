from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Allow running from repo root without installing as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.poker.round1_deal import solve_round1  # noqa: E402


FEEDBACK = ROOT / "runs" / "feedback" / "round1_feedback.jsonl"


def _norm_row(ids: List[int] | Tuple[int, ...] | None) -> Tuple[int, ...]:
    if not ids:
        return tuple()
    return tuple(sorted(int(x) for x in ids))


def norm_action(a: Dict[str, Any]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]:
    a = a or {}
    return (
        _norm_row(list(a.get("place_top") or [])),
        _norm_row(list(a.get("place_middle") or [])),
        _norm_row(list(a.get("place_bottom") or [])),
        (int(a["discard_card"]) if a.get("discard_card") is not None else None),
    )


@dataclass(frozen=True)
class CaseResult:
    idx: int
    deal3: Tuple[int, int, int]
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]
    chosen_rank: int  # 1..K if present, else 0
    best_score: float
    chosen_score: float
    margin_best_minus_second: float


def read_feedback(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def _get_board(row: Dict[str, Any]) -> Dict[str, List[int]]:
    b = row.get("board") or row.get("board_before") or {}
    return {
        "top": [int(x) for x in (b.get("top") or [])],
        "middle": [int(x) for x in (b.get("middle") or [])],
        "bottom": [int(x) for x in (b.get("bottom") or [])],
        "discard": [int(x) for x in (b.get("discard") or [])],
    }


def _get_deal3(row: Dict[str, Any]) -> List[int]:
    d = row.get("deal3") or row.get("deal") or row.get("deal_cards") or []
    return [int(x) for x in d]


def eval_feedback(feedback_rows: List[Dict[str, Any]], *, top_k: int = 10) -> List[CaseResult]:
    out: List[CaseResult] = []
    for i, r in enumerate(feedback_rows):
        if bool(r.get("none_in_top9")):
            # Unlabeled row: user indicated none of the shown candidates were acceptable.
            continue
        board = _get_board(r)
        deal = _get_deal3(r)
        if len(deal) != 3:
            # Skip malformed rows (shouldn't happen).
            continue

        acceptable_raw = r.get("acceptable")
        if isinstance(acceptable_raw, list) and acceptable_raw:
            acceptable = [norm_action(a) for a in acceptable_raw]
        else:
            chosen0 = r.get("chosen") or {}
            if not chosen0:
                # Another unlabeled shape (chosen missing) — skip.
                continue
            acceptable = [norm_action(chosen0)]

        # In Round1, the full action space is small (usually 27 actions), so top_k=60 covers all.
        k = max(1, int(top_k))
        res = solve_round1(
            top=board["top"],
            middle=board["middle"],
            bottom=board["bottom"],
            discard=board["discard"],
            deal=deal,
            top_k=max(60, k),
        )

        cands = [c.as_dict() for c in res]
        best = norm_action(cands[0])
        best_score = float(cands[0]["score"])
        margin = 0.0
        if len(cands) >= 2:
            margin = float(cands[0]["score"]) - float(cands[1]["score"])

        # Evaluate acceptable ranks.
        chosen_rank = 0
        chosen_score = float("nan")
        best_acc = None
        best_acc_score = float("-inf")

        for j, c in enumerate(cands):
            na = norm_action(c)
            if na in acceptable:
                rank = j + 1
                score = float(c["score"])
                if chosen_rank == 0 or rank < chosen_rank:
                    chosen_rank = rank
                    chosen_score = score
                if score > best_acc_score:
                    best_acc_score = score
                    best_acc = na

        chosen = best_acc if best_acc is not None else acceptable[0]

        out.append(
            CaseResult(
                idx=i,
                deal3=(int(deal[0]), int(deal[1]), int(deal[2])),
                chosen=chosen,
                best=best,
                chosen_rank=int(chosen_rank),
                best_score=float(best_score),
                chosen_score=float(chosen_score),
                margin_best_minus_second=float(margin),
            )
        )

    return out


def main() -> None:
    rows = read_feedback(FEEDBACK)
    if not rows:
        print(f"No feedback rows found at {FEEDBACK}")
        return

    results = eval_feedback(rows, top_k=10)
    n = len(results)
    if n == 0:
        print("No usable Round1 feedback rows (missing deal3?)")
        return

    exact = sum(1 for r in results if r.best == r.chosen)
    in_top10 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 10)
    in_top25 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 25)

    print(f"Feedback rows: {n}")
    print(f"Exact match (solver best in acceptable): {exact} ({exact/n:.1%})")
    print(f"Acceptable in top-10: {in_top10} ({in_top10/n:.1%})")
    print(f"Acceptable in top-25: {in_top25} ({in_top25/n:.1%})")
    print()

    disagreed = [r for r in results if r.best != r.chosen]
    disagreed.sort(key=lambda x: (x.chosen_rank if x.chosen_rank != 0 else 9999), reverse=True)
    print("Worst disagreements (by acceptable rank; 0 means missing):")
    for r in disagreed[:10]:
        note = str(rows[r.idx].get("note", "") or "").strip() if 0 <= r.idx < len(rows) else ""
        print(
            f"- idx={r.idx} acceptable_rank={r.chosen_rank} best_score={r.best_score:.3f} acceptable_score={r.chosen_score:.3f} margin12={r.margin_best_minus_second:.3f}"
        )
        if note:
            print(f"  note: {note}")
        print(f"  best =pt{list(r.best[0])} pm{list(r.best[1])} pb{list(r.best[2])} d={r.best[3]}")
        print(f"  acc  =pt{list(r.chosen[0])} pm{list(r.chosen[1])} pb{list(r.chosen[2])} d={r.chosen[3]}")

    print()
    uncertain = sorted(results, key=lambda x: abs(x.margin_best_minus_second))
    print("Most uncertain (best vs 2nd margin):")
    for r in uncertain[:8]:
        print(
            f"- idx={r.idx} margin12={r.margin_best_minus_second:.3f} exact={r.best==r.chosen} acceptable_rank={r.chosen_rank}"
        )


if __name__ == "__main__":
    main()

