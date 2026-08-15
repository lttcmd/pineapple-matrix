from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import sys

# Allow running from repo root without installing as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.poker.round0_deal import Round0Placement, solve_round0  # noqa: E402


FEEDBACK = ROOT / "runs" / "feedback" / "round0_feedback.jsonl"


def _norm_row(ids: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted(int(x) for x in ids))


def norm_place(p: Dict[str, Any]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    return (_norm_row(p.get("top", [])), _norm_row(p.get("middle", [])), _norm_row(p.get("bottom", [])))


def norm_placement_obj(p: Round0Placement) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    return (_norm_row(p.top), _norm_row(p.middle), _norm_row(p.bottom))


@dataclass(frozen=True)
class CaseResult:
    idx: int
    dealt5: Tuple[int, ...]
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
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


def eval_feedback(feedback_rows: List[Dict[str, Any]], *, top_k: int = 25) -> List[CaseResult]:
    out: List[CaseResult] = []
    for i, r in enumerate(feedback_rows):
        if bool(r.get("none_in_top9")):
            # Unlabeled row: user indicated none of the shown candidates were acceptable.
            continue
        dealt5 = tuple(int(x) for x in r["dealt5"])
        acceptable_raw = r.get("acceptable")
        if isinstance(acceptable_raw, list) and acceptable_raw:
            acceptable = [norm_place(p) for p in acceptable_raw]
        else:
            acceptable = [norm_place(r["chosen"])]

        res = solve_round0(list(dealt5), top_k=top_k)
        best = norm_placement_obj(res.best)
        best_score = float(res.best_breakdown.total)

        # Evaluate "best acceptable" rank/score as min rank over acceptable set.
        chosen_rank = 0
        chosen_score = float("nan")
        best_acc = None
        best_acc_rank = 0
        best_acc_score = float("-inf")

        def scan_candidates(cands: List[Dict[str, Any]]) -> None:
            nonlocal chosen_rank, chosen_score, best_acc, best_acc_rank, best_acc_score
            for j, c in enumerate(cands):
                cand = {"top": c["top"], "middle": c["middle"], "bottom": c["bottom"]}
                np = norm_place(cand)
                if np in acceptable:
                    rank = j + 1
                    score = float(c["score_total"])
                    if chosen_rank == 0 or rank < chosen_rank:
                        chosen_rank = rank
                        chosen_score = score
                    if score > best_acc_score:
                        best_acc_score = score
                        best_acc_rank = rank
                        best_acc = np

        scan_candidates(list(res.top_candidates))

        # If none of the acceptable placements were in top_k, rerun with max K=232.
        if chosen_rank == 0:
            res2 = solve_round0(list(dealt5), top_k=232)
            scan_candidates(list(res2.top_candidates))

        # For reporting, keep a single representative acceptable placement (the highest-scoring acceptable, if any).
        chosen = best_acc if best_acc is not None else acceptable[0]

        margin = 0.0
        if len(res.top_candidates) >= 2:
            margin = float(res.top_candidates[0]["score_total"]) - float(res.top_candidates[1]["score_total"])

        out.append(
            CaseResult(
                idx=i,
                dealt5=dealt5,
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

    results = eval_feedback(rows, top_k=25)
    n = len(results)
    exact = sum(1 for r in results if r.best == r.chosen)
    in_top10 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 10)
    in_top25 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 25)

    print(f"Feedback rows: {n}")
    print(f"Exact match (solver best == chosen): {exact} ({exact/n:.1%})")
    print(f"Chosen in top-10: {in_top10} ({in_top10/n:.1%})")
    print(f"Chosen in top-25: {in_top25} ({in_top25/n:.1%})")
    print()

    # Biggest disagreements where chosen is far down or missing
    disagreed = [r for r in results if r.best != r.chosen]
    disagreed.sort(key=lambda x: (x.chosen_rank if x.chosen_rank != 0 else 9999), reverse=True)
    print("Worst disagreements (by chosen rank; 0 means missing even in 232):")
    for r in disagreed[:10]:
        note = str(rows[r.idx].get("note", "") or "").strip() if 0 <= r.idx < len(rows) else ""
        print(
            f"- idx={r.idx} chosen_rank={r.chosen_rank} best_score={r.best_score:.3f} chosen_score={r.chosen_score:.3f} margin12={r.margin_best_minus_second:.3f}"
        )
        print(f"  dealt5={list(r.dealt5)}")
        print(f"  best =T{list(r.best[0])} M{list(r.best[1])} B{list(r.best[2])}")
        print(f"  pick =T{list(r.chosen[0])} M{list(r.chosen[1])} B{list(r.chosen[2])}")
        if note:
            print(f"  note: {note}")

    # Also show the most "uncertain" cases (small margin)
    print()
    uncertain = sorted(results, key=lambda x: abs(x.margin_best_minus_second))
    print("Most uncertain (best vs 2nd margin):")
    for r in uncertain[:8]:
        print(f"- idx={r.idx} margin12={r.margin_best_minus_second:.3f} exact={r.best==r.chosen} chosen_rank={r.chosen_rank}")


if __name__ == "__main__":
    main()

