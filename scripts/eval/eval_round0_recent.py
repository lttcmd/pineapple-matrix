from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

# Allow running from repo root without installing as a package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.poker.round0_deal import Round0Placement, score_round0_placement, solve_round0  # noqa: E402


def _norm_row(ids: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted(int(x) for x in ids))


def norm_place_dict(p: Dict[str, Any]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    return (_norm_row(p.get("top", [])), _norm_row(p.get("middle", [])), _norm_row(p.get("bottom", [])))


def norm_place_obj(p: Round0Placement) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    return (_norm_row(p.top), _norm_row(p.middle), _norm_row(p.bottom))


def place_to_obj(p: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]) -> Round0Placement:
    return Round0Placement(top=tuple(p[0]), middle=tuple(p[1]), bottom=tuple(p[2]))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


TERM_KEYS = ["s_shape", "s_bottom_plan", "s_middle_plan", "s_top_trash", "s_steal", "s_order"]


@dataclass(frozen=True)
class Case:
    idx: int
    dealt5: Tuple[int, ...]
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    chosen_rank: int
    best_total: float
    chosen_total: float
    note: str
    deltas: Dict[str, float]
    best_primary: str
    chosen_primary: str


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=str, default=str(ROOT / "runs" / "feedback" / "round0_feedback.jsonl"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=25)
    args = ap.parse_args()

    path = Path(args.path)
    rows = read_jsonl(path)
    if not rows:
        print(f"No rows found at {path}")
        return

    n = int(args.n)
    sub = rows[-n:] if n > 0 else rows
    base_idx = len(rows) - len(sub)

    cases: List[Case] = []
    exact = 0
    in_top10 = 0
    in_top25 = 0

    for local_i, r in enumerate(sub):
        idx = base_idx + local_i
        dealt5 = tuple(int(x) for x in r["dealt5"])
        note = str(r.get("note", "") or "").strip()

        acceptable_raw = r.get("acceptable")
        if isinstance(acceptable_raw, list) and acceptable_raw:
            acceptable = [norm_place_dict(p) for p in acceptable_raw]
        else:
            acceptable = [norm_place_dict(r["chosen"])]

        res = solve_round0(list(dealt5), top_k=int(args.top_k))
        best = norm_place_obj(res.best)
        best_total = float(res.best_breakdown.total)
        best_primary = str((res.best_breakdown.plan_detail or {}).get("bottom_primary", ""))

        # rank of best acceptable within top_k; if missing rerun wider
        chosen_rank = 0
        chosen_total = float("nan")
        best_acc: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]] | None = None
        best_acc_total = float("-inf")

        def scan(cands: List[Dict[str, Any]]) -> None:
            nonlocal chosen_rank, chosen_total, best_acc, best_acc_total
            for j, c in enumerate(cands):
                np = norm_place_dict({"top": c["top"], "middle": c["middle"], "bottom": c["bottom"]})
                if np in acceptable:
                    rank = j + 1
                    score = float(c["score_total"])
                    if chosen_rank == 0 or rank < chosen_rank:
                        chosen_rank = rank
                        chosen_total = score
                    if score > best_acc_total:
                        best_acc_total = score
                        best_acc = np

        scan(list(res.top_candidates))
        if chosen_rank == 0:
            res2 = solve_round0(list(dealt5), top_k=232)
            scan(list(res2.top_candidates))

        chosen_norm = best_acc if best_acc is not None else acceptable[0]
        chosen_obj = place_to_obj(chosen_norm)

        best_b = score_round0_placement(dealt5, res.best)
        chosen_b = score_round0_placement(dealt5, chosen_obj)
        chosen_primary = str((chosen_b.plan_detail or {}).get("bottom_primary", ""))

        deltas = {k: float(getattr(best_b, k) - getattr(chosen_b, k)) for k in TERM_KEYS}

        if best == chosen_norm:
            exact += 1
        if chosen_rank != 0 and chosen_rank <= 10:
            in_top10 += 1
        if chosen_rank != 0 and chosen_rank <= 25:
            in_top25 += 1

        cases.append(
            Case(
                idx=idx,
                dealt5=dealt5,
                best=best,
                chosen=chosen_norm,
                chosen_rank=int(chosen_rank),
                best_total=float(best_total),
                chosen_total=float(chosen_b.total),
                note=note,
                deltas=deltas,
                best_primary=best_primary,
                chosen_primary=chosen_primary,
            )
        )

    total = len(cases)
    print(f"File: {path}")
    print(f"Window: last {total} rows (idx {base_idx}..{base_idx+total-1})")
    print(f"Exact match: {exact}/{total} ({exact/total:.1%})")
    print(f"Chosen in top-10: {in_top10}/{total} ({in_top10/total:.1%})")
    print(f"Chosen in top-25: {in_top25}/{total} ({in_top25/total:.1%})")
    print()

    mism = [c for c in cases if c.best != c.chosen]
    mism.sort(key=lambda c: (c.best_total - c.chosen_total), reverse=True)
    print(f"Mismatches: {len(mism)}/{total}")
    print()

    for c in mism[:12]:
        gap = c.best_total - c.chosen_total
        print(f"== idx={c.idx} gap(best-chosen)={gap:.3f} chosen_rank={c.chosen_rank} ==")
        print(f"dealt5={list(c.dealt5)}")
        print(f"best  : T{list(c.best[0])} M{list(c.best[1])} B{list(c.best[2])}  bottom_primary={c.best_primary}  total={c.best_total:.3f}")
        print(
            f"chosen: T{list(c.chosen[0])} M{list(c.chosen[1])} B{list(c.chosen[2])}  bottom_primary={c.chosen_primary}  total={c.chosen_total:.3f}"
        )
        if c.note:
            print(f"note  : {c.note}")
        top_terms = sorted(c.deltas.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        print("term deltas (best - chosen): " + ", ".join(f"{k}={v:+.3f}" for k, v in top_terms))
        print()


if __name__ == "__main__":
    main()

