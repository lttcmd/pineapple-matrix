from __future__ import annotations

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


FEEDBACK = ROOT / "runs" / "feedback" / "round0_feedback.jsonl"


def _norm(ids: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted(int(x) for x in ids))


def norm_place(p: Dict[str, Any]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    return (_norm(p.get("top", [])), _norm(p.get("middle", [])), _norm(p.get("bottom", [])))


def place_to_obj(p: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]) -> Round0Placement:
    return Round0Placement(top=tuple(p[0]), middle=tuple(p[1]), bottom=tuple(p[2]))


def fmt_place(p: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]) -> str:
    return f"T{list(p[0])} M{list(p[1])} B{list(p[2])}"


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


TERM_KEYS = [
    "s_shape",
    "s_bottom_plan",
    "s_middle_plan",
    "s_top_trash",
    "s_steal",
    "s_order",
]


@dataclass(frozen=True)
class Mismatch:
    idx: int
    dealt5: Tuple[int, ...]
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    best_total: float
    chosen_total: float
    deltas: Dict[str, float]
    hints: List[str]


def infer_hints(
    dealt5: Tuple[int, ...],
    best: Round0Placement,
    chosen: Round0Placement,
    best_b: Any,
    chosen_b: Any,
) -> List[str]:
    hints: List[str] = []

    # Simple structural hints (high signal, not poker-perfect).
    if len(best.top) != len(chosen.top):
        hints.append(f"Top count differs: best={len(best.top)} chosen={len(chosen.top)} (shape/top-bias issue)")

    # Keep low connectors together in Middle.
    def low_conn(row: Tuple[int, ...]) -> bool:
        ranks = sorted({_rank(cid) for cid in row})
        if len(ranks) != 2:
            return False
        return abs(ranks[1] - ranks[0]) == 1 and max(ranks) <= 7

    # local import to avoid circular if cards helper changes
    from backend.poker.round0_deal import _rank  # noqa: WPS433

    if low_conn(best.middle) and not low_conn(chosen.middle):
        hints.append("Best keeps low connector in Middle; your choice does not (check connector rules).")
    if low_conn(chosen.middle) and not low_conn(best.middle):
        hints.append("Your choice keeps low connector in Middle; best splits it (add/raise middle connector bonus).")

    # Suited-3 placement
    def suited3_in_bottom(breakdown: Any) -> bool:
        d = breakdown.plan_detail or {}
        return float(d.get("suited3_to_bottom_bonus", 0.0)) > 0.0

    if suited3_in_bottom(chosen_b) and not suited3_in_bottom(best_b):
        hints.append("Your choice preserves dealt suited3 on Bottom; best does not (raise suited3 priority).")

    # FL mode behavior
    best_fl = bool((best_b.plan_detail or {}).get("fl_mode", False))
    chosen_fl = bool((chosen_b.plan_detail or {}).get("fl_mode", False))
    if chosen_fl and not best_fl:
        hints.append("Your choice triggers FL-mode but best doesn't (FL gate too strict / misdetected).")

    # Pair location differences
    if bool(chosen_b.plans.get("middle_pair")) and not bool(best_b.plans.get("middle_pair")):
        hints.append("Your choice puts a pair in Middle; best doesn't (pair-in-middle undervalued or order penalty too strong).")
    if bool(chosen_b.plans.get("bottom_pair")) and not bool(best_b.plans.get("bottom_pair")):
        hints.append("Your choice puts a pair in Bottom; best doesn't (bottom engine undervalued).")

    # Dumping wheel helper on Top
    best_top_ranks = {_rank(cid) for cid in best.top}
    chosen_top_ranks = {_rank(cid) for cid in chosen.top}
    if any(2 <= r <= 6 for r in best_top_ranks) and not any(2 <= r <= 6 for r in chosen_top_ranks):
        hints.append("Best dumps a wheel helper on Top; your choice keeps it off Top (Option A preference).")

    return hints


def main() -> None:
    rows = read_feedback(FEEDBACK)
    if not rows:
        print(f"No feedback rows found at {FEEDBACK}")
        return

    mismatches: List[Mismatch] = []

    for i, r in enumerate(rows):
        dealt5 = tuple(int(x) for x in r["dealt5"])
        acceptable_raw = r.get("acceptable")
        if isinstance(acceptable_raw, list) and acceptable_raw:
            acceptable_norm = [norm_place(p) for p in acceptable_raw]
        else:
            acceptable_norm = [norm_place(r["chosen"])]

        res = solve_round0(list(dealt5), top_k=232)
        best = res.best

        best_norm = norm_place({"top": best.top, "middle": best.middle, "bottom": best.bottom})
        if best_norm in acceptable_norm:
            continue

        # Compare best vs the highest-scoring acceptable placement (closest by our current heuristic).
        best_b = score_round0_placement(dealt5, best)
        acc_objs = [place_to_obj(p) for p in acceptable_norm]
        acc_scored = [(p, score_round0_placement(dealt5, p)) for p in acc_objs]
        acc_scored.sort(key=lambda x: float(x[1].total), reverse=True)
        chosen = acc_scored[0][0]
        chosen_norm = norm_place({"top": chosen.top, "middle": chosen.middle, "bottom": chosen.bottom})
        chosen_b = acc_scored[0][1]

        deltas: Dict[str, float] = {}
        for k in TERM_KEYS:
            deltas[k] = float(getattr(best_b, k) - getattr(chosen_b, k))

        hints = infer_hints(dealt5, best, chosen, best_b, chosen_b)

        mismatches.append(
            Mismatch(
                idx=i,
                dealt5=dealt5,
                best=best_norm,
                chosen=chosen_norm,
                best_total=float(best_b.total),
                chosen_total=float(chosen_b.total),
                deltas=deltas,
                hints=hints,
            )
        )

    mismatches.sort(key=lambda m: (m.best_total - m.chosen_total), reverse=True)

    print(f"Feedback rows: {len(rows)}")
    print(f"Mismatches: {len(mismatches)}")
    print()

    # Summary stats (what patterns dominate?)
    hint_counts: Dict[str, int] = {}
    term_abs_sum: Dict[str, float] = {k: 0.0 for k in TERM_KEYS}
    term_sum: Dict[str, float] = {k: 0.0 for k in TERM_KEYS}
    for m in mismatches:
        for h in m.hints:
            hint_counts[h] = hint_counts.get(h, 0) + 1
        for k in TERM_KEYS:
            term_sum[k] += float(m.deltas.get(k, 0.0))
            term_abs_sum[k] += abs(float(m.deltas.get(k, 0.0)))

    if mismatches:
        print("== Summary over mismatches ==")
        # Most common hint templates (bucketed by prefix)
        buckets: Dict[str, int] = {}
        for h, c in hint_counts.items():
            key = h.split(":")[0]
            buckets[key] = buckets.get(key, 0) + int(c)
        for k, c in sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)[:8]:
            print(f"- {k}: {c}")
        print("Most influential terms (avg |delta|):")
        for k, v in sorted(term_abs_sum.items(), key=lambda kv: kv[1], reverse=True):
            print(f"- {k}: avg_abs_delta={(v/len(mismatches)):.3f} avg_delta={(term_sum[k]/len(mismatches)):+.3f}")
        print()

    for m in mismatches[:50]:
        gap = m.best_total - m.chosen_total
        note = str(rows[m.idx].get("note", "") or "").strip() if 0 <= m.idx < len(rows) else ""
        print(f"== idx={m.idx} gap(best-chosen)={gap:.3f} ==")
        print(f"dealt5={list(m.dealt5)}")
        print(f"best  : {fmt_place(m.best)}  total={m.best_total:.3f}")
        print(f"chosen: {fmt_place(m.chosen)}  total={m.chosen_total:.3f}")
        if note:
            print(f"note  : {note}")
        # top 3 term deltas
        top_terms = sorted(m.deltas.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        print("term deltas (best - chosen): " + ", ".join(f"{k}={v:+.3f}" for k, v in top_terms))
        if m.hints:
            print("likely rule(s):")
            for h in m.hints[:4]:
                print(f"  - {h}")
        print()


if __name__ == "__main__":
    main()

