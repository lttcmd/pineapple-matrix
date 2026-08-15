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

from backend.poker.cards import card_id_to_card  # noqa: E402
from backend.poker.round3_deal import solve_round3  # noqa: E402


FEEDBACK = ROOT / "runs" / "feedback" / "round3_feedback.jsonl"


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


def fmt_action(a: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]) -> str:
    pt, pm, pb, d = a
    return f"pt{list(pt)} pm{list(pm)} pb{list(pb)} d={d}"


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


def _suit_counts(ids: List[int]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for cid in ids:
        s = int(card_id_to_card(int(cid)).suit)
        out[s] = out.get(s, 0) + 1
    return out


TERM_KEYS = [
    "base",
    # Round3 adjustments (current)
    "r3_middle_straight_outs_bonus",
    "r3_middle_pair_outs_bonus",
    "r3_discard_ace_pen",
    "r3_bottom_complete_4flush_now_bonus",
    "r3_miss_bottom_complete_4flush_pen",
    "r3_bottom_complete_4straight_now_bonus",
    "r3_miss_bottom_complete_4straight_pen",
    "r3_middle_make_pair_bonus",
    "r3_middle_make_trips_bonus",
]


@dataclass(frozen=True)
class Mismatch:
    idx: int
    deal3: Tuple[int, int, int]
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]
    best_total: float
    chosen_total: float
    deltas: Dict[str, float]
    hints: List[str]


def infer_hints(
    *,
    board: Dict[str, List[int]],
    deal: List[int],
    best_terms: Dict[str, float],
    chosen_terms: Dict[str, float],
) -> List[str]:
    hints: List[str] = []

    # Flush completion
    bot = list(board["bottom"])
    if len(bot) == 4:
        sc = _suit_counts(bot)
        suit4 = next((s for s, c in sc.items() if c == 4), None)
        if suit4 is not None:
            if float(chosen_terms.get("r3_bottom_complete_4flush_now_bonus", 0.0)) > 0 and float(
                best_terms.get("r3_bottom_complete_4flush_now_bonus", 0.0)
            ) <= 0:
                hints.append("Chosen completes Bottom 4-flush; best does not.")
            if float(best_terms.get("r3_miss_bottom_complete_4flush_pen", 0.0)) < 0:
                hints.append("Best skips completing Bottom 4-flush despite having suited card.")

    if float(best_terms.get("r3_miss_bottom_complete_4straight_pen", 0.0)) < 0:
        hints.append("Best skips completing Bottom 4-straight despite having an end-card.")

    if float(best_terms.get("r3_discard_ace_pen", 0.0)) < 0:
        hints.append("Best discards an Ace while Top still has room.")

    _ = deal
    return hints


def main() -> None:
    rows = read_feedback(FEEDBACK)
    if not rows:
        print(f"No feedback rows found at {FEEDBACK}")
        return

    mismatches: List[Mismatch] = []

    for i, r in enumerate(rows):
        board = _get_board(r)
        deal = _get_deal3(r)
        if len(deal) != 3:
            continue

        acceptable_raw = r.get("acceptable")
        if isinstance(acceptable_raw, list) and acceptable_raw:
            acceptable_norm = [norm_action(a) for a in acceptable_raw]
        else:
            acceptable_norm = [norm_action(r.get("chosen") or {})]

        cands = [c.as_dict() for c in solve_round3(**board, deal=deal, top_k=60)]
        best = norm_action(cands[0])
        if best in acceptable_norm:
            continue

        by_key: Dict[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None], Dict[str, Any]] = {
            norm_action(c): c for c in cands
        }

        best_c = by_key.get(best, cands[0])
        best_terms = dict(best_c.get("terms") or {})

        chosen = None
        chosen_c = None
        best_acc_score = float("-inf")
        for a in acceptable_norm:
            c = by_key.get(a)
            if not c:
                continue
            sc = float(c.get("score", float("-inf")))
            if sc > best_acc_score:
                best_acc_score = sc
                chosen = a
                chosen_c = c
        if chosen is None or chosen_c is None:
            chosen = acceptable_norm[0]
            chosen_c = {"score": float("nan"), "terms": {}}

        chosen_terms = dict(chosen_c.get("terms") or {})

        deltas: Dict[str, float] = {}
        for k in TERM_KEYS:
            deltas[k] = float(best_terms.get(k, 0.0)) - float(chosen_terms.get(k, 0.0))

        hints = infer_hints(board=board, deal=deal, best_terms=best_terms, chosen_terms=chosen_terms)

        mismatches.append(
            Mismatch(
                idx=i,
                deal3=(int(deal[0]), int(deal[1]), int(deal[2])),
                best=best,
                chosen=chosen,
                best_total=float(best_c.get("score", 0.0)),
                chosen_total=float(chosen_c.get("score", 0.0)),
                deltas=deltas,
                hints=hints,
            )
        )

    mismatches.sort(key=lambda m: (m.best_total - m.chosen_total), reverse=True)

    print(f"Feedback rows: {len(rows)}")
    print(f"Mismatches: {len(mismatches)}")
    print()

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
        for h, c in sorted(hint_counts.items(), key=lambda kv: kv[1], reverse=True)[:12]:
            print(f"- {h}: {c}")
        print("Most influential terms (avg |delta|):")
        for k, v in sorted(term_abs_sum.items(), key=lambda kv: kv[1], reverse=True):
            print(f"- {k}: avg_abs_delta={(v/len(mismatches)):.3f} avg_delta={(term_sum[k]/len(mismatches)):+.3f}")
        print()

    for m in mismatches[:20]:
        gap = m.best_total - m.chosen_total
        note = str(rows[m.idx].get("note", "") or "").strip() if 0 <= m.idx < len(rows) else ""
        print(f"== idx={m.idx} gap={gap:+.3f} ==")
        if note:
            print(f"note: {note[:240]}")
        for h in m.hints:
            print(f"- hint: {h}")
        print(f"best : {fmt_action(m.best)} score={m.best_total:.3f}")
        print(f"acc  : {fmt_action(m.chosen)} score={m.chosen_total:.3f}")
        print("top term deltas:")
        for k, v in sorted(m.deltas.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]:
            if abs(float(v)) < 1e-9:
                continue
            print(f"  - {k}: {v:+.3f}")
        print()


if __name__ == "__main__":
    main()

