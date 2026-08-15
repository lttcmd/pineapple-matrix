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
from backend.poker.round2_deal import solve_round2  # noqa: E402


FEEDBACK = ROOT / "runs" / "round2_feedback.jsonl"


RANKS = "23456789TJQKA"
SUITS = "shdc"  # ascii to avoid console encoding issues


def pretty(cid: int) -> str:
    c = card_id_to_card(int(cid))
    return f"{RANKS[int(c.rank) - 2]}{SUITS[int(c.suit)]}"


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


def fmt_action(a: Dict[str, Any]) -> str:
    pt = [pretty(x) for x in (a.get("place_top") or [])]
    pm = [pretty(x) for x in (a.get("place_middle") or [])]
    pb = [pretty(x) for x in (a.get("place_bottom") or [])]
    d = a.get("discard_card")
    ds = pretty(d) if d is not None else None
    return f"pt{pt} pm{pm} pb{pb} d={ds}"


@dataclass(frozen=True)
class Mismatch:
    idx: int
    best: Dict[str, Any]
    chosen: Dict[str, Any]
    chosen_rank: int | None


def read_feedback() -> List[Dict[str, Any]]:
    if not FEEDBACK.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in FEEDBACK.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def get_board(row: Dict[str, Any]) -> Dict[str, List[int]]:
    b = row.get("board") or row.get("board_before") or {}
    return {
        "top": [int(x) for x in (b.get("top") or [])],
        "middle": [int(x) for x in (b.get("middle") or [])],
        "bottom": [int(x) for x in (b.get("bottom") or [])],
        "discard": [int(x) for x in (b.get("discard") or [])],
    }


def get_deal3(row: Dict[str, Any]) -> List[int]:
    d = row.get("deal3") or row.get("deal") or row.get("deal_cards") or []
    return [int(x) for x in d]


def find_mismatches(rows: List[Dict[str, Any]], *, top_k: int = 40) -> List[Mismatch]:
    mismatches: List[Mismatch] = []
    for idx, row in enumerate(rows):
        board = get_board(row)
        deal = get_deal3(row)
        if len(deal) != 3:
            continue

        acceptable_raw = row.get("acceptable")
        if isinstance(acceptable_raw, list) and acceptable_raw:
            acceptable = [norm_action(a) for a in acceptable_raw]
        else:
            acceptable = [norm_action(row.get("chosen") or {})]

        cands = [c.as_dict() for c in solve_round2(**board, deal=deal, top_k=max(60, int(top_k)))]
        best = cands[0]
        best_norm = norm_action(best)
        if best_norm in acceptable:
            continue

        chosen = row.get("chosen") or {}
        chosen_norm = norm_action(chosen)
        chosen_rank = None
        for j, c in enumerate(cands):
            if norm_action(c) == chosen_norm:
                chosen_rank = j + 1
                break

        mismatches.append(Mismatch(idx=idx, best=best, chosen=chosen, chosen_rank=chosen_rank))

    return mismatches


def main() -> None:
    rows = read_feedback()
    if not rows:
        print(f"No feedback rows at {FEEDBACK}")
        return

    mismatches = find_mismatches(rows)
    print(f"rows={len(rows)} mismatches={len(mismatches)}")

    for m in mismatches:
        row = rows[m.idx]
        board = get_board(row)
        deal = get_deal3(row)

        print()
        print(f"== idx={m.idx} chosen_rank={m.chosen_rank} ==")
        note = (row.get("note") or "").strip()
        if note:
            one = note.splitlines()[0].strip()
            print(f"note: {one[:200]}")

        print("board:")
        print("  top   :", [pretty(x) for x in board["top"]])
        print("  middle:", [pretty(x) for x in board["middle"]])
        print("  bottom:", [pretty(x) for x in board["bottom"]])
        print("  discard:", [pretty(x) for x in board["discard"]])
        print("deal3 :", [pretty(x) for x in deal])

        print("best  :", fmt_action(m.best), f"score={float(m.best.get('score', 0.0)):.3f}")
        bt = {k: v for k, v in (m.best.get('terms') or {}).items() if k != "base" and abs(float(v)) > 1e-9}
        if bt:
            print("  best_terms:", bt)

        print("chosen:", fmt_action(m.chosen), f"score={float(m.chosen.get('score', float('nan'))):.3f}")

        # Show top 7 candidates to see nearby options
        cands = [c.as_dict() for c in solve_round2(**board, deal=deal, top_k=12)]
        print("top candidates:")
        for i, c in enumerate(cands[:7]):
            t = {k: v for k, v in (c.get("terms") or {}).items() if k != "base" and abs(float(v)) > 1e-9}
            print(f"  {i+1:>2} {fmt_action(c)} score={float(c.get('score',0.0)):.3f} terms={t}")


if __name__ == "__main__":
    main()

