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


def _rank_counts(ids: List[int]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for cid in ids:
        r = int(card_id_to_card(int(cid)).rank)
        out[r] = out.get(r, 0) + 1
    return out


def _card_pretty(cid: int | None) -> str:
    if cid is None:
        return "—"
    c = card_id_to_card(int(cid))
    ranks = "23456789TJQKA"
    suits = "shdc"  # consistent, compact
    r = ranks[int(c.rank) - 2] if 2 <= int(c.rank) <= 14 else str(int(c.rank))
    s = suits[int(c.suit)] if 0 <= int(c.suit) <= 3 else str(int(c.suit))
    return f"{r}{s}({int(cid)})"


def _ids_pretty(ids: list[int] | tuple[int, ...]) -> str:
    return "[" + ", ".join(_card_pretty(int(x)) for x in ids) + "]"


@dataclass(frozen=True)
class Mismatch:
    idx: int
    deal3: Tuple[int, int, int]
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None]
    best_total: float
    chosen_total: float
    deltas: Dict[str, float]  # best_terms[k] - chosen_terms[k]
    hints: List[str]


def infer_hints(
    *,
    board: Dict[str, List[int]],
    deal: List[int],
    best: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None],
    chosen: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None],
    best_terms: Dict[str, float],
    chosen_terms: Dict[str, float],
) -> List[str]:
    hints: List[str] = []

    # 3-flush engines
    bot = list(board["bottom"])
    if len(bot) == 3:
        sc = _suit_counts(bot)
        suit3 = next((s for s, c in sc.items() if c == 3), None)
        if suit3 is not None:
            # chosen extends 3flush -> 4flush
            if float(chosen_terms.get("r1_bottom_extend_3flush_to_4flush_bonus", 0.0)) > 0 and float(
                best_terms.get("r1_bottom_extend_3flush_to_4flush_bonus", 0.0)
            ) <= 0:
                hints.append("Chosen extends Bottom 3-flush to 4-flush; best does not.")
            if float(best_terms.get("r1_bottom_kill_3flush_with_offsuit_pen", 0.0)) < 0.0:
                hints.append("Best kills Bottom 3-flush with an off-suit card (too early).")

    # Middle already has a pair -> Top seeding with K/Q/A two distinct
    mr = _rank_counts(list(board["middle"]))
    mid_has_pair = (max(mr.values()) if mr else 0) >= 2
    if mid_has_pair:
        if float(chosen_terms.get("r1_top_2card_high_seed_bonus", 0.0)) > 0 and float(
            best_terms.get("r1_top_2card_high_seed_bonus", 0.0)
        ) <= 0:
            hints.append("Chosen seeds Top with 2 high cards (Q/K/A) while Middle already has a pair (FL outs).")

    # Closing Bottom too fast
    if float(best_terms.get("r1_bottom_close_fast_pen", 0.0)) < 0.0:
        hints.append("Best dumps 2 cards into Bottom without a strong draw (closes Bottom too fast).")

    _ = deal
    return hints


def main() -> None:
    rows = read_feedback(FEEDBACK)
    if not rows:
        print(f"No feedback rows found at {FEEDBACK}")
        return

    mismatches: List[Mismatch] = []
    all_term_keys: set[str] = set()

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

        # Full enumeration is small; ask for enough to include everything.
        cands = [c.as_dict() for c in solve_round1(**board, deal=deal, top_k=60)]
        best = norm_action(cands[0])
        if best in acceptable_norm:
            continue

        # Map for quick lookup of score/terms by action key.
        by_key: Dict[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int | None], Dict[str, Any]] = {
            norm_action(c): c for c in cands
        }

        best_c = by_key.get(best, cands[0])
        best_terms = dict(best_c.get("terms") or {})
        all_term_keys.update(str(k) for k in best_terms.keys())

        # Pick the acceptable action with the highest score (under current solver).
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
            # If acceptable actions aren't in enumeration (shouldn't happen), fall back.
            chosen = acceptable_norm[0]
            chosen_c = {"score": float("nan"), "terms": {}}

        chosen_terms = dict(chosen_c.get("terms") or {})
        all_term_keys.update(str(k) for k in chosen_terms.keys())

        # Delta for every term key we saw in either action.
        deltas: Dict[str, float] = {}
        for k in set(best_terms.keys()) | set(chosen_terms.keys()):
            deltas[str(k)] = float(best_terms.get(k, 0.0)) - float(chosen_terms.get(k, 0.0))

        hints = infer_hints(
            board=board,
            deal=deal,
            best=best,
            chosen=chosen,
            best_terms=best_terms,
            chosen_terms=chosen_terms,
        )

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

    # Summary stats
    hint_counts: Dict[str, int] = {}
    term_abs_sum: Dict[str, float] = {}
    term_sum: Dict[str, float] = {}
    for m in mismatches:
        for h in m.hints:
            hint_counts[h] = hint_counts.get(h, 0) + 1
        for k, v in (m.deltas or {}).items():
            term_sum[k] = float(term_sum.get(k, 0.0)) + float(v)
            term_abs_sum[k] = float(term_abs_sum.get(k, 0.0)) + abs(float(v))

    if mismatches:
        print("== Summary over mismatches ==")
        buckets: Dict[str, int] = {}
        for h, c in hint_counts.items():
            key = h.split(":")[0]
            buckets[key] = buckets.get(key, 0) + int(c)
        for k, c in sorted(buckets.items(), key=lambda kv: kv[1], reverse=True)[:10]:
            print(f"- {k}: {c}")
        print("Most influential terms (avg |delta|):")
        for k, v in sorted(term_abs_sum.items(), key=lambda kv: kv[1], reverse=True)[:25]:
            print(
                f"- {k}: avg_abs_delta={(v/len(mismatches)):.3f} avg_delta={(term_sum.get(k,0.0)/len(mismatches)):+.3f}"
            )
        print()

    for m in mismatches[:12]:
        gap = m.best_total - m.chosen_total
        note = str(rows[m.idx].get("note", "") or "").strip() if 0 <= m.idx < len(rows) else ""
        print(f"== idx={m.idx} gap(best-chosen)={gap:.3f} ==")
        print(f"deal3={list(m.deal3)}  pretty={_ids_pretty(list(m.deal3))}")
        b = _get_board(rows[m.idx]) if 0 <= m.idx < len(rows) else {"top": [], "middle": [], "bottom": [], "discard": []}
        print(
            "board_before:"
            f" top={_ids_pretty(b['top'])}"
            f" mid={_ids_pretty(b['middle'])}"
            f" bot={_ids_pretty(b['bottom'])}"
            f" disc={_ids_pretty(b['discard'])}"
        )
        print(f"best  : {fmt_action(m.best)}  score={m.best_total:.3f}")
        print(f"chosen: {fmt_action(m.chosen)}  score={m.chosen_total:.3f}")
        if note:
            print(f"note  : {note}")
        top_terms = sorted((m.deltas or {}).items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
        print("term deltas (best - chosen): " + ", ".join(f"{k}={v:+.3f}" for k, v in top_terms))
        if m.hints:
            print("likely rule(s):")
            for h in m.hints[:5]:
                print(f"  - {h}")
        print()


if __name__ == "__main__":
    main()

