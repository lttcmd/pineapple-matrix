from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.poker.cards import card_id_to_card
from backend.poker.simulate import BoardState
from backend.poker.synergy import DealAction, _compute_marginals_for_deal, _score_deal_action, _stage_lambda, enumerate_deal_actions


LIMITS = {"top": 3, "middle": 5, "bottom": 5}


def _cid_label(cid: int) -> str:
    c = card_id_to_card(int(cid))
    ranks = "23456789TJQKA"
    suits = "♠♥♦♣"
    return f"{ranks[c.rank - 2]}{suits[c.suit]}"


def _labels(cids: Sequence[int]) -> str:
    return " ".join(_cid_label(c) for c in cids) if cids else "(empty)"


def _action_str(a: DealAction) -> str:
    parts: List[str] = []
    if a.place_top:
        parts.append(f"Top: {_labels(list(a.place_top))}")
    if a.place_middle:
        parts.append(f"Mid: {_labels(list(a.place_middle))}")
    if a.place_bottom:
        parts.append(f"Bot: {_labels(list(a.place_bottom))}")
    if a.discard_card is not None:
        parts.append(f"Discard: {_cid_label(int(a.discard_card))}")
    return " | ".join(parts) if parts else "(no-op)"


def _action_key(a: DealAction) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Optional[int]]:
    return (tuple(a.place_top), tuple(a.place_middle), tuple(a.place_bottom), int(a.discard_card) if a.discard_card is not None else None)


def _find_rank(scored: List[Tuple[DealAction, float]], chosen: DealAction) -> Tuple[int, float]:
    ck = _action_key(chosen)
    for i, (a, s) in enumerate(scored):
        if _action_key(a) == ck:
            return i + 1, float(s)
    return -1, float("nan")


def _top_opening_penalty_applies(before: BoardState, a: DealAction) -> bool:
    # matches the intent of _top_opening_penalty: top empty and placing non J/Q/K/A
    if len(before.top) != 0:
        return False
    if not a.place_top:
        return False
    for cid in a.place_top:
        r = card_id_to_card(int(cid)).rank
        if r < 11:  # below J
            return True
    return False


def _bottom_junk_fill_applies(before: BoardState, a: DealAction) -> bool:
    # Heuristic: bottom already has a pair and we add a bottom card that doesn't match any existing rank/suit cluster.
    if not a.place_bottom:
        return False
    if len(before.bottom) >= 5:
        return False
    # pairish bottom?
    ranks = [card_id_to_card(int(c)).rank for c in before.bottom]
    has_pair = len(ranks) != len(set(ranks))
    if not has_pair:
        return False
    suits = [card_id_to_card(int(c)).suit for c in before.bottom]
    suit_set = set(suits)
    rank_set = set(ranks)
    for cid in a.place_bottom:
        c = card_id_to_card(int(cid))
        if (c.rank not in rank_set) and (c.suit not in suit_set):
            return True
    return False


@dataclass(frozen=True)
class DecisionAudit:
    street: int
    deal: List[int]
    before: BoardState
    chosen: DealAction
    chosen_rank: int
    chosen_score: float
    best_score: float
    delta_best: float
    verdict: str
    notes: List[str]
    top3: List[Tuple[DealAction, float]]


def audit_decision(before: BoardState, deal3: Sequence[int], chosen: DealAction) -> DecisionAudit:
    placed_total = len(before.top) + len(before.middle) + len(before.bottom)
    opp_lambda = float(_stage_lambda(int(placed_total)))
    marginals = _compute_marginals_for_deal(
        top=list(before.top), middle=list(before.middle), bottom=list(before.bottom), deal=list(deal3), limits=LIMITS
    )
    acts = enumerate_deal_actions(
        top=list(before.top), middle=list(before.middle), bottom=list(before.bottom), discard=list(before.discard), deal=list(deal3), limits=LIMITS
    )
    scored = []
    for a in acts:
        s = _score_deal_action(
            top_before=list(before.top),
            middle_before=list(before.middle),
            bottom_before=list(before.bottom),
            discard_before=list(before.discard),
            deal=list(deal3),
            act=a,
            limits=LIMITS,
            opp_lambda=opp_lambda,
            marginals=marginals,
        )
        scored.append((a, float(s)))
    scored.sort(key=lambda x: x[1], reverse=True)

    best_score = float(scored[0][1]) if scored else float("nan")
    rank, chosen_score = _find_rank(scored, chosen)
    delta = float(best_score - chosen_score) if (rank > 0 and scored) else float("nan")

    # Verdict thresholds (no hindsight): is it near the top of the policy's own scorer?
    if rank == 1 or (rank > 0 and delta <= 0.25):
        verdict = "GOOD"
    elif rank > 0 and (rank <= 3 or delta <= 1.0):
        verdict = "OK/QUESTIONABLE"
    else:
        verdict = "BAD/BUG?"

    notes: List[str] = []
    if _top_opening_penalty_applies(before, chosen):
        notes.append("Top opening: placed a non-face card onto an empty Top (we normally avoid this early).")
    if _bottom_junk_fill_applies(before, chosen):
        notes.append("Bottom fill: added a bottom card that likely doesn't advance existing pair/flush structure.")
    if rank == -1:
        notes.append("Chosen action not found in enumerated legal actions (this would indicate a logging/encoding mismatch).")

    return DecisionAudit(
        street=-1,
        deal=list(deal3),
        before=before,
        chosen=chosen,
        chosen_rank=int(rank),
        chosen_score=float(chosen_score),
        best_score=float(best_score),
        delta_best=float(delta),
        verdict=verdict,
        notes=notes,
        top3=scored[:3],
    )


def _as_board_state(d: Dict[str, Any]) -> BoardState:
    return BoardState(
        top=tuple(d.get("top") or []),
        middle=tuple(d.get("middle") or []),
        bottom=tuple(d.get("bottom") or []),
        discard=tuple(d.get("discard") or []),
    )


def _as_deal_action(d: Dict[str, Any]) -> DealAction:
    return DealAction(
        place_top=tuple(d.get("place_top") or []),
        place_middle=tuple(d.get("place_middle") or []),
        place_bottom=tuple(d.get("place_bottom") or []),
        discard_card=d.get("discard", None),
    )


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-hand/per-round audit of decisions (no hindsight), using /autoplace scorer.")
    ap.add_argument("jsonl", type=str, help="Path to selfplay jsonl (runs/*.jsonl)")
    ap.add_argument("--out", type=str, default="", help="Write markdown report to this file (default: alongside jsonl).")
    args = ap.parse_args()

    in_path = Path(args.jsonl)
    if not in_path.exists():
        raise SystemExit(f"File not found: {in_path}")

    out_path = Path(args.out) if args.out else in_path.with_suffix(".audit.md")

    hands = list(iter_jsonl(in_path))
    lines: List[str] = []
    lines.append(f"## 20-hand audit (policy: /autoplace scorer, no hindsight)\n")
    lines.append(f"- source: `{in_path.as_posix()}`\n")
    lines.append(f"- hands: {len(hands)}\n")

    bad_n = 0
    for h in hands:
        hi = int(h.get("hand_index", -1))
        foul = bool(h.get("final_foul", False))
        score = int(h.get("final_score", 0))
        roy = h.get("final_royalties", {}) or {}
        lines.append("\n---\n")
        lines.append(f"### Hand {hi}\n")
        lines.append(f"- final: **{'FOUL' if foul else 'OK'}**, score={score}, royalties(top/mid/bot)={int(roy.get('top',0))}/{int(roy.get('middle',0))}/{int(roy.get('bottom',0))}\n")
        lines.append(f"- initial5: {_labels(list(h.get('initial5') or []))}\n")

        decisions = h.get("decisions", []) or []
        for d in decisions:
            street = int(d["street"])
            dealt = list(d.get("dealt") or [])
            before = _as_board_state(d.get("before") or {})
            chosen = _as_deal_action(d.get("chosen") or {})
            bug_flags = list(d.get("bug_flags") or [])

            lines.append(f"\n#### Street {street}\n")
            if street == 0:
                lines.append(f"- dealt5: {_labels(dealt)}\n")
                lines.append(f"- chosen: {_action_str(chosen)}\n")
                lines.append(f"- initial5_score: {float(d.get('chosen_eval', 0.0)):.3f}\n")
                if bug_flags:
                    lines.append(f"- flags: {', '.join(bug_flags)}\n")
                # show top 3 heuristic candidates for context
                alts = d.get("top_alternatives") or []
                if alts:
                    lines.append("\nTop candidates (initial5 heuristic):\n")
                    for i2, a2 in enumerate(alts[:3], start=1):
                        aa = DealAction(
                            place_top=tuple(a2.get("place_top") or []),
                            place_middle=tuple(a2.get("place_middle") or []),
                            place_bottom=tuple(a2.get("place_bottom") or []),
                            discard_card=None,
                        )
                        lines.append(f"- {i2}. {float(a2.get('heuristic', 0.0)):.3f} — {_action_str(aa)}\n")
                continue

            # streets 1..4: audit with /autoplace scorer
            audit = audit_decision(before, dealt, chosen)
            if audit.verdict.startswith("BAD"):
                bad_n += 1

            lines.append(f"- deal: {_labels(dealt)}\n")
            lines.append(f"- before: Top={_labels(list(before.top))} | Mid={_labels(list(before.middle))} | Bot={_labels(list(before.bottom))} | Disc={_labels(list(before.discard))}\n")
            lines.append(f"- chosen: {_action_str(chosen)}\n")
            lines.append(
                f"- rank: **{audit.chosen_rank}** / {len(enumerate_deal_actions(top=list(before.top), middle=list(before.middle), bottom=list(before.bottom), discard=list(before.discard), deal=list(dealt), limits=LIMITS))}  "
                f"(score={audit.chosen_score:.3f}, best={audit.best_score:.3f}, Δ={audit.delta_best:.3f})\n"
            )
            lines.append(f"- verdict: **{audit.verdict}**\n")
            if bug_flags:
                lines.append(f"- flags: {', '.join(bug_flags)}\n")
            if audit.notes:
                lines.append("- notes:\n")
                for n in audit.notes:
                    lines.append(f"  - {n}\n")

            lines.append("\nTop actions (by /autoplace scorer):\n")
            for i2, (a2, s2) in enumerate(audit.top3, start=1):
                lines.append(f"- {i2}. {s2:.3f} — {_action_str(a2)}\n")

    lines.append("\n---\n")
    lines.append(f"### Summary\n")
    lines.append(f"- bad/bug? decisions (by scorer rank/Δ): **{bad_n}**\n")

    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()

