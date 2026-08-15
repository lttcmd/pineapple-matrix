from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from backend.poker.cards import card_id_to_card


def _card_text(cid: int) -> str:
    c = card_id_to_card(int(cid))
    rank_map = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
    rank = rank_map.get(int(c.rank), str(int(c.rank)))
    suit = "shdc"[int(c.suit)]
    return f"{rank}{suit}"


def _fmt_cards(cards: List[int]) -> str:
    if not cards:
        return "-"
    return " ".join(_card_text(int(cid)) for cid in cards)


def _fmt_round0_action(action: Dict) -> str:
    if "top" in action or "middle" in action or "bottom" in action:
        top = _fmt_cards(list(action.get("top", [])))
        mid = _fmt_cards(list(action.get("middle", [])))
        bot = _fmt_cards(list(action.get("bottom", [])))
    else:
        top = _fmt_cards(list(action.get("place_top", [])))
        mid = _fmt_cards(list(action.get("place_middle", [])))
        bot = _fmt_cards(list(action.get("place_bottom", [])))
    return f"Top: {top}\nMiddle: {mid}\nBottom: {bot}"


def _deal_pretty(deal: List[int]) -> str:
    return _fmt_cards(deal)


def main() -> None:
    path = ROOT / "runs" / "feedback" / "live_play_feedback.jsonl"
    if not path.exists():
        print(f"Missing file: {path}")
        return

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    if not records:
        print("No records found.")
        return

    # Group by hand, keep first round0 record if present.
    by_hand: Dict[str, Dict[int, Dict]] = {}
    for r in records:
        hid = r.get("hand_id")
        rd = r.get("round")
        if hid is None or rd is None:
            continue
        by_hand.setdefault(hid, {})
        if rd not in by_hand[hid]:
            by_hand[hid][rd] = r

    # Sort hands by hand_index if present.
    def hand_key(item):
        hid, rounds = item
        r0 = rounds.get(0) or {}
        return int(r0.get("hand_index", 0))

    for hid, rounds in sorted(by_hand.items(), key=hand_key):
        r0 = rounds.get(0)
        if r0:
            print("=" * 70)
            print(f"HAND {r0.get('hand_index', '?')} ({hid})")
            print("ROUND 0")
            print(f"Deal: {_deal_pretty(list(r0.get('deal', [])))}")
            print("\nPLAYER")
            print(_fmt_round0_action(r0.get("player_action", {})))
            print("\nBOT")
            print(_fmt_round0_action(r0.get("bot_action", {})))
        print()


if __name__ == "__main__":
    main()
