from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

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


def main() -> None:
    path = ROOT / "runs" / "feedback" / "live_play_feedback.jsonl"
    if not path.exists():
        print(f"Missing file: {path}")
        return

    per_hand: Dict[int, Dict] = {}
    max_hand_index = -1
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            hand_index = int(rec.get("hand_index", -1))
            if hand_index > max_hand_index:
                max_hand_index = hand_index
            if rec.get("round") != 4:
                continue
            per_hand[hand_index] = rec

    if max_hand_index < 0:
        print("No hand records found.")
        return

    running_player = 0
    running_bot = 0

    for hand_index in range(max_hand_index + 1):
        rec = per_hand.get(hand_index)
        if rec is None:
            print(f"HAND {hand_index}: (no round 4 record)")
            print("\n" + "-" * 48 + "\n")
            continue
        final_boards = rec.get("final_boards") or {}
        player_board = final_boards.get("player") or rec.get("player_after") or {}
        bot_board = final_boards.get("bot") or rec.get("bot_after") or {}

        player_score = rec.get("player_score") or {}
        bot_score = rec.get("bot_score") or {}
        match_score = rec.get("match_score") or {}
        per_hand_score = rec.get("per_hand_score") or {}

        p_hand = int(per_hand_score.get("player", 0)) if isinstance(per_hand_score, dict) else 0
        b_hand = int(per_hand_score.get("bot", 0)) if isinstance(per_hand_score, dict) else 0
        if p_hand == 0 and b_hand == 0:
            p_hand = int(player_score.get("score", 0) or 0) + int(
                match_score.get("player", {}).get("total", 0) or 0
            )
            b_hand = int(bot_score.get("score", 0) or 0) + int(match_score.get("bot", {}).get("total", 0) or 0)

        running_player += p_hand
        running_bot += b_hand

        print(f"HAND {hand_index}:")
        print("BOT:")
        print(f"TOP: {_fmt_cards(list(bot_board.get('top', [])))}")
        print(f"MIDDLE: {_fmt_cards(list(bot_board.get('middle', [])))}")
        print(f"BOTTOM: {_fmt_cards(list(bot_board.get('bottom', [])))}")
        print(f"FOUL: {bool(bot_score.get('foul', False))}")
        print(f"HAND SCORE: {b_hand}")
        print()
        print("PLAYER:")
        print(f"TOP: {_fmt_cards(list(player_board.get('top', [])))}")
        print(f"MIDDLE: {_fmt_cards(list(player_board.get('middle', [])))}")
        print(f"BOTTOM: {_fmt_cards(list(player_board.get('bottom', [])))}")
        print(f"FOUL: {bool(player_score.get('foul', False))}")
        print(f"HAND SCORE: {p_hand}")
        print("\n" + "-" * 48 + "\n")

    print(f"TOTAL PLAYER: {running_player}")
    print(f"TOTAL BOT: {running_bot}")


if __name__ == "__main__":
    main()
