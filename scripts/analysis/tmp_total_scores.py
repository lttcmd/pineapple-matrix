from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "runs" / "feedback" / "live_play_feedback.jsonl"

per_hand = {}
hand_order = []

with path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        hand_id = rec.get("hand_id")
        hand_index = rec.get("hand_index")
        round_no = rec.get("round")
        match = rec.get("match_score")
        if hand_id is None or match is None or round_no != 4:
            continue
        player_total = int(match["player"]["total"])
        bot_total = int(match["bot"]["total"])
        per_hand[hand_id] = {
            "hand_index": int(hand_index) if hand_index is not None else -1,
            "player": player_total,
            "bot": bot_total,
        }
        hand_order.append(hand_id)

# De-dup in case of repeated ids
unique_ids = list(dict.fromkeys(hand_order))
unique_ids.sort(key=lambda hid: per_hand[hid]["hand_index"])

running_player = 0
running_bot = 0

print("Per-hand totals (Round 4 results)")
for hid in unique_ids:
    h = per_hand[hid]
    running_player += h["player"]
    running_bot += h["bot"]
    print(
        f"hand {h['hand_index']:2d} ({hid}): "
        f"player {h['player']} | bot {h['bot']} "
        f"=> running player {running_player} | bot {running_bot}"
    )
