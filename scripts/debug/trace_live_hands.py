import json
from collections import defaultdict
from backend.poker.cards import card_id_to_card

rows = []
with open("runs/live_play_feedback.jsonl") as f:
    for line in f:
        rows.append(json.loads(line.strip()))

hands = defaultdict(list)
for r in rows:
    hands[r["hand_id"]].append(r)

def fmt(ids):
    if not ids:
        return "(empty)"
    return " ".join(str(card_id_to_card(int(i))) for i in ids)

for hid in sorted(hands.keys()):
    recs = sorted(hands[hid], key=lambda x: x["round"])
    print(f"=== {hid} ===")
    for rec in recs:
        rnd = rec["round"]
        ba = rec["bot_action"]
        bb = rec["bot_before"]
        deal = fmt(rec["deal"])
        if rnd == 0:
            pt = fmt(ba.get("place_top", ba.get("top", [])))
            pm = fmt(ba.get("place_middle", ba.get("middle", [])))
            pb = fmt(ba.get("place_bottom", ba.get("bottom", [])))
            print(f"  R0 deal=[{deal}]  T[{pt}] M[{pm}] B[{pb}]")
        else:
            pt = fmt(ba.get("place_top", []))
            pm = fmt(ba.get("place_middle", []))
            pb = fmt(ba.get("place_bottom", []))
            dc = card_id_to_card(int(ba["discard_card"])) if ba.get("discard_card") is not None else "None"
            mid_b = fmt(bb["middle"])
            bot_b = fmt(bb["bottom"])
            print(f"  R{rnd} deal=[{deal}]  T[{pt}] M[{pm}] B[{pb}] d={dc}")
            print(f"       (mid_before=[{mid_b}]  bot_before=[{bot_b}])")
    final = recs[-1]["bot_after"]
    print(f"  FINAL: T=[{fmt(final['top'])}] M=[{fmt(final['middle'])}] B=[{fmt(final['bottom'])}]")
    foul = recs[-1].get("bot_score")
    print(f"  score={foul}")
    print()
