"""Analyze foul patterns from simulation runs."""
import json
import sys
from pathlib import Path

from backend.poker.cards import card_id_to_card
from backend.poker.eval5 import rank5_ids


def label(cid: int) -> str:
    c = card_id_to_card(cid)
    ranks = {2:'2',3:'3',4:'4',5:'5',6:'6',7:'7',8:'8',9:'9',10:'T',11:'J',12:'Q',13:'K',14:'A'}
    suits = {0:'s',1:'h',2:'d',3:'c'}
    return f"{ranks[c.rank]}{suits[c.suit]}"


def hand_class(cards: list) -> str:
    if len(cards) == 5:
        hc, _ = rank5_ids(cards)
        return hc
    elif len(cards) == 3:
        ranks = sorted([card_id_to_card(c).rank for c in cards], reverse=True)
        if ranks[0] == ranks[1] == ranks[2]:
            return "trips"
        if ranks[0] == ranks[1] or ranks[1] == ranks[2]:
            return "pair"
        return "high_card"
    return "incomplete"


def analyze_run(jsonl_path: Path):
    fouls = []
    foul_patterns = {}
    mid_vs_top_fouls = 0
    bot_vs_mid_fouls = 0
    total = 0
    
    for line in jsonl_path.read_text().splitlines():
        h = json.loads(line)
        total += 1
        
        if not h["final_foul"]:
            continue
            
        top = h["final"]["top"]
        mid = h["final"]["middle"]
        bot = h["final"]["bottom"]
        
        top_class = hand_class(top)
        mid_class = hand_class(mid)
        bot_class = hand_class(bot)
        
        # Determine foul type
        # Top strength
        top_ranks = sorted([card_id_to_card(c).rank for c in top], reverse=True)
        if top_ranks[0] == top_ranks[1] == top_ranks[2]:
            top_cat = 2  # trips
        elif top_ranks[0] == top_ranks[1] or top_ranks[1] == top_ranks[2]:
            top_cat = 1  # pair
        else:
            top_cat = 0  # high card
        top_scalar = top_cat * (15**3) + top_ranks[0] * (15**2) + top_ranks[1] * 15 + top_ranks[2]
        
        # Mid/Bot strength from eval5
        _, mid_hr = rank5_ids(mid)
        _, bot_hr = rank5_ids(bot)
        
        if mid_hr.scalar <= top_scalar:
            mid_vs_top_fouls += 1
            foul_type = "mid<=top"
        elif bot_hr.scalar <= mid_hr.scalar:
            bot_vs_mid_fouls += 1
            foul_type = "bot<=mid"
        else:
            foul_type = "unknown"
        
        pattern = f"{foul_type}: {top_class} / {mid_class} / {bot_class}"
        foul_patterns[pattern] = foul_patterns.get(pattern, 0) + 1
        
        fouls.append({
            "idx": h["hand_index"],
            "top": [label(c) for c in top],
            "mid": [label(c) for c in mid],
            "bot": [label(c) for c in bot],
            "top_class": top_class,
            "mid_class": mid_class,
            "bot_class": bot_class,
            "foul_type": foul_type,
            "decisions": h.get("decisions", []),
        })
    
    print(f"=== SUMMARY: {len(fouls)}/{total} fouls ({100*len(fouls)/total:.1f}%) ===")
    print(f"  mid<=top fouls: {mid_vs_top_fouls}")
    print(f"  bot<=mid fouls: {bot_vs_mid_fouls}")
    print()
    
    print("=== FOUL PATTERN BREAKDOWN ===")
    for p, cnt in sorted(foul_patterns.items(), key=lambda x: -x[1]):
        print(f"  {cnt:3d}x  {p}")
    print()
    
    print("=== FIRST 6 FOUL EXAMPLES (with decision trace) ===")
    for f in fouls[:6]:
        print(f"Hand {f['idx']} [{f['foul_type']}]:")
        print(f"  Top ({f['top_class']}):    {f['top']}")
        print(f"  Mid ({f['mid_class']}):    {f['mid']}")
        print(f"  Bot ({f['bot_class']}):    {f['bot']}")
        
        # Show decision trace
        for d in f["decisions"]:
            street = d["street"]
            dealt = [label(c) for c in d["dealt"]]
            chosen = d["chosen"]
            pt = [label(c) for c in chosen["place_top"]]
            pm = [label(c) for c in chosen["place_middle"]]
            pb = [label(c) for c in chosen["place_bottom"]]
            disc = label(chosen["discard"]) if chosen["discard"] is not None else "-"
            
            # Show state before
            before = d["before"]
            before_top = [label(c) for c in before["top"]]
            before_mid = [label(c) for c in before["middle"]]
            before_bot = [label(c) for c in before["bottom"]]
            
            flags = d.get("bug_flags", [])
            flag_str = f" *** {flags}" if flags else ""
            
            print(f"    R{street}: dealt {dealt}")
            print(f"         before: T{before_top} M{before_mid} B{before_bot}")
            print(f"         placed: T+{pt} M+{pm} B+{pb} disc={disc}{flag_str}")
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        # Find latest run
        runs = sorted(Path("runs").glob("*.jsonl"))
        if not runs:
            print("No runs found in runs/")
            sys.exit(1)
        path = runs[-1]
    
    print(f"Analyzing: {path.name}")
    print()
    analyze_run(path)
