from backend.poker.round3_deal import solve_round3
from backend.poker.cards import card_id_to_card

SUITS = {0: "c", 1: "d", 2: "h", 3: "s"}
RANKS = {2:"2",3:"3",4:"4",5:"5",6:"6",7:"7",8:"8",9:"9",10:"T",11:"J",12:"Q",13:"K",14:"A"}

def fmt(cid):
    c = card_id_to_card(cid)
    return RANKS.get(c.rank, str(c.rank)) + SUITS.get(c.suit, str(c.suit))

top    = [36, 37]
middle = [7, 40, 6]
bottom = [18, 19, 25, 22]
discard= [29, 3]
deal   = [8, 35, 44]

print("Board:")
print(f"  Top:    {[fmt(c) for c in top]}")
print(f"  Middle: {[fmt(c) for c in middle]}")
print(f"  Bottom: {[fmt(c) for c in bottom]}")
print(f"  Deal:   {[fmt(c) for c in deal]}")
print()

results = solve_round3(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, top_k=9)
for i, r in enumerate(results):
    d = r.as_dict()
    pt = [fmt(c) for c in d["place_top"]]
    pm = [fmt(c) for c in d["place_middle"]]
    pb = [fmt(c) for c in d["place_bottom"]]
    dc = fmt(d["discard_card"]) if d["discard_card"] is not None else "None"
    score = d["score"]
    print(f"#{i+1} score={score:.3f}  T:{pt} M:{pm} B:{pb} D:{dc}")
    key_terms = {k: v for k, v in d["terms"].items() if k != "base" and abs(v) > 0.01}
    print(f"   terms: {key_terms}")
