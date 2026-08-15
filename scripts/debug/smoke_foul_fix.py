"""
Smoke test: verify ordering guard fixes prevent Middle-overbuild fouls.
Card encoding: card_id = suit * 13 + (rank - 2).  Suits: 0,1,2,3.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from types import SimpleNamespace
from backend.poker.round3_deal import _round3_adjustments
from backend.poker.heuristic import evaluate_board

def cid(rank, suit=0):
    """card_id = suit * 13 + (rank - 2).  rank: 2-14, suit: 0-3."""
    return suit * 13 + (rank - 2)

def mk_act(**kw):
    return SimpleNamespace(
        place_top=set(kw.get("top", [])),
        place_middle=set(kw.get("middle", [])),
        place_bottom=set(kw.get("bottom", [])),
        discard_card=kw.get("discard", None),
    )

def run_case(label, top_b, mid_b, bot_b, deal, act_kw, verbose=False):
    act = mk_act(**act_kw)
    new_mid = mid_b + list(act.place_middle)
    new_bot = bot_b + list(act.place_bottom)
    new_top = top_b + list(act.place_top)
    base = evaluate_board(new_top, new_mid, new_bot)
    delta, terms = _round3_adjustments(
        top_before=top_b, middle_before=mid_b, bottom_before=bot_b,
        discard_before=[], deal=deal, act=act, base_score=base,
    )
    total = base + delta
    mid_key = (terms.get("r3_make_middle_pair_now_bonus")
               or terms.get("r3_middle_make_trips_bonus")
               or terms.get("r3_middle_make_pair_bonus")
               or "-")
    print(f"  {label:48s} total={total:+7.1f}  base={base:+6.1f}  delta={delta:+6.1f}  mid_term={mid_key}")
    if verbose:
        nz = {k: v for k, v in terms.items() if k != "base" and abs(v) > 0.01}
        for k, v in sorted(nz.items(), key=lambda x: x[1]):
            print(f"    {k}: {v:+.1f}")
    return total

# ============================================================
# Case 1: seed969226430-hand0 at Round-3.
# After R2: T=[9c,Ks], M=[3s,3c,2s,2d] (two pair 33+22), B=[Jc,7h,Js] (pair JJ, 2 slots).
# Deal: [3h, 3d, 9d].
# BAD: 3d → Middle (trips 3s), 3h → Top, discard 9d.
# GOOD: 3d → Bottom, 3h → Top, discard 9d.
# total placed_before = 2+4+3 = 9 → is_round3 = True
# ============================================================
print("=== Case 1: trips-3 into Middle vs pair-JJ bottom (2 slots left) ===")
# suits are just different values so ranks stay unique
top_b1 = [cid(9,3), cid(13,0)]               # 9♣ K♠
mid_b1 = [cid(3,0), cid(3,3), cid(2,0), cid(2,2)]  # 3♠ 3♣ 2♠ 2♦
bot_b1 = [cid(11,3), cid(7,1), cid(11,0)]    # J♣ 7♥ J♠
deal1  = [cid(3,1), cid(3,2), cid(9,2)]      # 3♥ 3♦ 9♦

acts1 = [
    ("A BAD  3d→Mid (trips-3, foul vs JJ)",    dict(top=[cid(3,1)], middle=[cid(3,2)], discard=cid(9,2))),
    ("B good 3d→Bot (pair stays in mid)",       dict(top=[cid(3,1)], bottom=[cid(3,2)], discard=cid(9,2))),
    ("C good 9d→Top, 3d→Bot",                   dict(top=[cid(9,2)], bottom=[cid(3,2)], discard=cid(3,1))),
]
scores1 = [run_case(lbl, top_b1, mid_b1, bot_b1, deal1, kw, verbose=True) for lbl, kw in acts1]
if scores1[0] < max(scores1[1], scores1[2]):
    print("  ✓ BAD action correctly demoted")
else:
    print("  ✗ BAD action still wins — guard not working!")

print()

# ============================================================
# Case 2: seed389923505-hand1 at Round-3.
# After R2: T=[9s,Qc], M=[4s,Ks], B=[2h,3s,3h,4c,9s] FULL (pair 3s only).
# Deal: [Qd, Kd, 8d].
# BAD: Qd+Kd → Middle (pair KK rank=13 > bottom pair 3 rank=3 = foul).
# GOOD: Kd→Top, 8d→Mid  OR  Qd→Top, 8d→Mid.
# total placed_before = 2+2+5 = 9 → is_round3 = True
# ============================================================
print("=== Case 2: pair-KK into Middle vs full pair-3 bottom ===")
top_b2 = [cid(9,0), cid(12,3)]               # 9♠ Q♣
mid_b2 = [cid(4,0), cid(13,0)]               # 4♠ K♠
bot_b2 = [cid(2,1), cid(3,0), cid(3,1), cid(4,3), cid(9,1)]  # 2♥ 3♠ 3♥ 4♣ 9♥ FULL
deal2  = [cid(12,2), cid(13,2), cid(8,2)]    # Q♦ K♦ 8♦

acts2 = [
    ("A BAD  Qd+Kd→Mid (KK foul vs 3s)",   dict(top=[], middle=[cid(12,2), cid(13,2)], discard=cid(8,2))),
    ("B good Kd→Top, 8d→Mid",               dict(top=[cid(13,2)], middle=[cid(8,2)], discard=cid(12,2))),
    ("C good Qd→Top, 8d→Mid",               dict(top=[cid(12,2)], middle=[cid(8,2)], discard=cid(13,2))),
]
scores2 = [run_case(lbl, top_b2, mid_b2, bot_b2, deal2, kw) for lbl, kw in acts2]
if scores2[0] < max(scores2[1], scores2[2]):
    print("  ✓ BAD action correctly demoted")
else:
    print("  ✗ BAD action still wins — guard not working!")

print()

# ============================================================
# Case 3: seed436669503-hand2 at Round-3.
# After R2: T=[Td], M=[8c,7s,7h] (pair 7s), B=[6h,6d,3d,4d,4h] FULL (two pair 66+44).
# Deal: [3s, 3c, Qc].
# BAD: 3s+3c → Middle (two pair 77+33, which beats bottom two pair 66+44 = foul).
# GOOD: Q→Top, one 3→Mid (kicker), discard other 3.
# total placed_before = 1+3+5 = 9 → is_round3 = True
# ============================================================
print("=== Case 3: two-pair 77+33 in Middle vs full two-pair 66+44 bottom ===")
top_b3 = [cid(10,2)]                         # T♦
mid_b3 = [cid(8,3), cid(7,0), cid(7,1)]     # 8♣ 7♠ 7♥
bot_b3 = [cid(6,1), cid(6,2), cid(3,2), cid(4,2), cid(4,1)]  # 6♥ 6♦ 3♦ 4♦ 4♥ FULL
deal3  = [cid(3,0), cid(3,3), cid(12,3)]    # 3♠ 3♣ Q♣

acts3 = [
    ("A BAD  3s+3c→Mid (77+33 > 66+44 foul)", dict(top=[], middle=[cid(3,0), cid(3,3)], discard=cid(12,3))),
    ("B good Qc→Top, 3s→Mid (kicker)",         dict(top=[cid(12,3)], middle=[cid(3,0)], discard=cid(3,3))),
    ("C good 3s→Top, Qc→Mid (kicker)",         dict(top=[cid(3,0)], middle=[cid(12,3)], discard=cid(3,3))),
]
scores3 = [run_case(lbl, top_b3, mid_b3, bot_b3, deal3, kw, verbose=True) for lbl, kw in acts3]
if scores3[0] < max(scores3[1], scores3[2]):
    print("  ✓ BAD action correctly demoted")
else:
    print("  ✗ BAD action still wins — guard not working!")
