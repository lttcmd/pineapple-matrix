# Handover: 1v1 Pineapple OFC Bot (Rules, Scoring, Learning Targets)

This handover explains the **1v1 Pineapple Open‑Face Chinese Poker** rules used in this project and how a classical self‑play bot should define its learning targets. It aligns with the current scoring implementation in `backend/poker/ofc_scoring.py`.

---

## Game Structure (1v1 Pineapple OFC)

### Board layout
- **Top**: 3 cards
- **Middle**: 5 cards
- **Bottom**: 5 cards

### Order constraint
At showdown, hand strength must satisfy:

```
Bottom > Middle > Top
```

If violated, the board is a **foul**.

### Rounds / Dealing
- **Round 0**: Deal 5 face‑up. Place all 5 into the board.
- **Rounds 1–4**: Deal 3 face‑up each round. **Discard 1**, place **2**.

Totals:
- Cards placed = 13
- Cards seen = 17 (4 discards)

---

## Scoring (Head‑to‑Head, with Royalties)

### Row wins
- Win a row: **+1**
- Lose a row: **−1**
- Tie: **0**

### Scoop
If a player wins all 3 rows:
- **+3** scoop bonus

### Fouls (head‑to‑head)
If one side fouls and the other doesn’t:
- Non‑fouling side gets **6 total** (3 rows + 3 scoop)
- Fouling side gets **0**

If both foul:
- Both totals are **0**

### Royalties (head‑to‑head)
Royalties are **added as a differential** between players:

```
royalty_delta = player_royalties - opponent_royalties
```

### Total (recommended)
```
total = row_total + scoop_bonus + royalty_delta
```

---

## Royalties (Tables in `ofc_scoring.py`)

### Top (3‑card)
Pairs start at **77** by default (`pairs_start_at_77=True`).

- **77** = +2
- **88** = +3
- **99** = +4
- **TT** = +5
- **JJ** = +6
- **QQ** = +7
- **KK** = +8
- **AA** = +9
- **Trips**: `222` = +10 up to `AAA` = +22

*(If `pairs_start_at_77=False`, 66 earns +1.)*

### Middle (5‑card)
- **Trips** = +2
- **Straight** = +4
- **Flush** = +8
- **Full House** = +12
- **Quads** = +20
- **Straight Flush** = +30
- **Royal Flush** = +50

### Bottom (5‑card)
- **Straight** = +2
- **Flush** = +4
- **Full House** = +6
- **Quads** = +10
- **Straight Flush** = +15
- **Royal Flush** = +25

---

## Foul Definition (Exact)

The foul test in `ofc_scoring.py`:
- Compare middle vs bottom as 5‑card hand ranks
- Compare top as a 3‑card hand encoded into a 5‑card‑comparable tuple

If:
- `bottom <= middle` **OR**
- `middle <= top`

then **foul**.

---

## What a Classical 1v1 Bot Should Learn

The bot’s objective depends on which scoring you want to optimize.

### Recommended objective (rows + scoop + royalties)
Optimize **rows + scoop + royalties**:

```
reward = row_total + scoop + (player_royalties - opponent_royalties)
```

This pushes the bot to build **higher‑royalty hands**, especially in middle/bottom.

---

## Learning Targets by Phase (Practical Guidance)

### Round 0 (initial 5)
Key tradeoffs:
- Preserve **bottom potential** (strongest row, highest foul risk)
- Keep **middle not too strong** relative to bottom
- Avoid **top forcing** that breaks order later

Learning signal:
- High foul penalties on future completions
- Reward for early structure that stays order‑safe

### Rounds 1–3 (middle game)
Key tradeoffs:
- Continue building bottom strength without over‑blocking middle
- Track **remaining slots** and future viability
- Discard strategically to avoid crippling order

Learning signal:
- Row win probability from current board + remaining cards
- Predicted foul risk at end

### Round 4 (final)
Key tradeoffs:
- Exact row ordering (avoid foul)
- Maximize row wins and royalty if enabled

Learning signal:
- Deterministic final score (no further uncertainty)

---

## Suggested Reward Weights (if shaping)

If you need a shaped reward during training:

- **Foul penalty**: very large negative (e.g., −6 or worse)
- **Row win**: +1 (match scoring)
- **Scoop**: +3
- **Royalties**: add directly if you want full OFC behavior

Optional intermediate shaping (careful):
- Small bonus for bottom structural strength
- Small penalty for order violations risk (estimated)

---

## Code References

- Scoring / foul rules: `backend/poker/ofc_scoring.py`
- Hand rank evaluation: `backend/poker/eval5.py`
- Round‑0 heuristic logic (current): `backend/poker/round0_deal.py`
- Round‑1–4 logic (current): `backend/poker/round1_deal.py` … `round4_deal.py`

