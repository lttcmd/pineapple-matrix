# 1v1 Pineapple Open‑Face Chinese Poker (OFC) — Rules & Scoring

This document summarizes the core rules for a **1v1 Pineapple OFC** match: dealing, rounds, placement rules, fouls, and scoring. It’s written to match typical Pineapple OFC used in most head‑to‑head play. If your house rules differ, adjust the relevant sections.

---

## Overview

- Two players build **three poker hands** (rows) face‑up:
  - **Top**: 3 cards
  - **Middle**: 5 cards
  - **Bottom**: 5 cards
- The strength must be ordered:
  - **Bottom ≥ Middle ≥ Top**
- All cards are dealt face‑up and placed immediately into a row (no hidden cards).

---

## Dealing & Rounds (Pineapple format)

**Round 0 (Initial Deal):**
- Each player is dealt **5 cards** face‑up.
- Place all 5 into the board (Top/Middle/Bottom), respecting row caps (3/5/5).

**Rounds 1–4 (Pineapple Draw):**
- Each round, each player receives **3 cards** face‑up.
- You must **discard 1** and **place 2** on your board.
- Continue until all rows are filled (13 total cards placed).

Total cards placed: 13 (3 top + 5 middle + 5 bottom).  
Total cards seen: 5 + 4×3 = 17 (you discard 4 total).

---

## Hand Strength (Row Order)

At showdown:
1. **Top** is a 3‑card poker hand (only high‑card, pair, or trips).
2. **Middle** and **Bottom** are 5‑card poker hands.
3. You must satisfy **Bottom ≥ Middle ≥ Top** by poker hand ranking.

If you violate the order, you **foul** (see below).

---

## Fouls

A **foul** happens if your rows are not in non‑decreasing strength:

```
Bottom >= Middle >= Top
```

If you foul:
- You **lose the hand** (automatic loss), and
- Your opponent typically gets a **scoop** (all 3 rows win) plus royalties.

---

## Scoring (Head‑to‑Head)

Each row is compared between players:
- **Win a row**: +1 point
- **Lose a row**: −1 point
- **Tie**: 0 points

### Scoop
If you win **all 3 rows**, you get a **scoop bonus**:
- **+3 extra points** (standard)

### Total Points
```
row_wins + scoop_bonus + royalties
```

---

## Royalties (Bonuses for Strong Hands)

Royalties are bonus points for strong rows, **added on top** of row wins/losses.

> Royalties are counted only for **non‑fouling** boards.

### Top (3‑card hand)
Typical royalties:
- **66** = +1
- **77** = +2
- **88** = +3
- **99** = +4
- **TT** = +5
- **JJ** = +6
- **QQ** = +7
- **KK** = +8
- **AA** = +9
- **Trips**:  
  - **222** = +10  
  - then +1 per rank up to  
  - **AAA** = +22

### Middle (5‑card hand)
Typical royalties:
- **Trips** = +2
- **Straight** = +4
- **Flush** = +8
- **Full House** = +12
- **Quads** = +20
- **Straight Flush** = +30

### Bottom (5‑card hand)
Typical royalties:
- **Straight** = +2
- **Flush** = +4
- **Full House** = +6
- **Quads** = +10
- **Straight Flush** = +15

*(These are standard OFC Pineapple values; if you use a different table, update this section.)*

---

## Fantasy Land (optional, common rule)

Many Pineapple OFC games include **Fantasy Land (FL)**:
- If you finish a hand with **Top = QQ+ or Trips**, you enter FL next hand.
- In FL, you are dealt **14 cards** at once, place **13**, and discard **1**.

Rules for **staying** in FL can vary (e.g., set/straight/flush in middle/bottom).  
If your implementation includes FL, document your exact trigger and stay rules.

---

## Example Scoring

Player A wins **Top** and **Middle**, loses **Bottom**:
- Row points: +1 (top) +1 (middle) −1 (bottom) = **+1**
- No scoop
- Add royalties (A’s top/mid/bot bonuses − B’s bonuses)

Final score = row points + scoop + royalties.

---

## Summary Cheat‑Sheet

- **Deal 5** → place all
- **4 more rounds**: deal 3 → **discard 1** → place 2
- **Order**: Bottom ≥ Middle ≥ Top
- **Score**: row wins/losses + scoop + royalties
- **Foul** = automatic loss + opponent scoop
- **Fantasy Land** (if enabled): QQ+ or trips on top

