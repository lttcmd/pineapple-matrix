## Pineapple OFC scoring (single-player royalties)

This repo uses the standard Pineapple Open Face Chinese Poker royalty tables for **middle**, **bottom**, and **top**.

Notes:
- **Score (single-player)** = **total royalties** (top + middle + bottom).
- If the board **fouls** (ordering invalid), score is **-6**.
- Ordering rule: **bottom > middle > top** (by hand strength).

Source of truth in this repo:
- `include/Rules.hpp` (C++ constants)
- `cpp/ofc_score.cpp` and `ofc_scoring.py` (matching implementations)

---

## Foul penalty

| Result | Score |
|---|---:|
| Fouled board | **-6** |

---

## Middle row royalties (5 cards)

| Hand (middle) | Royalties |
|---|---:|
| Straight | 4 |
| Flush | 8 |
| Full house | 12 |
| Quads | 20 |
| Straight flush | 30 |
| Royal flush | 50 |
| Trips | 2 |

Notes:
- Pairs / two-pair / high-card in the middle do **not** earn royalties.

---

## Bottom row royalties (5 cards)

| Hand (bottom) | Royalties |
|---|---:|
| Straight | 2 |
| Flush | 4 |
| Full house | 6 |
| Quads | 10 |
| Straight flush | 15 |
| Royal flush | 25 |

Notes:
- Trips in the bottom do **not** earn royalties (trips royalty is middle-only here).

---

## Top row royalties (3 cards)

### Pairs (77+ requested)

| Top pair | Royalties |
|---|---:|
| 77 | 2 |
| 88 | 3 |
| 99 | 4 |
| TT | 5 |
| JJ | 6 |
| QQ | 7 |
| KK | 8 |
| AA | 9 |

Notes:
- In the canonical rules implementation, **66 also scores 1** royalty, but this table starts at **77** per your request.

### Trips (222 up to AAA)

| Top trips | Royalties |
|---|---:|
| 222 | 10 |
| 333 | 11 |
| 444 | 12 |
| 555 | 13 |
| 666 | 14 |
| 777 | 15 |
| 888 | 16 |
| 999 | 17 |
| TTT | 18 |
| JJJ | 19 |
| QQQ | 20 |
| KKK | 21 |
| AAA | 22 |

