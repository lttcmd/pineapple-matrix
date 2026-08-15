# Scoring / Value Definition (Card Synergy Matrix)

This document defines exactly how the prototype assigns a numeric value to **each candidate card** given a selected set of 0–4 cards.

The system is **not** a GTO solver. It is an *intuition / feature generator* that ranks candidate cards by:
- likelihood of producing good 5-card poker outcomes, and
- the *strength within a category* (e.g., A-high > K-high; K-high flush > J-high flush; higher straights beat lower straights).

---

## Inputs / Card Representation

- A card is represented by an integer id `0..51`.
- Mapping:
  - `suit = card_id // 13` in `0..3`
  - `rank_idx = card_id % 13` in `0..12`
  - `rank = rank_idx + 2` in `2..14` (where 14 = Ace)

This is implemented in `backend/poker/cards.py`.

---

## Problem Setup (per request)

Request payload:

```json
{ "selected": [12, 25, 37], "n": 1000 }
```

- `selected`: 0–4 unique card ids.
- `n`: Monte Carlo samples per candidate (default 1000).

For every **candidate card** `c` in the 52-card deck:
- if `c` is in `selected`, the card is disabled and returned as `null`
- otherwise we score the **base** set:
  - `base = selected + [c]`

The output is a score for every non-selected `c`.

---

## Monte Carlo over 5-card outcomes

We treat the scoring as “Texas baseline” 5-card completion:

- Let `k = len(base)` (1..5)
- Draw `need = 5 - k` cards uniformly at random without replacement from the remaining deck.
- Evaluate the final 5-card hand.
- Repeat `n` times.

This estimates:
- `P(final_hand_class = X)` for each hand class `X`
- plus an expected *tie-break strength* statistic (explained below)

### Determinism
Sampling is made deterministic per `(base, n)` via a stable seed derived from `sorted(base)` and `n`.

### Caching
Results are cached in-memory keyed by `(tuple(sorted(base)), n)` to avoid recomputation when the UI repeats states.

---

## Hand Evaluation (class + tie-break strength)

The evaluator classifies each 5-card hand into one of:

1. `high_card`
2. `pair`
3. `two_pair`
4. `trips`
5. `straight`
6. `flush`
7. `full_house`
8. `quads`
9. `straight_flush`

In addition, it computes a **tie-break tuple** that orders hands *within the same class* the same way poker does.

Examples:
- High card: `(A, Q, 9, 6, 2)` beats `(K, Q, 9, 6, 2)`
- Straight: 9-high straight beats 8-high straight
- Flush: K-high flush beats J-high flush

Implementation:
- `backend/poker/eval5.py`:
  - `rank5_ids(card_ids) -> (hand_class, HandRank)`
  - `HandRank` contains:
    - `category` (0..8) where higher is better
    - `tb5` a padded 5-tuple of ranks
    - `tb_scalar` a base-15 encoding of `tb5` so it is comparable

### Kicker strength statistic: `tb_norm`
Per Monte Carlo sample we compute a tie-break scalar `tb_scalar` (larger means better).

We aggregate over samples:

\[
tb\_norm(base) = \mathbb{E}[tb\_scalar] / tb\_max
\]

where `tb_max` is the maximum possible `tb_scalar` for a 5-tuple of ranks (using base 15).

So:
- `tb_norm` is in approximately `[0, 1]`
- higher `tb_norm` means “on average, higher kickers / higher straights / higher flush ranks”

This is how the scorer captures:
- Ace-high vs King-high when no made hand occurs
- K-high flush vs J-high flush
- 9 completing a 5-6-7-8 straight being better than 4 (though both can still be good)

---

## Feature Probabilities from Final Hand Classes

We compute derived “potential” probabilities from the final 5-card class probabilities:

- `pair` feature:
  - \(P(pair) + P(two\_pair) + P(trips) + P(full\_house) + P(quads)\)
- `trips` feature:
  - \(P(trips) + P(full\_house)\)
- `straight` feature:
  - \(P(straight) + P(straight\_flush)\)
- `flush` feature:
  - \(P(flush) + P(straight\_flush)\)
- `fullhouse` feature:
  - \(P(full\_house)\)
- `quads` feature:
  - \(P(quads)\)

These are used because the “goal” is *hand potential* rather than exact expected value in a full game tree.

---

## Gap penalty (connectedness heuristic)

We add a small penalty for rank “gappiness” in the base set:

- Let `ranks = sorted(unique ranks in base)`
- `span = max(ranks) - min(ranks)`
- `ideal_span = len(ranks) - 1`
- `extra = max(0, span - ideal_span)`
- `gap_penalty = extra / 12`

This encourages connected cards (straight-ish structure) and discourages very spread-out ranks.

---

## Raw synergy score (per candidate)

Weights are fixed constants (configurable in `Weights`).

Current weights live in `backend/poker/synergy.py`:
- `w_pair`
- `w_trips`
- `w_straight`
- `w_flush`
- `w_fullhouse`
- `w_quads`
- `w_gap_penalty`
- `w_kicker` (tie-break/kicker strength)

Raw score:

\[
\begin{aligned}
raw(base) =
&\; w_{pair}\cdot P_{pair}
 + w_{trips}\cdot P_{trips}
 + w_{straight}\cdot P_{straight}
 + w_{flush}\cdot P_{flush} \\\\
&+ w_{fullhouse}\cdot P_{fullhouse}
 + w_{quads}\cdot P_{quads}
 - w_{gap}\cdot gap\_penalty(base)
 + w_{kicker}\cdot tb\_norm(base)
\end{aligned}
\]

Where `P_*` are the derived feature probabilities above.

---

## Mean-centering (“+EV” style)

The raw scores are then mean-centered across all candidates in the request (excluding selected cards):

\[
ev(c) = raw(selected + c) - \text{mean}_{c'} raw(selected + c')
\]

This makes the score behave like “better/worse than average for this selection”.

---

## Final output normalization (0.000–1.000)

The value shown in the UI and returned as `values[card_id]` is normalized per request:

\[
norm(c) =
\begin{cases}
0.5, & \text{if } \max(ev)=\min(ev) \\\\
\dfrac{ev(c) - \min(ev)}{\max(ev) - \min(ev)}, & \text{otherwise}
\end{cases}
\]

Properties:
- Always in `[0, 1]`
- `1.000` is the best candidate for the current selection
- `0.000` is the worst candidate for the current selection
- Values are **relative to the selection**; they are not globally comparable across different selections.

---

## Breakdown fields (for debugging / tooltips)

For each card id, the API returns a `breakdown` object containing:
- `score`: the displayed normalized score (0..1)
- `gap_penalty`: gap penalty term for that candidate
- `probs`: a dict including:
  - `pair`, `trips`, `straight`, `flush`, `fullhouse`, `quads`
  - `class_*` probabilities for each final class (debug)
  - `tb_norm` (expected kicker strength statistic)
  - `raw_score` (raw score before mean-centering)
  - `ev_score` (mean-centered score before normalization)
  - `norm_score` (same as `score`, included for clarity)

---

## Notes for Porting into a Bot Repo

If you embed this module directly:
- Copy `backend/poker/` into your bot’s package
- Update imports (`backend.poker...` → your package path)
- Add `pydantic>=2` to dependencies

For model-free usage (no Pydantic), you can also:
- replace `HeatmapRequest` with a plain dict/kwargs
- return plain python dicts instead of Pydantic models

