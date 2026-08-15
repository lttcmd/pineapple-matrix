## Steps: How the bot selects cards + placements (Round 0 → Round 4)

This file is the “mechanical checklist” of what the code does to pick placements.
It focuses on the real call chain and scoring functions used today.

---

## Round 0 (initial 5 cards)

**Entry point (API):** `POST /round0/deal` → `backend/main.py` → `choose_initial5_fast()` or `choose_initial5_with_rollouts()` in `backend/poker/simulate.py`.

### step1) Deal 5 unique cards
- Backend shuffles a full 52-card deck and takes `dealt5 = deck[:5]`.

### step2) Enumerate *all* legal Round-0 placements (232)
- `simulate._enumerate_initial5_actions(dealt5)` assigns each of the 5 cards to one of `top/middle/bottom`
- Filters out assignments that overflow row caps (`top<=3, middle<=5, bottom<=5`).
- No discard exists in Round 0.

### step3) Score each placement using the Round-0 specialized heuristic
- `initial5.score_initial5_placement(dealt5, action)` returns a float score.
- This heuristic is “Round-0 doctrine” (examples):
  - keep trips together (bottom)
  - no pair on top
  - avoid suited/connected value on top
  - reward 4-to-a-flush on bottom, keep suited clusters together
  - reward coherent distributions like (1,2,2), (0,2,3), (0,1,4)

### step4) Pick the best placement (fast mode)
- `choose_initial5_fast()` selects the action with max `score_initial5_placement`.

### step5) (Optional) Rollouts for Round 0
If `n_rollouts > 0`:
- `choose_initial5_with_rollouts()`:
  - sorts all 232 actions by `score_initial5_placement`
  - keeps top-K (`rollout_top_k`)
  - for each candidate, runs `simulate._rollout_eval_action(...)`
    - samples future 3-card rounds from the remaining deck
    - plays the rest of the hand using the same policy used in later rounds (`compute_auto_place`), but with **nested rollouts disabled** during the rollout
    - computes:
      - `exp_score` (average final score)
      - `foul_rate`
      - `utility = exp_score - foul_lambda * foul_rate`
  - picks the action with highest `utility`

### step6) Return placement (and rollout metrics if used)
- API returns `place_top/place_middle/place_bottom`
- In rollout mode it also returns EV-ish metrics (`exp_score`, `foul_rate`, `utility`).

---

## Round 1 (first 3-card deal after Round 0)

**Entry point (API):** `POST /autoplace` → `backend/poker/synergy.py::compute_auto_place()`

### step1) Validate inputs
- Board cards must be globally unique across `top/middle/bottom/discard`.
- `deal` must be exactly 3 unique cards.
- Overlap between `deal` and board is allowed (it means the user already placed/discarded a dealt card).

### step2) Resolve “what’s left to do” for this deal
- `_resolve_deal_state(...)` returns:
  - `remaining` deal cards not already used
  - `place_needed` (how many more cards must be placed from this deal)
  - `discard_needed` (whether a discard is still needed)

### step3) Enumerate all legal actions (place 2 + discard 1)
- `enumerate_deal_actions(...)` generates every `DealAction` consistent with:
  - placing the required number of cards into rows without overflow
  - discarding the required number of cards

### step4) Compute “opportunity-cost” marginals (per card, per row)
- `_compute_marginals_for_deal(...)` computes marginal value of placing each deal card into each row:
  - `marginal[row][card] = evaluate_board(board + card_to_row) - evaluate_board(board)`
- `_stage_lambda(placed_total)` decides how strongly to apply this (early > mid > late).

### step5) Score every action with the shared action scorer (single source of truth)
- For each action, `compute_auto_place()` calls `_score_deal_action(...)`.
- `_score_deal_action(...)` does:
  - apply action → `new_top/new_mid/new_bot (+ new_discard)`
  - base score: `evaluate_board(new_top, new_mid, new_bot)`
  - subtract `_discard_penalty(discard_card, new_top, new_mid, new_bot)` (if discarding)
  - subtract `_top_lock_penalty(...)` (don’t create top pair/trips early; don’t over-fill top)
  - subtract `_top_opening_penalty(...)` (don’t start top with junk early)
  - subtract `_bottom_junk_fill_penalty(...)` (don’t waste bottom slots with “non-advancing” junk when bottom already has value)
  - subtract `opp_lambda * opportunity_cost` (placing a card in a row where it was much better elsewhere)
  - apply late “bottom rescue gating” penalty (late: don’t strengthen middle if bottom is dead and the action doesn’t improve bottom)

### step6) Choose the best heuristic action
- Actions are sorted by `_score_deal_action` score; best is current winner.

### step7) (Optional) Risk-gated rollouts (top-K only)
If `rollout_n > 0`:
- only consider the top-K heuristic actions (`rollout_top_k`)
- only rollout actions below a “certainty threshold” (varies by stage)
- compute rollout utility with `_rollout_utility_for_action(...)`:
  - simulates future deals to finish the hand
  - uses a **simpler** per-step policy inside rollouts (evaluate_board + discard penalty + top-lock penalty)
  - returns `utility, foul_rate, exp_score`
- **Late strict dead-mode**:
  - if `strict_late_dead` and we’re late (R3/R4 proxy), then rollout uses:
    - `foul_lambda_eff = foul_lambda + dead_lambda`
  - making fouls “catastrophic” in rollout selection late
- replace winner if rollout `utility` beats the current best score

### step8) Return the action
- Response is the chosen action: `place_top/place_middle/place_bottom/discard_card` + chosen score.

---

## Round 2 (second 3-card deal)

Same pipeline as Round 1:

### step1) Validate + resolve deal state
### step2) Enumerate all legal `DealAction`s
### step3) Compute marginals + stage opp-lambda
### step4) Score actions with `_score_deal_action(...)`
### step5) Pick best (optional rollouts)
### step6) Apply + return

What changes in practice is the **stage**:
- `placed_total` is larger, so `_stage_lambda` is smaller (less opp-cost pressure).
- rollout risk threshold changes slightly by stage.

---

## Round 3 (third 3-card deal)

Same pipeline as Round 1/2, but the “late game” behaviors start to matter more.

### step1) Validate + resolve deal state
### step2) Enumerate actions
### step3) Score with `_score_deal_action(...)` (late penalties/gating can apply)
### step4) Optional rollouts (late strict dead-mode can trigger here)
### step5) Choose + return

Key late-game mechanics:
- `_score_deal_action` late “bottom rescue gating” can penalize feeding middle if bottom is dead and doesn’t improve.
- If `strict_late_dead=true`, rollouts penalize fouls much harder (via `dead_lambda`).

---

## Round 4 (final 3-card deal)

Same pipeline, typically highest foul-risk because the board is near-locked.

### step1) Validate + resolve deal state
### step2) Enumerate remaining legal actions
### step3) Score with `_score_deal_action(...)`
### step4) Optional rollouts (usually most valuable here if enabled)
### step5) Choose + return

Important note:
- If the deal is already fully resolved (board/discard already contains the dealt cards), `/autoplace` returns a no-op action with the current board score.

---

## (UI) How heatmaps relate to placements

### No active deal (normal heatmap browsing)
- `POST /heatmap3` computes per-row heatmaps by:
  - trying “add card X to row Y”
  - scoring the resulting *board* with `evaluate_board`
  - normalizing to 0..1

### Active deal (3 cards)
- `POST /heatmap3` switches to “deal-mode heatmaps”:
  - for each deal card and each target row, it asks:
    - “What is the best full action (place2+discard1) *given that this card is forced into this row*?”
  - scores those best-actions using `_score_deal_action`
  - normalizes to 0..1

This is why deal-mode heatmaps are much closer to the actual `/autoplace` recommendation: they’re both evaluating **complete actions**, not isolated row placements.

