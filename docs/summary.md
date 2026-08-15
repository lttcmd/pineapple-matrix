# Round0 / Round1 / Round2 dealing + evaluation scripts (project reference)

This file is a **working reference** for how “dealing” works for Round 0/1/2 in this repo, and how we **evaluate** solver behavior against your labeled feedback JSONL datasets under `runs/`.

## Quick glossary

- **Rows**: `top` (cap 3), `middle` (cap 5), `bottom` (cap 5).
- **Card ids**: integers `0..51` (see `backend/poker/cards.py`).
- **Deal-3 rounds**: a 3-card deal where we **place 2** and **discard 1** (Pineapple).

## Round 0 (initial 5) “dealing” / decision

- **Module**: `backend/poker/round0_deal.py`
- **What Round 0 handles**:
  - **Input**: exactly **5 distinct** card ids (`dealt5`)
  - **Output**: a placement assigning each of the 5 cards into `top/middle/bottom` under caps **(3/5/5)**.
  - **No discards** in Round 0.

### How Round 0 “dealing” is represented

There is no `deal_round0()` here; Round 0 assumes you already have the initial 5 cards and focuses on **solving the placement** problem.

### How Round 0 placement is chosen

- `enumerate_round0_placements(cards5)` enumerates all row-assignments (effectively \(3^5 = 243\) assignments) and filters by caps.
- `score_round0_placement(cards5, placement)` computes an interpretable score with:
  - **Hard rejects** (return `REJECT_SCORE`) for things that are basically never allowed (e.g. Top pair/trips).
  - **Soft penalties/bonuses** that encode your “pro opening” preferences (shape, flush/straight plan preservation, FL-mode preferences, etc).
- `solve_round0(cards5, top_k=10)` scores all placements, sorts, returns:
  - best placement
  - a breakdown object
  - `top_candidates` (JSON-friendly list with per-term scores + diagnostics)

## Round 1 dealing / decision (deal 3, place 2, discard 1)

- **Module**: `backend/poker/round1_deal.py`
- **Deal function**: `deal_round1(top, middle, bottom, discard, seed) -> [cid, cid, cid]`
  - Builds the remaining deck from all **used** cards: `top + middle + bottom + discard`
  - Uses deterministic RNG: `random.Random(seed & 0xFFFFFFFF)`
  - Samples **3** from the remaining deck (`rng.sample(deck, 3)`)

### How Round 1 actions are chosen (solver)

`solve_round1(top, middle, bottom, discard, deal, top_k=10)`:

- Enumerates all legal actions for the deal via `backend/poker/synergy.py`:
  - An action = choose discard (1) + choose placements of the remaining cards into rows under caps.
  - Implemented by `enumerate_deal_actions(...)`.
- Scores each action with:
  1) **Shared action scoring**: `synergy._score_deal_action(...)`
  2) **Round 1-specific tweaks**: `_round1_adjustments(...)`
- Returns the top-k `Round1Candidate`s, each with:
  - `place_top`, `place_middle`, `place_bottom`, `discard_card`
  - final `score`
  - `terms` dict that always includes `"base"` plus any active Round1 adjustment terms

### What Round 1’s tweaks mainly enforce

The Round 1 adjustment block is intentionally opinionated. Key themes:

- **Don’t close Bottom too quickly** by dumping 2 cards into Bottom unless it creates a **strong draw** (4-flush or 4-straight with 1 slot left) or a clearly strong made upgrade.
- **Strongly prefer completing a Bottom 4-flush now** if possible.
- **Prefer extending Bottom flush engines** (especially Bottom starting as a 3-flush).
- **Reward stabilizing Middle** (making pair/trips/two-pair patterns) to reduce later foul risk.
- **Various “notes-driven” placement preferences** captured as explicit bonuses/penalties with names like:
  - `r1_bottom_extend_3flush_to_4flush_bonus`
  - `r1_bottom_kill_3flush_with_offsuit_pen`
  - `r1_bottom_complete_4flush_now_bonus`
  - `r1_middle_make_pair_bonus`, etc.

## Round 2 dealing / decision (deal 3, place 2, discard 1)

- **Module**: `backend/poker/round2_deal.py`
- **Deal function**: `deal_round2(top, middle, bottom, discard, seed) -> [cid, cid, cid]`
  - Same style as Round 1: remaining-deck sampling using `seed & 0xFFFFFFFF`

### How Round 2 actions are chosen (solver)

`solve_round2(top, middle, bottom, discard, deal, top_k=10)` mirrors Round 1:

- Enumerate actions via `synergy.enumerate_deal_actions(...)`
- Base score via `synergy._score_deal_action(...)`
- Apply `_round2_adjustments(...)`
- Return top candidates with `terms` containing `"base"` plus round2-specific terms.

### What Round 2’s tweaks mainly enforce

Round 2 is later in the hand, so it heavily emphasizes:

- **Foul-avoidance** (penalize building Top strength while Middle stays a weak high-card line late).
- **Complete Bottom 4-flush immediately** (huge bonus; huge penalty if skipped without a narrow exception).
- **Preserve Bottom 4-straight potential** when a 4-card draw is present with 1 slot left.
- **Stabilize Middle** (pair/trips/two-pair bonuses are stronger than Round 1).
- **Fantasy Land is opportunistic**:
  - reward completing QQ+/KK+/AA pair on Top
  - penalize closing Top’s last slot in a way that blocks an FL shot when Top is already seeded with Q/K/A

## Shared deal-action enumeration + base scoring (Round 1/2)

Everything shared by Round 1 and Round 2 lives in:

- **Module**: `backend/poker/synergy.py`

Key pieces:

- **Action space**: `enumerate_deal_actions(...)`
  - Handles partial “already resolved” deals by allowing overlap between `deal` and existing board/discard.
- **Base scoring**: `_score_deal_action(...)`
  - Starts from `evaluate_board(top, middle, bottom)` (heuristic board evaluator)
  - Applies:
    - discard penalties (`_discard_penalty`)
    - top-lock penalties (`_top_lock_penalty`)
    - “top opening discipline” (`_top_opening_penalty`)
    - bottom “junk fill” discipline (`_bottom_junk_fill_penalty`)
    - opportunity-cost coupling based on per-card marginals (`_compute_marginals_for_deal`) scaled by `_stage_lambda(placed_total)`
    - late “bottom rescue” gating penalties (don’t improve Middle while leaving Bottom dead late)

This is the “base” that Round 1 and Round 2 then nudge with their own adjustment terms.

## Feedback datasets (what eval scripts read)

Under `runs/`:

- `runs/round0_feedback.jsonl`
  - Each line is a JSON object containing at least:
    - `dealt5`: list of 5 card ids
    - `chosen`: placement `{top:[...], middle:[...], bottom:[...]}`
    - optional `acceptable`: list of acceptable placements
    - optional `note`
- `runs/round1_feedback.jsonl` and `runs/round2_feedback.jsonl`
  - Each line contains a “board before” + a 3-card deal + a labeled chosen/acceptable action.
  - The eval scripts accept multiple key names (they look for `board` or `board_before`, and `deal3` or `deal` or `deal_cards`).

## Evaluation scripts (score + rank agreement)

### Round 0 evaluation

- **Script**: `scripts/eval_round0_feedback.py`
- **What it does**:
  - Reads `runs/round0_feedback.jsonl`
  - For each case, runs `solve_round0(dealt5, top_k=25)`
  - Computes:
    - exact match: `best == chosen` (or `best == best_acceptable` if `acceptable` exists)
    - whether chosen/acceptable appears in top-10 / top-25
    - prints worst disagreements + “uncertain” cases (small best-vs-2nd margin)
- **How it handles acceptables**:
  - If `acceptable[]` exists, it treats *any* acceptable placement as success and reports the best-ranked / best-scoring acceptable.
  - If an acceptable placement isn’t in the initial `top_k`, it reruns with `top_k=232` to cover the full space.

### Round 1 evaluation

- **Script**: `scripts/eval_round1_feedback.py`
- **What it does**:
  - Reads `runs/round1_feedback.jsonl`
  - For each case, runs `solve_round1(..., top_k=max(60, requested_k))` (60 typically covers the full action space)
  - Compares best action against `acceptable` (or `chosen`) and reports rank and summary metrics.

### Round 2 evaluation

- **Script**: `scripts/eval_round2_feedback.py`
- Same idea as Round 1, but calling `solve_round2(...)` and reading `runs/round2_feedback.jsonl`.

## Rule-report scripts (why mismatches happen)

These are “debug/diagnostics” scripts that bucket mismatches and show which named terms are driving them.

- **Round 0**: `scripts/rule_report_round0_feedback.py`
  - If solver best is not in acceptable set:
    - compares solver best vs highest-scoring acceptable (under current scoring)
    - prints term deltas (`s_shape`, `s_bottom_plan`, `s_middle_plan`, `s_top_trash`, `s_steal`, `s_order`)
    - emits simple “hint” buckets (e.g., low-connector-in-middle patterns, suited3-bottom patterns, FL-mode patterns).

- **Round 1**: `scripts/rule_report_round1_feedback.py`
  - Builds candidates via `solve_round1(..., top_k=60)`, compares best vs best acceptable, prints deltas for key Round1 adjustment terms (plus `base`), and emits hint buckets (3-flush engine, closing Bottom too fast, etc.).

- **Round 2**: `scripts/rule_report_round2_feedback.py`
  - Same pattern as Round 1, but focusing on Round2 adjustment terms (foul-risk penalties, complete-4flush terms, FL terms, etc.).

## Extra Round 2 mismatch inspector (human-readable cards)

- **Script**: `scripts/inspect_round2_mismatches.py`
- **What it does**:
  - Prints mismatches with pretty card formatting (e.g. `As`, `Td`) and dumps top candidates with scores/terms so you can see “nearby” actions.

## How to run the eval + reports (from repo root)

```powershell
python scripts/eval_round0_feedback.py
python scripts/rule_report_round0_feedback.py

python scripts/eval_round1_feedback.py
python scripts/rule_report_round1_feedback.py

python scripts/eval_round2_feedback.py
python scripts/rule_report_round2_feedback.py
python scripts/inspect_round2_mismatches.py
```

