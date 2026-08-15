## Pineapple Matrix — Heuristics Handover (Updated 2026-01-10)

This file is the **single handover snapshot** for the current Pineapple OFC solver: what’s implemented, where the logic lives, and what still needs work.

### Current goal
- **Primary**: keep fouls low (target **10–20%**) while still chasing **royalties / Fantasy Land**
- **Important**: keep **heatmap** and **autoplace** consistent (no “two value systems” divergence)

---

## What’s working (today)

### Web apps
- **Main solver UI**: `frontend/`
  - `/heatmap3` (deal-mode heatmaps) + `/autoplace` (place2 + discard1)
  - **Deal round cards** (deal only) + **Deal + auto** (apply recommendation)
  - **Unified log textarea** with full state dump (copyable)
  - Final scoring via `/score` once board is complete
- **Fantasy Land mini-app**: `frontend_fl/` + `/fl/solve`
  - Select 14 cards → brute-force best non-foul arrangement maximizing royalties

### Backend logic (decision-making)
- **Round 0 opening**: `backend/poker/initial5.py`
  - Implements the Round-0 doctrine (top discipline, keep suited/connected groups, allow empty Top)
  - Used by `/round0/deal` and the simulator
- **Rounds 1–4 board evaluator**: `backend/poker/heuristic.py`
  - `evaluate_board(top, middle, bottom)` is the core board-value function (partial boards)
  - Includes plan preservation + stage awareness + ordering safety terms
- **Deal-action enumerator + heatmaps + autoplace**: `backend/poker/synergy.py`
  - **Deal-mode combined-action scoring** (prevents “pick best card then block with second best”)
  - **Discard protection** and **bottom rescue gating** to reduce `bot<=mid` fouls
  - **NEW discipline terms**:
    - `_top_opening_penalty`: prefer leaving Top empty early unless the first Top card is J/Q/K/A
    - `_bottom_junk_fill_penalty`: when Bottom already has a pair and still has space, avoid “junk fill” that doesn’t advance pair/flush/straight
  - **IMPORTANT REFACTOR (today)**: one shared scoring function:
    - `_score_deal_action(...)` is now the **single source of truth** used by both `/autoplace` and deal-mode `/heatmap3`

### Simulator
- **Self-play**: `backend/poker/simulate.py`
  - **IMPORTANT REFACTOR (today)**: simulator decisions for streets 1–4 now call the same `/autoplace` module (`compute_auto_place`) so the sim measures the same policy as the UI
  - Added `PolicyConfig` to avoid hardcoded parameters and reduce drift
  - Supports `--strict-late-dead` and `--dead-lambda` CLI flags to match UI settings

---

## How the deal decision is scored (the “truth”)

When a 3-card deal is active, we enumerate all legal actions (place2 + discard1) and score them with:
- `evaluate_board(new_top, new_mid, new_bot)`
- minus `_discard_penalty(...)`
- minus `_top_lock_penalty(...)` (avoid early Top lock / Top overbuild)
- minus `_top_opening_penalty(...)` (don’t start Top with junk early)
- minus `_bottom_junk_fill_penalty(...)` (don’t waste Bottom slots when it already has value)
- minus opportunity-cost coupling (`opp_lambda`) using per-deal marginals
- minus late-game “bottom rescue gating” (don’t feed Middle late if Bottom can’t catch up)

This is implemented in `backend/poker/synergy.py` as `_score_deal_action(...)` and used by:
- `compute_auto_place()` (API `/autoplace`)
- `compute_heatmap_triple()` when `len(deal)==3` (API `/heatmap3`)

---

## Tuning knobs (what matters)

### Deal-mode rollouts (optional; only in `/autoplace`)
- `rollout_n`: small number like 10–40
- `rollout_top_k`: 6–12
- `foul_lambda`: penalty weight for foul probability

### “Late strict dead-mode” (UI toggle + backend)
- `strict_late_dead`: when ON, late game rollouts treat fouls as catastrophic
- `dead_lambda`: extra penalty added on top of `foul_lambda` late (defaults ~60)

### Opportunity-cost coupling
- `opp_lambda` is stage-based (early/mid/late) via `_stage_lambda(...)` in `synergy.py`

---

## Latest simulation datapoint (policy = UI /autoplace)

Run: `runs/selfplay_20260110_hands100_seed45_autoplacealigned.jsonl`
- **Fouls**: 20%
- **Dominant foul type**: `bot<=mid` (still the main remaining failure mode)
- **RPH (nonfoul)**: ~1.33

Interpretation:
- Alignment is now correct (UI and sim measure the same policy).
- Fouls are in the acceptable band, but upside (RPH/FL%) is still volatile and needs tuning.

---

## Known issues / where to improve next

### 1) Remaining `bot<=mid` fouls are mostly “late Bottom didn’t get there”
The policy sometimes builds a real Middle (two pair / trips / flush) while Bottom ends as only a pair / weak two-pair.

Next improvements (highest ROI):
- Make the late-game “bottom rescue gating” more nuanced:
  - penalize Middle improvement **only** when Bottom has low ceiling (no pair and no live draw) and few slots
  - allow Middle upgrades if Bottom simultaneously improves or already has a strong ceiling

### 2) Upside recovery without reopening foul spikes
The new discipline terms prevent obvious blunders, but can also reduce upside if applied too strongly too early.

Next improvements:
- Stage-scale `_bottom_junk_fill_penalty` and `_top_opening_penalty` so they are milder early and strongest late.

### 3) Add targeted regression scenarios
Add a small list of “known bad” boards/deals and assert the chosen action (or at least ranking order) doesn’t regress.

---

## Commands

Simulator (policy = UI autoplace):

```bash
python -m backend.poker.simulate --hands 200 --seed 46 --rollouts 30 --rollout-top-k 8 --rollout-lambda 18 --out runs/selfplay_tmp.jsonl
python -m backend.poker.analyze_fouls runs/selfplay_tmp.jsonl
```

Enable late strict dead-mode:

```bash
python -m backend.poker.simulate --hands 200 --seed 46 --rollouts 30 --rollout-top-k 8 --rollout-lambda 18 --strict-late-dead --dead-lambda 60 --out runs/selfplay_tmp_strict.jsonl
```
