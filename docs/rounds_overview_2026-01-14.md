## Pineapple Matrix — Rounds Overview (Wednesday 14 Jan 2026)

This doc is a **round-by-round handover** for the Pineapple “OFC assistant” workstream: what each round means in the game, where the code for that round lives, how feedback is recorded and evaluated, and the current tuning status.

---

## OFC Pineapple: round rules (what we’re modeling)

- **Round 0 (opening)**: deal **5 cards**, place them across:
  - **Top**: up to 3 cards total
  - **Middle**: up to 5 cards total
  - **Bottom**: up to 5 cards total
- **Rounds 1–4**: each round deal **3 cards**, you **place 2** and **discard 1**.
- **End constraint (“don’t foul”)**: at showdown **Bottom > Middle > Top** in poker hand strength, otherwise the whole hand fouls.

In this repo, we’ve built **explicit per-round solvers** for **Round0–Round3** to support fast iteration + labeled feedback tuning.

---

## Two “solver stacks” in this repo (important distinction)

### A) Main teacher / autoplace policy (general-purpose)
- **Where**: `backend/poker/synergy.py`, `backend/poker/heuristic.py`
- **What it does**:
  - Enumerates legal actions for a 3-card deal (place2 + discard1)
  - Scores actions via partial-board heuristics + synergy shaping
  - Used by `/autoplace` and `/heatmap3` (deal-mode combined-action scoring)
- **Why it exists**: broad “play OFC” policy + heatmap UI, useful for self-play simulation and general strategy.

### B) Round-specific feedback solvers (Round0–Round3)
- **Where**:
  - `backend/poker/round0_deal.py`
  - `backend/poker/round1_deal.py`
  - `backend/poker/round2_deal.py`
  - `backend/poker/round3_deal.py`
- **What it does**:
  - Produces a ranked **top-K** list of candidate placements/actions
  - Scores with round-specific heuristics that we tune against **your labeled feedback**
- **Why it exists**: super fast loop to “make the solver agree with my choices” using data-driven heuristic shaping (without hardcoding specific cards).

This doc focuses on **(B)**, but references (A) where it overlaps (outs, common board constraints, etc.).

---

## Backend API endpoints (Round0–Round3)

All are defined in `backend/main.py`.

### Round 0
- **Solve**: `POST /round0/solve` (solve a specific dealt-5)
- **Deal**: `POST /round0/deal` (deal random 5 and return best placement; rollouts optional)
- **Feedback**: `POST /round0/feedback` → appends to `runs/round0_feedback.jsonl`

### Round 1
- **Deal**: `POST /round1/deal`
- **Solve**: `POST /round1/solve` (place2+discard1 on a 3-card deal)
- **Feedback**: `POST /round1/feedback` → appends to `runs/round1_feedback.jsonl`

### Round 2
- **Deal**: `POST /round2/deal`
- **Solve**: `POST /round2/solve`
- **Feedback**: `POST /round2/feedback` → appends to `runs/round2_feedback.jsonl`

### Round 3
- **Deal**: `POST /round3/deal`
- **Solve**: `POST /round3/solve`
- **Feedback**: `POST /round3/feedback` → appends to `runs/round3_feedback.jsonl`

---

## Frontend pages (Round0–Round3 feedback UI)

- **Round 0**: `frontend/round0.html` + `frontend/round0.js`
- **Round 1**: `frontend/round1.html` + `frontend/round1.js`
- **Round 2**: `frontend/round2.html` + `frontend/round2.js`
- **Round 3**: `frontend/round3.html` + `frontend/round3.js`

Round pages all support:
- Viewing a ranked candidate list (top ~10)
- Selecting **1–3 acceptable** candidates
- Saving a **note** (free text)
- Clicking **“None in top 9”** if none are acceptable (still saves a note)

**Round 3 page has multi-stage feedback**:
- You can switch “Feedback round” between **R0/R1/R2/R3**
- It will submit to the correct `/roundX/feedback` endpoint
- It shows a **Discard pile (Round 1 + Round 2)** panel to keep “dead cards” visible (important for outs reasoning).

---

## Feedback file formats + evaluation scripts

### Files (training data)
All live under `runs/`:
- `runs/round0_feedback.jsonl`
- `runs/round1_feedback.jsonl`
- `runs/round2_feedback.jsonl`
- `runs/round3_feedback.jsonl`

Each line is one JSON object with:
- The **board state** and **deal cards**
- Your **acceptable** placements/actions (1–3), and optional `chosen`
- `none_in_top9: true|false`
- `note` (string)

### Evaluation scripts (measure exact match + top-K)
All live under `scripts/`:
- `scripts/eval_round0_feedback.py`
- `scripts/eval_round1_feedback.py`
- `scripts/eval_round2_feedback.py`
- `scripts/eval_round3_feedback.py`

They compute:
- **Exact match**: solver #1 is in acceptable
- **Top-10** / **Top-25** coverage
- Worst disagreements (with notes)

### Rule report scripts (debug why mismatches happen)
- `scripts/rule_report_round0_feedback.py`
- `scripts/rule_report_round1_feedback.py`
- `scripts/rule_report_round2_feedback.py`
- `scripts/rule_report_round3_feedback.py`

These help identify which heuristic terms are driving gaps on mismatches.

---

## Outs: “basic outs” module (shared idea across rounds)

- **Where**: `backend/poker/outs.py`
- **Goal**: provide a **simple live-outs signal** for decisions like:
  - “should I keep 6-7-9 vs 5-6-7 in Middle?”
  - “are the key straight ranks or pair ranks still live given known dead cards?”
- **How it’s used** (current approach):
  - Not a full EV solver; it’s a **soft tie-break / shaping term**
  - Takes into account used cards already on board + discards (known dead)
  - Integrated into later-round heuristics as small bonuses to “keep better-out structures”

---

## Round-by-round: what each solver does + current status

### Round 0 (deal 5, place 5)
- **Code**: `backend/poker/round0_deal.py`
- **Core output**: a ranked list of **placements** (how to split the 5 into Top/Middle/Bottom).
- **Feedback file**: `runs/round0_feedback.jsonl`
- **Eval**: `python scripts/eval_round0_feedback.py`

**Where we’re at (today)**:
- `runs/round0_feedback.jsonl`: currently **empty**
- There is an older dataset: `runs/round0_old feedback.jsonl`
- Implication: Round0 tuning is “parked” until new feedback rows are collected again.

### Round 1 (deal 3, place 2 discard 1)
- **Code**: `backend/poker/round1_deal.py`
- **Core output**: ranked list of **actions**:
  - `place_top` (0–2 cards), `place_middle` (0–2), `place_bottom` (0–2), and `discard_card` (the 1 you throw away)
- **Feedback file**: `runs/round1_feedback.jsonl`
- **Eval**: `python scripts/eval_round1_feedback.py`

**Where we’re at (today)**:
- `runs/round1_feedback.jsonl`: currently **empty**
- There is an older dataset: `runs/round1_oldfeedback.jsonl`

### Round 2 (deal 3, place 2 discard 1)
- **Code**: `backend/poker/round2_deal.py`
- Same action format as Round1.
- **Feedback file**: `runs/round2_feedback.jsonl`
- **Eval**: `python scripts/eval_round2_feedback.py`

**Where we’re at (today)**:
- `runs/round2_feedback.jsonl`: currently **empty**
- There is an older dataset: `runs/round2_oldfeedback.jsonl`

### Round 3 (deal 3, place 2 discard 1) — late-game logic
- **Code**: `backend/poker/round3_deal.py`
- Same action format as Round1/Round2.
- **Feedback file**: `runs/round3_feedback.jsonl`
- **Eval**: `python scripts/eval_round3_feedback.py`

**What Round3 heuristics prioritize (current philosophy)**:
- **Finish made hands now** (especially completing Bottom straights/flushes) when it’s clearly correct.
- **Respect row ordering** (avoid lines that make Top too strong relative to Middle).
- **Late “slot management”**:
  - Keep Middle flexible if it still needs to outgrow Top
  - Avoid wasting the final Middle slot on a non-improving kicker
- **Fantasy Land shots** (selectively):
  - When Bottom is already a monster and Middle has clear runway, it can be worth pairing **QQ+/KK+/AA on Top**.
- **Outs-aware soft bonuses**:
  - Prefer lines that keep more live outs for improving Middle (pair/straight potential), conditioned on known dead cards.

**Where we’re at (today)**:
- `runs/round3_feedback.jsonl`: **8 rows**
- Latest evaluation result: **8/8 exact (100%)**, **top-10: 8/8**
- Recent fixes added today:
  - Prefer **not closing Middle** with a useless kicker (when Middle already has a pair and the card doesn’t improve it)
  - Prefer **QQ+ Top “FL shot”** when Bottom is already very strong and Middle has runway

---

## How to run the current round evals

From repo root:

```bash
python scripts/eval_round0_feedback.py
python scripts/eval_round1_feedback.py
python scripts/eval_round2_feedback.py
python scripts/eval_round3_feedback.py
```

And for mismatch debugging:

```bash
python scripts/rule_report_round0_feedback.py
python scripts/rule_report_round1_feedback.py
python scripts/rule_report_round2_feedback.py
python scripts/rule_report_round3_feedback.py
```

---

## Practical “what to do next”

- **Collect fresh feedback rows** for Round0–Round2 again (their current feedback files are empty).
- Keep using Round3 multi-round feedback UI to label where it breaks:
  - If something fails at Round1/2, stop there, label it, and the row goes into the correct `runs/roundX_feedback.jsonl`.
- As datasets grow:
  - Keep heuristics **general/pattern-based** (not specific-card rules)
  - Use the eval scripts to target only mismatches that have notes (high-signal tuning loop)

