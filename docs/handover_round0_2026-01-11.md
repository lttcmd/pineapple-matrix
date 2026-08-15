### Round 0 Solver Handover (2026-01-11)

### Current status (high level)
- **Goal**: Round-0 (initial 5-card) OFC Pineapple placement solver that matches your preferred “pro” openings.
- **Key loop**: You label hands in `runs/round0_feedback.jsonl` (optionally with notes) → we run analysis scripts → make small, interpretable heuristic changes → keep only if behavior/metrics improve.

### Current dataset + metrics
- **Feedback rows**: **344**
- From `python scripts/eval_round0_feedback.py`:
  - **Exact match**: **227 / 344 (66.0%)**
  - **Chosen in top‑10**: **326 / 344 (94.8%)**
  - **Chosen in top‑25**: **336 / 344 (97.7%)**

### Where the code lives
- **Round 0 solver**: `backend/poker/round0_deal.py`
- **API**: `backend/main.py` exposes Round0 endpoints + feedback save endpoint.
- **UI**: `frontend/round0.html`, `frontend/round0.js`, `frontend/styles.css`
- **Analysis scripts**:
  - `scripts/eval_round0_feedback.py` (overall metrics + worst disagreements)
  - `scripts/rule_report_round0_feedback.py` (rule-focused mismatch buckets + term deltas)

### What we implemented (important behavior)

### 1) Correct plan feasibility + transparency
- Straight/flush “plans” are now **seed × feasibility** (prevents impossible-plan false positives).
- Added **outs visibility** into `plan_detail["outs"]` for Top/Middle/Bottom:
  - `seen_rank_counts`, `seen_suit_counts`
  - per-row best straight window + missing ranks + remaining rank-outs
  - per-row best suit + remaining suit-outs

### 2) Your Round‑0 style preferences (current key heuristics)
- **Top is not “junk wants 1 card”**: removed the old bias; dumping to Top is only lightly rewarded for truly dead low cards.
- **Option A (wheel helpers)**: strong penalty for putting **2–6** on Top (keeps wheel helpers off Top).
- **4‑flush priority**: allow splitting a pair if it preserves a clean **4‑flush Bottom** (this fixed multiple “4 suited dealt” cases).
- **Small pair in Middle is OK**:
  - kept relaxed “anchor” logic
  - added bonuses like `mid_small_pair_cover_bonus` (Bottom has higher cover + upside)
- **FL-mode / Q-K-A handling**:
  - “FL-mode” triggers when Bottom has a good seed and Middle has slack (and now also for feasible **2-card connector** Bottom seeds).
  - stronger preference to actually **use Q/K on Top** in FL mode (with backup bonuses) via:
    - `fl_top_qk_bonus`, `fl_top_qk_pen`
    - plus the existing `top_fl_seed_bonus` for non-override scenarios

### 3) Conditional low-connector handling (small + gated)
- We added a very narrow “keep low connector together in Middle” and “don’t dump one half to Top” rule:
  - `dealt_low_connector_pair`
  - `dealt_low_conn_bonus`
  - `dealt_low_conn_split_to_top_pen`
- It’s gated so it doesn’t fight 3+ suited dealt engines (and stays low magnitude).

### 4) New “pro pattern” override (the one you called out tonight)
Hand example:
- Dealt: **A♥ A♠ Q♥ T♦ J♦**
- Your preference: **Q top, AA middle, JT♦ bottom** (Bottom engine + FL chase).

We added a narrow rule that specifically supports this pattern:
- If:
  - Top has **Q/K**,
  - Middle holds **AA/KK**,
  - Bottom holds a **high suited connector** (T+ high), and both **flush + straight feasibility** are live,
- Then:
  - Cancel the immediate “Middle > Bottom” penalty term (v2) via `pro_cancel_v2`
  - Add a Bottom engine bonus via `pro_hi_pair_mid_suited_conn_bot_bonus`
- This makes the solver choose: **Top Q♥ / Middle AA / Bottom JT♦** as #1 for that hand.

### How to run everything tomorrow

### Run analysis
From repo root:
- `python scripts/eval_round0_feedback.py`
- `python scripts/rule_report_round0_feedback.py`

### (Optional) quick single-hand check
Use:
- `python -c "from backend.poker.round0_deal import solve_round0; print(solve_round0([..], top_k=10))"`
Or use the Round0 UI and copy the “Why” JSON.

### What to do next (recommended)
- Keep labeling hands (especially where you have a strong opinion) and include short notes.
- Next high-impact buckets to tackle (based on recent rule reports):
  - **Top count differs**
  - **Low connector placement disagreements**
  - **“FL mode should trigger” disagreements** (now improved by including 2-card connectors)

### Files changed late in this session (main)
- `backend/poker/round0_deal.py`:
  - outs explainability block
  - 4-flush pair-split exception
  - FL-mode expansion to include feasible 2-card connector seeds
  - stronger “use Q/K on Top in FL mode”
  - “pro AA/KK middle + suited connector bottom” override (`pro_cancel_v2`, `pro_hi_pair_mid_suited_conn_bot_bonus`)

