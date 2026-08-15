# Pineapple Matrix

Pineapple OFC solver and training platform — heuristic engine, value network, GTO self-play, and live play UI.

## Quick start

```powershell
# Install dependencies (from repo root)
pip install -r requirements.txt

# Start the server
python -m uvicorn backend.main:app --reload
```

Then open `http://127.0.0.1:8000/` in your browser.

## Project layout

```
backend/
  main.py               — FastAPI app (thin assembler)
  routes/               — One router per domain
    rounds.py           — /round0–4/deal|solve|feedback, /live_play/feedback
    scoring.py          — /score, /score_vs
    heatmaps.py         — /heatmap, /heatmap3, /autoplace, /outs
    bot.py              — /model_status, /fl/solve, /fl/deal_setup
    feedback.py         — /feedback/rate_candidate, /feedback/save_note, /feedback/stats
  poker/                — Core game logic (heuristics, scoring, solvers — do not edit)

frontend/               — HTML/JS UI (round pages, live play, bot vs bot)
training/               — Value net + student model training pipeline
  models/               — Saved checkpoints (value_net_best.pt etc.)
scripts/
  training/             — selfplay_learn.py (GTO self-play training loop)
  eval/                 — Feedback evaluation and rule reports
  debug/                — Inspection and diagnostic scripts
  analysis/             — Comparison and summary scripts
runs/
  feedback/             — Human feedback JSONL files (ratings, notes, live play)
  logs/                 — Self-play training logs
docs/                   — Game rules, heuristics reference, project notes
```

## Self-play training

```powershell
python -m scripts.training.selfplay_learn --games 500 --fl-bonus 8.0 --nfsp-eta 0.10
```

## Evaluation scripts

```powershell
# Rule report for round 0 feedback
python -m scripts.eval.rule_report_round0_feedback

# Summary of all feedback
python -m scripts.eval.feedback_summary
```

## Docs

- [Game rules](docs/pineapple_1v1_rules.md)
- [Scoring](docs/scoring_rules.md)
- [Heuristics reference](docs/heuristics_reference.md)
- [Rounds overview](docs/rounds_overview_2026-01-14.md)
