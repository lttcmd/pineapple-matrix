# training Pipeline

This folder contains a locked training interface plus a dataset generator
with a small Round0 beam and light exploration.

## Interface

`interface.py` exposes:

- `legal_actions(state, deal)` -> list of actions
- `apply_action(state, action)` -> next_state
- `teacher_score(state, action)` -> float

`teacher_score` reads the current deal from `state["deal"]`.

State shape (dict):
- `round`: 0..4
- `top`, `middle`, `bottom`, `discard`: lists of card ids

Round 0 actions:
- `{"top": [...], "middle": [...], "bottom": [...]}` (5 cards total)

Round 1-4 actions:
- `{"place_top": [...], "place_middle": [...], "place_bottom": [...], "discard_card": int|None}`

## Dataset Generation

Command:

```
python "training/generate_dataset.py" --hands 20000 --round0-beam 4 --explore-prob 0.08
```

Outputs shards to `training/data` as compressed `.npz`:

- Each shard contains `records`, an object array of dicts:
  - `state`
  - `deal`
  - `actions`
  - `scores`
  - `best_action`

## Defaults

- Round0 beam: 4
- Beam margin: 6.0 (actions within this score of top are kept)
- Exploration: 8% from top-4
- Shard size: 5k records

## Training (PyTorch)

Train a simple Q(s,a) regressor on the shards:

```
python "training/train_student.py" --data "training/data" --epochs 6 --batch-size 256
```

Notes:
- Uses CUDA automatically if available (or set `--device cuda`).
- Default caps actions per state at 64 (`--max-actions 0` to use all).

## Quick Eval

```
python "training/eval_student.py" --data "training/data" --model "training/models/student_q.pt"
```

Metrics:
- MAE on teacher scores
- Top-1 agreement with teacher
