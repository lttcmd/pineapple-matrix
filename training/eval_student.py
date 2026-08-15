from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from encode import encode_sample, feature_dim


def _load_records(data_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for shard in sorted(data_dir.glob("train_shard_*.npz")):
        data = np.load(shard, allow_pickle=True)
        shard_records = data["records"].tolist()
        records.extend(shard_records)
    return records


class StudentMLP(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _score_actions(
    model: nn.Module,
    state: Dict[str, Any],
    deal: List[int],
    actions: List[Dict[str, Any]],
    *,
    device: str,
    score_mean: float,
    score_std: float,
) -> List[float]:
    feats = [encode_sample(state, deal, a) for a in actions]
    xb = torch.tensor(feats, dtype=torch.float32, device=device)
    with torch.no_grad():
        preds = model(xb).cpu().numpy().tolist()
    return [float(p) * score_std + score_mean for p in preds]


def evaluate(
    *,
    data_dir: Path,
    model_path: Path,
    max_records: int | None,
    max_actions: int | None,
    seed: int,
    device: str,
) -> None:
    records = _load_records(data_dir)
    if not records:
        raise RuntimeError(f"No shards found in {data_dir}")

    rng = random.Random(int(seed))
    if max_records is not None and len(records) > int(max_records):
        records = rng.sample(records, int(max_records))

    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    in_dim = int(ckpt.get("in_dim", feature_dim()))
    score_mean = float(ckpt.get("score_mean", 0.0))
    score_std = float(ckpt.get("score_std", 1.0)) or 1.0

    model = StudentMLP(in_dim)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    total_actions = 0
    mae_sum = 0.0
    top1_matches = 0
    total_records = 0

    for i, rec in enumerate(records):
        state = rec["state"]
        deal = rec["deal"]
        actions = rec["actions"]
        scores = rec["scores"]
        if not actions:
            continue

        idxs = list(range(len(actions)))
        if max_actions is not None and len(idxs) > int(max_actions):
            idxs = rng.sample(idxs, int(max_actions))

        actions_sub = [actions[i] for i in idxs]
        scores_sub = [float(scores[i]) for i in idxs]

        preds = _score_actions(
            model,
            state,
            deal,
            actions_sub,
            device=device,
            score_mean=score_mean,
            score_std=score_std,
        )

        # MAE on sampled actions
        for p, t in zip(preds, scores_sub):
            mae_sum += abs(p - t)
        total_actions += len(preds)

        # Top-1 agreement (student vs teacher)
        student_best = int(max(range(len(preds)), key=lambda k: preds[k]))
        teacher_best = int(max(range(len(scores_sub)), key=lambda k: scores_sub[k]))
        if student_best == teacher_best:
            top1_matches += 1
        total_records += 1

        if (i + 1) % 200 == 0:
            print(f"processed {i + 1}/{len(records)} records", end="\r", flush=True)

    print()
    if total_actions == 0:
        print("No actions evaluated.")
        return

    mae = mae_sum / total_actions
    top1 = top1_matches / max(1, total_records)
    print(f"records evaluated: {total_records}")
    print(f"actions evaluated: {total_actions}")
    print(f"MAE: {mae:.6f}")
    print(f"Top-1 agreement: {top1 * 100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick eval of student vs teacher on shards.")
    parser.add_argument("--data", type=str, default="training/data", help="Shard folder")
    parser.add_argument("--model", type=str, default="training/models/student_q.pt", help="Model path")
    parser.add_argument("--max-records", type=int, default=2000, help="Max records to evaluate (0 = all)")
    parser.add_argument("--max-actions", type=int, default=64, help="Max actions per record (0 = all)")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    parser.add_argument("--device", type=str, default="", help="cpu, cuda, or auto")
    args = parser.parse_args()

    device = args.device.strip().lower()
    if device in {"", "auto"}:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"

    max_records = None if int(args.max_records) <= 0 else int(args.max_records)
    max_actions = None if int(args.max_actions) <= 0 else int(args.max_actions)

    evaluate(
        data_dir=Path(args.data),
        model_path=Path(args.model),
        max_records=max_records,
        max_actions=max_actions,
        seed=int(args.seed),
        device=device,
    )


if __name__ == "__main__":
    main()
