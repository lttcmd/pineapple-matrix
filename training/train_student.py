from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from encode import encode_sample, feature_dim


def _load_records(data_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for shard in sorted(data_dir.glob("train_shard_*.npz")):
        data = np.load(shard, allow_pickle=True)
        shard_records = data["records"].tolist()
        records.extend(shard_records)
    return records


class ActionDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        *,
        max_actions: int | None = None,
        seed: int = 1337,
        score_mean: float = 0.0,
        score_std: float = 1.0,
    ) -> None:
        self.samples: List[Tuple[List[float], float]] = []
        rng = random.Random(int(seed))
        std = float(score_std) if float(score_std) > 0 else 1.0
        for rec in records:
            state = rec["state"]
            deal = rec["deal"]
            actions = rec["actions"]
            scores = rec["scores"]
            idxs = list(range(len(actions)))
            if max_actions is not None and len(idxs) > int(max_actions):
                idxs = rng.sample(idxs, int(max_actions))
            for i in idxs:
                feat = encode_sample(state, deal, actions[i])
                target = (float(scores[i]) - float(score_mean)) / std
                self.samples.append((feat, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        feat, target = self.samples[idx]
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)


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


def _split_records(
    records: List[Dict[str, Any]],
    val_split: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(int(seed))
    idxs = list(range(len(records)))
    rng.shuffle(idxs)
    cut = int(len(idxs) * (1.0 - float(val_split)))
    train_idx = idxs[:cut]
    val_idx = idxs[cut:]
    train = [records[i] for i in train_idx]
    val = [records[i] for i in val_idx]
    return train, val


def train(
    *,
    data_dir: Path,
    model_out: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    val_split: float,
    max_actions: int | None,
    seed: int,
    device: str,
) -> None:
    records = _load_records(data_dir)
    if not records:
        raise RuntimeError(f"No shards found in {data_dir}")

    # Compute global score normalization stats.
    all_scores: List[float] = []
    for rec in records:
        all_scores.extend([float(x) for x in rec["scores"]])
    score_mean = float(np.mean(all_scores)) if all_scores else 0.0
    score_std = float(np.std(all_scores)) if all_scores else 1.0
    if score_std <= 0:
        score_std = 1.0
    print(f"score normalization: mean={score_mean:.4f} std={score_std:.4f}")

    train_recs, val_recs = _split_records(records, val_split, seed)
    train_ds = ActionDataset(
        train_recs,
        max_actions=max_actions,
        seed=seed,
        score_mean=score_mean,
        score_std=score_std,
    )
    val_ds = ActionDataset(
        val_recs,
        max_actions=max_actions,
        seed=seed + 1,
        score_mean=score_mean,
        score_std=score_std,
    )

    train_loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(batch_size), shuffle=False)

    in_dim = feature_dim()
    model = StudentMLP(in_dim).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=float(lr))
    loss_fn = nn.MSELoss()

    for epoch in range(int(epochs)):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += float(loss.item()) * xb.size(0)
        train_loss = total_loss / max(1, len(train_ds))

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                val_loss_sum += float(loss.item()) * xb.size(0)
        val_loss = val_loss_sum / max(1, len(val_ds))

        print(f"epoch {epoch + 1}/{epochs} | train {train_loss:.6f} | val {val_loss:.6f}")

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": in_dim,
            "score_mean": score_mean,
            "score_std": score_std,
        },
        model_out,
    )
    print(f"saved model to {model_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train training from shards.")
    parser.add_argument("--data", type=str, default="training/data", help="Shard folder")
    parser.add_argument("--out", type=str, default="training/models/student_q.pt", help="Model output path")
    parser.add_argument("--epochs", type=int, default=6, help="Epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio")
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

    max_actions = None if int(args.max_actions) <= 0 else int(args.max_actions)

    train(
        data_dir=Path(args.data),
        model_out=Path(args.out),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        val_split=float(args.val_split),
        max_actions=max_actions,
        seed=int(args.seed),
        device=device,
    )


if __name__ == "__main__":
    main()
