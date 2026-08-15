"""
Value network for Pineapple OFC.

V(board_state) → expected final royalty score.

Architecture: 128 → embed(512) → ResBlock×3 → head(256→128→1)  (~1.8 M params)
Input: board state encoded as 128 pattern features (see features.py)
Output: predicted final royalty score of the hand (normalised during training,
        de-normalised at inference)

Unlike the old 216-dim one-hot encoding (which could never generalise across
equivalent card configurations), the 128-dim pattern encoding is suit-anonymised
and captures strategic content: flush draw strength, straight connectivity,
hand class progress, royalty potential, cross-row ordering safety, suit blocking,
rank blocking, draw probabilities, and Fantasy Land quality.

The training target is the player's SOLO ROYALTY score (not the 1v1 net score),
which cuts variance in half (std≈3.5 vs 7.1) and removes opponent randomness
from the label.  This means the value net can learn to build stronger hands
independent of what the opponent happens to construct.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from backend.poker.features import FEATURE_DIM, encode_board_patterns

# Soft torch dependency — the network won't work without it, but at least we
# can import this module and fail gracefully.
try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None     # type: ignore

ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = ROOT / "training" / "models"
_BEST_PATH   = _MODELS_DIR / "value_net_best.pt"
_LATEST_PATH = _MODELS_DIR / "value_net.pt"

# Pattern feature dimension (from features.py)
ENCODE_DIM = FEATURE_DIM  # 128


def _pick_ckpt() -> Path:
    """
    Pick the best compatible checkpoint at import time.

    Prefers value_net_best.pt, then value_net.pt.
    If neither exists yet, returns _LATEST_PATH (training will create it).
    Compatibility is checked at load time in BoardValueNet.load().
    """
    for path in (_BEST_PATH, _LATEST_PATH):
        if path.exists():
            return path
    return _LATEST_PATH


CKPT_PATH = _pick_ckpt()


# ---------------------------------------------------------------------------
# Board state encoder (delegates to features.py)
# ---------------------------------------------------------------------------

def encode_board(
    *,
    top: Sequence[int],
    middle: Sequence[int],
    bottom: Sequence[int],
    discard: Sequence[int],
    round_idx: int,
    extra_dead: Sequence[int] = (),
) -> np.ndarray:
    """
    Encode a partial board state as a FEATURE_DIM-float pattern vector.

    This delegates to features.encode_board_patterns() — the encoding is
    suit-anonymised and strategy-focused rather than card-identity-based.

    extra_dead: additional card IDs treated as removed from the deck (e.g.
    opponent's visible board in a 1v1 game), making outs calculations accurate.
    """
    return encode_board_patterns(
        top=top,
        middle=middle,
        bottom=bottom,
        discard=discard,
        round_idx=round_idx,
        extra_dead=extra_dead,
    )


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

if _TORCH_AVAILABLE:
    class ResBlock(nn.Module):
        """
        Pre-norm residual block: LayerNorm → Linear → GELU → Dropout → Linear → LayerNorm,
        added back to the input, then one final GELU on the sum.

        Pre-norm stabilises gradient flow in deeper stacks; LayerNorm is safe
        for both batched training and single-sample inference (unlike BatchNorm).
        """

        def __init__(self, dim: int, dropout: float = 0.10) -> None:
            super().__init__()
            self.norm1  = nn.LayerNorm(dim)
            self.ff1    = nn.Linear(dim, dim)
            self.act    = nn.GELU()
            self.drop   = nn.Dropout(dropout)
            self.ff2    = nn.Linear(dim, dim)
            self.norm2  = nn.LayerNorm(dim)
            self.out_act = nn.GELU()

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            residual = x
            x = self.norm1(x)
            x = self.ff1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.ff2(x)
            x = self.norm2(x)
            return self.out_act(x + residual)

    class BoardValueNet(nn.Module):
        """
        Deep residual MLP: 128 → embed(512) → ResBlock×3 → head(256→128→1).

        ~1.8 M parameters — roughly 31× the old 64→256→128→64→1 design.

        Architecture:
          embed : Linear(128→512) + LayerNorm + GELU
          body  : 3 × ResBlock(512) — pre-norm residual blocks with GELU + Dropout(0.10)
          head  : Linear(512→256) → GELU → Dropout(0.10) → Linear(256→128) → GELU → Linear(128→1)

        Why residual?  The board encoding mixes low-level signals (individual
        row draws) with high-level composites (cross-row blocking, FL quality).
        Residual connections let early layers pass through clean low-level signals
        while later layers refine them, avoiding vanishing gradients in the 7-layer
        stack.

        Trained on solo royalty scores from self-play (not 1v1 net scores).
        Outputs a single float (normalised during training, de-normalised
        during inference via score_mean / score_std).
        """

        def __init__(self, in_dim: int = ENCODE_DIM) -> None:
            super().__init__()
            self.embed = nn.Sequential(
                nn.Linear(in_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
            )
            self.body = nn.Sequential(
                ResBlock(512, dropout=0.10),
                ResBlock(512, dropout=0.10),
                ResBlock(512, dropout=0.10),
            )
            self.head = nn.Sequential(
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            # Running normalisation stats (updated during training)
            self.score_mean: float = 0.0
            self.score_std: float = 1.0

        # ------------------------------------------------------------------
        # Properties
        # ------------------------------------------------------------------

        @property
        def in_features(self) -> int:
            """Input dimension this network was built for."""
            return int(self.embed[0].in_features)

        # ------------------------------------------------------------------
        # Forward
        # ------------------------------------------------------------------

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.head(self.body(self.embed(x))).squeeze(-1)

        # ------------------------------------------------------------------
        # Inference helpers
        # ------------------------------------------------------------------

        def predict(self, state_vec: np.ndarray) -> float:
            """Predict expected final score for an encoded board state."""
            x = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                raw = self.forward(x).item()
            return float(raw) * self.score_std + self.score_mean

        def predict_batch(self, vecs: np.ndarray) -> np.ndarray:
            """
            Predict scores for a batch of encoded board states in a single forward pass.

            Parameters
            ----------
            vecs : np.ndarray of shape (N, ENCODE_DIM), dtype float32

            Returns
            -------
            np.ndarray of shape (N,) with de-normalised predicted scores.
            """
            x = torch.tensor(vecs, dtype=torch.float32)
            with torch.no_grad():
                raw = self.forward(x).cpu().numpy()
            return raw * self.score_std + self.score_mean

        def predict_board(
            self,
            *,
            top: Sequence[int],
            middle: Sequence[int],
            bottom: Sequence[int],
            discard: Sequence[int],
            round_idx: int,
            extra_dead: Sequence[int] = (),
        ) -> float:
            """Convenience wrapper: encode then predict.

            extra_dead: additional card IDs treated as removed from the deck
            (e.g. opponent's visible board), improving outs accuracy.
            """
            vec = encode_board(
                top=top, middle=middle, bottom=bottom,
                discard=discard, round_idx=round_idx,
                extra_dead=extra_dead,
            )
            return self.predict(vec)

        # ------------------------------------------------------------------
        # Persistence
        # ------------------------------------------------------------------

        def save(self, path: Path = CKPT_PATH) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": self.state_dict(),
                    "score_mean": float(self.score_mean),
                    "score_std": float(self.score_std),
                    "encode_dim": ENCODE_DIM,
                },
                path,
            )

        @classmethod
        def load(cls, path: Path = CKPT_PATH) -> "BoardValueNet":
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            saved_dim = int(ckpt.get("encode_dim", 64))
            if saved_dim != ENCODE_DIM:
                raise ValueError(
                    f"Checkpoint '{Path(path).name}' was trained with a {saved_dim}-dim "
                    f"encoder but the current encoder produces {ENCODE_DIM} dims. "
                    f"Delete the old checkpoint and start fresh training."
                )
            net = cls(in_dim=saved_dim)
            net.load_state_dict(ckpt["state_dict"])
            net.score_mean = float(ckpt["score_mean"])
            net.score_std  = float(ckpt["score_std"])
            net.eval()
            return net

        @staticmethod
        def exists(path: Path = CKPT_PATH) -> bool:
            return Path(path).is_file()

    # -------------------------------------------------------------------------
    # NFSP Average Strategy Network
    # -------------------------------------------------------------------------

    class AverageStrategyNet(nn.Module):
        """
        NFSP average strategy network — the Nash-converging component.

        Architecture is intentionally lighter than BoardValueNet (128-dim hidden
        vs 512) to train quickly on the large historical buffer NFSP requires.

        In NFSP, this network is trained via supervised learning to imitate the
        average of all past best-response decisions.  The average strategy
        converges to a Nash equilibrium as the number of self-play iterations
        grows, unlike the best-response network which can cycle.

        Input: same 160-dim (ENCODE_DIM) pattern features as BoardValueNet.
        Output: a single float (value of the board state under the average policy).

        Training target: the best-response network's CHOSEN action score, not
        the final game outcome.  Over iterations, averaging these targets across
        diverse strategies produces the Nash mixture value function.
        """

        def __init__(self, in_dim: int = ENCODE_DIM) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.score_mean: float = 0.0
            self.score_std: float = 1.0

        @property
        def in_features(self) -> int:
            return int(self.net[0].in_features)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x).squeeze(-1)

        def predict(self, state_vec: np.ndarray) -> float:
            x = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                raw = self.forward(x).item()
            return float(raw) * self.score_std + self.score_mean

        def predict_batch(self, vecs: np.ndarray) -> np.ndarray:
            x = torch.tensor(vecs, dtype=torch.float32)
            with torch.no_grad():
                raw = self.forward(x).cpu().numpy()
            return raw * self.score_std + self.score_mean

        def save(self, path: Path) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": self.state_dict(),
                    "score_mean": float(self.score_mean),
                    "score_std": float(self.score_std),
                    "encode_dim": ENCODE_DIM,
                    "net_type": "avg_strategy",
                },
                path,
            )

        @classmethod
        def load(cls, path: Path) -> "AverageStrategyNet":
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            saved_dim = int(ckpt.get("encode_dim", ENCODE_DIM))
            if saved_dim != ENCODE_DIM:
                raise ValueError(
                    f"Avg strategy checkpoint '{Path(path).name}' was trained with "
                    f"{saved_dim}-dim features but current encoder produces {ENCODE_DIM}."
                )
            net = cls(in_dim=saved_dim)
            net.load_state_dict(ckpt["state_dict"])
            net.score_mean = float(ckpt["score_mean"])
            net.score_std  = float(ckpt["score_std"])
            net.eval()
            return net

        @staticmethod
        def exists(path: Path) -> bool:
            return Path(path).is_file()

else:
    class BoardValueNet:  # type: ignore
        """Stub when PyTorch is not installed."""
        def __init__(self, *a, **kw) -> None:
            raise ImportError(
                "PyTorch is required for BoardValueNet. "
                "Install with: pip install torch"
            )

    class AverageStrategyNet:  # type: ignore
        """Stub when PyTorch is not installed."""
        def __init__(self, *a, **kw) -> None:
            raise ImportError(
                "PyTorch is required for AverageStrategyNet. "
                "Install with: pip install torch"
            )
