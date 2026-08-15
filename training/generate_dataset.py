from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import importlib.util
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from backend.poker.cards import remaining_deck_ids


def _load_interface():
    here = Path(__file__).resolve()
    root = here.parents[1]
    if str(root) not in sys.path:
        sys.path.append(str(root))
    interface_path = here.with_name("interface.py")
    spec = importlib.util.spec_from_file_location("student_model_interface", interface_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load interface.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_training_interface()


def _sample_deal(rng: random.Random, used: Sequence[int], n: int = 3) -> List[int]:
    deck = remaining_deck_ids(used)
    return [int(x) for x in rng.sample(deck, n)]


def _score_actions(
    state: Dict[str, Any],
    deal: Sequence[int],
    actions: List[Dict[str, Any]],
    teacher_score,
) -> List[float]:
    scored = []
    state_with_deal = dict(state)
    state_with_deal["deal"] = list(deal)
    for act in actions:
        scored.append(float(teacher_score(state_with_deal, act)))
    return scored


def _best_action(actions: List[Dict[str, Any]], scores: List[float]) -> Dict[str, Any]:
    best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    return actions[best_idx]


def _select_action(
    actions: List[Dict[str, Any]],
    scores: List[float],
    rng: random.Random,
    explore_prob: float,
    explore_top_k: int,
) -> Dict[str, Any]:
    if not actions:
        return {}
    best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    if rng.random() >= explore_prob:
        return actions[best_idx]
    k = max(1, min(int(explore_top_k), len(actions)))
    sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    pick_idx = rng.choice(sorted_idx[:k])
    return actions[pick_idx]


def _beam_actions(
    actions: List[Dict[str, Any]],
    scores: List[float],
    beam_k: int,
    beam_margin: float | None,
) -> List[Dict[str, Any]]:
    if not actions:
        return []
    sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_score = scores[sorted_idx[0]]
    picked = []
    for idx in sorted_idx:
        if beam_margin is not None and (top_score - scores[idx]) > float(beam_margin):
            continue
        picked.append(actions[idx])
        if len(picked) >= int(beam_k):
            break
    return picked or [actions[sorted_idx[0]]]


def _save_shard(out_dir: Path, shard_idx: int, records: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.array(records, dtype=object)
    shard_path = out_dir / f"train_shard_{shard_idx:05d}.npz"
    np.savez_compressed(shard_path, records=arr)


def run_generation(
    *,
    out_dir: Path,
    hands: int,
    seed: int,
    shard_size: int,
    round0_beam: int,
    round0_beam_margin: float | None,
    explore_prob: float,
    explore_top_k: int,
) -> None:
    legal_actions, apply_action, teacher_score = _load_interface()

    records: List[Dict[str, Any]] = []
    shard_idx = 0
    rng = random.Random(int(seed))
    last_percent = -1
    bar_width = 28

    for h in range(int(hands)):
        percent = int((h / max(1, int(hands))) * 100)
        if percent != last_percent:
            filled = int(bar_width * percent / 100)
            bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
            print(f"{bar} {percent:3d}%", end="\r", flush=True)
            last_percent = percent

        base_seed = rng.randint(1, 2**31 - 1)
        hand_rng = random.Random(base_seed)

        state = {"round": 0, "top": [], "middle": [], "bottom": [], "discard": []}
        deal0 = _sample_deal(hand_rng, used=[], n=5)
        actions0 = legal_actions(state, deal0)
        scores0 = _score_actions(state, deal0, actions0, teacher_score)
        best0 = _best_action(actions0, scores0)
        records.append(
            {
                "state": dict(state),
                "deal": list(deal0),
                "actions": actions0,
                "scores": scores0,
                "best_action": best0,
            }
        )

        beam_actions = _beam_actions(actions0, scores0, round0_beam, round0_beam_margin)
        for bidx, a0 in enumerate(beam_actions):
            branch_state = apply_action(state, a0)
            branch_rng = random.Random(base_seed + (bidx + 1) * 1000003)

            for round_idx in range(1, 5):
                used = list(branch_state["top"]) + list(branch_state["middle"]) + list(branch_state["bottom"]) + list(
                    branch_state["discard"]
                )
                deal = _sample_deal(branch_rng, used=used, n=3)
                actions = legal_actions(branch_state, deal)
                scores = _score_actions(branch_state, deal, actions, teacher_score)
                best = _best_action(actions, scores)
                records.append(
                    {
                        "state": dict(branch_state),
                        "deal": list(deal),
                        "actions": actions,
                        "scores": scores,
                        "best_action": best,
                    }
                )

                chosen = _select_action(
                    actions=actions,
                    scores=scores,
                    rng=branch_rng,
                    explore_prob=explore_prob,
                    explore_top_k=explore_top_k,
                )
                branch_state = apply_action(branch_state, chosen)

        if len(records) >= int(shard_size):
            _save_shard(out_dir, shard_idx, records)
            shard_idx += 1
            records = []

    if records:
        _save_shard(out_dir, shard_idx, records)
    bar = "[" + "#" * bar_width + "]"
    print(f"{bar} 100%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate student training shards with Round0 beam + exploration.")
    parser.add_argument("--out", type=str, default="training/data", help="Output folder for shards")
    parser.add_argument("--hands", type=int, default=5000, help="Number of hands to simulate")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed for dataset generation")
    parser.add_argument("--shard-size", type=int, default=5000, help="Records per shard")
    parser.add_argument("--round0-beam", type=int, default=4, help="Round0 beam width")
    parser.add_argument("--round0-beam-margin", type=float, default=6.0, help="Score margin for beam (None disables)")
    parser.add_argument("--explore-prob", type=float, default=0.08, help="Exploration probability")
    parser.add_argument("--explore-top-k", type=int, default=4, help="Sample exploration from top-K")

    args = parser.parse_args()
    out_dir = Path(args.out)
    beam_margin = None if args.round0_beam_margin <= 0 else float(args.round0_beam_margin)

    run_generation(
        out_dir=out_dir,
        hands=args.hands,
        seed=args.seed,
        shard_size=args.shard_size,
        round0_beam=args.round0_beam,
        round0_beam_margin=beam_margin,
        explore_prob=args.explore_prob,
        explore_top_k=args.explore_top_k,
    )


if __name__ == "__main__":
    main()
