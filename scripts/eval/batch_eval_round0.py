from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from backend.poker.cards import card_id_to_card
from backend.poker.round0_deal import solve_round0
from rollouts.rollout_round0 import rollout_round0


def _sample_hand(rng: random.Random) -> List[int]:
    deck = list(range(52))
    return rng.sample(deck, 5)


def _cand_key(cand: Dict[str, object]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    top = tuple(int(x) for x in cand.get("top", []))
    mid = tuple(int(x) for x in cand.get("middle", []))
    bot = tuple(int(x) for x in cand.get("bottom", []))
    return (top, mid, bot)


def _card_str(cid: int) -> str:
    c = card_id_to_card(int(cid))
    rank_map = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
    rank = rank_map.get(int(c.rank), str(int(c.rank)))
    suit = "shdc"[int(c.suit)]
    return f"{rank}{suit}"


def _fmt_cards(cards: Sequence[int]) -> str:
    return "[" + " ".join(_card_str(int(cid)) for cid in cards) + "]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch compare heuristic vs rollout Round0.")
    parser.add_argument("--runs", type=int, default=50, help="Number of random hands")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    parser.add_argument("--r0-top", type=int, default=4, help="Round0 top_k")
    parser.add_argument("--r1-top", type=int, default=8, help="Round1 top_k")
    parser.add_argument("--r1-deals", type=int, default=4, help="Round1 deals per candidate")
    parser.add_argument("--r1-k", type=int, default=4, help="Round1 actions kept per deal")
    parser.add_argument("--r2-deals", type=int, default=4, help="Round2 deals per board")
    parser.add_argument("--r2-k", type=int, default=4, help="Round2 actions kept per deal")
    parser.add_argument("--r3-deals", type=int, default=4, help="Round3 deals per board")
    parser.add_argument("--r3-k", type=int, default=4, help="Round3 actions kept per deal")
    parser.add_argument("--r4-deals", type=int, default=4, help="Round4 deals per board")
    args = parser.parse_args()

    runs = int(args.runs)
    seed = int(args.seed)
    rng = random.Random(int(seed))

    same_best = 0
    different_best = 0
    total = 0
    heuristic_in_rollout_top = 0
    last_percent = -1
    bar_width = 28

    for i in range(int(runs)):
        hand = _sample_hand(rng)
        display_top_k = max(4, int(args.r0_top))
        base = solve_round0(hand, top_k=display_top_k)
        base_top = list(base.top_candidates)
        heuristic_best = base_top[0]
        heuristic_key = _cand_key(heuristic_best)

        rollout = rollout_round0(
            hand,
            top_k=display_top_k,
            round1_top_k=int(args.r1_top),
            round1_deals=int(args.r1_deals),
            round1_action_k=int(args.r1_k),
            round2_deals=int(args.r2_deals),
            round2_action_k=int(args.r2_k),
            round3_deals=int(args.r3_deals),
            round3_action_k=int(args.r3_k),
            round4_deals=int(args.r4_deals),
            show_progress=False,
            show_config=False,
            seed=int(seed),
        )
        rollout_best = rollout[0].candidate
        rollout_key = _cand_key(rollout_best)

        if heuristic_key == rollout_key:
            same_best += 1
        else:
            different_best += 1

        if any(_cand_key(r.candidate) == heuristic_key for r in rollout):
            heuristic_in_rollout_top += 1

        total += 1
        print()
        print("=" * 78)
        print(f"Hand {total}/{runs} seed={seed} cards={_fmt_cards(hand)}")
        print("\nTop 4 (heuristic)")
        for idx, c in enumerate(base_top[:4], 1):
            top = _fmt_cards(c["top"])
            mid = _fmt_cards(c["middle"])
            bot = _fmt_cards(c["bottom"])
            score = float(c.get("score_total", 0.0))
            print(f"{idx:2d}. score={score:6.2f}  top={top} mid={mid} bot={bot}")
        print("\nTop 4 (rollout-adjusted)")
        for idx, r in enumerate(rollout[:4], 1):
            top = _fmt_cards(r.candidate["top"])
            mid = _fmt_cards(r.candidate["middle"])
            bot = _fmt_cards(r.candidate["bottom"])
            print(
                f"{idx:2d}. avg={r.avg_score:6.2f} foul={r.foul_rate:4.2f} fl={r.fantasy_rate:4.2f}  "
                f"top={top} mid={mid} bot={bot}"
            )

        percent = int((total / max(1, runs)) * 100)
        if percent != last_percent:
            filled = int(bar_width * percent / 100)
            bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
            print(f"{bar} {percent:3d}% ({total}/{runs})")
            last_percent = percent

    print()

    print("\nSummary")
    print(f"hands: {total}")
    print(f"same_best: {same_best}")
    print(f"different_best: {different_best}")
    print(f"heuristic_best_in_rollout_top: {heuristic_in_rollout_top}")


if __name__ == "__main__":
    main()
