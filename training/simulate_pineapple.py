import argparse
import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple


RANKS = "23456789TJQKA"
SUITS = "cdhs"  # clubs, diamonds, hearts, spades
RANK_TO_VAL = {r: i for i, r in enumerate(RANKS, start=2)}


def parse_card(card: str) -> Tuple[str, str]:
    """
    Parse cards like '6d', 'Th', 'AS' (case-insensitive).
    Returns (rank_char, suit_char) where suit is lowercase.
    """
    c = card.strip()
    if len(c) != 2:
        raise ValueError(f"Invalid card '{card}'. Expected like '6d' or 'Th'.")
    rank = c[0].upper()
    suit = c[1].lower()
    if rank not in RANKS:
        raise ValueError(f"Invalid rank in '{card}'. Use 2-9,T,J,Q,K,A.")
    if suit not in SUITS:
        raise ValueError(f"Invalid suit in '{card}'. Use c,d,h,s.")
    return rank, suit


def card_str(card: Tuple[str, str]) -> str:
    return f"{card[0]}{card[1]}"


def full_deck() -> List[Tuple[str, str]]:
    return [(r, s) for r in RANKS for s in SUITS]


def is_straight(ranks: Sequence[str]) -> bool:
    """
    Straight detection for 5 cards. Handles wheel A-2-3-4-5.
    """
    vals = sorted({RANK_TO_VAL[r] for r in ranks})
    if len(vals) != 5:
        return False
    # Wheel: A2345
    if vals == [2, 3, 4, 5, 14]:
        return True
    return max(vals) - min(vals) == 4 and len(vals) == 5


@dataclass(frozen=True)
class HandFlags:
    # "at least" style flags:
    pair_plus: bool
    two_pair_plus: bool
    trips_plus: bool
    straight_plus: bool
    # best-category label (standard 5-card ranking)
    best: str


def evaluate_5(cards: Sequence[Tuple[str, str]]) -> HandFlags:
    """
    Standard 5-card poker classification.
    Returns "at least" flags for pair+/two pair+/trips+/straight+.
    Straight+ counts straight flush too.
    Trips+ counts three-of-a-kind, full house, four-of-a-kind.
    Two pair+ counts two pair, full house.
    Pair+ counts any hand with >= 1 pair (pair, two pair, trips, full house, quads).
    """
    if len(cards) != 5:
        raise ValueError("evaluate_5 expects exactly 5 cards.")

    ranks = [r for (r, _) in cards]
    suits = [s for (_, s) in cards]

    rank_counts = Counter(ranks)
    counts_sorted = sorted(rank_counts.values(), reverse=True)  # e.g. [3,1,1]
    unique_ranks = len(rank_counts)

    flush = len(set(suits)) == 1
    straight = is_straight(ranks)

    # Determine best category (classic ordering)
    if straight and flush:
        best = "straight_flush"
    elif counts_sorted == [4, 1]:
        best = "four_of_a_kind"
    elif counts_sorted == [3, 2]:
        best = "full_house"
    elif flush:
        best = "flush"
    elif straight:
        best = "straight"
    elif counts_sorted == [3, 1, 1]:
        best = "three_of_a_kind"
    elif counts_sorted == [2, 2, 1]:
        best = "two_pair"
    elif counts_sorted == [2, 1, 1, 1]:
        best = "one_pair"
    else:
        best = "high_card"

    pair_plus = counts_sorted in ([2, 1, 1, 1], [2, 2, 1], [3, 1, 1], [3, 2], [4, 1])
    two_pair_plus = counts_sorted in ([2, 2, 1], [3, 2])
    trips_plus = counts_sorted in ([3, 1, 1], [3, 2], [4, 1])
    straight_plus = best in ("straight", "straight_flush")

    return HandFlags(
        pair_plus=pair_plus,
        two_pair_plus=two_pair_plus,
        trips_plus=trips_plus,
        straight_plus=straight_plus,
        best=best,
    )


def remove_cards(deck: List[Tuple[str, str]], dead: Iterable[Tuple[str, str]]) -> List[Tuple[str, str]]:
    dead_set = set(dead)
    return [c for c in deck if c not in dead_set]


def simulate(board3: Sequence[str], dead_cards: Sequence[str], trials: int, seed: int | None) -> dict:
    rng = random.Random(seed)

    board = [parse_card(c) for c in board3]
    dead = [parse_card(c) for c in dead_cards]

    # Validate uniqueness
    all_fixed = board + dead
    if len(set(all_fixed)) != len(all_fixed):
        dupes = [card_str(c) for c, n in Counter(all_fixed).items() if n > 1]
        raise ValueError(f"Duplicate fixed cards detected: {dupes}")

    deck = remove_cards(full_deck(), all_fixed)
    if len(deck) < 2:
        raise ValueError("Not enough cards left in deck after removing fixed cards.")

    stats = Counter()
    best_stats = Counter()
    for _ in range(trials):
        draw = rng.sample(deck, 2)
        hand = board + draw
        flags = evaluate_5(hand)

        # "at least" stats
        if flags.pair_plus:
            stats["pair_plus"] += 1
        if flags.two_pair_plus:
            stats["two_pair_plus"] += 1
        if flags.trips_plus:
            stats["trips_plus"] += 1
        if flags.straight_plus:
            stats["straight_plus"] += 1

        best_stats[flags.best] += 1

    def pct(x: int) -> float:
        return (x / trials) * 100.0

    return {
        "trials": trials,
        "pair_plus_pct": pct(stats["pair_plus"]),
        "two_pair_plus_pct": pct(stats["two_pair_plus"]),
        "trips_plus_pct": pct(stats["trips_plus"]),
        "straight_plus_pct": pct(stats["straight_plus"]),
        "best_breakdown_pct": {k: pct(v) for k, v in best_stats.items()},
        "remaining_deck_size": len(deck),
    }


def fmt_pct(x: float) -> str:
    return f"{x:6.2f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Monte Carlo stats for 5-card outcomes from a fixed 3-card board + 2 random draws."
    )
    parser.add_argument("--trials", type=int, default=500_000, help="Number of Monte Carlo trials (default: 500000)")
    parser.add_argument("--seed", type=int, default=1, help="RNG seed for reproducibility (default: 1)")
    args = parser.parse_args()

    # Your scenario:
    dead_cards = ["Kd", "6c", "2c", "5c", "Qc", "4c"]  # already used elsewhere
    option_a = ["6d", "7h", "9h"]
    option_b = ["5s", "6d", "7h"]

    res_a = simulate(option_a, dead_cards, trials=args.trials, seed=args.seed)
    res_b = simulate(option_b, dead_cards, trials=args.trials, seed=args.seed + 1)

    def print_res(name: str, board: Sequence[str], res: dict):
        print(f"\n{name}: {' '.join(board)}  (+ 2 random cards)  trials={res['trials']}  deck_left={res['remaining_deck_size']}")
        print(f"  pair+     : {fmt_pct(res['pair_plus_pct'])}")
        print(f"  two pair+ : {fmt_pct(res['two_pair_plus_pct'])}")
        print(f"  trips+    : {fmt_pct(res['trips_plus_pct'])}")
        print(f"  straight+ : {fmt_pct(res['straight_plus_pct'])}")

        # Optional: best-category breakdown (helps interpret where the mass is going)
        breakdown = res["best_breakdown_pct"]
        # show in a stable "ranking-ish" order
        order = [
            "straight_flush",
            "four_of_a_kind",
            "full_house",
            "flush",
            "straight",
            "three_of_a_kind",
            "two_pair",
            "one_pair",
            "high_card",
        ]
        print("  best-hand breakdown:")
        for k in order:
            if k in breakdown:
                print(f"    {k:16s} {fmt_pct(breakdown[k])}")

    print_res("Option A", option_a, res_a)
    print_res("Option B", option_b, res_b)


if __name__ == "__main__":
    main()

