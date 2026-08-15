from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Iterable, Sequence

# Allow running from repo root or scripts/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.poker.cards import full_deck_ids  # noqa: E402
from backend.poker.ofc_scoring import score_hand  # noqa: E402
from backend.poker.round0_deal import solve_round0  # noqa: E402
from backend.poker.round1_deal import deal_round1, solve_round1  # noqa: E402
from backend.poker.round2_deal import deal_round2, solve_round2  # noqa: E402
from backend.poker.round3_deal import deal_round3, solve_round3  # noqa: E402
from backend.poker.round4_deal import deal_round4, solve_round4  # noqa: E402
from backend.poker.simulate import _is_fantasy_land  # noqa: E402


def _draw_initial5(seed: int) -> list[int]:
    deck = full_deck_ids()
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    rng.shuffle(deck)
    return [int(x) for x in deck[:5]]


def _apply_action(
    top: list[int],
    middle: list[int],
    bottom: list[int],
    discard: list[int],
    *,
    place_top: Sequence[int],
    place_middle: Sequence[int],
    place_bottom: Sequence[int],
    discard_card: int | None,
) -> None:
    top.extend(int(x) for x in place_top)
    middle.extend(int(x) for x in place_middle)
    bottom.extend(int(x) for x in place_bottom)
    if discard_card is not None:
        discard.append(int(discard_card))


def _seed_stream(seed: int) -> Iterable[int]:
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    while True:
        yield int(rng.getrandbits(32))


def run_sim(hands: int, seed: int) -> None:
    seed_iter = _seed_stream(seed)
    foul_count = 0
    fantasy_count = 0
    total_score = 0
    total_royalties_nonfoul = 0
    nonfoul = 0

    for _ in range(int(hands)):
        hand_seed = next(seed_iter)
        cards5 = _draw_initial5(hand_seed)
        r0 = solve_round0(cards5, top_k=1).best

        top = list(r0.top)
        middle = list(r0.middle)
        bottom = list(r0.bottom)
        discard: list[int] = []

        # Round 1
        deal1 = deal_round1(top=top, middle=middle, bottom=bottom, discard=discard, seed=next(seed_iter))
        a1 = solve_round1(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal1, top_k=1)[0]
        _apply_action(
            top,
            middle,
            bottom,
            discard,
            place_top=a1.place_top,
            place_middle=a1.place_middle,
            place_bottom=a1.place_bottom,
            discard_card=a1.discard_card,
        )

        # Round 2
        deal2 = deal_round2(top=top, middle=middle, bottom=bottom, discard=discard, seed=next(seed_iter))
        a2 = solve_round2(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal2, top_k=1)[0]
        _apply_action(
            top,
            middle,
            bottom,
            discard,
            place_top=a2.place_top,
            place_middle=a2.place_middle,
            place_bottom=a2.place_bottom,
            discard_card=a2.discard_card,
        )

        # Round 3
        deal3 = deal_round3(top=top, middle=middle, bottom=bottom, discard=discard, seed=next(seed_iter))
        a3 = solve_round3(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal3, top_k=1)[0]
        _apply_action(
            top,
            middle,
            bottom,
            discard,
            place_top=a3.place_top,
            place_middle=a3.place_middle,
            place_bottom=a3.place_bottom,
            discard_card=a3.discard_card,
        )

        # Round 4
        deal4 = deal_round4(top=top, middle=middle, bottom=bottom, discard=discard, seed=next(seed_iter))
        a4 = solve_round4(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal4, top_k=1)[0]
        _apply_action(
            top,
            middle,
            bottom,
            discard,
            place_top=a4.place_top,
            place_middle=a4.place_middle,
            place_bottom=a4.place_bottom,
            discard_card=a4.discard_card,
        )

        sb = score_hand(top, middle, bottom)
        total_score += int(sb.score)
        if sb.foul:
            foul_count += 1
            continue

        nonfoul += 1
        total_royalties_nonfoul += int(sb.top_royalty + sb.middle_royalty + sb.bottom_royalty)
        if _is_fantasy_land(top):
            fantasy_count += 1

    n = int(hands)
    foul_pct = (100.0 * foul_count / n) if n else 0.0
    fantasy_pct = (100.0 * fantasy_count / nonfoul) if nonfoul else 0.0
    rph_including_foul = (float(total_score) / n) if n else 0.0
    rph_excluding_foul = (float(total_royalties_nonfoul) / nonfoul) if nonfoul else 0.0

    print(f"HANDS: {n}")
    print(f"FOUL %: {foul_pct:.2f}% ({foul_count}/{n})")
    print(f"FANTASY LAND %: {fantasy_pct:.2f}% ({fantasy_count}/{nonfoul} nonfoul)")
    print(f"ROYALTIES PER HAND (including foul): {rph_including_foul:.3f}")
    print(f"ROYALTIES PER HAND (excluding foul): {rph_excluding_foul:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hands using top action each round (R0-R4).")
    parser.add_argument("--hands", type=int, default=1000, help="Number of hands to simulate.")
    parser.add_argument("--seed", type=int, default=123, help="Seed for repeatability.")
    args = parser.parse_args()
    run_sim(args.hands, args.seed)


if __name__ == "__main__":
    main()
