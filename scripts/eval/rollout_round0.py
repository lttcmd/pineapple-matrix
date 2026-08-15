from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import argparse
import random
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from backend.poker.cards import card_id_to_card, full_deck_ids
from backend.poker.cards import remaining_deck_ids
from backend.poker.ofc_scoring import score_hand
from backend.poker.round0_deal import solve_round0
from backend.poker.round1_deal import deal_round1, solve_round1
from backend.poker.round2_deal import deal_round2, solve_round2
from backend.poker.round3_deal import deal_round3, solve_round3
from backend.poker.round4_deal import deal_round4, solve_round4


@dataclass(frozen=True, slots=True)
class RolloutResult:
    candidate: Dict[str, object]
    avg_score: float
    foul_rate: float
    fantasy_rate: float


def _card_str(cid: int) -> str:
    c = card_id_to_card(int(cid))
    rank_map = {14: "A", 13: "K", 12: "Q", 11: "J", 10: "T"}
    rank = rank_map.get(int(c.rank), str(int(c.rank)))
    suit = "shdc"[int(c.suit)]
    return f"{rank}{suit}"


def _fmt_cards(cards: Sequence[int]) -> str:
    return "[" + " ".join(_card_str(int(cid)) for cid in cards) + "]"


def _is_fantasy_land(top: Sequence[int]) -> bool:
    """
    Fantasy land trigger (common Pineapple rule): top is QQ+ OR trips.
    """
    if len(top) != 3:
        return False
    ranks = sorted((card_id_to_card(cid).rank for cid in top), reverse=True)
    r1, r2, r3 = ranks
    if r1 == r2 == r3:
        return True
    if r1 == r2 or r2 == r3:
        pair = r2
        return pair >= 12  # QQ+
    return False


def _deal5(seed: int) -> List[int]:
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    deck = full_deck_ids()
    rng.shuffle(deck)
    return deck[:5]


def _apply_round_candidate(state: Dict[str, List[int]], cand: object) -> None:
    def _get(name: str, default):
        if isinstance(cand, dict):
            return cand.get(name, default)
        return getattr(cand, name, default)

    state["top"] += list(_get("place_top", []))
    state["middle"] += list(_get("place_middle", []))
    state["bottom"] += list(_get("place_bottom", []))
    disc = _get("discard_card", None)
    if disc is not None:
        state["discard"].append(int(disc))


def _solve_round1(
    top: List[int],
    middle: List[int],
    bottom: List[int],
    discard: List[int],
    deal: List[int],
    top_k: int,
) -> List[object]:
    return solve_round1(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, top_k=top_k)


def _solve_round2(
    top: List[int],
    middle: List[int],
    bottom: List[int],
    discard: List[int],
    deal: List[int],
    top_k: int,
) -> List[object]:
    return solve_round2(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, top_k=top_k)


def _solve_round3(
    top: List[int],
    middle: List[int],
    bottom: List[int],
    discard: List[int],
    deal: List[int],
    top_k: int,
) -> List[object]:
    return solve_round3(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, top_k=top_k)


def _solve_round4(
    top: List[int],
    middle: List[int],
    bottom: List[int],
    discard: List[int],
    deal: List[int],
    top_k: int,
) -> List[object]:
    return solve_round4(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, top_k=top_k)


def _playout_from_round1(
    *,
    top: List[int],
    middle: List[int],
    bottom: List[int],
    discard: List[int],
    rng: random.Random,
) -> int:
    # Round 1
    deal1 = deal_round1(top=top, middle=middle, bottom=bottom, discard=discard, seed=rng.randint(1, 2**31 - 1))
    c1 = _solve_round1(top, middle, bottom, discard, deal1, 1)[0]
    state = {"top": list(top), "middle": list(middle), "bottom": list(bottom), "discard": list(discard)}
    _apply_round_candidate(state, c1)

    # Round 2
    deal2 = deal_round2(
        top=state["top"],
        middle=state["middle"],
        bottom=state["bottom"],
        discard=state["discard"],
        seed=rng.randint(1, 2**31 - 1),
    )
    c2 = _solve_round2(
        state["top"],
        state["middle"],
        state["bottom"],
        state["discard"],
        deal2,
        1,
    )[0]
    _apply_round_candidate(state, c2)

    # Round 3
    deal3 = deal_round3(
        top=state["top"],
        middle=state["middle"],
        bottom=state["bottom"],
        discard=state["discard"],
        seed=rng.randint(1, 2**31 - 1),
    )
    c3 = _solve_round3(
        state["top"],
        state["middle"],
        state["bottom"],
        state["discard"],
        deal3,
        1,
    )[0]
    _apply_round_candidate(state, c3)

    # Round 4
    deal4 = deal_round4(
        top=state["top"],
        middle=state["middle"],
        bottom=state["bottom"],
        discard=state["discard"],
        seed=rng.randint(1, 2**31 - 1),
    )
    c4 = _solve_round4(
        state["top"],
        state["middle"],
        state["bottom"],
        state["discard"],
        deal4,
        1,
    )[0]
    _apply_round_candidate(state, c4)

    sb = score_hand(state["top"], state["middle"], state["bottom"])
    return int(sb.score)


def _sample_deals(used: Sequence[int], count: int, rng: random.Random) -> List[List[int]]:
    deck = remaining_deck_ids(list(used))
    if len(deck) < 3:
        return []
    deals: List[List[int]] = []
    seen: set[Tuple[int, int, int]] = set()
    attempts = 0
    target = int(max(0, count))
    while len(deals) < target and attempts < target * 10:
        deal = sorted(rng.sample(deck, 3))
        key = (deal[0], deal[1], deal[2])
        if key not in seen:
            seen.add(key)
            deals.append(deal)
        attempts += 1
    return deals


def _progress(label: str, current: int, total: int, last: int, bar_width: int = 28) -> int:
    if total <= 0:
        return last
    percent = int((current / total) * 100)
    if percent != last and percent % 5 == 0:
        filled = int(bar_width * percent / 100)
        bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
        print(f"{label} {bar} {percent:3d}% ({current}/{total})")
        return percent
    return last


def rollout_round0(
    cards5: Sequence[int],
    *,
    top_k: int = 4,
    round1_top_k: int = 8,
    round1_deals: int = 4,
    round1_action_k: int = 4,
    round2_deals: int = 4,
    round2_action_k: int = 4,
    round3_deals: int = 4,
    round3_action_k: int = 4,
    round4_deals: int = 4,
    show_progress: bool = True,
    show_config: bool = True,
    seed: int = 1337,
) -> List[RolloutResult]:
    """
    Rollout evaluator for Round 0.
    - Use top_k candidates from solve_round0
    - Round1: top round1_top_k candidates; sample round1_deals deals; keep top round1_action_k actions
    - Round2: sample round2_deals per board; keep top round2_action_k actions
    - Round3: sample round3_deals per board; keep top round3_action_k actions
    - Round4: for each board, sample round4_deals and solve directly
    """
    def _get_top_candidates(cards: Sequence[int], k: int) -> list[dict]:
        return list(solve_round0(cards, top_k=int(k)).top_candidates)

    rng = random.Random(int(seed))
    candidates = _get_top_candidates(cards5, top_k)
    results: List[RolloutResult] = []
    if show_config:
        print(
            "rollout config: "
            f"r0_top={top_k} r1_top={round1_top_k} r1_deals={round1_deals} r1_k={round1_action_k} "
            f"r2_deals={round2_deals} r2_k={round2_action_k} r3_deals={round3_deals} r3_k={round3_action_k} "
            f"r4_deals={round4_deals}"
        )

    total_cands = len(candidates)
    done_cands = 0
    last_r0 = -1
    total_r1 = 0
    total_r2 = 0
    total_r3 = 0
    total_r4 = 0
    done_r1 = 0
    done_r2 = 0
    done_r3 = 0
    done_r4 = 0
    last_r1 = -1
    last_r2 = -1
    last_r3 = -1
    last_r4 = -1

    total_trials = 0
    total_foul = 0
    total_nonfoul = 0
    total_fantasy = 0

    for cand in candidates:
        top = list(cand["top"])
        middle = list(cand["middle"])
        bottom = list(cand["bottom"])
        discard: List[int] = []

        total = 0.0
        foul_count = 0
        fantasy_count = 0
        nonfoul_count = 0
        trials = 0

        deals1 = _sample_deals(
            list(top) + list(middle) + list(bottom) + list(discard),
            int(round1_deals),
            rng,
        )
        # Round 1 expansion
        round1_states: List[Dict[str, List[int]]] = []
        total_r1 += len(deals1) * max(1, int(round1_action_k))
        for d1 in deals1:
            c1_list = _solve_round1(
                top=top,
                middle=middle,
                bottom=bottom,
                discard=discard,
                deal=d1,
                top_k=int(round1_top_k),
            )
            c1_keep = c1_list[: max(1, int(round1_action_k))]
            for c1 in c1_keep:
                state1 = {"top": list(top), "middle": list(middle), "bottom": list(bottom), "discard": list(discard)}
                _apply_round_candidate(state1, c1)
                round1_states.append(state1)
                done_r1 += 1
                if show_progress:
                    last_r1 = _progress("R1", done_r1, total_r1, last_r1)

        # Round 2 expansion
        round2_states: List[Dict[str, List[int]]] = []
        total_r2 += len(round1_states) * int(round2_deals) * max(1, int(round2_action_k))
        for state1 in round1_states:
            deals2 = _sample_deals(
                list(state1["top"]) + list(state1["middle"]) + list(state1["bottom"]) + list(state1["discard"]),
                int(round2_deals),
                rng,
            )
            for d2 in deals2:
                c2_list = _solve_round2(
                    top=state1["top"],
                    middle=state1["middle"],
                    bottom=state1["bottom"],
                    discard=state1["discard"],
                    deal=d2,
                    top_k=int(round2_action_k),
                )
                c2_keep = c2_list[: max(1, int(round2_action_k))]
                for c2 in c2_keep:
                    state2 = {
                        "top": list(state1["top"]),
                        "middle": list(state1["middle"]),
                        "bottom": list(state1["bottom"]),
                        "discard": list(state1["discard"]),
                    }
                    _apply_round_candidate(state2, c2)
                    round2_states.append(state2)
                    done_r2 += 1
                    if show_progress:
                        last_r2 = _progress("R2", done_r2, total_r2, last_r2)

        # Round 3 expansion
        round3_states: List[Dict[str, List[int]]] = []
        total_r3 += len(round2_states) * int(round3_deals) * max(1, int(round3_action_k))
        for state2 in round2_states:
            deals3 = _sample_deals(
                list(state2["top"]) + list(state2["middle"]) + list(state2["bottom"]) + list(state2["discard"]),
                int(round3_deals),
                rng,
            )
            for d3 in deals3:
                c3_list = _solve_round3(
                    top=state2["top"],
                    middle=state2["middle"],
                    bottom=state2["bottom"],
                    discard=state2["discard"],
                    deal=d3,
                    top_k=int(round3_action_k),
                )
                c3_keep = c3_list[: max(1, int(round3_action_k))]
                for c3 in c3_keep:
                    state3 = {
                        "top": list(state2["top"]),
                        "middle": list(state2["middle"]),
                        "bottom": list(state2["bottom"]),
                        "discard": list(state2["discard"]),
                    }
                    _apply_round_candidate(state3, c3)
                    round3_states.append(state3)
                    done_r3 += 1
                    if show_progress:
                        last_r3 = _progress("R3", done_r3, total_r3, last_r3)

        # Round 4 evaluation
        total_r4 += len(round3_states) * int(round4_deals)
        for state3 in round3_states:
            deals4 = _sample_deals(
                list(state3["top"]) + list(state3["middle"]) + list(state3["bottom"]) + list(state3["discard"]),
                int(round4_deals),
                rng,
            )
            for d4 in deals4:
                c4 = _solve_round4(
                    top=state3["top"],
                    middle=state3["middle"],
                    bottom=state3["bottom"],
                    discard=state3["discard"],
                    deal=d4,
                    top_k=1,
                )[0]
                state4 = {
                    "top": list(state3["top"]),
                    "middle": list(state3["middle"]),
                    "bottom": list(state3["bottom"]),
                    "discard": list(state3["discard"]),
                }
                _apply_round_candidate(state4, c4)
                sb = score_hand(state4["top"], state4["middle"], state4["bottom"])
                score = int(sb.score)
                total += float(score)
                trials += 1
                if score < 0:
                    foul_count += 1
                else:
                    nonfoul_count += 1
                    if _is_fantasy_land(state4["top"]):
                        fantasy_count += 1
                done_r4 += 1
                if show_progress:
                    last_r4 = _progress("R4", done_r4, total_r4, last_r4)

        denom = max(1, int(trials))
        avg_score = total / float(denom)
        foul_rate = float(foul_count) / float(denom)
        fantasy_rate = float(fantasy_count) / float(nonfoul_count) if nonfoul_count else 0.0
        total_trials += int(trials)
        total_foul += int(foul_count)
        total_nonfoul += int(nonfoul_count)
        total_fantasy += int(fantasy_count)
        results.append(
            RolloutResult(
                candidate=dict(cand),
                avg_score=avg_score,
                foul_rate=foul_rate,
                fantasy_rate=fantasy_rate,
            )
        )

        done_cands += 1
        if show_progress:
            last_r0 = _progress("R0", done_cands, total_cands, last_r0)

    results.sort(key=lambda r: float(r.avg_score), reverse=True)
    if show_config:
        print(
            "rollout stats: "
            f"boards={total_trials} fouls={total_foul} nonfoul={total_nonfoul} "
            f"fantasy={total_fantasy}"
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round0 rollout evaluator (single hand).")
    parser.add_argument("--r0-top", type=int, default=4, help="Round0 top_k")
    parser.add_argument("--r1-top", type=int, default=8, help="Round1 top_k")
    parser.add_argument("--r1-deals", type=int, default=4, help="Round1 deals per candidate")
    parser.add_argument("--r1-k", type=int, default=4, help="Round1 actions kept per deal")
    parser.add_argument("--r2-deals", type=int, default=4, help="Round2 deals per board")
    parser.add_argument("--r2-k", type=int, default=4, help="Round2 actions kept per deal")
    parser.add_argument("--r3-deals", type=int, default=4, help="Round3 deals per board")
    parser.add_argument("--r3-k", type=int, default=4, help="Round3 actions kept per deal")
    parser.add_argument("--r4-deals", type=int, default=4, help="Round4 deals per board")
    parser.add_argument("--seed", type=int, default=1337, help="RNG seed for rollouts")
    parser.add_argument("--hand-seed", type=int, default=7, help="Seed for demo hand")
    parser.add_argument("--no-progress", action="store_true", help="Disable per-round progress")
    parser.add_argument("--no-config", action="store_true", help="Disable config print")
    args = parser.parse_args()

    demo_seed = int(args.hand_seed)
    sample = _deal5(demo_seed)
    print(f"hand={_fmt_cards(sample)} seed={demo_seed}")
    base_top_k = max(10, int(args.r0_top))
    base = solve_round0(sample, top_k=base_top_k)
    base_candidates = list(base.top_candidates)
    print("\nTop 10 (heuristic):")
    for c in base_candidates[:10]:
        top = _fmt_cards(c["top"])
        mid = _fmt_cards(c["middle"])
        bot = _fmt_cards(c["bottom"])
        print(f"score={c['score_total']:.2f} top={top} mid={mid} bot={bot}")

    t0 = time.perf_counter()
    out = rollout_round0(
        sample,
        top_k=int(args.r0_top),
        round1_top_k=int(args.r1_top),
        round1_deals=int(args.r1_deals),
        round1_action_k=int(args.r1_k),
        round2_deals=int(args.r2_deals),
        round2_action_k=int(args.r2_k),
        round3_deals=int(args.r3_deals),
        round3_action_k=int(args.r3_k),
        round4_deals=int(args.r4_deals),
        seed=int(args.seed),
        show_progress=not args.no_progress,
        show_config=not args.no_config,
    )
    elapsed = time.perf_counter() - t0
    print(f"rollout time: {elapsed:.3f}s")
    print("\nTop 10 (rollout-adjusted):")
    for r in out[:10]:
        top = _fmt_cards(r.candidate["top"])
        mid = _fmt_cards(r.candidate["middle"])
        bot = _fmt_cards(r.candidate["bottom"])
        print(
            f"avg={r.avg_score:.2f} foul={r.foul_rate:.2f} fl={r.fantasy_rate:.2f} "
            f"top={top} mid={mid} bot={bot}"
        )
