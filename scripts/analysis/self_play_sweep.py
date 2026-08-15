"""
Self-play parameter sweep.

Runs the bot against itself under different foul_lambda / dead_lambda settings
to find which combination gives the best trade-off of expected score and foul rate.

Usage:
    python scripts/self_play_sweep.py --hands 200 --seed 42
    python scripts/self_play_sweep.py --hands 500 --seed 42 --rollouts 8

The script prints a ranked table of parameter combinations.
Best setting = highest avg royalties among non-fouled hands.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

# Make sure the project root is on the path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.poker.simulate import simulate_hand, _is_fantasy_land


def run_config(
    *,
    hands: int,
    seed: int,
    rollouts: int,
    rollout_top_k: int,
    foul_lambda: float,
    dead_lambda: float,
    strict_late_dead: bool,
) -> dict[str, Any]:
    """Run N hands with the given config and return aggregate stats."""
    total = 0
    foul_n = 0
    fantasy_n = 0
    score_sum = 0.0
    roy_sum = 0.0

    for i in range(hands):
        h = simulate_hand(
            seed,
            i,
            rollouts=rollouts,
            rollout_top_k=rollout_top_k,
            rollout_lambda=foul_lambda,
            strict_late_dead=strict_late_dead,
            dead_lambda=dead_lambda,
        )
        total += 1
        score_sum += h.final_score
        if h.final_foul:
            foul_n += 1
        else:
            roy_sum += sum(h.final_royalties.values())
            if _is_fantasy_land(h.final.top):
                fantasy_n += 1

    nonfoul = max(1, total - foul_n)
    foul_pct = 100.0 * foul_n / total
    avg_score = score_sum / total
    avg_roy = roy_sum / nonfoul
    fl_pct = 100.0 * fantasy_n / nonfoul

    return {
        "foul_lambda": foul_lambda,
        "dead_lambda": dead_lambda,
        "strict_late_dead": strict_late_dead,
        "rollouts": rollouts,
        "foul_pct": round(foul_pct, 2),
        "avg_score": round(avg_score, 3),
        "avg_royalties_nonfoul": round(avg_roy, 3),
        "fantasy_land_pct": round(fl_pct, 2),
        "hands": total,
        "fouls": foul_n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Sweep bot parameters via self-play to find optimal settings.")
    ap.add_argument("--hands", type=int, default=200,
                    help="Simulated hands per config (more = slower but more reliable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rollouts", type=int, default=0,
                    help="Rollouts per decision (0=heuristic only, fast; 8-20=better but slow)")
    ap.add_argument("--rollout-top-k", type=int, default=8)
    ap.add_argument("--out", type=str, default="",
                    help="Optional path to write results JSON")
    ap.add_argument("--quick", action="store_true",
                    help="Quick sweep: only 3 foul_lambda values (for testing)")
    args = ap.parse_args()

    if args.quick:
        foul_lambdas = [5.0, 15.0, 30.0]
        dead_lambdas = [40.0]
        strict_options = [False]
    else:
        foul_lambdas = [2.0, 5.0, 10.0, 18.0, 30.0, 50.0]
        dead_lambdas = [20.0, 40.0, 60.0, 80.0]
        strict_options = [False, True]

    configs = list(itertools.product(foul_lambdas, dead_lambdas, strict_options))
    # Skip dead_lambda / strict combos that don't make sense (strict without high dead_lambda).
    configs = [
        (fl, dl, sl)
        for fl, dl, sl in configs
        if not (sl and dl < 40.0)
    ]

    print(f"Running {len(configs)} configs × {args.hands} hands each")
    print(f"Rollouts per decision: {args.rollouts}")
    print("-" * 80)

    results = []
    for idx, (fl, dl, sl) in enumerate(configs, 1):
        label = f"fl={fl:.0f} dl={dl:.0f} strict={sl}"
        print(f"[{idx:2d}/{len(configs)}] {label} ...", end=" ", flush=True)
        r = run_config(
            hands=args.hands,
            seed=args.seed,
            rollouts=args.rollouts,
            rollout_top_k=args.rollout_top_k,
            foul_lambda=fl,
            dead_lambda=dl,
            strict_late_dead=sl,
        )
        results.append(r)
        print(
            f"foul={r['foul_pct']:.1f}%  avg_score={r['avg_score']:.2f}"
            f"  avg_roy(nonfoul)={r['avg_royalties_nonfoul']:.2f}"
            f"  FL={r['fantasy_land_pct']:.1f}%"
        )

    # Rank by: highest avg_royalties_nonfoul (primary), lowest foul_pct (secondary).
    ranked = sorted(results, key=lambda x: (x["avg_royalties_nonfoul"], -x["foul_pct"]), reverse=True)

    print("\n" + "=" * 80)
    print("RANKED RESULTS (best first by avg royalties on non-fouled hands)")
    print("=" * 80)
    print(f"{'Rank':<5} {'foul_λ':<8} {'dead_λ':<8} {'strict':<7} "
          f"{'Foul%':<8} {'AvgScore':<10} {'AvgRoy':<10} {'FL%':<6}")
    print("-" * 80)
    for i, r in enumerate(ranked, 1):
        print(
            f"{i:<5} {r['foul_lambda']:<8.0f} {r['dead_lambda']:<8.0f} "
            f"{str(r['strict_late_dead']):<7} "
            f"{r['foul_pct']:<8.1f} {r['avg_score']:<10.3f} "
            f"{r['avg_royalties_nonfoul']:<10.3f} {r['fantasy_land_pct']:<6.1f}"
        )

    best = ranked[0]
    print(f"\nBEST CONFIG: foul_lambda={best['foul_lambda']}, dead_lambda={best['dead_lambda']}, "
          f"strict_late_dead={best['strict_late_dead']}")
    print(f"  foul_pct={best['foul_pct']:.1f}%, avg_score={best['avg_score']:.3f}, "
          f"avg_royalties(nonfoul)={best['avg_royalties_nonfoul']:.3f}")

    if args.out:
        out_path = Path(args.out)
    else:
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = ROOT / "runs" / f"sweep_{ts}_h{args.hands}_s{args.seed}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"ranked": ranked, "best": best}, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
