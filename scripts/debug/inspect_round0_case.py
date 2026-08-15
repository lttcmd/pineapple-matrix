import argparse
import sys
from pathlib import Path

# Ensure repo root is on sys.path so `backend.*` imports work when running from scripts/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.poker.round0_deal import solve_round0  # noqa: E402


def _parse_csv_ints(s: str) -> list[int]:
    s = (s or "").strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deal", required=True, help="CSV card ids, e.g. 37,34,15,18,6")
    ap.add_argument("--k", type=int, default=15, help="Top-K to print")
    args = ap.parse_args()

    deal = _parse_csv_ints(args.deal)
    res = solve_round0(deal, top_k=args.k)

    def _fmt(ids: list[int]) -> str:
        return "[" + ", ".join(str(i) for i in ids) + "]"

    print(f"deal={list(res.dealt5)}")
    for i, c in enumerate(res.top_candidates, 1):
        score = float(c.get("score_total", 0.0))
        pt = list(c.get("top", []))
        pm = list(c.get("middle", []))
        pb = list(c.get("bottom", []))
        counts = list(c.get("counts", []))
        print(f"#{i} score={score:.3f} counts={counts} top={_fmt(pt)} mid={_fmt(pm)} bot={_fmt(pb)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

