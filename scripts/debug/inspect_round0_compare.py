import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.poker.round0_deal import Round0Placement, score_round0_placement  # noqa: E402


def _csv_ints(s: str) -> list[int]:
    s = (s or "").strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def _placement(top: str, mid: str, bot: str) -> Round0Placement:
    return Round0Placement(top=tuple(_csv_ints(top)), middle=tuple(_csv_ints(mid)), bottom=tuple(_csv_ints(bot)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deal", required=True, help="CSV ids (5 cards)")
    ap.add_argument("--top", default="")
    ap.add_argument("--middle", default="")
    ap.add_argument("--bottom", default="")
    ap.add_argument("--top2", default="")
    ap.add_argument("--middle2", default="")
    ap.add_argument("--bottom2", default="")
    args = ap.parse_args()

    deal = tuple(_csv_ints(args.deal))
    p1 = _placement(args.top, args.middle, args.bottom)
    b1 = score_round0_placement(deal, p1)
    print("P1:", p1)
    print(" total", float(b1.total))
    print(" hard_flags", list(getattr(b1, "hard_flags", [])))
    print(" strength", getattr(b1, "strength_top", None), getattr(b1, "strength_middle", None), getattr(b1, "strength_bottom", None))
    print(" s_hard", float(getattr(b1, "s_hard", 0.0)))
    print(" s_shape", float(getattr(b1, "s_shape", 0.0)))
    print(" s_order", float(getattr(b1, "s_order", 0.0)))
    print(" s_bottom_plan", float(getattr(b1, "s_bottom_plan", 0.0)))
    print(" s_middle_plan", float(getattr(b1, "s_middle_plan", 0.0)))
    print(" s_top_trash", float(getattr(b1, "s_top_trash", 0.0)))
    print(" s_steal", float(getattr(b1, "s_steal", 0.0)))
    print()

    if args.top2 or args.middle2 or args.bottom2:
        p2 = _placement(args.top2, args.middle2, args.bottom2)
        b2 = score_round0_placement(deal, p2)
        print("P2:", p2)
        print(" total", float(b2.total))
        print(" hard_flags", list(getattr(b2, "hard_flags", [])))
        print(" strength", getattr(b2, "strength_top", None), getattr(b2, "strength_middle", None), getattr(b2, "strength_bottom", None))
        print(" s_hard", float(getattr(b2, "s_hard", 0.0)))
        print(" s_shape", float(getattr(b2, "s_shape", 0.0)))
        print(" s_order", float(getattr(b2, "s_order", 0.0)))
        print(" s_bottom_plan", float(getattr(b2, "s_bottom_plan", 0.0)))
        print(" s_middle_plan", float(getattr(b2, "s_middle_plan", 0.0)))
        print(" s_top_trash", float(getattr(b2, "s_top_trash", 0.0)))
        print(" s_steal", float(getattr(b2, "s_steal", 0.0)))
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

