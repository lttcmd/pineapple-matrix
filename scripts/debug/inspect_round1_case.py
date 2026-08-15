from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.poker.cards import card_id_to_card
from backend.poker.round1_deal import solve_round1


RANKS = "23456789TJQKA"
SUITS = "shdc"


def _parse_csv_ints(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _pretty(ids: List[int]) -> str:
    out = []
    for cid in ids:
        c = card_id_to_card(int(cid))
        r = RANKS[int(c.rank) - 2]
        s = SUITS[int(c.suit)]
        out.append(f"{r}{s}({int(cid)})")
    return "[" + ", ".join(out) + "]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", default="")
    ap.add_argument("--middle", default="")
    ap.add_argument("--bottom", default="")
    ap.add_argument("--discard", default="")
    ap.add_argument("--deal", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--want-top", default="")
    ap.add_argument("--want-middle", default="")
    ap.add_argument("--want-bottom", default="")
    ap.add_argument("--want-discard", default="")
    args = ap.parse_args()

    top = _parse_csv_ints(args.top)
    middle = _parse_csv_ints(args.middle)
    bottom = _parse_csv_ints(args.bottom)
    discard = _parse_csv_ints(args.discard)
    deal = _parse_csv_ints(args.deal)
    want_top = _parse_csv_ints(args.want_top)
    want_mid = _parse_csv_ints(args.want_middle)
    want_bot = _parse_csv_ints(args.want_bottom)
    want_disc_raw = (args.want_discard or "").strip()
    want_disc = int(want_disc_raw) if want_disc_raw else None

    print("board:")
    print(" top   ", _pretty(top))
    print(" middle", _pretty(middle))
    print(" bottom", _pretty(bottom))
    print(" discard", _pretty(discard))
    print("deal:", _pretty(deal))
    print()

    cands = solve_round1(top=top, middle=middle, bottom=bottom, discard=discard, deal=deal, top_k=int(args.k))
    if want_top or want_mid or want_bot or (want_disc is not None):
        want_key = (
            tuple(sorted(int(x) for x in want_top)),
            tuple(sorted(int(x) for x in want_mid)),
            tuple(sorted(int(x) for x in want_bot)),
            want_disc,
        )
        found = None
        for i, c in enumerate(cands, start=1):
            d = c.as_dict()
            key = (
                tuple(sorted(int(x) for x in (d.get("place_top") or []))),
                tuple(sorted(int(x) for x in (d.get("place_middle") or []))),
                tuple(sorted(int(x) for x in (d.get("place_bottom") or []))),
                (int(d["discard_card"]) if d.get("discard_card") is not None else None),
            )
            if key == want_key:
                found = (i, float(d["score"]))
                break
        if found:
            print(f"WANT found: rank={found[0]} score={found[1]:.3f}")
        else:
            print("WANT not found in top-k output.")
        print()

    for i, c in enumerate(cands, start=1):
        d = c.as_dict()
        pt = list(d.get("place_top") or [])
        pm = list(d.get("place_middle") or [])
        pb = list(d.get("place_bottom") or [])
        dc = d.get("discard_card")
        dc_list = [int(dc)] if dc is not None else []
        print(
            f"#{i} score={float(d['score']):.3f} "
            f"pt={_pretty(pt)} pm={_pretty(pm)} pb={_pretty(pb)} disc={_pretty(dc_list) if dc_list else '—'}"
        )


if __name__ == "__main__":
    main()

