from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _kw_counts(notes: list[str], *, top_k: int) -> list[tuple[str, int]]:
    # Tiny, deterministic keyword miner (kept intentionally simple).
    kws = [
        "flush",
        "straight",
        "foul",
        "block",
        "close",
        "open",
        "pair",
        "trips",
        "two pair",
        "fantasy",
        "fl",
    ]
    c: Counter[str] = Counter()
    for t in notes:
        tl = (t or "").lower()
        for k in kws:
            if k in tl:
                c[k] += 1
    return c.most_common(top_k)


def _one_line_note(note: str, *, limit: int) -> str:
    s = re.sub(r"\s+", " ", str(note or "").strip())
    if not s:
        return ""
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 1)].rstrip() + "…"


def _round0(top_n: int, kw_top: int, note_len: int) -> None:
    import eval_round0_feedback as r0  # type: ignore

    rows = r0.read_feedback(ROOT / "runs" / "feedback" / "round0_feedback.jsonl")
    if not rows:
        print("Round0: empty")
        return
    results = r0.eval_feedback(rows, top_k=25)
    n = len(results)
    exact = sum(1 for r in results if r.best == r.chosen)
    in_top10 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 10)

    print(f"Round0: rows={n} exact={exact/n:.1%} top10={in_top10/n:.1%}")

    disagreed = [r for r in results if r.best != r.chosen]
    if disagreed:
        disagreed.sort(key=lambda x: (x.chosen_rank if x.chosen_rank != 0 else 9999), reverse=True)
        print(f"  issues(top {min(top_n, len(disagreed))}):")
        for r in disagreed[:top_n]:
            note = _one_line_note(rows[r.idx].get("note", ""), limit=note_len)
            extra = f" | note={note}" if note else ""
            print(f"   - idx={r.idx} rank={r.chosen_rank}{extra}")

    notes = [str(r.get("note") or "") for r in rows]
    nonempty = sum(1 for t in notes if t.strip())
    kws = _kw_counts(notes, top_k=kw_top)
    if nonempty:
        print(f"  notes={nonempty}/{len(notes)} keywords={dict(kws)}")


def _round1(top_n: int, kw_top: int, note_len: int) -> None:
    import eval_round1_feedback as r1  # type: ignore

    rows = r1.read_feedback(ROOT / "runs" / "feedback" / "round1_feedback.jsonl")
    if not rows:
        print("Round1: empty")
        return
    results = r1.eval_feedback(rows, top_k=10)
    n = len(results)
    if n == 0:
        print("Round1: empty")
        return
    exact = sum(1 for r in results if r.best == r.chosen)
    in_top10 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 10)
    mism = n - exact
    print(f"Round1: rows={n} exact={exact/n:.1%} top10={in_top10/n:.1%} mismatches={mism}")

    if mism:
        disagreed = [r for r in results if r.best != r.chosen]
        disagreed.sort(key=lambda x: (x.chosen_rank if x.chosen_rank != 0 else 9999), reverse=True)
        print(f"  issues(top {min(top_n, len(disagreed))}):")
        for r in disagreed[:top_n]:
            note = _one_line_note(rows[r.idx].get("note", ""), limit=note_len)
            extra = f" | note={note}" if note else ""
            print(f"   - idx={r.idx} rank={r.chosen_rank}{extra}")

    notes = [str(r.get("note") or "") for r in rows]
    nonempty = sum(1 for t in notes if t.strip())
    kws = _kw_counts(notes, top_k=kw_top)
    if nonempty:
        print(f"  notes={nonempty}/{len(notes)} keywords={dict(kws)}")


def _round2(top_n: int, kw_top: int, note_len: int) -> None:
    import eval_round2_feedback as r2  # type: ignore

    rows = r2.read_feedback(ROOT / "runs" / "feedback" / "round2_feedback.jsonl")
    if not rows:
        print("Round2: empty")
        return
    results = r2.eval_feedback(rows, top_k=10)
    n = len(results)
    if n == 0:
        print("Round2: empty")
        return
    exact = sum(1 for r in results if r.best == r.chosen)
    in_top10 = sum(1 for r in results if r.chosen_rank != 0 and r.chosen_rank <= 10)
    mism = n - exact
    print(f"Round2: rows={n} exact={exact/n:.1%} top10={in_top10/n:.1%} mismatches={mism}")

    if mism:
        disagreed = [r for r in results if r.best != r.chosen]
        disagreed.sort(key=lambda x: (x.chosen_rank if x.chosen_rank != 0 else 9999), reverse=True)
        print(f"  issues(top {min(top_n, len(disagreed))}):")
        for r in disagreed[:top_n]:
            note = _one_line_note(rows[r.idx].get("note", ""), limit=note_len)
            extra = f" | note={note}" if note else ""
            print(f"   - idx={r.idx} rank={r.chosen_rank}{extra}")

    notes = [str(r.get("note") or "") for r in rows]
    nonempty = sum(1 for t in notes if t.strip())
    kws = _kw_counts(notes, top_k=kw_top)
    if nonempty:
        print(f"  notes={nonempty}/{len(notes)} keywords={dict(kws)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compact feedback summary for round0/1/2.")
    ap.add_argument("--rounds", default="all", help="all|round0|round1|round2|comma list")
    ap.add_argument("--top", type=int, default=3, help="How many issues to print per round")
    ap.add_argument("--kw", type=int, default=5, help="How many keyword hits to show")
    ap.add_argument("--note-len", type=int, default=90, help="Max chars of note snippet in output")
    args = ap.parse_args()

    rounds = args.rounds.strip().lower()
    want = set()
    if rounds == "all":
        want = {"round0", "round1", "round2"}
    else:
        want = {r.strip() for r in rounds.split(",") if r.strip()}

    if "round0" in want:
        _round0(args.top, args.kw, args.note_len)
    if "round1" in want:
        _round1(args.top, args.kw, args.note_len)
    if "round2" in want:
        _round2(args.top, args.kw, args.note_len)


if __name__ == "__main__":
    main()

