"""Quick heuristic-only baseline diagnostic."""
import sys
import statistics
sys.path.insert(0, '.')
from scripts.selfplay_learn import generate_batch

print("Running 300-game heuristic-only baseline (new pivot-rule heuristic)...")
_, _, stats = generate_batch(300, seed=123, net=None)
print(f"  avg_score     = {stats['avg_score']:.3f}")
print(f"  roy_nonfoul   = {stats['avg_royalties_nonfoul']:.3f}")
print(f"  foul          = {stats['foul_pct']:.1f}%")
print(f"  net_magnitude = {stats['avg_net_magnitude']:.2f}")
print("(Old baseline:     avg_score=-1.200  roy_nonfoul=1.164  foul=33.0%)")
