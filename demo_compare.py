"""Compare a fresh ITS re-run (demo_run) with the submitted results. Used by run.bat option 2."""
import sys
import pandas as pd

fresh_path, sub_path = sys.argv[1], sys.argv[2]
try:
    new = pd.read_csv(fresh_path)
    old = pd.read_csv(sub_path)
except Exception as e:
    print("[ERROR] cannot read results:", e)
    sys.exit(1)
key = ["event", "entity", "signal"]
m = old.merge(new, on=key, suffixes=("_submitted", "_fresh"))
if len(m) != len(old) or len(new) != len(old):
    print(f"[ERROR] row mismatch: submitted {len(old)}, fresh {len(new)}, matched {len(m)}")
    sys.exit(1)
m["diff_pp"] = (m["pct_mean_fresh"] - m["pct_mean_submitted"]).abs()
print()
print("ITS impact (% change in signal during the shutdown): submitted vs fresh re-run")
print("-" * 74)
print(f"{'event':5} {'entity':12} {'signal':13} {'submitted %':>12} {'fresh %':>9} {'diff (pp)':>10}")
show = m[(m.entity == "Pakistan")]
for _, r in show.iterrows():
    print(f"{r.event:5} {r.entity:12} {r.signal:13} {r.pct_mean_submitted:12.1f} {r.pct_mean_fresh:9.1f} {r.diff_pp:10.2f}")
print("-" * 74)
print(f"{len(m)} series compared. Max difference {m.diff_pp.max():.2f} pp, mean {m.diff_pp.mean():.2f} pp (Monte Carlo noise).")
print(f"Fresh run: max R-hat {new.rhat_max.max():.3f}, min bulk ESS {new.ess_bulk_min.min():.0f}, divergences {int(new.divergences.sum())}.")
ok = m.diff_pp.max() < 2.0 and new.rhat_max.max() < 1.01
print("RESULT:", "REPRODUCED within Monte Carlo noise" if ok else "CHECK: larger difference than expected")
sys.exit(0)
