"""Live demo: ONE Bayesian ITS counterfactual fit (E2, 8 Feb 2024 election day, Pakistan, ping-slash24).

Same model and priors as notebook 02 (src/models.py), but reduced sampling so it finishes in about a minute:
4 chains x 500 tune x 500 draws, run in this process (cores=1, no multiprocessing).
Usage: python demo_its.py [event] [entity] [signal] [chains] [tune] [draws]
"""
import sys, time, pathlib, warnings, logging, os
T0 = time.time()
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("pymc").setLevel(logging.ERROR)
a = sys.argv[1:]
EVENT = a[0] if len(a) > 0 else "E2"
ENTITY = a[1] if len(a) > 1 else "Pakistan"
SIGNAL = a[2] if len(a) > 2 else "ping-slash24"
CHAINS = int(a[3]) if len(a) > 3 else 4
TUNE = int(a[4]) if len(a) > 4 else 500
DRAWS = int(a[5]) if len(a) > 5 else 500

print("Loading libraries (PyMC, PyTensor, ArviZ) ...", flush=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymc as pm
import models
from data_prep import EVENTS, load_hourly
from models import fit_event, impact_summary, diagnostics
from plots import plot_counterfactual

# run all chains in this process: avoids slow process start-up on Windows
_orig_sample = pm.sample
def _sample(*args, **kw):
    kw["cores"] = 1
    return _orig_sample(*args, **kw)
pm.sample = _sample

print(f"  libraries loaded in {time.time() - T0:.0f} s", flush=True)
ev = EVENTS.set_index("event").loc[EVENT]
series = load_hourly(ev.window)[f"{ENTITY}|{SIGNAL}"]
print(f"Series: {EVENT} | {ENTITY} | {SIGNAL}   (shutdown {ev.start} to {ev.end} UTC)")
print("Model : trend + daily + weekly Fourier terms, AR(1) Student-t errors (same priors as notebook 02)")
print(f"Sampling: NUTS, {CHAINS} chains x {TUNE} tune + {DRAWS} draws, cores=1 (full notebook: 4 x 1000 + 1000)")
print("Fitting the Bayesian model (compile + sampling) ...", flush=True)
t = time.time()
f = fit_event(series, ev.start, ev.end, kind="its", seed=2026 + 1, chains=CHAINS, tune=TUNE, draws=DRAWS)
t_fit = time.time() - t
imp, _ = impact_summary(f)
dg = diagnostics(f)
print(f"  fit finished in {t_fit:.0f} s", flush=True)

st = pd.read_csv(ROOT / "results" / "its_impact_recovery.csv")
row = st[(st.event == EVENT) & (st.entity == ENTITY) & (st.signal == SIGNAL)].iloc[0]
print()
print("=" * 66)
print(f"Impact during the shutdown ({int(imp['n_hours'])} h): % change vs counterfactual")
print(f"  this live demo : {imp['pct_mean']:6.2f} %   94% HDI [{imp['pct_lo']:.2f}, {imp['pct_hi']:.2f}]")
print(f"  stored full run: {row.pct_mean:6.2f} %   94% HDI [{row.pct_lo:.2f}, {row.pct_hi:.2f}]   (results/its_impact_recovery.csv)")
d = abs(imp["pct_mean"] - row.pct_mean)
print(f"  difference     : {d:.2f} percentage points")
print(f"  P(signal dropped) = {imp['p_drop']:.3f}   lost connectivity-hours = {imp['lost_h_mean']:.2f}")
print(f"Convergence: max R-hat (potential scale reduction factor) = {dg['rhat_max']:.3f}, "
      f"min bulk ESS (effective sample size) = {dg['ess_bulk_min']:.0f}, divergences = {dg['divergences']}")
ok = d < 1.0 and dg["rhat_max"] < 1.05
print("RESULT:", "OK - matches the stored full run within Monte Carlo noise" if ok else "CHECK - larger difference than expected")
print("=" * 66)

out = ROOT / "demo_run"
out.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 4))
plot_counterfactual(ax, f, series, title=f"{EVENT} | {ENTITY} | {SIGNAL}: live demo impact {imp['pct_mean']:.1f}% "
                    f"[{imp['pct_lo']:.1f}, {imp['pct_hi']:.1f}] (stored {row.pct_mean:.1f}%)")
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
png = out / "demo_its_counterfactual.png"
fig.savefig(png, dpi=150, bbox_inches="tight")
print(f"Plot saved: {png}")
print(f"Total time: {time.time() - T0:.0f} s")
if not os.environ.get("BDA_NO_OPEN"):
    os.startfile(str(png))
sys.exit(0 if ok else 2)
