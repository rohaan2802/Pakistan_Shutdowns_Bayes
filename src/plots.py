"""Small plotting helpers shared by the notebooks."""
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from models import to_orig

PKT = pd.Timedelta(hours=5)


def plot_counterfactual(ax, f, series, title="", show_days_before=4, hdi=0.94):
    """Observed signal vs Bayesian counterfactual (median + 94% predictive band), times in PKT."""
    a = f["start"] - pd.Timedelta(days=show_days_before)
    pre = series[a:f["start"]]
    q = (1 - hdi) / 2
    lo, med, hi = (to_orig(f, np.quantile(f["z_rep"], p, axis=0)) for p in (q, 0.5, 1 - q))
    g = f["grid"] + PKT
    ax.plot(pre.index + PKT, pre.values, color="0.35", lw=0.9, label="observed (training)")
    ax.fill_between(g, lo, hi, color="#4c9be8", alpha=0.3, lw=0, label="94% counterfactual band")
    ax.plot(g, med, color="#1f63b4", lw=1.0, ls="--", label="counterfactual median")
    ax.plot(g, f["obs"].values, color="black", lw=1.0, label="observed")
    ax.axvspan(f["start"] + PKT, f["end"] + PKT, color="#d62728", alpha=0.15, label="reported shutdown")
    ax.set_title(title, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(labelsize=7)
    return ax
