# %% [markdown]
# # 02 · Bayesian interrupted time series: counterfactual impact (RQ1) and recovery time (RQ3)
#
# **Idea.** For every (event, region, signal) we learn what "normal" connectivity looks like in the 14 days *before* the shutdown,
# then ask the model what the signal *would* have done during the shutdown if nothing had happened. The gap between the observed
# signal and this counterfactual is the shutdown effect, and because the model is Bayesian we get a full posterior for it.
#
# **Model** (see `src/models.py`, kind = `"its"`), on the standardised log signal $z_t = (\log y_t - m)/s$:
#
# $$z_t = \underbrace{\alpha + \beta w_t + \sum_{k=1}^{3}\big[a_k\cos\tfrac{2\pi k h_t}{24} + b_k\sin\tfrac{2\pi k h_t}{24}\big] + \sum_{k=1}^{2}\big[c_k\cos\tfrac{2\pi k d_t}{7} + e_k\sin\tfrac{2\pi k d_t}{7}\big]}_{f(x_t):\ \text{trend + daily + weekly seasonality}} + r_t$$
# $$r_t = \rho\, r_{t-1} + \varepsilon_t,\qquad \varepsilon_t \sim \text{StudentT}(\nu, 0, \sigma)$$
#
# Priors: $\alpha\sim N(0,1)$, $\beta\sim N(0,0.25)$, Fourier coefficients $\sim N(0,0.5)$, $\rho\sim\text{Beta}(2,2)$, $\sigma\sim\text{HalfNormal}(0.5)$,
# $\nu\sim\text{Gamma}(2,0.1)$. Because $z$ is standardised these priors are weakly informative (they allow seasonal swings of a few SDs).
#
# * Student-t errors: IODA series have occasional spikes; a t-likelihood stops them from dragging the fit.
# * AR(1) residuals: hourly residuals are strongly autocorrelated. Ignoring this would make the credible intervals far too narrow.
#   AR(1) is the Euler-Maruyama discretisation of an Ornstein-Uhlenbeck SDE (link to our gallery pick A5).
# * Posterior inference: NUTS, 4 chains × 1000 draws after 1000 tuning steps, `target_accept=0.9`.
#
# **Impact** (per posterior predictive draw, over the reported shutdown hours): % change $=\sum_t y_t / \sum_t \tilde y_t - 1$ and
# lost connectivity-hours $=\sum_t (1 - y_t/\tilde y_t)$, where $\tilde y_t$ is a simulated no-shutdown path. One connectivity-hour = one hour of total loss of the measured signal.
#
# **Recovery** (RQ3): for each draw, the first hour after the reported end that begins 6 consecutive hours where the observed signal is above the lower edge of
# the 94% predictive band. This gives a posterior distribution of the recovery time.
#
# **Abbreviations used in this notebook (full forms):** AR(1) = first-order autoregressive (process); BGP = Border Gateway Protocol; gtr = Google Transparency Report traffic (IODA datasource); IODA = Internet Outage Detection and Analysis; ITS = interrupted time series; merit-nt = Merit network telescope (IODA datasource of unsolicited background traffic); NUTS = No-U-Turn Sampler; ping-slash24 = IODA datasource: number of /24 blocks (256 IPv4 addresses each) that answer ping probes; RQ = research question (RQ1 to RQ4); E1 = Event 1 (May 2023 nationwide shutdown); E4 = Event 4 (Aug 2025 Balochistan).

# %%
import sys, pathlib, time, json, warnings
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)
import logging
warnings.formatwarning = lambda msg, cat, *a, **k: f"{cat.__name__}: {msg}\n"   # show warnings without machine-specific file paths
warnings.filterwarnings("ignore", message=".*BLAS.*")                                # PyTensor BLAS performance note (harmless)
warnings.filterwarnings("ignore", message="invalid value encountered in subtract")   # np.quantile over 'not recovered' (inf) draws
logging.getLogger("pytensor.tensor.blas").setLevel(logging.ERROR)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, arviz as az, pymc as pm
from data_prep import EVENTS, load_hourly
from models import fit_event, impact_summary, recovery_time, diagnostics, to_orig, PARAMS
from plots import plot_counterfactual
FIG = ROOT / "figures"; RES = ROOT / "results"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})
SEED = 2026
print("PyMC", pm.__version__, "| ArviZ", az.__version__)

# %% [markdown]
# ## Which series we model
# Main signal `ping-slash24` for every entity inside each event's scope, plus national Google traffic (`gtr`).

# %%
series_list = []
for _, r in EVENTS.iterrows():
    for ent in r.entities.split(";"):
        series_list.append((r.event, ent, "ping-slash24"))
    series_list.append((r.event, "Pakistan", "gtr"))
series_list = list(dict.fromkeys(series_list))
print(len(series_list), "series"); series_list

# %%
ev = EVENTS.set_index("event")
fits, rows, rec_draws, t_all = {}, [], {}, time.time()
for k, (e, ent, sig) in enumerate(series_list):
    r = ev.loc[e]
    s = load_hourly(r.window)[f"{ent}|{sig}"]
    t = time.time()
    f = fit_event(s, r.start, r.end, kind="its", seed=SEED + k)
    imp, _ = impact_summary(f)
    rec, rd = recovery_time(f)
    dg = diagnostics(f)
    rows.append(dict(event=e, entity=ent, signal=sig, **imp, **rec, **dg,
                     rho_mean=float(f["rho"].mean()), nu_mean=float(f["nu"].mean()), fit_seconds=round(time.time() - t, 1)))
    fits[(e, ent, sig)] = f
    rec_draws[(e, ent, sig)] = rd
print(f"total ITS fitting time: {time.time() - t_all:.0f} s")
res = pd.DataFrame(rows)
res.to_csv(RES / "its_impact_recovery.csv", index=False)

# %% [markdown]
# ## Convergence diagnostics (all ITS fits)

# %%
res[["event", "entity", "signal", "rhat_max", "ess_bulk_min", "ess_tail_min", "divergences", "rho_mean", "nu_mean", "fit_seconds"]].round(3)

# %%
print("max R-hat over all fits:", res.rhat_max.max(), "| min bulk ESS:", res.ess_bulk_min.min(),
      "| total divergences:", int(res.divergences.sum()))

# %% [markdown]
# ## RQ1 · How much connectivity was lost?

# %%
tab = res[["event", "entity", "signal", "n_hours", "pct_mean", "pct_lo", "pct_hi", "lost_h_mean", "lost_h_lo", "lost_h_hi", "p_drop"]].copy()
tab.round(2)

# %%
def cf_grid(keys, fname, ncol=3, title=""):
    n = len(keys); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.2 * nrow), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        e, ent, sig = key
        r = ev.loc[e]
        s = load_hourly(r.window)[f"{ent}|{sig}"]
        row = res[(res.event == e) & (res.entity == ent) & (res.signal == sig)].iloc[0]
        plot_counterfactual(ax, fits[key], s, title=f"{e} · {ent} · {sig}\nimpact {row.pct_mean:.1f}% [{row.pct_lo:.1f}, {row.pct_hi:.1f}]")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / fname, bbox_inches="tight")
    return fig

cf_grid([("E1", "Pakistan", "ping-slash24"), ("E1", "Pakistan", "gtr"), ("E2", "Pakistan", "ping-slash24"), ("E2", "Pakistan", "gtr")],
        "fig03_counterfactual_national_E1_E2.png", ncol=2, title="National counterfactuals: May 2023 (E1) and election day 2024 (E2)");

# %%
cf_grid([k for k in series_list if k[0] == "E1" and k[2] == "ping-slash24"], "fig04_counterfactual_provinces_E1.png",
        title="E1 (9-12 May 2023): observed vs counterfactual, ping-slash24");

# %%
cf_grid([k for k in series_list if k[0] == "E2" and k[2] == "ping-slash24"], "fig05_counterfactual_provinces_E2.png",
        title="E2 (8 Feb 2024): observed vs counterfactual, ping-slash24");

# %%
cf_grid([k for k in series_list if k[0] in ("E3", "E4")], "fig06_counterfactual_E3_E4.png",
        title="E3 (Nov 2024 PTI protest) and E4 (Aug 2025 Balochistan)");

# %%
# forest plot of all impacts
t2 = tab.copy()
t2["lab"] = t2.event + " · " + t2.entity + " · " + t2.signal
t2 = t2.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 0.33 * len(t2) + 1))
cols = t2.signal.map({"ping-slash24": "#1f63b4", "gtr": "#e07b00"})
ax.hlines(t2.index, t2.pct_lo, t2.pct_hi, color=cols, lw=2.2)
ax.scatter(t2.pct_mean, t2.index, color=cols, zorder=3, s=22)
ax.axvline(0, color="0.4", lw=0.8, ls=":")
ax.set_yticks(t2.index, t2.lab, fontsize=8)
ax.set_xlabel("change vs counterfactual during reported shutdown (%), mean and 94% HDI")
ax.set_title("Shutdown impact by event, region and signal (blue = ping-slash24, orange = Google traffic)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig07_impact_forest.png", bbox_inches="tight")

# %% [markdown]
# ## RQ3 · How long did recovery take?
# Hours after the **reported** end until the observed signal is back inside the 94% normal band for 6 hours in a row
# (∞ = not back within the 5-day horizon).

# %%
res[["event", "entity", "signal", "rec_median_h", "rec_lo_h", "rec_hi_h", "p_rec_6h", "p_rec_24h", "p_recovered_5d"]].round(3)

# %%
keys = [k for k in series_list if k[2] == "ping-slash24" and k[0] in ("E1", "E2")] + [("E1", "Pakistan", "gtr"), ("E2", "Pakistan", "gtr")]
fig, axes = plt.subplots(2, 7, figsize=(20, 5.5), sharey=False)
for ax, key in zip(axes.flat, keys):
    d = rec_draws[key]
    fin = d[np.isfinite(d)]
    ax.hist(fin, bins=np.arange(0, 121, 3), color="#1f63b4", alpha=0.8)
    ax.set_title(f"{key[0]} · {key[1]} · {key[2]}\nP(not back in 5 d) = {np.mean(~np.isfinite(d)):.2f}", fontsize=8)
    ax.set_xlabel("hours after reported end", fontsize=8); ax.tick_params(labelsize=7)
fig.suptitle("Posterior of recovery time (RQ3)", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "fig08_recovery_posteriors.png", bbox_inches="tight")

# %% [markdown]
# ## Model checking: posterior predictive check and trace plot (example: E1 · Pakistan · ping-slash24)

# %%
f = fits[("E1", "Pakistan", "ping-slash24")]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
az.plot_ppc(f["idata"], num_pp_samples=100, ax=axes[0], random_seed=SEED)
axes[0].set_title("PPC: distribution of standardised log signal (training window)")
# one-step-ahead fit in time: mean function + AR term vs observed
mu_tr = f["mu_train"].mean(0)
axes[1].plot(f["train_index"] + pd.Timedelta(hours=5), f["z_train"], color="k", lw=0.7, label="observed z")
axes[1].plot(f["train_index"] + pd.Timedelta(hours=5), mu_tr, color="#1f63b4", lw=1, label="posterior mean f(x) (trend + seasonality)")
axes[1].legend(fontsize=7); axes[1].set_title("Training window: seasonal mean function vs data")
fig.tight_layout(); fig.savefig(FIG / "fig09_its_ppc.png", bbox_inches="tight")

# %%
# The posterior predictive sample in idata includes the AR(1) term conditional on the previous observation, so we can also
# check calibration: share of training hours inside the 94% one-step predictive interval.
pp = f["idata"].posterior_predictive["z"].stack(s=("chain", "draw")).values
lo, hi = np.quantile(pp, [0.03, 0.97], axis=1)
ppc_cov = float(np.mean((f["z_train"] >= lo) & (f["z_train"] <= hi)))
print(f"one-step 94% predictive coverage on training data: {ppc_cov:.3f}")
ppc_rows = []
for key, ff in fits.items():
    pp = ff["idata"].posterior_predictive["z"].stack(s=("chain", "draw")).values
    lo, hi = np.quantile(pp, [0.03, 0.97], axis=1)
    ppc_rows.append(dict(event=key[0], entity=key[1], signal=key[2],
                         train_cov94=float(np.mean((ff["z_train"] >= lo) & (ff["z_train"] <= hi)))))
ppc_df = pd.DataFrame(ppc_rows); ppc_df.to_csv(RES / "its_ppc_coverage.csv", index=False)
print(ppc_df.train_cov94.describe().round(3))

# %%
az.plot_trace(f["idata"], var_names=["alpha", "beta", "rho", "sigma", "nu"], compact=True, figsize=(11, 8))
plt.tight_layout(); plt.savefig(FIG / "fig10_its_trace.png", bbox_inches="tight")

# %%
az.summary(f["idata"], var_names=PARAMS["its"]).round(3)

# %% [markdown]
# ## Prior predictive check
# Quick check that the priors produce plausible standardised series (a few SDs of daily swing, not hundreds).

# %%
from models import build_model, features
s = load_hourly(ev.loc["E1"].window)["Pakistan|ping-slash24"]
idx = pd.date_range(ev.loc["E1"].start - pd.Timedelta(days=14), ev.loc["E1"].start, freq="1h", inclusive="left")
w, F = features(idx, idx[0])
with build_model("its", w, F, np.zeros(len(idx)), np.r_[False, np.ones(len(idx) - 1, bool)]):
    prior = pm.sample_prior_predictive(200, random_seed=SEED)
zp = prior.prior_predictive["z"].values.reshape(-1, len(idx))
fig, ax = plt.subplots(figsize=(9, 3))
for i in range(15):
    ax.plot(idx + pd.Timedelta(hours=5), zp[i], lw=0.5, alpha=0.7)
ax.set_title("Prior predictive draws of the standardised log signal (15 draws)"); ax.set_ylim(-15, 15)
fig.tight_layout(); fig.savefig(FIG / "fig11_its_prior_predictive.png", bbox_inches="tight")
print("prior predictive: 94% of |z| below", np.round(np.quantile(np.abs(zp), 0.94), 2))

# %% [markdown]
# ## E4 check: can any other IODA signal see the August 2025 Balochistan mobile data suspension?
# `ping-slash24` for Balochistan shows almost no change during E4 (active probing mostly reaches fixed-line networks, which kept working).
# Here we fit the **same ITS counterfactual** (same priors, 14-day training window) to every other Balochistan signal IODA publishes for
# this window: the Merit network telescope (`merit-nt`, unique source IPs of unsolicited traffic), probe loss (`ping-slash24-loss`, % of
# probes lost; a shutdown would make it go **up**), probe latency (`ping-slash24-latency`) and BGP (`bgp`, visible /24 prefixes).
# Google traffic (`gtr`) and Mozilla telemetry were also requested for the region: IODA returns no `gtr` data for Balochistan and the Mozilla
# series is almost empty, so neither can be modelled. Seeds are separate from the main fits above, so the main results do not change.

# %%
from data_prep import load_raw_extra, to_hourly
r4 = ev.loc["E4"]; d4 = load_hourly(r4.window)
e4_sig = {"ping-slash24": d4["Balochistan|ping-slash24"], "merit-nt": d4["Balochistan|merit-nt"]}
for sig in ["ping-slash24-loss", "ping-slash24-latency"]:
    e4_sig[sig] = to_hourly(load_raw_extra(r4.window, "Balochistan", sig), sig)
for sig in ["gtr", "mozilla"]:
    raw = load_raw_extra(r4.window, "Balochistan", sig)
    print(f"{sig}: {'no data returned by IODA' if raw is None else f'{int(raw.notna().sum())} non-empty samples of {len(raw)}'}")
bgp4 = d4["Balochistan|bgp"]
pre4 = bgp4[(bgp4.index >= r4.start - pd.Timedelta(days=14)) & (bgp4.index < r4.start)]; dur4 = bgp4[(bgp4.index >= r4.start) & (bgp4.index < r4.end)]
print(f"bgp: visible /24s before = {pre4.min():.0f} to {pre4.max():.0f}, during = {dur4.min():.1f} to {dur4.max():.0f} "
      "(constant, so there is nothing to model)")
e4_rows, e4_fits = [], {}
for k, (sig, s4) in enumerate(e4_sig.items()):
    f4 = fit_event(s4, r4.start, r4.end, kind="its", seed=SEED + 500 + k)
    imp4, _ = impact_summary(f4)
    e4_rows.append(dict(event="E4", entity="Balochistan", signal=sig, **{k_: imp4[k_] for k_ in ["n_hours", "pct_mean", "pct_lo", "pct_hi", "p_drop"]},
                        **diagnostics(f4)))
    e4_fits[sig] = f4
e4_alt = pd.DataFrame(e4_rows); e4_alt.to_csv(RES / "e4_alternative_signals.csv", index=False)
e4_alt.round(3)

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 6.4))
for ax, (sig, f4) in zip(axes.flat, e4_fits.items()):
    rw = e4_alt[e4_alt.signal == sig].iloc[0]
    plot_counterfactual(ax, f4, e4_sig[sig], show_days_before=6,
                        title=f"E4 · Balochistan · {sig}\nchange {rw.pct_mean:+.1f}% [{rw.pct_lo:+.1f}, {rw.pct_hi:+.1f}]")
axes.flat[0].legend(fontsize=7, loc="lower left")
fig.suptitle("E4 (Aug 2025 Balochistan): ITS counterfactual on every usable IODA signal", y=1.0)
fig.tight_layout(); fig.savefig(FIG / "fig19_E4_alternative_signals.png", bbox_inches="tight")

# %% [markdown]
# **Reading.** No signal shows a credible *drop* that a mobile-data shutdown would cause: the telescope count went up (wide interval that includes 0),
# latency did not change, and probe loss went **down** (the opposite of a shutdown; it is driven by a measurement level shift on about 2 August
# 2025, when loss fell from about 30% to about 10% inside the training window). BGP stayed at 420 visible /24s. So E4 stays a documented
# **measurement limitation**: the public IODA signals for Balochistan mostly see fixed-line networks, not mobile data.

# %% [markdown]
# ## Save summary numbers

# %%
summary = {
    "n_series": len(res),
    "max_rhat": float(res.rhat_max.max()), "min_ess_bulk": float(res.ess_bulk_min.min()),
    "min_ess_tail": float(res.ess_tail_min.min()), "total_divergences": int(res.divergences.sum()),
    "train_cov94_mean": float(ppc_df.train_cov94.mean()),
}
json.dump(summary, open(RES / "its_summary.json", "w"), indent=2)
summary
