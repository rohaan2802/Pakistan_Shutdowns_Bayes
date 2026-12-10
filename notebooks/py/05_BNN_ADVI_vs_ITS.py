# %% [markdown]
# # 05 · Part B: Bayesian Neural Network with ADVI as a counterfactual forecaster, compared with the seasonal ITS
#
# **Question.** Does a flexible Bayesian neural network (BNN) trained with ADVI (Automatic Differentiation Variational Inference) give
# better or better-calibrated "normal" forecasts than our hand-built seasonal ITS model?
#
# **BNN** (`src/models.py`, kind = `"bnn"`): the trend + Fourier mean function is replaced by a 2-hidden-layer network (8 tanh units each)
# with inputs $[w_t,\ \cos/\sin(2\pi h_t/24),\ \cos/\sin(4\pi h_t/24),\ \cos/\sin(2\pi d_t/7)]$ and $N(0,1)$ priors on every weight and bias.
# The noise model is **the same** as for the ITS (AR(1) Student-t residuals), so the comparison is only about the mean function.
# Inference: mean-field ADVI, 40,000 Adam steps (learning rate 0.01), then 4,000 draws from the fitted approximation.
#
# **Comparisons**
# 1. Hold-out test on *normal* data: fit on days −14 … −3 before each shutdown, forecast the last 3 normal days before it.
#    Metrics: 94% interval coverage, mean absolute % error of the median, mean log predictive density (higher = better).
# 2. PSIS-LOO (`az.compare`) on the same training data. (For the BNN the draws come from ADVI, so PSIS-LOO is approximate;
#    the Pareto-k warnings tell us how reliable it is.)
# 3. Do the two models give the same shutdown impact? Refit the BNN on the full 14-day window for every series of notebook 02.
# 4. Extra (gallery pick A6, Bayes factors): marginal likelihood of the ITS with vs without the AR(1) term, from Sequential Monte Carlo.
#
# **Abbreviations used in this notebook (full forms):** ADVI = Automatic Differentiation Variational Inference; AR(1) = first-order autoregressive (process); BNN = Bayesian neural network; ITS = interrupted time series; ping-slash24 = IODA datasource: number of /24 blocks (256 IPv4 addresses each) that answer ping probes; PSIS-LOO = Pareto-smoothed importance sampling leave-one-out cross-validation; E1 = Event 1 (May 2023 nationwide shutdown).

# %%
import sys, pathlib, json, time, warnings
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import logging
warnings.formatwarning = lambda msg, cat, *a, **k: f"{cat.__name__}: {msg}\n"   # show warnings without machine-specific file paths
warnings.filterwarnings("ignore", message=".*BLAS.*")                                # PyTensor BLAS performance note (harmless)
warnings.filterwarnings("ignore", message="invalid value encountered in subtract")   # np.quantile over 'not recovered' (inf) draws
logging.getLogger("pytensor.tensor.blas").setLevel(logging.ERROR)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, arviz as az, pymc as pm
from data_prep import EVENTS, load_hourly
from models import fit_counterfactual, fit_event, impact_summary, interval_scores, to_orig, build_model, features
from plots import plot_counterfactual
FIG = ROOT / "figures"; RES = ROOT / "results"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})
SEED = 2026
ev = EVENTS.set_index("event")

# %% [markdown]
# ## 1-2. Hold-out forecasts of normal connectivity + PSIS-LOO

# %%
cmp_series = [(e, ent, "ping-slash24") for e in ("E1", "E2") for ent in ev.loc[e].entities.split(";")] + \
             [("E1", "Pakistan", "gtr"), ("E2", "Pakistan", "gtr")]
rows, loo_rows, keep, t0 = [], [], {}, time.time()
for k, (e, ent, sig) in enumerate(cmp_series):
    r = ev.loc[e]; s = load_hourly(r.window)[f"{ent}|{sig}"]
    a, b = r.start - pd.Timedelta(days=14), r.start - pd.Timedelta(days=3)
    fs = {}
    for kind in ("its", "bnn"):
        t = time.time()
        f = fit_counterfactual(s, a, b, b, r.start, kind=kind, seed=SEED + k)
        sc = interval_scores(f)
        rows.append(dict(event=e, entity=ent, signal=sig, model=kind, seconds=round(time.time() - t, 1), **sc))
        fs[kind] = f
    c = az.compare({"ITS": fs["its"]["idata"], "BNN": fs["bnn"]["idata"]}, ic="loo")
    khat_bnn = float(az.loo(fs["bnn"]["idata"], pointwise=True).pareto_k.max())
    loo_rows.append(dict(event=e, entity=ent, signal=sig, best=c.index[0],
                         elpd_ITS=float(c.loc["ITS", "elpd_loo"]), elpd_BNN=float(c.loc["BNN", "elpd_loo"]),
                         elpd_diff=float(c.elpd_diff.iloc[1]), dse=float(c.dse.iloc[1]), max_pareto_k_BNN=khat_bnn,
                         max_pareto_k_ITS=float(az.loo(fs["its"]["idata"], pointwise=True).pareto_k.max())))
    keep[(e, ent, sig)] = fs
print(f"hold-out comparison took {time.time() - t0:.0f} s")
ho = pd.DataFrame(rows); loo = pd.DataFrame(loo_rows)
ho.to_csv(RES / "bnn_vs_its_holdout.csv", index=False); loo.to_csv(RES / "bnn_vs_its_loo.csv", index=False)

# %%
ho.pivot_table(index=["event", "entity", "signal"], columns="model", values=["coverage94", "mape_pct", "mean_lpd"]).round(3)

# %%
agg = ho.groupby("model")[["coverage94", "mape_pct", "mean_lpd", "width94", "seconds"]].mean()
agg.to_csv(RES / "bnn_vs_its_holdout_mean.csv"); agg.round(3)

# %%
wins = ho.pivot_table(index=["event", "entity", "signal"], columns="model", values="mean_lpd")
print("hold-out log predictive density: BNN better in", int((wins.bnn > wins.its).sum()), "of", len(wins), "series")
loo.round(2)

# %%
print("PSIS-LOO prefers ITS in", int((loo.best == "ITS").sum()), "of", len(loo), "series;",
      "difference > 2 dse in", int(((loo.elpd_diff > 2 * loo.dse)).sum()), "series")

# %%
key = ("E1", "Pakistan", "ping-slash24"); fs = keep[key]
fig, axes = plt.subplots(1, 3, figsize=(16, 3.6))
for ax, kind in zip(axes[:2], ("its", "bnn")):
    f = fs[kind]; r = ev.loc[key[0]]
    s = load_hourly(r.window)[f"{key[1]}|{key[2]}"]
    lo, med, hi = (to_orig(f, np.quantile(f["z_rep"], q, axis=0)) for q in (0.03, 0.5, 0.97))
    pre = s[f["grid"][0] - pd.Timedelta(days=4): f["grid"][0]]
    ax.plot(pre.index + pd.Timedelta(hours=5), pre.values, color="0.4", lw=0.8)
    ax.fill_between(f["grid"] + pd.Timedelta(hours=5), lo, hi, color="#4c9be8", alpha=0.3, lw=0)
    ax.plot(f["grid"] + pd.Timedelta(hours=5), med, "--", color="#1f63b4", lw=1)
    ax.plot(f["grid"] + pd.Timedelta(hours=5), f["obs"].values, color="k", lw=0.9)
    sc = ho[(ho.event == key[0]) & (ho.entity == key[1]) & (ho.signal == key[2]) & (ho.model == kind)].iloc[0]
    ax.set_title(f"{kind.upper()} hold-out forecast (3 normal days)\ncoverage {sc.coverage94:.2f}, MAPE {sc.mape_pct:.2f}%", fontsize=9)
    ax.tick_params(labelsize=7)
hist = fs["bnn"]["idata"].attrs["elbo_hist"]
axes[2].plot(hist, lw=0.4, color="#7a3db8"); axes[2].set_yscale("log")
axes[2].set_title("ADVI objective (negative ELBO) during training", fontsize=9); axes[2].set_xlabel("iteration")
fig.tight_layout(); fig.savefig(FIG / "fig16_bnn_vs_its_holdout.png", bbox_inches="tight")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
p = ho.pivot_table(index=["event", "entity", "signal"], columns="model", values=["coverage94", "mean_lpd"])
axes[0].scatter(p["coverage94"]["its"], p["coverage94"]["bnn"], color="#1f63b4"); axes[0].plot([0, 1], [0, 1], ":", color="0.5")
axes[0].axhline(0.94, color="#d62728", lw=0.7); axes[0].axvline(0.94, color="#d62728", lw=0.7)
axes[0].set_xlabel("ITS 94% coverage"); axes[0].set_ylabel("BNN 94% coverage"); axes[0].set_title("Hold-out interval coverage", fontsize=10)
lim = [min(p["mean_lpd"].min()), max(p["mean_lpd"].max())]
axes[1].scatter(p["mean_lpd"]["its"], p["mean_lpd"]["bnn"], color="#1f63b4"); axes[1].plot(lim, lim, ":", color="0.5")
axes[1].set_xlabel("ITS mean log predictive density"); axes[1].set_ylabel("BNN"); axes[1].set_title("Hold-out log predictive density (above line = BNN better)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig17_bnn_vs_its_scores.png", bbox_inches="tight")

# %% [markdown]
# ## 3. Does the choice of forecaster change the estimated shutdown impact?

# %%
its_res = pd.read_csv(RES / "its_impact_recovery.csv")
bnn_rows = []
for k, row in its_res.iterrows():
    r = ev.loc[row.event]; s = load_hourly(r.window)[f"{row.entity}|{row.signal}"]
    f = fit_event(s, r.start, r.end, kind="bnn", seed=SEED + 100 + k)
    imp, _ = impact_summary(f)
    bnn_rows.append(dict(event=row.event, entity=row.entity, signal=row.signal, **{f"bnn_{a}": v for a, v in imp.items()}))
    if (row.event, row.entity, row.signal) == ("E1", "Pakistan", "ping-slash24"):
        f_bnn_e1 = f
bnn_imp = its_res[["event", "entity", "signal", "pct_mean", "pct_lo", "pct_hi"]].merge(pd.DataFrame(bnn_rows))
bnn_imp.to_csv(RES / "bnn_vs_its_impact.csv", index=False)
bnn_imp[["event", "entity", "signal", "pct_mean", "pct_lo", "pct_hi", "bnn_pct_mean", "bnn_pct_lo", "bnn_pct_hi"]].round(2)

# %%
same_sign = np.sign(bnn_imp.pct_mean) == np.sign(bnn_imp.bnn_pct_mean)
overlap = (bnn_imp.bnn_pct_lo <= bnn_imp.pct_hi) & (bnn_imp.pct_lo <= bnn_imp.bnn_pct_hi)
r_corr = float(np.corrcoef(bnn_imp.pct_mean, bnn_imp.bnn_pct_mean)[0, 1])
print("same sign:", int(same_sign.sum()), "/", len(bnn_imp), "| 94% HDIs overlap:", int(overlap.sum()), "/", len(bnn_imp),
      "| correlation of means:", round(r_corr, 3))
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.errorbar(bnn_imp.pct_mean, bnn_imp.bnn_pct_mean, xerr=[bnn_imp.pct_mean - bnn_imp.pct_lo, bnn_imp.pct_hi - bnn_imp.pct_mean],
            yerr=[bnn_imp.bnn_pct_mean - bnn_imp.bnn_pct_lo, bnn_imp.bnn_pct_hi - bnn_imp.bnn_pct_mean], fmt="o", ms=4, lw=0.8, color="#1f63b4")
lim = [min(bnn_imp.pct_lo.min(), bnn_imp.bnn_pct_lo.min()) - 2, max(bnn_imp.pct_hi.max(), bnn_imp.bnn_pct_hi.max()) + 2]
ax.plot(lim, lim, ":", color="0.5"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("ITS impact (%), mean and 94% HDI"); ax.set_ylabel("BNN impact (%)")
ax.set_title("Shutdown impact: ITS vs BNN counterfactual (22 series)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig18_bnn_vs_its_impact.png", bbox_inches="tight")

# %% [markdown]
# ## 4. Bayes factor (gallery pick A6): is the AR(1) error term needed?
# Marginal likelihoods from Sequential Monte Carlo for the ITS model with and without AR(1) residuals, on the 14-day training window of
# E1 · Pakistan · ping-slash24.

# %%
r = ev.loc["E1"]; s = load_hourly(r.window)["Pakistan|ping-slash24"]
grid_tr = pd.date_range(r.start - pd.Timedelta(days=14), r.start, freq="1h", inclusive="left")
y = s.reindex(grid_tr); oi = np.where(y.notna().values)[0]
lz = np.log(y.values[oi]); z = (lz - lz.mean()) / lz.std()
w, F = features(grid_tr[oi], grid_tr[0]); prev_ok = np.r_[False, np.diff(oi) == 1]
logml = {}
for ar in (True, False):
    with build_model("its", w, F, z, prev_ok, ar=ar):
        smc = pm.sample_smc(draws=2000, chains=4, random_seed=SEED, progressbar=False)
    lm = smc.sample_stats["log_marginal_likelihood"].values
    lm = np.array([np.asarray(c, dtype=float).ravel()[-1] for c in lm.reshape(lm.shape[0], -1)]) if lm.dtype == object else lm[:, -1] if lm.ndim > 1 else lm
    logml["AR(1)" if ar else "independent"] = (float(np.mean(lm)), float(np.std(lm)))
log_bf = logml["AR(1)"][0] - logml["independent"][0]
bf = {"log_marginal_likelihood": logml, "log_BF_AR_vs_independent": log_bf}
json.dump(bf, open(RES / "bayes_factor_ar.json", "w"), indent=2); bf

# %%
summ = {"holdout_mean": agg.reset_index().to_dict(orient="records"),
        "loo_prefers_ITS": int((loo.best == "ITS").sum()), "loo_n": len(loo),
        "loo_diff_gt_2dse": int((loo.elpd_diff > 2 * loo.dse).sum()),
        "bnn_lpd_better_n": int((wins.bnn > wins.its).sum()),
        "impact_same_sign": int(same_sign.sum()), "impact_hdi_overlap": int(overlap.sum()), "impact_corr": r_corr,
        "log_BF_AR_vs_independent": log_bf}
json.dump(summ, open(RES / "bnn_summary.json", "w"), indent=2, default=float); summ
