# %% [markdown]
# # 03 · Do some provinces suffer bigger disruptions? Hierarchical model (RQ2)
#
# The ITS step (notebook 02) gave one impact estimate per (province, event). Looking at them one by one is noisy, and some provinces
# only appear in one or two events. A **multilevel model with partial pooling** lets every estimate borrow strength from the others:
# a province effect is estimated from all events it appears in, and an event effect from all provinces it hit.
#
# $$y_i \sim N(\theta_i, se_i),\quad \theta_i = \mu + \sigma_p z^{(p)}_{\text{prov}[i]} + \sigma_e z^{(e)}_{\text{event}[i]} + \tau z^{(r)}_i,\quad z \sim N(0,1)$$
# $$\mu \sim N(0, 0.2),\ \sigma_p \sim \text{HalfNormal}(0.1),\ \sigma_e \sim \text{HalfNormal}(0.1),\ \tau \sim \text{HalfNormal}(0.05)$$
#
# $y_i$ is the posterior mean of the average log ratio $\overline{\log(\text{obs}/\text{counterfactual})}$ over the shutdown hours and $se_i$ its posterior SD
# (so first-stage uncertainty is carried into the second stage). Non-centred parameterisation avoids the funnel.
# Only `ping-slash24` rows are used (the only signal available per province), and only provinces inside each event's reported scope.
#
# **Abbreviations used in this notebook (full forms):** ITS = interrupted time series; ping-slash24 = IODA datasource: number of /24 blocks (256 IPv4 addresses each) that answer ping probes; PSIS-LOO = Pareto-smoothed importance sampling leave-one-out cross-validation; RQ = research question (RQ1 to RQ4); SD = standard deviation.

# %%
import sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)
import logging
warnings.formatwarning = lambda msg, cat, *a, **k: f"{cat.__name__}: {msg}\n"   # show warnings without machine-specific file paths
warnings.filterwarnings("ignore", message=".*BLAS.*")                                # PyTensor BLAS performance note (harmless)
warnings.filterwarnings("ignore", message="invalid value encountered in subtract")   # np.quantile over 'not recovered' (inf) draws
logging.getLogger("pytensor.tensor.blas").setLevel(logging.ERROR)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, arviz as az, pymc as pm
from hier_model import build_hier
from data_prep import PROVINCES
FIG = ROOT / "figures"; RES = ROOT / "results"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})
SEED = 2026

# %%
its = pd.read_csv(RES / "its_impact_recovery.csv")
d = its[(its.signal == "ping-slash24") & (its.entity.isin(PROVINCES))].reset_index(drop=True)
provinces = [p for p in PROVINCES if p in set(d.entity)]
events = sorted(d.event.unique())
d[["event", "entity", "logratio_mean", "logratio_sd", "pct_mean", "pct_lo", "pct_hi"]].round(4)

# %%
with build_hier(d, provinces, events, with_province=True) as m_full:
    idata_full = pm.sample(2000, tune=2000, chains=4, target_accept=0.99, random_seed=SEED, progressbar=False,
                           idata_kwargs={"log_likelihood": True})
with build_hier(d, provinces, events, with_province=False) as m_noprov:
    idata_noprov = pm.sample(2000, tune=2000, chains=4, target_accept=0.99, random_seed=SEED + 1, progressbar=False,
                             idata_kwargs={"log_likelihood": True})

# %% [markdown]
# ## Diagnostics

# %%
def diag(idata, names):
    s = az.summary(idata, var_names=names, kind="diagnostics")
    return dict(rhat_max=float(s.r_hat.max()), ess_bulk_min=float(s.ess_bulk.min()), ess_tail_min=float(s.ess_tail.min()),
                divergences=int(idata.sample_stats.diverging.sum()))
dg = {"with_province": diag(idata_full, ["mu", "sigma_p", "sigma_e", "tau", "zp", "ze", "zr"]),
      "no_province": diag(idata_noprov, ["mu", "sigma_e", "tau", "ze", "zr"])}
dg

# %%
summ = az.summary(idata_full, var_names=["mu", "sigma_p", "sigma_e", "tau", "province_pct", "event_pct"], hdi_prob=0.94)
summ.round(3)

# %%
az.plot_trace(idata_full, var_names=["mu", "sigma_p", "sigma_e", "tau"], compact=True, figsize=(10, 6))
plt.tight_layout(); plt.savefig(FIG / "fig12_hier_trace.png", bbox_inches="tight")

# %% [markdown]
# ## Province and event effects

# %%
post = idata_full.posterior
pp = post["province_pct"].stack(s=("chain", "draw")).values   # (province, draws)
rows = []
for i, p in enumerate(provinces):
    lo, hi = az.hdi(pp[i], hdi_prob=0.94)
    rows.append(dict(province=p, n_events=int((d.entity == p).sum()), pct_mean=pp[i].mean(), pct_lo=lo, pct_hi=hi,
                     p_bigger_drop_than_avg=float((post["province_effect"].stack(s=("chain", "draw")).values[i] < 0).mean())))
prov_tab = pd.DataFrame(rows)
ep = post["event_pct"].stack(s=("chain", "draw")).values
ev_tab = pd.DataFrame([dict(event=e, pct_mean=ep[j].mean(), pct_lo=az.hdi(ep[j], hdi_prob=0.94)[0],
                            pct_hi=az.hdi(ep[j], hdi_prob=0.94)[1]) for j, e in enumerate(events)])
prov_tab.to_csv(RES / "hier_province_effects.csv", index=False); ev_tab.to_csv(RES / "hier_event_effects.csv", index=False)
display(prov_tab.round(3)); display(ev_tab.round(3))

# %%
# pairwise probabilities: P(province A has a larger drop than province B), using the province effects
pe = post["province_effect"].stack(s=("chain", "draw")).values
pair = pd.DataFrame([[float((pe[i] < pe[j]).mean()) if i != j else np.nan for j in range(len(provinces))] for i in range(len(provinces))],
                    index=provinces, columns=provinces)
pair.to_csv(RES / "hier_pairwise_prob_bigger_drop.csv")
pair.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, tabx, lab in [(axes[0], prov_tab.rename(columns={"province": "name"}), "province (average event)"),
                      (axes[1], ev_tab.rename(columns={"event": "name"}), "event (average province)")]:
    y = np.arange(len(tabx))[::-1]
    ax.hlines(y, tabx.pct_lo, tabx.pct_hi, lw=2.5, color="#1f63b4")
    ax.scatter(tabx.pct_mean, y, color="#1f63b4", zorder=3)
    ax.axvline(0, color="0.4", ls=":", lw=0.8)
    ax.set_yticks(y, tabx.name)
    ax.set_xlabel("expected change in ping-slash24 (%) · mean and 94% HDI")
    ax.set_title(f"Partially pooled effect by {lab}", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig13_hier_province_event_effects.png", bbox_inches="tight")

# %%
# shrinkage: first-stage (no pooling) estimate vs partially pooled theta for every (province, event)
th = post["theta"].stack(s=("chain", "draw")).values
d["pooled_pct_mean"] = 100 * (np.exp(th) - 1).mean(1)
d["pooled_pct_lo"] = [100 * (np.exp(az.hdi(th[i], hdi_prob=0.94)[0]) - 1) for i in range(len(d))]
d["pooled_pct_hi"] = [100 * (np.exp(az.hdi(th[i], hdi_prob=0.94)[1]) - 1) for i in range(len(d))]
d["raw_pct_from_logratio"] = 100 * (np.exp(d.logratio_mean) - 1)
d[["event", "entity", "raw_pct_from_logratio", "pooled_pct_mean", "pooled_pct_lo", "pooled_pct_hi"]].to_csv(RES / "hier_shrinkage.csv", index=False)
d[["event", "entity", "raw_pct_from_logratio", "pooled_pct_mean", "pooled_pct_lo", "pooled_pct_hi"]].round(2)

# %% [markdown]
# ## Do provinces really differ? Compare with a model that has no province effects (PSIS-LOO)

# %%
cmp = az.compare({"with province effects": idata_full, "event effects only": idata_noprov}, ic="loo")
cmp.to_csv(RES / "hier_loo_compare.csv")
cmp

# %% [markdown]
# ## "Longer" disruptions: recovery time by province (from notebook 02)

# %%
rec = d[["event", "entity"]].merge(its[["event", "entity", "signal", "rec_median_h", "rec_lo_h", "rec_hi_h", "p_rec_24h"]][its.signal == "ping-slash24"])
rec.to_csv(RES / "recovery_by_province.csv", index=False)
rec.pivot(index="entity", columns="event", values="rec_median_h")

# %%
json.dump({"diagnostics": dg, "sigma_p_mean": float(post.sigma_p.mean()), "sigma_e_mean": float(post.sigma_e.mean()),
           "tau_mean": float(post.tau.mean()), "mu_pct_mean": float(100 * (np.exp(post.mu) - 1).mean())},
          open(RES / "hier_summary.json", "w"), indent=2)
