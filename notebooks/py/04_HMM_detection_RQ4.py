# %% [markdown]
# # 04 · Can we detect "normal" vs "disrupted" states without labels? Two-state HMM (RQ4)
#
# Here the model is **not told** when the shutdowns happened. It sees the whole 5-10 week window of a signal and has to decide,
# hour by hour, whether the network is in a *normal* or a *disrupted* hidden state.
#
# * Input (label-free): $x_t = (\log y_t - b_t)/\text{MAD}$ where $b_t$ is the median of the same hour 1, 2, 7, 8 and 14 days earlier
#   (follows the daily and weekly cycle and only uses the past).
# * Hidden state $S_t\in\{0,1\}$ follows a Markov chain with $P(0\to1)=p_{01}\sim\text{Beta}(1,50)$ and $P(1\to0)=p_{10}\sim\text{Beta}(1,10)$.
# * Emissions: $x_t\mid S_t{=}0 \sim \text{StudentT}(4, \mu_0, \sigma_0)$, $x_t\mid S_t{=}1 \sim \text{StudentT}(4, \mu_0-\delta, \sigma_1)$ with $\delta = 3 + \text{Gamma}(2, 0.5)$:
#   the disrupted mean is always at least 3 robust SDs below the normal mean (ordering + minimum gap, so no label switching and no "state 1 = small level shift" mode),
#   $\mu_0\sim N(0,0.5)$, $\sigma_0\sim\text{LogNormal}(0,0.3)$ (the input is already in robust-SD units) and $\sigma_1=\sigma_0+\text{HalfNormal}(1.5)$.
#   *Honest note:* the fitted $\delta$ ends up close to the 3-SD floor in most series, so the minimum gap does real work; it removes the multimodality that made 4 of 20 fits fail in
#   an earlier version (Gamma(8,2) prior, Normal emission), but it also makes the detector blind to shallow drops.
# * Sampling: NUTS via the NumPyro (JAX) backend, 4 parallel chains × 3000 draws after 2000 tuning steps, `target_accept=0.95`, data-driven starting values.
#   Any series whose chains still disagree (R-hat > 1.01) would be flagged and left out of the summary detection metrics; in the final run all 20 fits converge.
# * As in the gallery example (*HMMs: marginalize and recover a DiscreteMarkovChain*), the discrete states are **marginalised** with the forward algorithm so NUTS
#   only samples continuous parameters; afterwards we **recover** $P(S_t = 1\mid x)$ with forward-backward, averaged over 400 posterior draws.
# * A "detection" is a run of ≥ 3 hours with $P(S_t=1\mid x) > 0.5$. We then compare detections with the reported shutdown windows and with IODA's own outage alerts.
#
# **Abbreviations used in this notebook (full forms):** HMM = hidden Markov model; IODA = Internet Outage Detection and Analysis; MAD = median absolute deviation; NUTS = No-U-Turn Sampler; RQ = research question (RQ1 to RQ4); JAX = numerical library with automatic differentiation; NumPyro = probabilistic programming library built on JAX.

# %%
import os, sys, pathlib, json, time, warnings
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")   # lets NumPyro run the 4 chains in parallel
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates, arviz as az, pymc as pm
from data_prep import EVENTS, load_hourly, PKT
from hmm_model import fit_hmm, episodes
FIG = ROOT / "figures"; RES = ROOT / "results"; RAW = ROOT / "data" / "raw"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})
SEED = 2026

# %%
REGION_FILE = {"Pakistan": "PK", "Punjab": "Punjab", "Sindh": "Sindh", "Balochistan": "Balochistan", "KP": "KP", "Islamabad": "Islamabad"}
def ioda_alerts(entity):
    """IODA's automatic outage alerts for this entity (all datasources), as UTC intervals."""
    js = json.load(open(RAW / f"ioda_outage_events_{REGION_FILE[entity]}_2023_2025.json"))
    a = pd.DataFrame(js["data"])
    a["start_t"] = pd.to_datetime(a.start, unit="s"); a["end_t"] = a.start_t + pd.to_timedelta(a.duration, unit="s")
    return a[["start_t", "end_t", "datasource", "score"]]

series_list = []
for _, r in EVENTS.iterrows():
    for ent in r.entities.split(";"):
        series_list.append((r.event, ent, "ping-slash24"))
series_list += [("E1", "Pakistan", "gtr"), ("E2", "Pakistan", "gtr")]
series_list = list(dict.fromkeys(series_list)); len(series_list)

# %%
ev = EVENTS.set_index("event")
out, hmm_fits, all_eps, t0 = [], {}, [], time.time()
for k, (e, ent, sig) in enumerate(series_list):
    r = ev.loc[e]
    s = load_hourly(r.window)[f"{ent}|{sig}"]
    t = time.time()
    h = fit_hmm(s, seed=SEED + k)
    hmm_fits[(e, ent, sig)] = h
    g, p1, valid = h["grid"], h["p1"], h["mask"]
    flagged = (p1 > 0.5) & valid
    inwin = (g >= r.start) & (g < r.end) & valid
    near = (g >= r.start - pd.Timedelta(hours=6)) & (g < r.end + pd.Timedelta(hours=48))   # shutdown + 48 h recovery buffer
    eps = episodes(g, np.where(valid, p1, 0.0))
    eps["event"], eps["entity"], eps["signal"] = e, ent, sig
    eps["overlaps_reported_shutdown"] = (eps.start < r.end + pd.Timedelta(hours=48)) & (eps.end > r.start - pd.Timedelta(hours=6))
    al = ioda_alerts(ent)
    eps["overlaps_ioda_alert"] = [bool(((al.start_t < b) & (al.end_t > a)).any()) for a, b in zip(eps.start, eps.end)]
    all_eps.append(eps)
    first = g[inwin & flagged]
    s_ = az.summary(h["idata"], var_names=["mu0", "delta", "sigma0", "sigma1_extra", "p01", "p10"])
    out.append(dict(event=e, entity=ent, signal=sig, hours_analysed=int(valid.sum()), reported_hours=int(inwin.sum()),
                    recall_hours=float(flagged[inwin].mean()) if inwin.any() else np.nan,
                    event_detected=bool(eps.overlaps_reported_shutdown.any()),
                    onset_delay_h=float((first[0] - r.start) / pd.Timedelta(hours=1)) if len(first) else np.nan,
                    false_alarm_hours=int((flagged & ~near).sum()),
                    false_alarm_h_per_week=float((flagged & ~near).sum() / ((valid & ~near).sum() / 168)),
                    other_episodes=int((~eps.overlaps_reported_shutdown).sum()),
                    other_episodes_with_ioda_alert=int(((~eps.overlaps_reported_shutdown) & eps.overlaps_ioda_alert).sum()),
                    delta_mean=float(s_.loc["delta", "mean"]), rhat_max=float(s_.r_hat.max()),
                    ess_bulk_min=float(s_.ess_bulk.min()), divergences=int(h["idata"].sample_stats.diverging.sum()),
                    fit_seconds=round(time.time() - t, 1)))
print(f"total HMM time {time.time() - t0:.0f} s")
det = pd.DataFrame(out); det["converged"] = (det.rhat_max <= 1.01) & (det.divergences == 0); eps_all = pd.concat(all_eps, ignore_index=True)
det.to_csv(RES / "hmm_detection_summary.csv", index=False); eps_all.to_csv(RES / "hmm_detected_episodes.csv", index=False)

# %% [markdown]
# ## Detection results vs reported shutdowns

# %%
det[["event", "entity", "signal", "reported_hours", "recall_hours", "event_detected", "onset_delay_h", "false_alarm_h_per_week",
     "other_episodes", "other_episodes_with_ioda_alert"]].round(3)

# %% [markdown]
# ## Convergence

# %%
det[["event", "entity", "signal", "delta_mean", "rhat_max", "ess_bulk_min", "divergences", "fit_seconds"]].round(3)

# %% [markdown]
# ## Episodes flagged outside the reported shutdowns (candidate unannounced disruptions or model false alarms)

# %%
oth = eps_all[~eps_all.overlaps_reported_shutdown].copy()
oth["start_PKT"] = oth.start + PKT; oth["end_PKT"] = oth.end + PKT
oth[["event", "entity", "signal", "start_PKT", "end_PKT", "hours", "max_p", "overlaps_ioda_alert"]]

# %%
show = [("E1", "Pakistan", "ping-slash24"), ("E1", "Islamabad", "ping-slash24"), ("E1", "Balochistan", "ping-slash24"),
        ("E2", "Pakistan", "ping-slash24"), ("E2", "Sindh", "ping-slash24"), ("E2", "Pakistan", "gtr"),
        ("E3", "Islamabad", "ping-slash24"), ("E4", "Balochistan", "ping-slash24")]
fig, axes = plt.subplots(len(show), 1, figsize=(13, 2.1 * len(show)))
for ax, key in zip(axes, show):
    h = hmm_fits[key]; r = ev.loc[key[0]]
    ax.plot(h["grid"] + PKT, h["x"], color="0.3", lw=0.6)
    ax.set_ylabel("x (robust SD)", fontsize=7)
    ax2 = ax.twinx()
    ax2.fill_between(h["grid"] + PKT, 0, h["p1"], color="#d62728", alpha=0.35, lw=0)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("P(disrupted)", fontsize=7, color="#d62728")
    ax.axvspan(r.start + PKT, r.end + PKT, facecolor="none", edgecolor="#1f63b4", lw=1.5, ls="--")
    ax.set_title(f"{key[0]} · {key[1]} · {key[2]}   (blue dashed box = reported shutdown)", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig14_hmm_state_probabilities.png", bbox_inches="tight")

# %%
h = hmm_fits[("E1", "Pakistan", "ping-slash24")]
az.plot_trace(h["idata"], var_names=["mu0", "delta", "sigma0", "sigma1_extra", "p01", "p10"], compact=True, figsize=(10, 8))
plt.tight_layout(); plt.savefig(FIG / "fig15_hmm_trace.png", bbox_inches="tight")

# %%
cv = det[det.converged]
summ = {"n_series": len(det), "n_converged": int(det.converged.sum()),
        "not_converged": [f"{a}|{b}|{c}" for a, b, c in det.loc[~det.converged, ["event", "entity", "signal"]].values],
        "events_detected_converged": int(cv.event_detected.sum()),
        "mean_recall_hours_converged": float(cv.recall_hours.mean()),
        "median_false_alarm_h_per_week_converged": float(cv.false_alarm_h_per_week.median()),
        "events_detected_all": int(det.event_detected.sum()),
        "max_rhat": float(det.rhat_max.max()), "total_divergences": int(det.divergences.sum()),
        "other_episodes_total": int(det.other_episodes.sum()),
        "other_episodes_with_ioda_alert": int(det.other_episodes_with_ioda_alert.sum())}
json.dump(summ, open(RES / "hmm_summary.json", "w"), indent=2); summ
