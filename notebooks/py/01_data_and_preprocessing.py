# %% [markdown]
# # 01 · Data collection and preprocessing
# **Project:** Measuring the Hidden Cost of Internet Shutdowns in Pakistan using Bayesian Counterfactual Modelling
# **Group:** Mohammad Rohaan (22I-2327), Saifullah Imran (22I-1310), Ayan Shahid (22K-5082) · Bayesian Data Analysis, FAST-NUCES
#
# In this notebook we
# 1. download the raw IODA signals (only if they are not already in `data/raw/`),
# 2. write the list of shutdown events we study, with the source for every date,
# 3. turn the raw signals into clean hourly series (`data/processed/`),
# 4. look at the data and choose which signals can actually show a mobile shutdown.
#
# **Data source:** IODA (Internet Outage Detection and Analysis), Georgia Tech, https://ioda.inetintel.cc.gatech.edu/ (public API, no key).
# Signals: `ping-slash24` (active probing: how many /24 address blocks answer pings), `gtr` (Google Transparency Report traffic, country level only),
# `merit-nt` (network telescope / unsolicited traffic) and `bgp` (number of routed prefixes).
#
# **Abbreviations used in this notebook (full forms):** FAST-NUCES = Foundation for Advancement of Science and Technology, National University of Computer and Emerging Sciences; gtr = Google Transparency Report traffic (IODA datasource); IODA = Internet Outage Detection and Analysis; ISOC = Internet Society; KP = Khyber Pakhtunkhwa; merit-nt = Merit network telescope (IODA datasource of unsolicited background traffic); PKT = Pakistan Time (UTC+5); ping-slash24 = IODA datasource: number of /24 blocks (256 IPv4 addresses each) that answer ping probes; UTC = Coordinated Universal Time; E1 = Event 1 (May 2023 nationwide shutdown); E2 = Event 2 (8 Feb 2024 election day); E4 = Event 4 (Aug 2025 Balochistan); API = application programming interface.

# %%
import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
import download_ioda, data_prep
from data_prep import EVENTS, ENTITIES, SIGNALS, load_hourly, load_raw
FIG = ROOT / "figures"; RES = ROOT / "results"; FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})
np.random.seed(2026)

# %% [markdown]
# ## 1. Download (skipped when the raw files already exist)

# %%
download_ioda.main()
print(len(list((ROOT / "data/raw").glob("*.json"))), "raw JSON files in data/raw")

# %% [markdown]
# ## 2. Shutdown events
# The event times below are taken from public reports (ISOC Pulse, Cloudflare Radar blog, Dawn, Amnesty), **not** from our own data,
# so that the counterfactual models are not tuned to the answer. All times are UTC (PKT = UTC+5).

# %%
pd.set_option("display.max_colwidth", 120)
EVENTS[["event", "label", "start", "end", "duration_h", "scope", "entities"]]

# %%
for _, r in EVENTS.iterrows():
    print(r.event, "->", r.source, "\n")

# %% [markdown]
# ## 3. Hourly series
# `ping-slash24` is aggregated with the hourly **median** (removes single 10-minute glitches), `gtr` with the hourly mean.
# Missing values stay missing (no imputation).

# %%
data_prep.build_processed()
inv = []
for _, r in EVENTS.iterrows():
    df = load_hourly(r.window)
    for col in df.columns:
        ent, sig = col.split("|")
        s = df[col]
        inv.append(dict(window=r.window, entity=ent, signal=sig, hours=len(s), missing_hours=int(s.isna().sum()),
                        missing_pct=round(100 * s.isna().mean(), 1), median_value=float(s.median())))
inv = pd.DataFrame(inv)
inv.to_csv(RES / "data_inventory.csv", index=False)
inv.pivot_table(index=["entity", "signal"], columns="window", values="missing_pct")

# %% [markdown]
# Google traffic (`gtr`) is only available for the whole country; IODA returns an empty series for the provinces.

# %%
print("gtr series per entity:", inv[inv.signal == "gtr"].groupby("entity").size().to_dict())

# %% [markdown]
# ## 4. What do the signals show around each shutdown?

# %%
fig, axes = plt.subplots(4, 4, figsize=(16, 11), sharex="row")
for i, (_, r) in enumerate(EVENTS.iterrows()):
    df = load_hourly(r.window)
    a, b = r.start - pd.Timedelta(days=6), r.end + pd.Timedelta(days=4)
    ent = "Balochistan" if r.event == "E4" else "Pakistan"
    for j, sig in enumerate(["gtr", "ping-slash24", "merit-nt", "bgp"]):
        ax = axes[i, j]
        col = f"{'Pakistan' if sig == 'gtr' else ent}|{sig}"
        if col in df:
            s = df[col][a:b]
            ax.plot(s.index + data_prep.PKT, s.values, lw=0.8, color="#1f4e79")
        ax.axvspan(r.start + data_prep.PKT, r.end + data_prep.PKT, color="#d62728", alpha=0.18)
        ax.set_title(f"{r.event} · {col.replace('|', ' · ')}", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", labelsize=7)
fig.suptitle("Raw hourly IODA signals around the four shutdowns (red = reported shutdown window, PKT)", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "fig01_signals_overview.png", bbox_inches="tight")

# %%
fig, axes = plt.subplots(4, 6, figsize=(20, 10))
for i, (_, r) in enumerate(EVENTS.iterrows()):
    df = load_hourly(r.window)
    a, b = r.start - pd.Timedelta(days=5), r.end + pd.Timedelta(days=4)
    for j, ent in enumerate(ENTITIES):
        ax = axes[i, j]
        s = df[f"{ent}|ping-slash24"][a:b]
        ax.plot(s.index + data_prep.PKT, s.values, lw=0.7, color="#1f4e79")
        ax.axvspan(r.start + data_prep.PKT, r.end + data_prep.PKT, color="#d62728", alpha=0.18)
        in_scope = ent in r.entities.split(";")
        ax.set_title(f"{r.event} · {ent}" + ("" if in_scope else " (not in scope)"), fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d"))
        ax.tick_params(labelsize=7)
fig.suptitle("Active probing (ping-slash24, responsive /24 blocks) by province", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "fig02_ping_by_province.png", bbox_inches="tight")

# %% [markdown]
# **What we see and what we decide**
# * `ping-slash24` shows a clear, sharp drop during E1 (May 2023) in Pakistan, Punjab, Sindh, Islamabad and (smaller) KP, and a smaller dip on
#   election day (E2). It exists for every province, so it is our **main signal**.
# * `gtr` (Google traffic) shows the drop in human traffic (lower daily peaks) during E1 and E2 but is national only, so it is a **second national signal**.
# * `bgp` is a step-like count of routed prefixes; mobile shutdowns do not withdraw routes, so it shows no event-shaped change. `merit-nt`
#   (network telescope) is very noisy at province level (Balochistan values are mostly 0-3 packets per bin). We downloaded both and keep them in
#   `data/raw/` but do not model them.
# * The Balochistan shutdown (E4) is not obvious by eye in any signal: these signals mostly see fixed-line infrastructure, and a mobile-data
#   suspension may not change them much. We still model it, because "no visible effect" is also a result.
