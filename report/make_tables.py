"""Builds the LaTeX tables of the report directly from ../results/*.csv so every number matches the executed notebooks."""
import json, math
import pandas as pd

R = "../results/"
SIG = {"ping-slash24": "ping", "gtr": "Google"}

def f(x, d=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return r"$\infty$"
    if isinstance(x, float) and math.isinf(x):
        return r"$\infty$"
    s = f"{x:.{d}f}"
    if s.startswith("-0") and float(s) == 0:
        s = s[1:]
    return s.replace("-", "$-$")

def write(name, body):
    open(f"tables/{name}.tex", "w").write(body)

# ---------- Table: ITS impact (RQ1) ----------
d = pd.read_csv(R + "its_impact_recovery.csv")
rows = []
prev = None
for _, r in d.iterrows():
    if prev is not None and r.event != prev:
        rows.append(r"\midrule")
    prev = r.event
    rows.append(f"{r.event} & {r.entity} & {SIG[r.signal]} & {int(r.n_hours)} & {f(r.pct_mean)} & [{f(r.pct_lo)}, {f(r.pct_hi)}] & "
                f"{f(r.lost_h_mean,2)} & [{f(r.lost_h_lo,2)}, {f(r.lost_h_hi,2)}] & {f(r.p_drop,2)} \\\\")
write("its_impact", "\n".join(rows))

# ---------- Table: recovery (RQ3) ----------
rows = []; prev = None
for _, r in d.iterrows():
    if prev is not None and r.event != prev:
        rows.append(r"\midrule")
    prev = r.event
    med = r.rec_median_h
    rows.append(f"{r.event} & {r.entity} & {SIG[r.signal]} & {f(med,0)} & [{f(r.rec_lo_h,0)}, {f(r.rec_hi_h,0)}] & "
                f"{f(r.p_rec_24h,2)} & {f(r.p_recovered_5d,2)} \\\\")
write("its_recovery", "\n".join(rows))

# ---------- Hierarchical ----------
p = pd.read_csv(R + "hier_province_effects.csv")
rows = [f"{r.province} & {r.n_events} & {f(r.pct_mean)} & [{f(r.pct_lo)}, {f(r.pct_hi)}] & {f(r.p_bigger_drop_than_avg,2)} \\\\" for _, r in p.iterrows()]
write("hier_province", "\n".join(rows))
e = pd.read_csv(R + "hier_event_effects.csv")
rows = [f"{r.event} & {f(r.pct_mean)} & [{f(r.pct_lo)}, {f(r.pct_hi)}] \\\\" for _, r in e.iterrows()]
write("hier_event", "\n".join(rows))

# ---------- HMM ----------
h = pd.read_csv(R + "hmm_detection_summary.csv")
rows = []; prev = None
for _, r in h.iterrows():
    onset = "n/a" if math.isnan(r.onset_delay_h) else f"{int(r.onset_delay_h)}"
    conv = "yes" if r.converged else "no"
    rows.append(f"{r.event} & {r.entity} & {SIG[r.signal]} & {r.reported_hours} & {f(r.recall_hours,2)} & {onset} & "
                f"{f(r.false_alarm_h_per_week,1)} & {r.other_episodes} ({r.other_episodes_with_ioda_alert}) & {f(r.delta_mean,2)} & "
                f"{f(r.rhat_max,2)} & {conv} \\\\")
write("hmm", "\n".join(rows))

# ---------- BNN vs ITS ----------
m = pd.read_csv(R + "bnn_vs_its_holdout_mean.csv")
rows = [f"{'BNN (ADVI)' if r.model=='bnn' else 'ITS (NUTS)'} & {f(r.coverage94,3)} & {f(r.mape_pct,2)} & {f(r.mean_lpd,3)} & {f(r.width94,2)} \\\\" for _, r in m.iterrows()]
write("bnn_holdout", "\n".join(rows))
bi = pd.read_csv(R + "bnn_vs_its_impact.csv")
sel = [("E1","Pakistan","ping-slash24"),("E1","Pakistan","gtr"),("E2","Pakistan","ping-slash24"),("E2","Pakistan","gtr"),("E3","Pakistan","gtr"),("E4","Balochistan","ping-slash24")]
rows = []
for ev, en, sg in sel:
    r = bi[(bi.event==ev)&(bi.entity==en)&(bi.signal==sg)].iloc[0]
    rows.append(f"{ev} & {en} & {SIG[sg]} & {f(r.pct_mean)} [{f(r.pct_lo)}, {f(r.pct_hi)}] & {f(r.bnn_pct_mean)} [{f(r.bnn_pct_lo)}, {f(r.bnn_pct_hi)}] \\\\")
write("bnn_impact", "\n".join(rows))


# ---------- E4: alternative signals ----------
e4 = pd.read_csv(R + "e4_alternative_signals.csv")
READ = {"ping-slash24": "main signal; no change",
        "merit-nt": "telescope count up; no drop",
        "ping-slash24-loss": "loss down (opposite sign); level-shift artefact",
        "ping-slash24-latency": "no change"}
rows = [f"\\code{{{r.signal}}} & {int(r.n_hours)} & {f(r.pct_mean)} [{f(r.pct_lo)}, {f(r.pct_hi)}] & {f(r.p_drop,2)} & {READ[r.signal]} \\\\" for _, r in e4.iterrows()]
write("e4_alt", "\n".join(rows))

# ---------- print checks ----------
print(json.load(open(R+"its_summary.json")))
print(json.load(open(R+"hier_summary.json")))
print(json.load(open(R+"hmm_summary.json")))
print(json.load(open(R+"bnn_summary.json")))
print(json.load(open(R+"bayes_factor_ar.json")))
hc = h[h.converged]
print("HMM converged min ess", hc.ess_bulk_min.min(), "delta E1 Punjab", h.delta_mean[1])
l = pd.read_csv(R+"bnn_vs_its_loo.csv"); print(l.round(2).to_string())
print("ITS pareto>0.7:", (l.max_pareto_k_ITS>0.7).sum(), l.max_pareto_k_BNN.max(), l.max_pareto_k_ITS.max())
print("ppc cov range", pd.read_csv(R+"its_ppc_coverage.csv").train_cov94.agg(['min','max','mean']).round(3).tolist())
inv = pd.read_csv(R+"data_inventory.csv"); print(inv.columns.tolist()); print(inv.groupby(['signal'])[inv.columns[5]].max())
print(inv[inv.signal=='ping-slash24'].groupby(inv.columns[0])[inv.columns[5]].max())
