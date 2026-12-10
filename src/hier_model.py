"""Hierarchical (multilevel) model of shutdown impact across provinces and events (RQ2).

Input: one row per (province, event) from the ITS step (ping-slash24 only, provinces inside the event scope):
    y_i  = posterior mean of the average log ratio  mean_t log(obs_t / counterfactual_t)
    se_i = its posterior SD (measurement error from the first stage)

Model (non-centred parameterisation, so NUTS does not get stuck in the funnel):
    y_i     ~ Normal(theta_i, se_i)
    theta_i = mu + sigma_p * zp[province_i] + sigma_e * ze[event_i] + tau * zr_i
    zp, ze, zr ~ Normal(0, 1)
    mu ~ Normal(0, 0.2)                 average log-ratio impact
    sigma_p ~ HalfNormal(0.1)            spread between provinces
    sigma_e ~ HalfNormal(0.1)            spread between events
    tau ~ HalfNormal(0.05)               province x event interaction / leftover
A log ratio of -0.1 is about a 9.5% drop, so these priors allow effects of up to ~ -30% without forcing them.
"""
import numpy as np
import pymc as pm


def build_hier(df, provinces, events, with_province=True):
    p_idx = df.entity.map({p: i for i, p in enumerate(provinces)}).values
    e_idx = df.event.map({e: i for i, e in enumerate(events)}).values
    coords = {"province": provinces, "event": events, "obs": np.arange(len(df))}
    with pm.Model(coords=coords) as m:
        mu = pm.Normal("mu", 0, 0.2)
        sigma_e = pm.HalfNormal("sigma_e", 0.1)
        ze = pm.Normal("ze", 0, 1, dims="event")
        ev_eff = pm.Deterministic("event_effect", sigma_e * ze, dims="event")
        tau = pm.HalfNormal("tau", 0.05)
        zr = pm.Normal("zr", 0, 1, dims="obs")
        theta = mu + ev_eff[e_idx] + tau * zr
        if with_province:
            sigma_p = pm.HalfNormal("sigma_p", 0.1)
            zp = pm.Normal("zp", 0, 1, dims="province")
            pr_eff = pm.Deterministic("province_effect", sigma_p * zp, dims="province")
            theta = theta + pr_eff[p_idx]
            # expected % change for each province in an "average" event
            pm.Deterministic("province_pct", 100 * (pm.math.exp(mu + pr_eff) - 1), dims="province")
        pm.Deterministic("event_pct", 100 * (pm.math.exp(mu + ev_eff) - 1), dims="event")
        pm.Deterministic("theta", theta, dims="obs")
        pm.Normal("y", theta, df.logratio_sd.values, observed=df.logratio_mean.values, dims="obs")
    return m
