"""Counterfactual forecasting models used in the project (all written in PyMC).

Both models share the same observation model and differ only in the mean function f(x_t):

    z_t = (log y_t - m) / s                      standardised log connectivity (m, s from training window)
    z_t = f(x_t) + r_t
    r_t = rho * r_{t-1} + eps_t,  eps_t ~ StudentT(nu, 0, sigma)     AR(1) residual
          (AR(1) = Euler-Maruyama discretisation of an Ornstein-Uhlenbeck process, gallery pick A5)

  ITS  ("its"):  f(x_t) = alpha + beta * w_t + sum_k [a_k cos(2pi k h_t/24) + b_k sin(...)]   (k = 1..3, daily)
                                            + sum_k [c_k cos(2pi k d_t/7)  + e_k sin(...)]    (k = 1..2, weekly)
                 alpha ~ N(0,1), beta ~ N(0,0.25), Fourier coefs ~ N(0,0.5)        -> fitted with NUTS
  BNN  ("bnn"):  f(x_t) = W_o' tanh(W_2' tanh(W_1' x_t + b_1) + b_2) + b_o,  2 hidden layers of 8 units,
                 inputs x_t = [w_t, daily sin/cos k=1,2, weekly sin/cos k=1]
                 all weights and biases ~ N(0,1)                                    -> fitted with ADVI
  shared:        rho ~ Beta(2,2), sigma ~ HalfNormal(0.5), nu ~ Gamma(2, 0.1)

h_t = hour of day in Pakistan time (UTC+5), d_t = fractional day of week, w_t = weeks since the
start of the training window. The likelihood is the conditional AR(1) likelihood; for an hour
whose previous hour is missing we use the stationary distribution r_t ~ StudentT(nu, 0, sigma/sqrt(1-rho^2)).
"""
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from scipy import stats

TRAIN_DAYS = 14
POST_DAYS = 5
K_DAY, K_WEEK = 3, 2
N_HIDDEN = 8


# ----------------------------------------------------------------------------------- features
def features(index_utc, t0):
    """Return (w, F): weeks since t0 and the Fourier matrix [daily k=1..3, weekly k=1..2]."""
    pkt = index_utc + pd.Timedelta(hours=5)
    h = pkt.hour.values + pkt.minute.values / 60.0
    d = pkt.dayofweek.values + h / 24.0
    w = (index_utc - t0).total_seconds().values / (7 * 24 * 3600)
    cols = []
    for k in range(1, K_DAY + 1):
        cols += [np.cos(2 * np.pi * k * h / 24), np.sin(2 * np.pi * k * h / 24)]
    for k in range(1, K_WEEK + 1):
        cols += [np.cos(2 * np.pi * k * d / 7), np.sin(2 * np.pi * k * d / 7)]
    return w, np.column_stack(cols)


def bnn_inputs(w, F):
    # trend, daily k=1,2 (cols 0-3), weekly k=1 (cols 6-7)
    return np.column_stack([w - 1.0, F[:, 0:4], F[:, 6:8]])


# ----------------------------------------------------------------------------------- model
def build_model(kind, w, F, z, prev_ok, ar=True):
    """kind = 'its' or 'bnn'. ar=False drops the AR(1) term (independent errors; only used for the Bayes-factor check).  z: observed standardised values (no NaN). prev_ok: previous hour observed."""
    with pm.Model() as model:
        if kind == "its":
            alpha = pm.Normal("alpha", 0, 1)
            beta = pm.Normal("beta", 0, 0.25)
            gamma = pm.Normal("gamma", 0, 0.5, shape=F.shape[1])
            mu = alpha + beta * w + pt.dot(F, gamma)
        elif kind == "bnn":
            X = bnn_inputs(w, F)
            W1 = pm.Normal("W1", 0, 1, shape=(X.shape[1], N_HIDDEN))
            b1 = pm.Normal("b1", 0, 1, shape=N_HIDDEN)
            W2 = pm.Normal("W2", 0, 1, shape=(N_HIDDEN, N_HIDDEN))
            b2 = pm.Normal("b2", 0, 1, shape=N_HIDDEN)
            Wo = pm.Normal("Wo", 0, 1, shape=N_HIDDEN)
            bo = pm.Normal("bo", 0, 1)
            h1 = pt.tanh(pt.dot(X, W1) + b1)
            h2 = pt.tanh(pt.dot(h1, W2) + b2)
            mu = pt.dot(h2, Wo) + bo
        else:
            raise ValueError(kind)
        sigma = pm.HalfNormal("sigma", 0.5)
        nu = pm.Gamma("nu", 2, 0.1)
        if not ar:
            pm.StudentT("z", nu=nu, mu=mu, sigma=sigma, observed=z)
            return model
        rho = pm.Beta("rho", 2, 2)
        r = z - mu
        r_prev = pt.concatenate([pt.zeros(1), r[:-1]])
        pok = prev_ok.astype("float64")
        cond_mu = mu + rho * r_prev * pok
        scale = pt.switch(prev_ok, sigma, sigma / pt.sqrt(1 - rho ** 2))
        pm.StudentT("z", nu=nu, mu=cond_mu, sigma=scale, observed=z)
    return model


def mean_function(kind, post, w, F):
    """Evaluate f(x) for every posterior draw (numpy). post: dict of flattened draws."""
    if kind == "its":
        return post["alpha"][:, None] + post["beta"][:, None] * w[None, :] + post["gamma"] @ F.T
    X = bnn_inputs(w, F)
    h1 = np.tanh(np.einsum("np,dph->dnh", X, post["W1"]) + post["b1"][:, None, :])
    h2 = np.tanh(np.einsum("dnh,dhk->dnk", h1, post["W2"]) + post["b2"][:, None, :])
    return np.einsum("dnk,dk->dn", h2, post["Wo"]) + post["bo"][:, None]


def flat_post(idata, names):
    p = idata.posterior
    out = {}
    for n in names:
        v = p[n].values
        out[n] = v.reshape((-1,) + v.shape[2:])
    return out


PARAMS = {"its": ["alpha", "beta", "gamma", "rho", "sigma", "nu"],
          "bnn": ["W1", "b1", "W2", "b2", "Wo", "bo", "rho", "sigma", "nu"]}


# ----------------------------------------------------------------------------------- fitting
def fit_counterfactual(series, train_start, train_end, fc_start, fc_end, kind="its", seed=1,
                       draws=1000, tune=1000, chains=4, advi_iter=40000):
    """Fit on [train_start, train_end) and forecast the hourly grid [fc_start, fc_end).

    Returns dict with posterior (idata), standardisation constants, forecast grid, observed values,
    f(x) on the grid ("mu"), expected counterfactual incl. AR decay ("cf_exp", standardised),
    simulated predictive paths ("z_rep", standardised) and the parameter draws.
    """
    grid_tr = pd.date_range(train_start, train_end, freq="1h", inclusive="left")
    ytr = series.reindex(grid_tr)
    okmask = ytr.notna().values & (ytr.values > 0 if True else True)
    obs_idx = np.where(okmask)[0]
    lz = np.log(ytr.values[obs_idx])
    m_, s_ = lz.mean(), lz.std()
    z = (lz - m_) / s_
    prev_ok = np.r_[False, np.diff(obs_idx) == 1]
    w_tr, F_tr = features(grid_tr[obs_idx], train_start)
    model = build_model(kind, w_tr, F_tr, z, prev_ok)
    with model:
        if kind == "its":
            idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=min(chains, 4), target_accept=0.9,
                              random_seed=seed, progressbar=False, idata_kwargs={"log_likelihood": True})
            # one-step-ahead posterior predictive for the training hours (used for PPC plots / coverage)
            pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=seed, progressbar=False)
        else:
            # small random start values break the symmetry between hidden units
            rng0 = np.random.default_rng(seed)
            p_in = bnn_inputs(w_tr, F_tr).shape[1]
            start = {"W1": rng0.normal(0, .3, (p_in, N_HIDDEN)), "W2": rng0.normal(0, .3, (N_HIDDEN, N_HIDDEN)),
                     "Wo": rng0.normal(0, .3, N_HIDDEN)}
            approx = pm.fit(n=advi_iter, method="advi", random_seed=seed, progressbar=False, start=start,
                            obj_optimizer=pm.adam(learning_rate=0.01))
            idata = approx.sample(draws * chains, random_seed=seed)
            # reshape to (chains, draws) purely for bookkeeping; these are independent VI draws
            idata = az.from_dict(posterior={k: idata.posterior[k].values.reshape((chains, draws) + idata.posterior[k].shape[2:])
                                            for k in PARAMS[kind]})
            idata.attrs["elbo_hist"] = approx.hist
        # pointwise log-likelihood (needed for PSIS-LOO) for both kinds
        if kind == "bnn":
            pm.compute_log_likelihood(idata, progressbar=False)
    post = flat_post(idata, PARAMS[kind])
    rho, sigma, nu = post["rho"], post["sigma"], post["nu"]
    # last training residual for every draw
    mu_tr = mean_function(kind, post, w_tr, F_tr)
    r_last = z[-1] - mu_tr[:, -1]
    last_time = grid_tr[obs_idx[-1]]
    grid = pd.date_range(fc_start, fc_end, freq="1h", inclusive="left")
    w_fc, F_fc = features(grid, train_start)
    mu_fc = mean_function(kind, post, w_fc, F_fc)
    lag0 = int((grid[0] - last_time) / pd.Timedelta(hours=1))  # steps from last observed hour to first forecast hour
    H = len(grid)
    steps = lag0 + np.arange(H)
    cf_exp = mu_fc + (rho[:, None] ** steps[None, :]) * r_last[:, None]
    # simulate AR(1) residual paths
    rng = np.random.default_rng(seed)
    r = r_last.copy()
    for _ in range(lag0 - 1):  # advance to the hour before the forecast grid
        r = rho * r + sigma * rng.standard_t(nu)
    paths = np.empty_like(mu_fc)
    for j in range(H):
        r = rho * r + sigma * rng.standard_t(nu)
        paths[:, j] = r
    z_rep = mu_fc + paths
    return dict(kind=kind, idata=idata, m=m_, s=s_, grid=grid, obs=series.reindex(grid), mu=mu_fc,
                cf_exp=cf_exp, z_rep=z_rep, rho=rho, sigma=sigma, nu=nu, steps=steps,
                n_train=len(z), train_index=grid_tr[obs_idx], z_train=z, mu_train=mu_tr)


def fit_event(series, start, end, kind="its", seed=1, train_days=TRAIN_DAYS, post_days=POST_DAYS, **kw):
    """Counterfactual for one shutdown: train on the 14 days before `start`, forecast shutdown + 5 days."""
    t0 = start - pd.Timedelta(days=train_days)
    f = fit_counterfactual(series, t0, start, start, end + pd.Timedelta(days=post_days), kind=kind, seed=seed, **kw)
    f.update(start=start, end=end)
    return f


# ----------------------------------------------------------------------------------- summaries
def to_orig(f, zz):
    return np.exp(zz * f["s"] + f["m"])


def impact_summary(f, hdi_prob=0.94):
    """Impact over the reported shutdown hours, computed per posterior predictive draw.

    pct  = sum_t obs_t / sum_t cf_t - 1         (% of expected connectivity lost / gained)
    lost = sum_t (1 - obs_t / cf_t)              lost "connectivity-hours" (1 = one hour of complete
                                                 loss of the measured signal)
    cf_t is the simulated no-shutdown path (posterior predictive, includes AR(1) noise).
    """
    g = f["grid"]
    inwin = (g >= f["start"]) & (g < f["end"]) & f["obs"].notna().values
    obs = f["obs"].values[inwin]
    cf = to_orig(f, f["z_rep"][:, inwin])
    pct = obs.sum() / cf.sum(axis=1) - 1.0
    lost = (1.0 - obs[None, :] / cf).sum(axis=1)
    logratio = (np.log(obs)[None, :] - np.log(cf)).mean(axis=1)
    hd = lambda x: az.hdi(np.asarray(x), hdi_prob=hdi_prob)
    out = dict(n_hours=int(inwin.sum()),
               pct_mean=100 * pct.mean(), pct_lo=100 * hd(pct)[0], pct_hi=100 * hd(pct)[1],
               lost_h_mean=lost.mean(), lost_h_lo=hd(lost)[0], lost_h_hi=hd(lost)[1],
               logratio_mean=logratio.mean(), logratio_sd=logratio.std(), p_drop=(pct < 0).mean())
    return out, dict(pct=pct, lost=lost, logratio=logratio)


def recovery_time(f, run=6, hdi_prob=0.94):
    """Posterior of hours from the reported end until the signal is back inside the normal band.

    For draw d the lower edge of the 94% predictive band at forecast step h is
        L_{d,t} = cf_exp_{d,t} + q_{0.03}(StudentT nu_d) * sigma_d * sqrt((1 - rho_d^(2h)) / (1 - rho_d^2))
    (t-quantile times the AR(1) h-step predictive sd). Recovered = first observed hour after the end that
    starts a run of `run` consecutive observed hours with z_obs >= L. np.inf = not within 5 days.
    """
    g = f["grid"]
    after = g >= f["end"]
    z_obs = (np.log(f["obs"].values[after]) - f["m"]) / f["s"]
    rho, sig, nu = f["rho"][:, None], f["sigma"][:, None], f["nu"]
    h = f["steps"][after][None, :] + 1
    sd_h = sig * np.sqrt((1 - rho ** (2 * h)) / (1 - rho ** 2))
    L = f["cf_exp"][:, after] + stats.t.ppf(0.03, nu)[:, None] * sd_h
    valid = ~np.isnan(z_obs)
    zv = z_obs[valid]
    ok = zv[None, :] >= L[:, valid]
    hours_after = np.arange(after.sum())[valid]
    # run-length trick: first index i where ok[i:i+run] are all True
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(ok, run, axis=1).all(axis=2)
    first = np.where(win.any(axis=1), win.argmax(axis=1), -1)
    rec = np.where(first >= 0, hours_after[np.clip(first, 0, None)], np.inf).astype(float)
    lo, hi = np.quantile(rec, [(1 - hdi_prob) / 2, 1 - (1 - hdi_prob) / 2])
    return dict(rec_median_h=float(np.median(rec)), rec_lo_h=float(lo), rec_hi_h=float(hi),
                p_recovered_5d=float(np.isfinite(rec).mean()), p_rec_6h=float((rec <= 6).mean()),
                p_rec_24h=float((rec <= 24).mean())), rec


def diagnostics(f):
    if f["kind"] != "its":
        return dict(rhat_max=np.nan, ess_bulk_min=np.nan, ess_tail_min=np.nan, divergences=np.nan)
    s = az.summary(f["idata"], var_names=PARAMS["its"], kind="diagnostics")
    return dict(rhat_max=float(s["r_hat"].max()), ess_bulk_min=float(s["ess_bulk"].min()),
                ess_tail_min=float(s["ess_tail"].min()),
                divergences=int(f["idata"].sample_stats["diverging"].sum()))


def interval_scores(f, hdi_prob=0.94):
    """Held-out forecast metrics on the ORIGINAL scale: 94% coverage, RMSE (% of level), mean log pred density."""
    ok = f["obs"].notna().values
    y = f["obs"].values[ok]
    zr = f["z_rep"][:, ok]
    lo, hi = np.quantile(zr, [(1 - hdi_prob) / 2, 1 - (1 - hdi_prob) / 2], axis=0)
    zy = (np.log(y) - f["m"]) / f["s"]
    cover = ((zy >= lo) & (zy <= hi)).mean()
    med = to_orig(f, np.median(zr, axis=0))
    mape = np.mean(np.abs(med - y) / y) * 100
    # log predictive density of each held-out hour via KDE-free Student-t mixture over draws (marginal, AR-aware)
    rho, sig, nu = f["rho"][:, None], f["sigma"][:, None], f["nu"][:, None]
    h = f["steps"][ok][None, :] + 1
    sd_h = sig * np.sqrt((1 - rho ** (2 * h)) / (1 - rho ** 2))
    lp = stats.t.logpdf(zy[None, :], df=nu, loc=f["cf_exp"][:, ok], scale=sd_h)
    lpd = np.mean(np.logaddexp.reduce(lp, axis=0) - np.log(lp.shape[0]))
    return dict(coverage94=cover, mape_pct=mape, mean_lpd=lpd, width94=np.mean(hi - lo))
