"""Two-state hidden Markov model (normal vs disrupted) for unsupervised shutdown detection (RQ4).

Same idea as the gallery example "HMMs in PyMC: marginalize and recover a DiscreteMarkovChain":
the discrete state chain is summed out with the forward algorithm (so NUTS only sees continuous
parameters) and the state probabilities are recovered afterwards with forward-backward.
The model uses NO shutdown labels.

Input (label-free preprocessing):
    x_t = [log y_t - b_t] / MAD,   b_t = median of log y at the same hour 1, 2, 7, 8 and 14 days
          earlier (a causal, robust baseline that follows both the daily and the weekly cycle; at least
          3 of the 5 lagged values must exist), MAD = robust scale of (log y - b) over the window.
    So x_t ~ 0 in normal hours and strongly negative when connectivity collapses.

Model:
    S_t in {0 = normal, 1 = disrupted},  P(S_t = j | S_{t-1} = i) = P[i, j]
    x_t | S_t = 0 ~ StudentT(4, mu0, sigma0)
    x_t | S_t = 1 ~ StudentT(4, mu0 - delta, sigma1),   delta = DELTA_MIN + Gamma(2, 0.5)
Priors:
    mu0 ~ N(0, 0.5); delta = 3 + Gamma(2, 0.5): the disrupted mean is at least DELTA_MIN = 3 robust SDs below the
    normal mean (ordering + minimum gap). This removes label switching and the modes where state 1 explains a small
    level shift or ordinary noise (these made 4 of 20 fits fail to converge with the earlier Gamma(8, 2) prior and a
    Normal disrupted emission). Consequence: delta often sits close to the 3-SD floor, and shallow drops are not detected.
    sigma0 ~ LogNormal(0, 0.3) (x is in robust-SD units); sigma1 = sigma0 + HalfNormal(1.5) (disrupted hours at least
    as variable as normal ones); p01 = P(normal -> disrupted) ~ Beta(1, 50); p10 = P(disrupted -> normal) ~ Beta(1, 10);
    initial state probabilities fixed at (0.99, 0.01). Missing hours contribute no emission term.
Sampling: NUTS through the NumPyro (JAX) backend of pm.sample (4 parallel chains, 3000 draws, 2000 tuning steps,
target_accept 0.95), because the forward recursion is a scan over ~800-1600 hours and the JAX-compiled scan is far
faster than the default backend.
"""
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import arviz as az
from scipy import stats
from scipy.special import logsumexp

NU0 = 4.0        # Student-t degrees of freedom, normal state
NU1 = 4.0        # Student-t degrees of freedom, disrupted state (drops of very different depth)
DELTA_MIN = 3.0  # a "disruption" is a drop of at least 3 robust SDs below the normal level


def prepare(series, lag_days=(1, 2, 7, 8, 14)):
    grid = pd.date_range(series.index.min().floor("h"), series.index.max().floor("h"), freq="1h")
    y = series.reindex(grid)
    ly = np.log(y.where(y > 0))
    # same hour 1, 2, 7, 8 and 14 days earlier -> median (daily + weekly cycle, uses only the past)
    lags = pd.concat([ly.shift(24 * k) for k in lag_days], axis=1)
    base = lags.median(axis=1, skipna=True)
    base[lags.notna().sum(axis=1) < 3] = np.nan        # need >= 3 earlier days for a baseline
    d = ly - base
    mad = np.nanmedian(np.abs(d - np.nanmedian(d))) * 1.4826
    x = (d / mad).values
    mask = ~np.isnan(x)
    return grid, x, mask, base, mad


def build_hmm(x, mask):
    xf = np.where(mask, x, 0.0)
    with pm.Model() as model:
        mu0 = pm.Normal("mu0", 0, 0.5)
        # ordering + minimum separation: the disrupted mean is at least DELTA_MIN robust SDs below the
        # normal mean. This removes the label-switching / "state 1 = ordinary noise or a level shift" modes
        delta = pm.Deterministic("delta", DELTA_MIN + pm.Gamma("delta_extra", 2, 0.5))
        # x is already in robust-SD units, so the normal-state scale should be close to 1
        sigma0 = pm.LogNormal("sigma0", 0.0, 0.3)
        # disrupted hours are at least as variable as normal ones: sigma1 = sigma0 + extra.
        # This rules out a degenerate minor mode (seen in early runs) where the "disrupted" state is
        # just a calm, tight cluster and the "normal" state is very wide.
        sigma1 = pm.Deterministic("sigma1", sigma0 + pm.HalfNormal("sigma1_extra", 1.5))
        p01 = pm.Beta("p01", 1, 50)
        p10 = pm.Beta("p10", 1, 10)
        le0 = pm.logp(pm.StudentT.dist(nu=NU0, mu=mu0, sigma=sigma0), xf)
        le1 = pm.logp(pm.StudentT.dist(nu=NU1, mu=mu0 - delta, sigma=sigma1), xf)
        le = pt.stack([le0, le1], axis=1) * mask[:, None]          # (T, 2); missing hour -> log 1 = 0
        P = pt.stack([pt.stack([1 - p01, p01]), pt.stack([p10, 1 - p10])])
        # forward algorithm in scaled probability space
        lmax = pt.max(le, axis=1, keepdims=True)
        e = pt.exp(le - lmax)
        a0 = np.array([0.99, 0.01]) * e[0]

        def step(e_t, a_prev, P):
            a = pt.dot(a_prev, P) * e_t
            c = a.sum()
            return a / c, pt.log(c)

        (_, logc), _ = pytensor.scan(step, sequences=[e[1:]], outputs_info=[a0 / a0.sum(), None],
                                     non_sequences=[P])
        pm.Potential("hmm_loglik", pt.log(a0.sum()) + logc.sum() + lmax.sum())
    return model


def state_probs(idata, x, mask, n_draws=400, seed=0):
    """Recover P(S_t = disrupted | data) by forward-backward, averaged over posterior draws."""
    post = idata.posterior.stack(s=("chain", "draw"))
    rng = np.random.default_rng(seed)
    idx = rng.choice(post.sizes["s"], size=min(n_draws, post.sizes["s"]), replace=False)
    xf = np.where(mask, x, 0.0)
    T = len(x)
    P1 = np.zeros(T)
    for i in idx:
        g = {k: float(post[k].values[i]) for k in ["mu0", "delta", "sigma0", "sigma1", "p01", "p10"]}
        le = np.column_stack([stats.t.logpdf(xf, NU0, g["mu0"], g["sigma0"]),
                              stats.t.logpdf(xf, NU1, g["mu0"] - g["delta"], g["sigma1"])]) * mask[:, None]
        logP = np.log([[1 - g["p01"], g["p01"]], [g["p10"], 1 - g["p10"]]])
        la = np.empty((T, 2)); lb = np.zeros((T, 2))
        la[0] = np.log([0.99, 0.01]) + le[0]
        for t in range(1, T):
            la[t] = logsumexp(la[t - 1][:, None] + logP, axis=0) + le[t]
        for t in range(T - 2, -1, -1):
            lb[t] = logsumexp(logP + (le[t + 1] + lb[t + 1])[None, :], axis=1)
        lp = la + lb
        lp -= logsumexp(lp, axis=1, keepdims=True)
        P1 += np.exp(lp[:, 1])
    return P1 / len(idx)


def episodes(grid, p1, thr=0.5, min_len=3):
    """Contiguous runs of hours with P(disrupted) > thr lasting at least min_len hours."""
    on = p1 > thr
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append(dict(start=grid[i], end=grid[j] + pd.Timedelta(hours=1), hours=j - i + 1,
                                max_p=float(p1[i:j + 1].max())))
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(out, columns=["start", "end", "hours", "max_p"])


def fit_hmm(series, seed=1, draws=3000, tune=2000, chains=4, target_accept=0.95, chain_method="parallel"):
    grid, x, mask, base, mad = prepare(series)
    model = build_hmm(x, mask)
    with model:
        # The likelihood can have a second, minor mode (state 1 used for ordinary noisy hours instead of
        # big drops). Starting all chains near the "large drop" region (plus PyMC's default jitter) stops
        # single chains from getting stuck there; R-hat is still checked for every fit.
        initvals = {"mu0": float(np.clip(np.nanmedian(x), -1, 1)), "delta_extra": 2.0, "sigma0": 0.9,
                    "sigma1_extra": 0.5, "p01": 0.005, "p10": 0.05}
        idata = pm.sample(draws=draws, tune=tune, chains=chains, target_accept=target_accept, random_seed=seed,
                          nuts_sampler="numpyro", progressbar=False, initvals=initvals,
                          nuts_sampler_kwargs={"chain_method": chain_method})
    p1 = state_probs(idata, x, mask, seed=seed)
    return dict(idata=idata, grid=grid, x=x, mask=mask, p1=p1, mad=mad)
