# Results summary: Hidden cost of internet shutdowns in Pakistan (Bayesian counterfactual modelling)

Group: Mohammad Rohaan (22I-2327), Saifullah Imran (22I-1310), Ayan Shahid (22K-5082). Bayesian Data Analysis, FAST-NUCES.

All numbers below come from the executed notebooks in `notebooks/`. They are copied from the CSV/JSON files in `results/`,
and the file name is given with each table. Intervals are 94% highest-density intervals (HDI) unless stated otherwise.
Times are UTC (Coordinated Universal Time) unless marked PKT (Pakistan time = UTC+5).

---

## 1. Problem and research questions

Pakistan has had several government-ordered internet shutdowns, mostly of mobile data. They are usually reported only as news.
Nobody puts a number on how much connectivity was lost, how long recovery took, or which regions were hit harder.
We estimate what connectivity *would* have looked like with no shutdown (the counterfactual) and compare it with what was observed.
This gives the lost connectivity with full Bayesian uncertainty.

* **RQ1 (research question):** How much connectivity was lost during major shutdowns compared with a counterfactual "no shutdown" scenario?
* **RQ2:** Do some provinces (e.g. Balochistan, KP (Khyber Pakhtunkhwa)) suffer bigger or longer disruptions than others?
* **RQ3:** How long does connectivity take to recover after a shutdown ends?
* **RQ4:** Can we detect hidden "normal" vs "disrupted" states automatically, without shutdown labels?
* **Part B:** Does a Bayesian neural network (BNN) trained with ADVI (Automatic Differentiation Variational Inference) give better or better-calibrated counterfactuals than the seasonal ITS (interrupted time series) model? We compare them with PSIS-LOO (Pareto-smoothed importance sampling leave-one-out cross-validation) and hold-out coverage.

## 2. Data

**Source:** IODA (Internet Outage Detection and Analysis, Georgia Tech), public API (application programming interface) at `https://api.ioda.inetintel.cc.gatech.edu/v2/`.
There are 86 raw JSON (JavaScript Object Notation) files in `data/raw/` (82 for the main analysis plus 4 extra Balochistan files for the E4 check: `gtr` (empty), `ping-slash24-loss`, `ping-slash24-latency`, `mozilla`), and they are not modified.

| Signal | What it measures | Resolution | Coverage | Used for |
|---|---|---|---|---|
| `ping-slash24` | Number of /24 IPv4 (Internet Protocol version 4) address blocks that answer active probing | 10 min | Pakistan + 5 provinces/territories | **Main signal** (all models) |
| `gtr` | Google Transparency Report traffic (search) | 30 min | Pakistan only (IODA returns empty series for provinces) | Second national signal |
| `merit-nt` | Unsolicited traffic seen by a network telescope | 5 min | all | Downloaded and inspected, not modelled (very noisy at province level, e.g. Balochistan 0 to 3 per bin) |
| `bgp` | Number of routed prefixes | 5 min | all | Downloaded and inspected, not modelled (step-like, and mobile shutdowns do not withdraw routes) |
| `ping-slash24-loss`, `ping-slash24-latency`, `mozilla`, regional `gtr` | Probe loss (%), probe latency (ms), Mozilla telemetry, Google traffic for the region | 10 min / 1 h / 30 min | Balochistan, Aug 2025 only | Downloaded for the E4 check only (§4.1). Regional `gtr` is empty and `mozilla` almost empty; loss and latency are modelled with the ITS |

Entities: Pakistan; Punjab (IODA region 3087), Sindh (3088), Balochistan (3082), Khyber Pakhtunkhwa "KP" (3089), Islamabad Capital Territory (3084).
We also downloaded IODA's own automatic outage alerts for Pakistan and each region (2023 to 2025) to cross-check the HMM.

**Events studied** (`data/processed/events.csv`). Times come from public reports, not from our data:

| Event | What | Start (UTC) | End (UTC) | Hours | Scope used | Source |
|---|---|---|---|---|---|---|
| E1 | Nationwide mobile shutdown after Imran Khan's arrest | 2023-05-09 13:00 | 2023-05-12 17:00 | 76 | Pakistan + all 5 | ISOC (Internet Society) Pulse; Cloudflare (Jazz down 13:00 UTC 9 May, all mobile restored 17:00 UTC 12 May) |
| E2 | General-election-day mobile data + voice shutdown | 2024-02-08 02:00 | 2024-02-08 15:00 | 13 | Pakistan + all 5 | ISOC Pulse (02:00 to 15:00 UTC) |
| E3 | PTI (Pakistan Tehreek-e-Insaf) protest shutdown (Islamabad/Rawalpindi + parts of Punjab and KP) | 2024-11-22 19:00 | 2024-11-27 02:00 | 103 | Pakistan, Islamabad, Punjab, KP | Dawn (from 23 Nov, restored 07:00 PKT 27 Nov); Amnesty |
| E4 | Province-wide Balochistan 3G/4G suspension | 2025-08-05 16:00 | 2025-08-21 12:00 | 380 | Balochistan, Pakistan | ISOC Pulse (start); Dawn (BHC-ordered restoration 21 Aug, end hour approximate) |

For E3, the start is taken as 00:00 PKT on 23 Nov because reports only give the date. For E4, the restoration hour on 21 Aug is approximate.

**Download windows:** E1 18 Apr to 26 May 2023 (912 h), E2 15 Jan to 20 Feb 2024 (864 h), E3 1 Nov to 6 Dec 2024 (840 h), E4 10 Jul to 15 Sep 2025 (1608 h).

**Preprocessing** (`src/data_prep.py`, notebook 01):
1. The raw values list becomes a UTC-indexed series, and `None` becomes missing.
2. Values are aggregated to 1 hour. For `ping-slash24` we take the hourly **median**, which removes single 10-minute probing glitches. For `gtr` we take the hourly mean.
3. An hour with fewer than half of its expected samples is set to missing. Nothing is imputed, and models skip missing hours.
4. Missing share (`results/data_inventory.csv`): `gtr` has 0% in all windows. `ping-slash24` has at most 12.5% (E1 window, a gap around 28 Apr to 1 May 2023), at most 4.5% in E4, 0.8% in E3 and 0% in E2.
5. Inside each model the signal is log-transformed and standardised using the training window.

## 3. Models

All models are written in PyMC (a Python library for Bayesian modelling) 5.28.5, with ArviZ 0.22.0 for diagnostics. Seeds are fixed (`SEED = 2026` plus an offset per series).

### 3.1 Main model: Bayesian interrupted time series with AR(1) Student-t errors (`src/models.py`, kind `its`; notebook 02)

The model works on the standardised log signal $z_t=(\log y_t-m)/s$, where $m$ and $s$ are the mean and SD (standard deviation) of $\log y$ over the training window:

$$z_t = f(x_t) + r_t,\qquad r_t=\rho\,r_{t-1}+\varepsilon_t,\qquad \varepsilon_t\sim\text{StudentT}(\nu,0,\sigma)$$

$$f(x_t)=\alpha+\beta w_t+\sum_{k=1}^{3}\Big[a_k\cos\tfrac{2\pi k h_t}{24}+b_k\sin\tfrac{2\pi k h_t}{24}\Big]+\sum_{k=1}^{2}\Big[c_k\cos\tfrac{2\pi k d_t}{7}+e_k\sin\tfrac{2\pi k d_t}{7}\Big]$$

Here $h_t$ is the PKT hour of day, $d_t$ the fractional PKT day of week, and $w_t$ the weeks since the start of training.

* **Priors:** $\alpha\sim N(0,1)$, $\beta\sim N(0,0.25)$, Fourier coefficients $\sim N(0,0.5)$, $\rho\sim\text{Beta}(2,2)$, $\sigma\sim\text{HalfNormal}(0.5)$, $\nu\sim\text{Gamma}(2,0.1)$. These are weakly informative on the standardised scale. In the prior predictive check (fig11), 94% of prior predictive $|z|$ values are below 2.07. So the priors produce series on the same scale as the standardised data, with nothing extreme.
* **Likelihood:** conditional AR(1) (first-order autoregressive) Student-t: $z_t\mid z_{t-1}\sim \text{StudentT}(\nu, f(x_t)+\rho(z_{t-1}-f(x_{t-1})), \sigma)$. If the previous hour is missing, we use the stationary scale $\sigma/\sqrt{1-\rho^2}$.
* **Why this structure:**
  * The trend plus daily and weekly cycles describe "normal" usage.
  * The Student-t likelihood makes the fit robust to probing spikes.
  * The AR(1) term handles strong hourly autocorrelation. Without it the intervals would be far too narrow. The Bayes factor in §4.5 strongly supports it.
  * AR(1) is the Euler–Maruyama discretisation of an Ornstein–Uhlenbeck SDE (stochastic differential equation) (gallery pick A5).
* **Fitting window:** the 14 days before the reported start. The shutdown and the 5 days after it are *not* used for fitting.
* **Posterior inference:** NUTS (No-U-Turn Sampler), 4 chains × 1000 draws after 1000 tuning steps, `target_accept = 0.9`.
* **Counterfactual:** for each posterior draw we simulate the AR(1) path forward from the last training residual over the shutdown and the 5 days after. This gives a posterior predictive no-shutdown path $\tilde y_t$.
* **Impact (RQ1):** $\text{pct}=\sum_t y_t/\sum_t\tilde y_t-1$ over the reported shutdown hours. **Lost connectivity-hours** are $\sum_t(1-y_t/\tilde y_t)$, where 1 unit equals one hour of complete loss of the measured signal. Both are computed per draw, so they have full posteriors.
* **Recovery (RQ3):** for draw $d$, the lower edge of the 94% predictive band is $L_{d,t}=\text{cf}_{d,t}+q_{0.03}(t_{\nu_d})\,\sigma_d\sqrt{(1-\rho_d^{2h})/(1-\rho_d^2)}$. Recovery time is the hours from the reported end to the first observed hour that starts 6 consecutive observed hours with $z_t\ge L_{d,t}$. "∞" means not recovered within 5 days.

### 3.2 Hierarchical model across provinces and events (`src/hier_model.py`; notebook 03, RQ2)

There is one row per (province, event) inside the event scope, using `ping-slash24` only. That gives 14 rows: E1 ×5, E2 ×5, E3 ×3, E4 ×1.
The outcome $y_i$ is the posterior mean of the average log ratio $\overline{\log(y_t/\tilde y_t)}$ from the ITS, and $se_i$ is its posterior SD.

$$y_i\sim N(\theta_i, se_i),\quad \theta_i=\mu+\sigma_p z^{(p)}_{\text{prov}[i]}+\sigma_e z^{(e)}_{\text{event}[i]}+\tau z^{(r)}_i,\quad z\sim N(0,1)\ \text{(non-centred)}$$

* **Priors:** $\mu\sim N(0,0.2)$, $\sigma_p\sim\text{HalfNormal}(0.1)$, $\sigma_e\sim\text{HalfNormal}(0.1)$, $\tau\sim\text{HalfNormal}(0.05)$. A log ratio of −0.1 is about −9.5%.
* **Inference:** NUTS, 4 × 2000 draws after 2000 tuning steps, `target_accept = 0.99`.
* **Comparison model:** the same model without province effects, compared using PSIS-LOO.

### 3.3 Two-state hidden Markov model (`src/hmm_model.py`; notebook 04, RQ4)

The HMM (hidden Markov model) uses no labels. Its input is $x_t=(\log y_t-b_t)/\text{MAD (median absolute deviation)}$, where $b_t$ is the median of $\log y$ at the same hour 1, 2, 7, 8 and 14 days earlier (at least 3 of these must exist). This baseline is causal and follows both the daily and weekly cycle. MAD is the robust scale over the window.

* **Hidden states:** $S_t\in\{0=\text{normal},1=\text{disrupted}\}$, a Markov chain with $p_{01}\sim\text{Beta}(1,50)$ and $p_{10}\sim\text{Beta}(1,10)$. The initial probabilities are fixed at (0.99, 0.01).
* **Emissions:** $x_t\mid S_t{=}0\sim\text{StudentT}(4,\mu_0,\sigma_0)$ and $x_t\mid S_t{=}1\sim\text{StudentT}(4,\mu_0-\delta,\sigma_1)$.
* **Priors:**
  * $\mu_0\sim N(0,0.5)$
  * $\delta=3+\text{Gamma}(2,0.5)$: the disrupted mean is at least 3 robust SDs below the normal mean (prior mean drop 7). This ordering/minimum gap removes label switching and level-shift modes. **Honest note:** the fitted δ sits close to the 3-SD floor in 14 of 20 series, so the minimum gap does real work.
  * $\sigma_0\sim\text{LogNormal}(0,0.3)$
  * $\sigma_1=\sigma_0+\text{HalfNormal}(1.5)$
* **Inference:**
  * As in the gallery HMM example, the discrete states are **marginalised** with the forward algorithm, written as a scaled-probability `pytensor.scan` inside a `pm.Potential`.
  * NUTS runs through the NumPyro/JAX backend: 4 chains (parallel) × 3000 draws after 2000 tuning steps, `target_accept` 0.95, data-driven starting values.
  * The state probabilities $P(S_t=1\mid x)$ are then **recovered** with forward–backward, averaged over 400 posterior draws.
* **Detection rule:** at least 3 consecutive hours with $P(S_t=1\mid x)>0.5$.

### 3.4 Bayesian neural network with ADVI (Part B; `src/models.py`, kind `bnn`; notebook 05)

* **Mean function:** a network with 2 hidden layers of 8 tanh units replaces $f(x_t)$:

  $$f(x_t)=W_o^\top\tanh(W_2^\top\tanh(W_1^\top x_t+b_1)+b_2)+b_o$$

  The inputs are $[w_t,\ \cos/\sin(2\pi h_t/24),\ \cos/\sin(4\pi h_t/24),\ \cos/\sin(2\pi d_t/7)]$.
* **Priors:** all weights and biases $\sim N(0,1)$.
* **Noise model:** identical to the ITS (AR(1) Student-t, same priors), so the comparison is only about the mean function.
* **Inference:** mean-field ADVI with 40,000 Adam steps (learning rate 0.01), then 4000 draws from the approximation.
* **Comparisons:**
  1. Hold-out: fit on days −14 to −3 before each event and forecast the last 3 *normal* days.
  2. PSIS-LOO (`az.compare`) on the same training data. For the BNN this is approximate because the draws come from VI.
  3. Impact estimates refitted on the full 14 days.

* **Bayes factor (gallery pick A6):** SMC (Sequential Monte Carlo) marginal likelihood of the ITS with and without the AR(1) term (E1 · Pakistan · ping-slash24 training window, 4 chains × 2000 particles).

---

## 4. Results

### 4.1 RQ1: connectivity lost during each shutdown (`results/its_impact_recovery.csv`, fig03 to fig07)

| Event | Entity | Signal | Hours | Change vs counterfactual % (94% HDI) | Lost connectivity-hours (94% HDI) | P(drop) |
|---|---|---|---|---|---|---|
| E1 | Pakistan | ping-slash24 | 76 | -9.4 (-9.8 to -8.9) | 7.11 (6.81 to 7.42) | 1.00 |
| E1 | Punjab | ping-slash24 | 76 | -9.1 (-9.9 to -8.4) | 6.94 (6.41 to 7.47) | 1.00 |
| E1 | Sindh | ping-slash24 | 76 | -7.3 (-7.6 to -6.9) | 5.52 (5.22 to 5.80) | 1.00 |
| E1 | Balochistan | ping-slash24 | 76 | -2.4 (-3.4 to -1.4) | 1.82 (1.04 to 2.53) | 1.00 |
| E1 | KP | ping-slash24 | 76 | -7.6 (-8.9 to -6.3) | 5.68 (4.73 to 6.70) | 1.00 |
| E1 | Islamabad | ping-slash24 | 76 | -12.8 (-13.1 to -12.5) | 9.70 (9.46 to 9.95) | 1.00 |
| E1 | Pakistan | gtr (Google Transparency Report traffic) | 76 | -25.8 (-35.6 to -16.0) | 19.67 (12.08 to 27.01) | 1.00 |
| E2 | Pakistan | ping-slash24 | 13 | -4.6 (-5.9 to -3.2) | 0.59 (0.42 to 0.76) | 1.00 |
| E2 | Punjab | ping-slash24 | 13 | -4.7 (-5.8 to -3.5) | 0.61 (0.45 to 0.75) | 1.00 |
| E2 | Sindh | ping-slash24 | 13 | -6.6 (-7.6 to -5.7) | 0.86 (0.74 to 0.98) | 1.00 |
| E2 | Balochistan | ping-slash24 | 13 | 2.0 (-5.9 to 9.8) | -0.29 (-1.31 to 0.74) | 0.31 |
| E2 | KP | ping-slash24 | 13 | -2.3 (-6.8 to 2.4) | 0.28 (-0.33 to 0.85) | 0.83 |
| E2 | Islamabad | ping-slash24 | 13 | -2.3 (-4.7 to 0.3) | 0.29 (-0.02 to 0.63) | 0.95 |
| E2 | Pakistan | gtr | 13 | -33.8 (-48.3 to -15.4) | 4.07 (1.93 to 6.01) | 0.99 |
| E3 | Pakistan | ping-slash24 | 103 | -1.9 (-2.5 to -1.3) | 1.95 (1.37 to 2.65) | 1.00 |
| E3 | Islamabad | ping-slash24 | 103 | 0.8 (-6.3 to 8.0) | -0.95 (-8.14 to 6.58) | 0.41 |
| E3 | Punjab | ping-slash24 | 103 | -2.5 (-3.8 to -1.2) | 2.54 (1.26 to 3.86) | 1.00 |
| E3 | KP | ping-slash24 | 103 | -3.8 (-5.1 to -2.5) | 3.84 (2.47 to 5.10) | 1.00 |
| E3 | Pakistan | gtr | 103 | 11.4 (0.7 to 22.0) | -12.89 (-23.36 to -1.61) | 0.02 |
| E4 | Balochistan | ping-slash24 | 380 | 0.9 (-0.1 to 2.0) | -3.64 (-7.66 to 0.21) | 0.05 |
| E4 | Pakistan | ping-slash24 | 380 | 0.2 (-1.4 to 1.9) | -0.90 (-7.38 to 5.47) | 0.41 |
| E4 | Pakistan | gtr | 380 | -1.4 (-7.1 to 4.5) | 3.26 (-19.75 to 25.05) | 0.68 |

**What this says (RQ1):**
* **E1 (May 2023) is the largest and clearest shutdown.**
  * Nationally, responsive address blocks were **9.4% below** the counterfactual for the whole 76 h (94% HDI −9.8 to −8.9). That is **7.1 lost connectivity-hours** (6.8 to 7.4).
  * Google traffic (the closest signal to human use) was **25.8% below** expected (−35.6 to −16.0), which is **19.7 lost connectivity-hours** (12.1 to 27.0). This matches Cloudflare's report of national traffic down "nearly 30%".
  * By region (ping-slash24): Islamabad −12.8%, Punjab −9.1%, KP −7.5%, Sindh −7.3% and Balochistan −2.4%. All 94% HDIs are below zero.
* **E2 (election day, 13 h):**
  * National ping-slash24 was −4.6% (−5.9 to −3.2) and Google traffic −33.8% (−48.3 to −15.4). That is 0.59 and 4.07 lost connectivity-hours respectively.
  * Punjab (−4.7%) and Sindh (−6.6%) show clear drops. KP (−2.3%, HDI −6.7 to 2.3), Islamabad (−2.3%, −4.8 to 0.3) and Balochistan (+2.1%, −5.9 to 9.8) are not clearly different from zero.
  * Caveat: 8 Feb 2024 was also a public holiday, so part of the lower Google traffic may be a holiday effect that the model cannot separate.
* **E3 (Nov 2024 protest):**
  * There are small but credible drops nationally (−1.9%) and in Punjab (−2.5%) and KP (−3.8%).
  * Islamabad shows **no measurable change** (+0.8%, −6.3 to 8.0). Its ping-slash24 series has level shifts just before and at the start of the window, which makes the counterfactual band very wide.
  * National Google traffic was *higher* than expected (+11.4%, 0.7 to 22.0). That fits a regional mobile shutdown that pushes users to fixed lines and Wi-Fi, but it is not evidence of lost national traffic.
* **E4 (Aug 2025 Balochistan, 380 h): no measurable effect, even after checking every other IODA signal.**
  * Balochistan ping-slash24 +0.9% (−0.1 to 2.0); Pakistan ping-slash24 +0.2% (−1.4 to 1.9); Pakistan Google traffic −1.4% (−7.1 to 4.5).
  * These IODA signals mainly see fixed-line infrastructure, plus national Google totals where Balochistan is a small share. A mobile-data-only suspension in one province is close to invisible to them.
  * **Extra check (notebook 02, `results/e4_alternative_signals.csv`, fig19):** we asked the IODA API for every other datasource for the Balochistan region and fitted the same ITS counterfactual to each usable one. IODA has no regional Google traffic (`gtr`) for Balochistan, the Mozilla series is almost empty and `bgp` is flat at 420 visible /24s, so those cannot be modelled. The rest show no drop:

    | Signal | Change % (94% HDI) | P(drop) | Reading |
    |---|---|---|---|
    | ping-slash24 | +0.9 (−0.1 to 2.0) | 0.05 | no change |
    | merit-nt (Merit network telescope) | +37.8 (−6.9 to 81.8) | 0.05 | up, interval includes 0 |
    | ping-slash24-loss | −55.5 (−87.9 to −17.8) | 0.98 | loss went *down*, the opposite of a shutdown; caused by a measurement level shift on about 2 Aug 2025 inside the training window |
    | ping-slash24-latency | −0.5 (−2.8 to 1.5) | 0.67 | no change |

  * So E4 stays a documented **measurement limitation**: this is a measurement limit and **not** evidence that the shutdown was harmless.

### 4.2 RQ3: recovery time after the reported end (`results/its_impact_recovery.csv`, fig08)

Recovery means the hours until the observed signal is back above the lower edge of the 94% normal band for 6 hours in a row. The interval is the central 94% interval of the posterior.

| Event | Entity | Signal | Median recovery (h) | 94% interval (h) | P(≤ 24 h) | P(recovered within 5 days) |
|---|---|---|---|---|---|---|
| E1 | Pakistan | ping-slash24 | 78 | 14 to 99 | 0.41 | 1.00 |
| E1 | Punjab | ping-slash24 | 13 | 7 to 15 | 0.99 | 1.00 |
| E1 | Sindh | ping-slash24 | 11 | 4 to 75 | 0.84 | 1.00 |
| E1 | Balochistan | ping-slash24 | 2 | 2 to 2 | 1.00 | 1.00 |
| E1 | KP | ping-slash24 | 3 | 2 to 55 | 0.71 | 1.00 |
| E1 | Islamabad | ping-slash24 | ∞ | 98 to ∞ | 0.00 | 0.47 |
| E1 | Pakistan | gtr | 0 | 0 to 1 | 1.00 | 1.00 |
| E2 | Pakistan | ping-slash24 | 13 | 10 to 15 | 1.00 | 1.00 |
| E2 | Punjab | ping-slash24 | 10 | 10 to 22 | 1.00 | 1.00 |
| E2 | Sindh | ping-slash24 | 15 | 13 to 15 | 1.00 | 1.00 |
| E2 | Balochistan | ping-slash24 | 0 | 0 to 0 | 1.00 | 1.00 |
| E2 | KP | ping-slash24 | 4 | 0 to 24 | 0.98 | 1.00 |
| E2 | Islamabad | ping-slash24 | 13 | 2 to 18 | 1.00 | 1.00 |
| E2 | Pakistan | gtr | 0 | 0 to 6 | 1.00 | 1.00 |
| E3 | Pakistan | ping-slash24 | 85 | 48 to ∞ | 0.00 | 0.85 |
| E3 | Islamabad | ping-slash24 | 1 | 0 to 1 | 1.00 | 1.00 |
| E3 | Punjab | ping-slash24 | 38 | 11 to ∞ | 0.22 | 0.96 |
| E3 | KP | ping-slash24 | ∞ | 82 to ∞ | 0.00 | 0.34 |
| E3 | Pakistan | gtr | 0 | 0 to 0 | 1.00 | 1.00 |
| E4 | Balochistan | ping-slash24 | 0 | 0 to 9 | 1.00 | 1.00 |
| E4 | Pakistan | ping-slash24 | 0 | 0 to 84 | 0.90 | 0.98 |
| E4 | Pakistan | gtr | 0 | 0 to 13 | 1.00 | 1.00 |

Where the upper end is ∞, some posterior draws do not recover within the 5-day horizon.

**What this says (RQ3):**
* **Google traffic bounces back almost immediately** (median 0 h for E1 and E2). Once mobile data returns, people go back online.
* **The address-space signal recovers more slowly, and recovery differs by place.**
  * After E2 (13 h), national ping-slash24 needed about **13 h** (10 to 15), with Punjab 10 h and Sindh 15 h.
  * After E1 (3 days), Punjab recovered in **13 h** (7 to 15) and Sindh in 11 h (4 to 75). The **national series took a median 78 h** (14 to 99), with P(≤ 24 h) = 0.41. The signal came back to a level a little below normal and stayed there for about 3 more days (fig04).
  * **Islamabad after E1 did not fully recover within 5 days in 53% of draws** (P(recovered within 5 days) = 0.47). Its level after the shutdown stays below the pre-shutdown band (fig04).
  * After E3, KP was not back within 5 days in 66% of draws, and national ping-slash24 had a median of 85 h.
* Recovery is not instant even when the order is lifted. For fixed-infrastructure signals it can take one to several days. This can come from staged restoration (as the Interior Ministry reported on 8 Feb 2024) or from real changes in the probed population. For E4 there was no measurable drop, so its "recovery" numbers mean nothing.

### 4.3 RQ2: do provinces differ? Hierarchical model (`results/hier_*.csv`, fig12, fig13)

Partially pooled **province effects** (expected % change in ping-slash24 for an average event; `results/hier_province_effects.csv`):

| Province | Events | Mean % | 94% HDI | P(drop larger than average province) |
|---|---|---|---|---|
| Punjab | 3 | -4.5 | -10.1 to 0.9 | 0.62 |
| Sindh | 2 | -4.8 | -10.4 to 1.2 | 0.66 |
| Balochistan | 3 | -1.5 | -7.3 to 4.9 | 0.15 |
| KP | 3 | -4.1 | -9.7 to 1.4 | 0.54 |
| Islamabad | 3 | -4.9 | -10.3 to 0.8 | 0.68 |

Partially pooled **event effects** (average province; `results/hier_event_effects.csv`):

| Event | Mean % | 94% HDI |
|---|---|---|
| E1 | -7.1 | -11.0 to -3.0 |
| E2 | -3.5 | -7.5 to 0.6 |
| E3 | -2.7 | -7.4 to 2.2 |
| E4 | -2.8 | -8.8 to 3.4 |

Hyper-parameters (posterior means): overall mean effect -4.0%, between-province SD σ_p = 0.028, between-event SD σ_e = 0.043, residual SD τ = 0.032 (log-ratio units).

PSIS-LOO (`results/hier_loo_compare.csv`): with province effects elpd_loo = 39.09; event effects only elpd_loo = 40.87; difference 1.78 (dse 0.74), so the model without province effects is nominally ahead (about 2.4 dse) and the data give no support for province effects beyond the event effects. Pareto-k warning = True (only 14 data points).

Pairwise P(row province has a bigger drop than column province), from `results/hier_pairwise_prob_bigger_drop.csv`: P(Islamabad > Balochistan) = 0.87, P(Punjab > Balochistan) = 0.86, P(Sindh > Balochistan) = 0.87, P(KP > Balochistan) = 0.83, P(Islamabad > Punjab) = 0.57, P(KP > Punjab) = 0.42.

**What this says (RQ2):**
* **Bigger:** in this signal, **Balochistan shows the smallest drop, not the largest** (−1.5%, HDI −7.3 to 4.9). Its drop is smaller than every other province's with probability 0.83 to 0.87. Islamabad (−4.9%), Sindh (−4.8%), Punjab (−4.5%) and KP (−4.1%) are very similar.
* The between-province SD (σ_p ≈ 0.028) is smaller than the between-event SD (σ_e ≈ 0.043), and PSIS-LOO does not favour adding province effects (Δelpd (expected log pointwise predictive density) 1.78 in favour of the model without them, dse 0.74). **Which shutdown it was matters more than which province.** E1 was clearly the largest (−7.1%, HDI −11.0 to −3.0).
* We do *not* read Balochistan's small effect as "Balochistan was hurt less". In Balochistan a much smaller share of connectivity runs through the fixed address space that active probing sees, so a mobile shutdown barely moves this signal there. This also explains why E4 (a Balochistan-only shutdown) is invisible.
* **Longer:** recovery times by province are in §4.2 and `results/recovery_by_province.csv`. After E1, Islamabad stayed below normal the longest (not recovered within 5 days in 53% of draws), Punjab took 13 h and Balochistan 2 h. After E3, KP was not back within 5 days in 66% of draws.
* **Shrinkage:** estimates backed by strong data hardly move (E1 Punjab: −9.16% before pooling, −9.13% after). Uncertain single estimates move toward the event mean: E2 Balochistan goes from +2.0% to +0.2% (HDI −5.4 to 5.9), and E3 Islamabad from +0.8% to −1.8% (`results/hier_shrinkage.csv`).

### 4.4 Part B: BNN with ADVI vs seasonal ITS (`results/bnn_*.csv`, fig16 to fig18)

**Hold-out forecasts of 3 normal days** (14 series = E1 and E2 ping-slash24 for 6 entities + E1 and E2 Google traffic; `results/bnn_vs_its_holdout_mean.csv`):

| Model | Mean 94% coverage | Mean MAPE (mean absolute percentage error) % | Mean log predictive density | Mean 94% width (std. units) |
|---|---|---|---|---|
| BNN | 0.966 | 2.96 | -1.317 | 3.76 |
| ITS | 0.888 | 3.61 | -1.503 | 3.12 |

* The BNN has the higher hold-out log predictive density in 11 of 14 series.
* PSIS-LOO on the training data prefers the **ITS in 12 of 14** series (all 12 ping-slash24 series), and the BNN in the 2 Google-traffic series. The elpd difference is larger than 2 × dse in 14 of 14 comparisons (`results/bnn_vs_its_loo.csv`).
* Max Pareto-k: BNN 0.99; ITS up to 1.28. k > 0.7 in 6 of 14 ITS fits (5 of the E1 ping-slash24 series plus E2 Pakistan), so LOO (leave-one-out cross-validation) is less reliable for those fits. The LOO gaps (8 to 56 elpd) are large compared with that.
* Example (fig16): E1 · Pakistan · ping-slash24 hold-out coverage is ITS 0.60 vs BNN 1.00. The BNN is close to a flat line with a wide band, while the ITS follows the daily cycle but is overconfident there.

**Impact estimates with the BNN counterfactual** (`results/bnn_vs_its_impact.csv`, fig18): same sign as the ITS in 20 of 22 series, 94% HDIs overlap in 22 of 22, and correlation of the posterior means is 0.947.
  * E1 · Pakistan · ping-slash24: ITS -9.4% (-9.8 to -8.9), BNN -9.3% (-10.1 to -8.4)
  * E1 · Pakistan · gtr: ITS -25.8% (-35.6 to -16.0), BNN -29.1% (-42.4 to -17.5)
  * E2 · Pakistan · gtr: ITS -33.8% (-48.3 to -15.4), BNN -43.8% (-50.4 to -37.1)
  * E3 · Pakistan · gtr: ITS 11.4% (0.7 to 22.0), BNN 0.0% (-11.0 to 11.8)

### 4.5 Bayes factor: is the AR(1) term needed? (`results/bayes_factor_ar.json`)

SMC log marginal likelihoods for E1 · Pakistan · ping-slash24 (mean ± SD over 4 SMC chains): AR(1) model -151.90 ± 0.36; independent-errors model -202.56 ± 0.22. **log BF (Bayes factor) = 50.7** in favour of AR(1), which is overwhelming evidence. So the autocorrelated error model used everywhere is justified.

**What this says (Part B):**
* The BNN with ADVI is **better calibrated on hold-out days on average** (coverage 0.966 vs 0.888, closer to the nominal 0.94) and has a slightly higher hold-out log predictive density.
* For the ping-slash24 series this mostly comes from **wider, flatter forecasts**. The ITS fits the training data much better (PSIS-LOO prefers it in all 12 ping-slash24 series) but is sometimes overconfident when the next days drift away from the last two weeks.
* For Google traffic, which has a sharp, non-sinusoidal daily shape, the BNN is better on both LOO and hold-out. Three Fourier harmonics are not flexible enough there.
* For the actual shutdown impacts the choice barely matters (correlation 0.947, all 22 HDIs overlap). The one change of conclusion is E3 national Google traffic, which goes from +11.4% (ITS) to +0.0% (BNN). So the "traffic went up during E3" finding is not robust.
* Our conclusion: keep the ITS as the main model because it is interpretable, fits better in-sample and gives the same impacts, and use the BNN as a robustness check. A practical improvement would be more Fourier harmonics for `gtr`.

### 4.6 RQ4: unsupervised detection with the two-state HMM (`results/hmm_detection_summary.csv`, `results/hmm_detected_episodes.csv`, fig14, fig15)

The HMM was fitted to 20 series: ping-slash24 for every entity in each event's scope, plus national Google traffic for E1 and E2. It is never told the shutdown dates.
* "Recall" is the share of reported shutdown hours with P(disrupted) > 0.5.
* "Onset delay" is the hours from the reported start to the first flagged hour.
* "False-alarm hours/week" counts flagged hours outside the reported window (from 6 h before the start to 48 h after the end).
* "Other episodes" are flagged runs of 3 h or more outside that window. We also check whether each one overlaps an IODA automatic outage alert for the same entity.

**Convergence:** all 20 fits converged (max R-hat 1.00, minimum bulk ESS (effective sample size) 2188, 0 divergences).

History (honest): the first run with plain HalfNormal scales had max R-hat 2.07 and 6 non-converged series. The second version (LogNormal/Gamma(8,2) priors, Normal disrupted emission, chains started near the large-drop region) converged in 16 of 20 fits; the failing four (E1 Islamabad, E2 Sindh, E3 Islamabad, E2 Pakistan gtr) had R-hat 1.53 to 1.74 because chains used the "disrupted" state either for a small level shift (δ ≈ 1 to 1.3) or for rare large drops (δ ≈ 4.4). The final model removes this root cause (multimodality from level shifts and from drops of different depth) rather than tuning seeds:
1. ordering plus minimum separation, δ = 3 + Gamma(2, 0.5);
2. Student-t(4) emission in the disrupted state too;
3. tune 2000, `target_accept` 0.95, data-driven start for μ₀, and 3000 draws (E2 Sindh mixes slowest: with 1000 draws its R-hat was 1.01 to 1.02).

The same model is used for all 20 series. Two independent full test runs (different seeds) converged in 19 of 20 fits each, with the only borderline fit being E2 Sindh at 1000 draws, which is why 3000 draws are used in the final run.

| Event | Entity | Signal | Reported h | Recall | Onset delay (h) | False-alarm h/week | Other episodes (with IODA alert) | δ (mean) | R-hat max | Converged |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Pakistan | ping-slash24 | 76 | 0.97 | 2 | 0.0 | 0 (0) | 7.05 | 1.00 | yes |
| E1 | Punjab | ping-slash24 | 76 | 0.97 | 2 | 0.0 | 0 (0) | 4.29 | 1.00 | yes |
| E1 | Sindh | ping-slash24 | 76 | 0.99 | 1 | 0.0 | 0 (0) | 5.31 | 1.00 | yes |
| E1 | Balochistan | ping-slash24 | 76 | 0.00 | n/a | 14.4 | 5 (0) | 3.14 | 1.00 | yes |
| E1 | KP | ping-slash24 | 76 | 0.75 | 19 | 0.0 | 0 (0) | 3.12 | 1.00 | yes |
| E1 | Islamabad | ping-slash24 | 76 | 0.75 | 19 | 0.0 | 0 (0) | 12.58 | 1.00 | yes |
| E2 | Pakistan | ping-slash24 | 13 | 0.92 | 1 | 28.6 | 6 (1) | 3.04 | 1.00 | yes |
| E2 | Punjab | ping-slash24 | 13 | 0.92 | 1 | 24.3 | 4 (0) | 3.09 | 1.00 | yes |
| E2 | Sindh | ping-slash24 | 13 | 0.92 | 1 | 2.4 | 1 (1) | 5.09 | 1.00 | yes |
| E2 | Balochistan | ping-slash24 | 13 | 0.00 | n/a | 13.6 | 5 (0) | 3.07 | 1.00 | yes |
| E2 | KP | ping-slash24 | 13 | 0.00 | n/a | 5.9 | 3 (0) | 3.14 | 1.00 | yes |
| E2 | Islamabad | ping-slash24 | 13 | 0.23 | 10 | 28.8 | 5 (1) | 3.03 | 1.00 | yes |
| E3 | Pakistan | ping-slash24 | 103 | 0.35 | 20 | 10.9 | 2 (1) | 3.09 | 1.00 | yes |
| E3 | Islamabad | ping-slash24 | 103 | 0.00 | n/a | 0.0 | 0 (0) | 6.98 | 1.00 | yes |
| E3 | Punjab | ping-slash24 | 103 | 0.35 | 20 | 1.7 | 1 (1) | 3.15 | 1.00 | yes |
| E3 | KP | ping-slash24 | 103 | 0.46 | 20 | 6.3 | 2 (0) | 3.05 | 1.00 | yes |
| E4 | Balochistan | ping-slash24 | 380 | 0.12 | 332 | 18.8 | 9 (0) | 3.06 | 1.00 | yes |
| E4 | Pakistan | ping-slash24 | 380 | 0.14 | 207 | 43.0 | 8 (0) | 3.02 | 1.00 | yes |
| E1 | Pakistan | gtr | 76 | 0.97 | 2 | 5.5 | 2 (1) | 3.04 | 1.00 | yes |
| E2 | Pakistan | gtr | 13 | 1.00 | 0 | 17.6 | 8 (1) | 3.15 | 1.00 | yes |

**Summary over all 20 fits (all converged):**
* The reported shutdown was flagged (overlap with the window ± buffer) in **16 of 20** series. Not detected: E1 Balochistan, E2 Balochistan, E2 KP, E3 Islamabad.
* Mean recall was **0.54**, and the median false-alarm rate was **6.1 flagged hours per week** outside the shutdowns.
* 61 episodes were flagged outside the reported windows, and 7 of them overlap an IODA outage alert.
* **Trade-off versus the earlier version** (16 of 20 converged; over its converged fits: 15 of 16 detected, mean recall 0.66, median false alarms 33.4 h/week, 119 other episodes and 23 alerts over all 20 fits): the stricter model (δ ≥ 3 robust SDs) cuts false alarms about five-fold and converges everywhere, but lowers recall for shallow drops (E1 Balochistan 0.66 → 0, E2 KP 0.69 → 0, E3 Punjab 0.95 → 0.35, E3 KP 0.58 → 0.46, E3 Pakistan 0.52 → 0.35). Large drops are found just as well (E1 Pakistan/Punjab/Sindh 0.97/0.97/0.99). The two summaries are not directly comparable because the earlier one excluded four fits.

**What this says (RQ4):**
* **Large shutdowns are found well, with no labels.**
  * E1 in Pakistan, Punjab and Sindh ping-slash24: recall 0.97, 0.97 and 0.99, detected within 1 to 2 h of the reported start, with **zero** false-alarm hours in the whole 5-week window.
  * KP and Islamabad were also found (recall 0.75, onset 19 h each; Islamabad now converges). E1 Google traffic had recall 0.97 (onset 2 h). E1 Balochistan (ping fell only 2.4%) is not detected.
* **Short or shallow shutdowns are found only partly.**
  * E2 (13 h) was flagged nationally, in Punjab and in Sindh (recall 0.92, onset 1 h; Sindh now converges with only 2.4 false-alarm h/week), and in national Google traffic (recall 1.00, onset 0 h). Islamabad is only partly found (0.23); Balochistan and KP are not found.
  * E3: recall 0.35 (national, Punjab) and 0.46 (KP), onset 20 h; Islamabad not detected. These are shallow dips (−1.9% to −3.8% in the ITS).
* **The Balochistan shutdown (E4) is effectively not detected.** Recall is 0.12, and the first flag comes 332 h after the start, so it is essentially chance. This matches §4.1.
* **Unannounced disruptions:** 7 flagged episodes outside the reported shutdowns coincide with IODA's own outage alerts (one each in E2 national, E2 Sindh, E2 Islamabad, E3 national, E3 Punjab, E1 Google traffic and E2 Google traffic), so they may be real unreported disruptions. The other 54 episodes have no IODA alert and are more likely level shifts or noise.
* **Answer:** yes for large, nationwide shutdowns, with near-perfect timing and very few false alarms. It is blind to shallow, short, regional or mobile-only shutdowns in this signal. Flagged episodes should be treated as candidates to check, not as confirmed shutdowns.

### 4.7 Why Google traffic drops much more than ping-slash24, and why E4 is invisible

* The two signals measure different things.
  * `ping-slash24` counts IPv4 /24 blocks that answer probes. Most of these are fixed-line routers, servers and business links.
  * Mobile users mostly sit behind carrier-grade NAT (Network Address Translation) and share a small number of address blocks, so turning off mobile data removes only a small part of the probed address space.
  * Google traffic counts actual user requests, and in Pakistan most users are on mobile.
* So the same shutdown shows up as −9.4% in ping-slash24 but −25.8% in Google traffic for E1, and −4.6% vs −33.8% for E2.
* This is what our Phase 2 proposal expected: mobile-only shutdowns are only weakly visible in active-probing and routing data. The ping-slash24 numbers are a **lower bound** on the human impact. Google traffic is closer to "people who could not get online", but it exists only at national level.
* E4 (Balochistan only, mobile only) has no national Google signal that could isolate it, and province-level probing hardly sees mobile data. This explains the ~0% result, and the extra check in §4.1 (network telescope, probe loss and latency, BGP (Border Gateway Protocol)) found no usable signal either: the measurement is blind there, and the shutdown was not harmless.

## 5. Diagnostics summary

| Model | Fits | Max R-hat | Min bulk ESS | Min tail ESS | Divergences | Other checks |
|---|---|---|---|---|---|---|
| ITS (NUTS) | 22 (+4 E4-check fits, also R-hat 1.00, 0 divergences) | 1.00 | 875 | 1437 | 0 | one-step 94% predictive coverage on training hours 0.940 to 0.973 (mean 0.955), `results/its_ppc_coverage.csv`; prior predictive fig11; PPC (posterior predictive check) fig09; trace fig10 |
| Hierarchical (NUTS) | 2 | 1.00 | 2162 | 1755 | 2 (1 per fit, out of 8000 draws) | trace fig12 |
| BNN (ADVI) | 14 hold-out + 22 impact fits | n/a (VI (variational inference)) | n/a | n/a | n/a | the negative ELBO (evidence lower bound) flattens well before 40,000 iterations (fig16 right); approximate PSIS-LOO Pareto-k ≤ 0.99 |
| HMM (NUTS, NumPyro (a probabilistic programming library on JAX)) | 20 | 1.00 (all 20 fits) | 2188 | | 0 | all fits converged with the final model (§4.6); trace fig15 |
| SMC (Bayes factor) | 2 | | | | | 4 chains each; the SD of the log marginal likelihood across chains is ≤ 0.36 |

## 6. Assumptions and limitations

1. **The counterfactual assumes the 14 days before a shutdown describe "normal".**
   * Anything else that changes behaviour at the same time is absorbed into the "impact". Examples: the election-day public holiday on 8 Feb 2024, and protests and curfews during E1 and E3.
   * The ITS also extrapolates a linear trend, which is risky for the 16-day E4 window.
2. **Measurement, not welfare.** (E4 stays unmeasurable even after fitting the ITS to the network telescope, probe loss, probe latency and BGP; IODA has no regional `gtr` for Balochistan.)
   * The signals are proxies. ping-slash24 sees mostly fixed infrastructure, which makes it a lower bound for mobile shutdowns, and Google traffic is national only.
   * merit-nt and bgp (Border Gateway Protocol routing) were not useful for these events. We have no mobile-operator or per-city data.
3. **Event timing:** start and end hours come from reports and are approximate for E3 (start date only) and E4 (restoration hour on 21 Aug). Restoration was often gradual.
4. **Level shifts in ping-slash24:** some series change level without any reported event (e.g. Islamabad in Nov 2024). This widens the ITS bands (E3 Islamabad). The final HMM avoids mistaking them for shutdowns by requiring a drop of at least 3 robust SDs.
5. **Hierarchical model:**
   * It has only 14 province × event rows, and E4 contributes a single row.
   * It is a two-stage model: the first-stage posterior is summarised by its mean and SD, which ignores the shape of that posterior.
6. **Recovery definition:** 6 consecutive hours inside the 94% band is our own choice. Different run lengths would change the numbers a little.
7. **BNN:** mean-field ADVI underestimates posterior correlations, and PSIS-LOO on VI draws is approximate.
8. **HMM:**
   * It has two states only, with no separate "level shift" state.
   * The baseline is a heuristic (median of lagged same-hour values) and becomes biased right after long shutdowns.
   * All 20 fits converge, but only because a disruption is defined as a drop of at least 3 robust SDs (δ sits near that floor in 14 of 20 series). This makes the HMM blind to shallow drops (E1 Balochistan, E2 Balochistan and KP, E3 Islamabad are not detected).
9. **Future work:**
   * Use operator-level data (Cloudflare Radar per-ASN) and more Fourier terms or a GP for the Google-traffic daily shape.
   * Fit a joint state-space model with a shutdown regime and a level-shift regime.
   * Use a fully joint hierarchical model on the raw series, and add more events (Access Now lists 21 shutdowns in Pakistan in 2024).

## 7. Figures (`figures/`)

| File | Caption |
|---|---|
| fig01_signals_overview.png | Raw hourly IODA signals (gtr, ping-slash24, merit-nt, bgp) around each shutdown; red = reported window (PKT). |
| fig02_ping_by_province.png | ping-slash24 by province for all four events; panels outside an event's scope are labelled. |
| fig03_counterfactual_national_E1_E2.png | National observed signal vs Bayesian counterfactual (median + 94% band) for E1 and E2, ping-slash24 and Google traffic. |
| fig04_counterfactual_provinces_E1.png | E1 (May 2023) counterfactuals for Pakistan and the 5 provinces/territories. |
| fig05_counterfactual_provinces_E2.png | E2 (election day 2024) counterfactuals for Pakistan and the 5 provinces/territories. |
| fig06_counterfactual_E3_E4.png | Counterfactuals for E3 (Nov 2024 protest) and E4 (Aug 2025 Balochistan). |
| fig07_impact_forest.png | Forest plot of % impact (mean, 94% HDI) for all 22 event × region × signal series. |
| fig08_recovery_posteriors.png | Posterior distributions of recovery time after the reported end (E1, E2). |
| fig09_its_ppc.png | Posterior predictive check and fitted seasonal mean on the training window (E1 · Pakistan · ping-slash24). |
| fig10_its_trace.png | Trace plots of the ITS parameters (E1 · Pakistan · ping-slash24). |
| fig11_its_prior_predictive.png | Prior predictive draws of the standardised log signal. |
| fig12_hier_trace.png | Trace plots of the hierarchical hyper-parameters. |
| fig13_hier_province_event_effects.png | Partially pooled province effects (average event) and event effects (average province). |
| fig14_hmm_state_probabilities.png | HMM input signal and posterior P(disrupted) per hour, with the reported shutdown windows. The low smooth shading where the black line is missing (the first week, before the lagged baseline exists, and data gaps) is only the Markov chain's prior drift with no data. It is not a detection, and those hours are excluded from every metric. |
| fig15_hmm_trace.png | Trace plots of the HMM parameters (E1 · Pakistan · ping-slash24). |
| fig16_bnn_vs_its_holdout.png | 3-day hold-out forecasts of normal connectivity by ITS and BNN, and the ADVI training curve. |
| fig17_bnn_vs_its_scores.png | Hold-out coverage and log predictive density, ITS vs BNN, for 14 series. |
| fig18_bnn_vs_its_impact.png | Shutdown impact estimated with the ITS vs the BNN counterfactual (22 series). |
| fig19_E4_alternative_signals.png | E4 (Aug 2025 Balochistan): ITS counterfactual for ping-slash24, network telescope (merit-nt), probe loss and probe latency. |

## 8. Results files (`results/`)

`data_inventory.csv`, `its_impact_recovery.csv`, `its_ppc_coverage.csv`, `its_summary.json`, `e4_alternative_signals.csv`, `hier_province_effects.csv`, `hier_event_effects.csv`,
`hier_pairwise_prob_bigger_drop.csv`, `hier_shrinkage.csv`, `hier_loo_compare.csv`, `hier_summary.json`, `recovery_by_province.csv`,
`hmm_detection_summary.csv`, `hmm_detected_episodes.csv`, `hmm_summary.json`, `bnn_vs_its_holdout.csv`, `bnn_vs_its_holdout_mean.csv`,
`bnn_vs_its_loo.csv`, `bnn_vs_its_impact.csv`, `bnn_summary.json`, `bayes_factor_ar.json`.

## 9. Runtime (8-core CPU, this machine)

Notebook 01 under 1 min; 02 about 2.4 min (142 s, including the 4 extra E4-check fits); 03 about 2.5 min; 04 about 17.5 min (1053 s; HMM, 20 series, 3000 draws each, mostly 40 to 60 s per fit and up to about 3 min for the long E4 series); 05 about 15 min (915 s).

## 10. References and sources

* IODA, Internet Outage Detection and Analysis, Georgia Tech: https://ioda.inetintel.cc.gatech.edu/ ; API: https://api.ioda.inetintel.cc.gatech.edu/v2/
* Internet Society Pulse, Pakistan 9 May 2023: https://pulse.internetsociety.org/en/shutdowns/internet-suspended-in-azad-kashmir-federal-capital-territory-punjab-sindh-pakistan-9-may-2023/
* Cloudflare, Q2 2023 Internet disruption summary: https://blog.cloudflare.com/q2-2023-internet-disruption-summary/ ; Cloudflare's view of Internet disruptions in Pakistan: https://blog.cloudflare.com/cloudflares-view-of-internet-disruptions-in-pakistan/
* Internet Society Pulse, Pakistan 8 Feb 2024: https://pulse.internetsociety.org/en/shutdowns/internet-suspended-in-pakistan-8-february-2024/ ; Pulse blog: https://pulse.internetsociety.org/en/blog/2024/02/pakistan-elections-2024-reports-of-internet-and-mobile-services-disrupted/
* Dawn, 23 Nov 2024: https://www.dawn.com/news/1874297 ; Dawn, 27 Nov 2024: https://www.dawn.com/news/1875102 ; Amnesty International, 27 Nov 2024: https://www.amnesty.org/en/latest/news/2024/11/urgent-and-transparent-investigation-needed-into-deadly-crackdown-on-opposition-protesters/
* Internet Society Pulse, Balochistan 5 Aug 2025: https://pulse.internetsociety.org/en/shutdowns/internet-suspended-in-balochistan-pakistan-5-august-2025/ ; Dawn, 21 Aug 2025: https://www.dawn.com/news/1932301/
* Access Now, #KeepItOn reports (21 shutdowns in Pakistan in 2024): https://www.accessnow.org/keepiton/
* PyMC Example Gallery: https://www.pymc.io/projects/examples/en/latest/gallery.html. We used ideas from the HMM marginalise/recover DiscreteMarkovChain example, Variational Inference: Bayesian Neural Networks (https://www.pymc.io/projects/examples/en/latest/variational_inference/bayesian_neural_network_advi.html), Bayes Factors and Marginal Likelihood, and Inferring parameters of SDEs using a Euler–Maruyama scheme.
* Abril-Pla, O. et al. (2023). PyMC: a modern and comprehensive probabilistic programming framework in Python. *PeerJ Computer Science* 9:e1516.
* Kumar, R. et al. (2019). ArviZ: a unified library for exploratory analysis of Bayesian models in Python. *JOSS* 4(33):1143.
* Vehtari, A., Gelman, A., Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. *Statistics and Computing* 27:1413–1432.
* Vehtari, A. et al. (2021). Rank-normalization, folding, and localization: an improved R-hat. *Bayesian Analysis* 16(2):667–718.
* Brodersen, K. H. et al. (2015). Inferring causal impact using Bayesian structural time-series models. *Annals of Applied Statistics* 9(1):247–274.
* Kucukelbir, A. et al. (2017). Automatic Differentiation Variational Inference. *JMLR* 18(14):1–45.
* Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proc. IEEE* 77(2):257–286.

## Abbreviations (full forms)

| Short form | Full form |
|---|---|
| ADVI | Automatic Differentiation Variational Inference |
| AI | artificial intelligence |
| API | application programming interface |
| AR(1) | first-order autoregressive (process) |
| ASN | autonomous system number |
| BF | Bayes factor |
| BGP / `bgp` | Border Gateway Protocol (internet routing); IODA datasource counting routed prefixes |
| BNN | Bayesian neural network |
| E1–E4 | Event 1 to Event 4: May 2023 nationwide shutdown; 8 Feb 2024 election day; Nov 2024 protest; Aug 2025 Balochistan |
| ELBO | evidence lower bound |
| ELPD / elpd | expected log pointwise predictive density |
| ESS | effective sample size |
| FAST-NUCES | Foundation for Advancement of Science and Technology, National University of Computer and Emerging Sciences |
| `gtr` | Google Transparency Report (traffic), IODA datasource |
| HDI | highest-density interval |
| HMM | hidden Markov model |
| ICMP | Internet Control Message Protocol (ping probes) |
| IODA | Internet Outage Detection and Analysis |
| IP / IPv4 | Internet Protocol / Internet Protocol version 4 |
| /24 prefix | block of 256 consecutive IPv4 addresses |
| ISOC | Internet Society |
| ISP | internet service provider |
| ITS | interrupted time series |
| JAX | numerical library with automatic differentiation (a name, not an acronym) |
| JSON | JavaScript Object Notation |
| KL | Kullback–Leibler (divergence) |
| KP | Khyber Pakhtunkhwa |
| LGCP | log-Gaussian Cox process |
| LOO | leave-one-out cross-validation |
| MAD | median absolute deviation |
| MAPE | mean absolute percentage error |
| MCMC | Markov chain Monte Carlo |
| `merit-nt` | Merit network telescope, IODA datasource of unsolicited background traffic |
| NAT | Network Address Translation |
| NUTS | No-U-Turn Sampler |
| PKT | Pakistan Time (UTC+5) |
| PPC | posterior predictive check |
| `ping-slash24` | IODA datasource: number of /24 blocks that answer ping probes |
| PSIS-LOO | Pareto-smoothed importance sampling leave-one-out cross-validation |
| PTI | Pakistan Tehreek-e-Insaf |
| PyMC | Python library for Bayesian modelling |
| R-hat | potential scale reduction factor (convergence statistic) |
| RQ1–RQ4 | research questions 1 to 4 |
| SD | standard deviation |
| SDE | stochastic differential equation |
| SMC | Sequential Monte Carlo |
| UTC | Coordinated Universal Time |
| VI | variational inference |
