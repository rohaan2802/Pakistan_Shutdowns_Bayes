<div align="center">

#   Pakistan Internet Shutdowns — Bayesian Analysis

**A reproducible PyMC case study that estimates the scale, uncertainty, recovery, and detectability of reported internet shutdowns in Pakistan from public connectivity signals.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/Modeling-PyMC-0B7285?style=for-the-badge)](https://www.pymc.io/)
[![Data](https://img.shields.io/badge/Data-IODA-0F766E?style=for-the-badge)](https://ioda.inetintel.cc.gatech.edu/)
[![Evidence](https://img.shields.io/badge/Evidence-24%20Panels-B7791F?style=for-the-badge)](docs/index.html#figures)
[![Bayesian](https://img.shields.io/badge/Inference-Bayesian-2563EB?style=for-the-badge)](src/models.py)
[![HMM](https://img.shields.io/badge/Detection-HMM-7C3AED?style=for-the-badge)](src/hmm_model.py)
[![Reproducible](https://img.shields.io/badge/Workflow-Reproducible-047857?style=for-the-badge)](src/project_summary.py)
[![Report](https://img.shields.io/badge/Report-PDF-B45309?style=for-the-badge)](report/Final_Report_Internet_Shutdowns_Bayesian.pdf)

</div>

---

## Live Links

| What | Link |
| :-- | :-- |
| Repository | [https://github.com/rohaan2802/Pakistan_Shutdowns_Bayes](https://github.com/rohaan2802/Pakistan_Shutdowns_Bayes) |
| GitHub Pages | [https://rohaan2802.github.io/Pakistan_Shutdowns_Bayes/](https://rohaan2802.github.io/Pakistan_Shutdowns_Bayes/) |
| Data source | [https://ioda.inetintel.cc.gatech.edu/](https://ioda.inetintel.cc.gatech.edu/) |

## Contents

1. [Overview](#overview)
2. [What the project answers](#what-the-project-answers)
3. [Data and study events](#data-and-study-events)
4. [Signal dictionary](#signal-dictionary)
5. [Modelling workflow](#modelling-workflow)
6. [Model responsibilities](#model-responsibilities)
7. [Reviewer route](#reviewer-route)
8. [Verified results](#verified-results)
9. [Headline results by event](#headline-results-by-event)
10. [Diagnostics and convergence](#diagnostics-and-convergence)
11. [Run and reproduce](#run-and-reproduce)
12. [Verification and evidence integrity](#verification-and-evidence-integrity)
13. [Notebook map and runtime](#notebook-map-and-runtime)
14. [Deliverables](#deliverables)
15. [Folder structure](#folder-structure)
16. [Evidence figures](#evidence-figures)
17. [Limitations](#limitations)
18. [Project team](#project-team)

## Overview

Reported shutdowns are often described as a binary event: service was on or off. This project instead asks how far observed connectivity fell below a plausible no-shutdown path, how long recovery took, whether estimates vary by province, and whether a disruption can be found without knowing the reported dates.

It uses public **IODA** connectivity signals for Pakistan and selected provinces. Raw API responses are retained, hourly series are prepared without filling missing observations, Bayesian models are fitted in PyMC, and each headline estimate is saved under `results/`. The report, slides, notebooks, data, result tables, source code, and 24 evidence panels are included locally.

## What the project answers

| Research question | Method | Saved evidence |
| :-- | :-- | :-- |
| RQ1 — How much connectivity was lost? | Bayesian seasonal interrupted time series (ITS) with AR(1) Student-t residuals | `results/its_impact_recovery.csv` |
| RQ2 — Do province estimates differ? | Hierarchical partial-pooling model across provinces and events | `results/hier_*.csv` |
| RQ3 — How long did recovery take? | Posterior recovery-time distribution after the reported end | `results/recovery_by_province.csv` |
| RQ4 — Can shutdowns be found without labels? | Two-state hidden Markov model (HMM) | `results/hmm_*.csv` |
| Robustness — Does a BNN change the conclusion? | Bayesian neural network with ADVI versus ITS | `results/bnn_*.csv` |

## Data and study events

IODA provides public signals including responding address blocks (`ping-slash24`), routed prefixes (`bgp`), unsolicited background traffic (`merit-nt`), and national Google traffic (`gtr`). They are complementary proxies—not direct counts of people disconnected.

| Event | Reported window (UTC) | Hours | Scope analysed | What happened |
| :-- | :-- | --: | :-- | :-- |
| E1 | 2023-05-09 13:00 → 2023-05-12 17:00 | 76 | Pakistan + all 5 | Nationwide mobile shutdown after Imran Khan’s arrest |
| E2 | 2024-02-08 02:00 → 15:00 | 13 | Pakistan + all 5 | Election-day mobile data and voice shutdown |
| E3 | 2024-11-22 19:00 → 2024-11-27 02:00 | 103 | Pakistan, Islamabad, Punjab, KP | Shutdown around the PTI protest in Islamabad / Rawalpindi |
| E4 | 2025-08-05 16:00 → 2025-08-21 12:00 | 380 | Balochistan, Pakistan | Province-wide Balochistan 3G/4G suspension |

Event times come from public reporting (ISOC Pulse, Cloudflare, Dawn, Amnesty), not from the connectivity data. The E3 start is set to 00:00 PKT on 23 November because reports give only a date, and the E4 restoration hour is approximate.

`data/raw/` stores unchanged IODA JSON — 86 files, of which 82 drive the main analysis and 4 are extra Balochistan signals used for the E4 check. `data/processed/` contains hourly study windows and the cited event times. Missing hours remain missing rather than being imputed.

### Download windows

| Event | Window downloaded | Hours |
| :-- | :-- | --: |
| E1 | 18 Apr → 26 May 2023 | 912 |
| E2 | 15 Jan → 20 Feb 2024 | 864 |
| E3 | 1 Nov → 6 Dec 2024 | 840 |
| E4 | 10 Jul → 15 Sep 2025 | 1608 |

## Signal dictionary

IODA reports several complementary measurements. Only two are modelled as headline signals; the rest were downloaded and inspected so the choice is documented rather than assumed.

| Signal | What it measures | Resolution | Coverage | Role in the study |
| :-- | :-- | :-- | :-- | :-- |
| `ping-slash24` | /24 IPv4 blocks answering active probing | 10 min | Pakistan + 5 provinces | **Primary signal** for every model |
| `gtr` | Google Transparency Report traffic | 30 min | Pakistan only | Second national signal |
| `merit-nt` | Unsolicited traffic seen by a network telescope | 5 min | all entities | Inspected, not modelled (too noisy per province) |
| `bgp` | Routed prefixes announced | 5 min | all entities | Inspected, not modelled (mobile shutdowns do not withdraw routes) |
| `ping-slash24-loss`, `-latency`, `mozilla` | Probe loss (%), probe latency (ms), browser telemetry | 10 min / 1 h / 30 min | Balochistan, Aug 2025 | E4 alternative-signal check only |

Preprocessing keeps the analysis honest: values are aggregated to one hour (median for `ping-slash24`, mean for `gtr`), an hour with fewer than half of its expected samples becomes missing, and nothing is imputed. Maximum missing share is 12.5% (E1 window), 4.5% in E4, 0.8% in E3 and 0% in E2; `gtr` is complete in every window.

## Modelling workflow

```text
Public IODA API responses
        ↓
raw JSON → hourly processed series → event windows
        ↓
Bayesian seasonal ITS counterfactuals (impact + recovery)
        ↓
hierarchical province/event model · unsupervised HMM · BNN robustness check
        ↓
saved CSV/JSON summaries → figures → LaTeX report → static project website
```

### Counterfactual impact and recovery

The main ITS model learns trend plus daily and weekly Fourier seasonality before an event, with autocorrelated Student-t residuals. It simulates the expected no-shutdown path over the event window and compares it to observations. Impact and recovery are calculated for each posterior draw, retaining uncertainty rather than reporting a single deterministic number.

### Provincial partial pooling

The hierarchical model uses first-stage ITS posterior summaries and their uncertainty. It estimates event, province, and residual variation while shrinking uncertain individual estimates toward shared information.

### Label-free detection

The HMM receives no shutdown dates. It identifies a normal or disrupted latent state from a robust, causal same-hour baseline. The disruption state requires a drop of at least three robust standard deviations, avoiding false detections but deliberately missing shallow effects.

### BNN robustness comparison

The BNN uses ADVI and a small two-hidden-layer network as a flexible counterfactual alternative. It is compared with ITS through held-out forecasts, approximate PSIS-LOO, and agreement of inferred shutdown impacts.

## Model responsibilities

Each modelling component is deliberately scoped. This makes it easier to review what a number means, which source produced it, and where interpretation should stop.

| Component | Role in the study | Inputs | Main saved output | Review boundary |
| :-- | :-- | :-- | :-- | :-- |
| Seasonal ITS | Primary impact and recovery estimator | Hourly IODA signal, pre-event history, reported event window | Counterfactual draws, percentage impact, recovery distribution | A counterfactual estimate, not independent causal proof |
| Hierarchical model | Shares information across province-event estimates | First-stage ITS summaries and their uncertainty | Province/event effects and variation summaries | Only 14 observations; Pareto-k warning is reported |
| Two-state HMM | Date-blind disruption detection check | Robust same-hour anomaly features; no event labels | Disruption probabilities and detection windows | Conservative threshold can miss shallow events |
| BNN comparison | Flexible counterfactual robustness check | Time features and the same study series | Hold-out comparison and impact agreement | ADVI comparison, not a production predictor |

The maintained source files map directly to this table: [`src/models.py`](src/models.py), [`src/hier_model.py`](src/hier_model.py), [`src/hmm_model.py`](src/hmm_model.py), and [`notebooks/py/05_BNN_ADVI_vs_ITS.py`](notebooks/py/05_BNN_ADVI_vs_ITS.py).

## Reviewer route

For a quick technical review, start with these maintained artifacts:

| Review goal | Open this file | What it demonstrates |
| :-- | :-- | :-- |
| Understand the study in one minute | [`src/project_summary.py`](src/project_summary.py) | A dependency-free console briefing generated from saved project evidence. |
| Review the primary model | [`src/models.py`](src/models.py) | Seasonal ITS and BNN construction with documented priors. |
| Review label-free detection | [`src/hmm_model.py`](src/hmm_model.py) | Two-state HMM, robust preprocessing, and forward-backward state recovery. |
| Inspect actual outputs | [`results/`](results/) | Committed CSV/JSON posterior summaries used by README, report, and website. |
| Check evidence consistency | [`tests/test_saved_results.py`](tests/test_saved_results.py) | Fast tests for event coverage and saved-result invariants. |
| Read the final analysis | [`report/Final_Report_Internet_Shutdowns_Bayesian.pdf`](report/Final_Report_Internet_Shutdowns_Bayesian.pdf) | Full methodology, diagnostics, tables, and sources. |

## Verified results

These are saved analysis results, not new live claims.

- **E1 national impact:** Pakistan `ping-slash24` was **9.4% below** the counterfactual across the event window; national Google traffic was **25.8% below** expected.
- **E2 national impact:** Pakistan `ping-slash24` was **4.6% below** counterfactual and Google traffic **33.8% below** expected.
- **Diagnostics:** the saved ITS summary covers **22 series**, maximum R-hat **1.00**, minimum bulk ESS **875**, and **0 divergences**. The saved HMM summary covers **20 series**, maximum R-hat **1.00**, and **0 divergences**.
- **Autocorrelation:** the saved SMC comparison reports **log Bayes factor 50.7** in favour of AR(1) errors over independent errors for the representative series.
- **Robustness:** ITS and BNN impact posterior means have correlation **0.947**; their 94% HDIs overlap in **22 of 22** saved comparisons.

Detailed equations, diagnostics, references, result tables, and interpretations are in [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md). The complete course report is [available as PDF](report/Final_Report_Internet_Shutdowns_Bayesian.pdf).

## Headline results by event

These are the saved national estimates behind the badges, site metrics, and report tables. Intervals are 94% highest-density intervals.

| Event | `ping-slash24` change | `gtr` change | Recovery (national ping) | Reading |
| :-- | :-- | :-- | :-- | :-- |
| E1 · May 2023 | −9.4% (−9.8 to −8.9) | −25.8% (−35.6 to −16.0) | median 78 h (14 to 99) | Largest, clearest shutdown; every region below zero |
| E2 · Feb 2024 | −4.6% (−5.9 to −3.2) | −33.8% (−48.3 to −15.4) | median 13 h (10 to 15) | Clear national drop; part of the traffic fall may be the public holiday |
| E3 · Nov 2024 | −1.9% (−2.5 to −1.3) | +11.4% (0.7 to 22.0) | median 85 h (48 to ∞) | Small national drop; Islamabad shows no measurable change |
| E4 · Aug 2025 | +0.2% (−1.4 to 1.9) | −1.4% (−7.1 to 4.5) | not meaningful | Mobile-only, province-only shutdown is invisible to these signals |

Supporting detail, in the order it appears in `results/`:

- **Provincial spread (RQ2):** partially pooled province effects are Punjab −4.5%, Sindh −4.8%, Balochistan −1.5%, KP −4.1%, Islamabad −4.9%. Between-province SD (0.028) is smaller than between-event SD (0.043), and PSIS-LOO prefers the model without province effects by 1.78 elpd (dse 0.74). Balochistan’s small effect is a visibility limit of fixed-line probing, not evidence that people were unaffected.
- **Label-free detection (RQ4):** 16 of 20 series flagged the reported window, mean recall 0.54, median 6.1 false-alarm hours per week. Seven of the 61 episodes outside the reported windows overlap an IODA outage alert.
- **Robustness (Part B):** BNN hold-out coverage 0.966 versus 0.888 for ITS, but PSIS-LOO prefers ITS in 12 of 14 series; impact posterior means correlate 0.947 and all 22 HDIs overlap. The one conclusion that changes is E3 national Google traffic (+11.4% ITS versus ≈0% BNN), so that finding is not robust.

## Diagnostics and convergence

Every fitted model has committed sampling diagnostics, so the fits can be reviewed without re-running PyMC.

| Model | Fits | Max R-hat | Min bulk ESS | Divergences | Other checks |
| :-- | :-- | :-- | :-- | :-- | :-- |
| ITS (NUTS) | 22 + 4 E4-check | 1.00 | 875 | 0 | One-step 94% coverage 0.940–0.973 (mean 0.955); PPC and prior predictive panels |
| Hierarchical (NUTS) | 2 | 1.00 | 2162 | 2 of 8000 draws | Hyper-parameter trace; PSIS-LOO with Pareto-k warning |
| HMM (NUTS, NumPyro) | 20 | 1.00 | 2188 | 0 | All 20 fits converged with the final model |
| BNN (ADVI) | 14 hold-out + 22 impact | n/a | n/a | n/a | ELBO flattens before 40,000 steps; approximate PSIS-LOO Pareto-k ≤ 0.99 |
| SMC (Bayes factor) | 2 | — | — | — | 4 chains each; log-marginal SD ≤ 0.36 |

The HMM history is documented rather than hidden: the first run reached max R-hat 2.07 with 6 non-converged series, and the second 16 of 20, because level shifts and drops of different depth created multimodality. The final model fixes that cause with an ordered disruption state and a minimum separation (δ = 3 + Gamma) instead of tuning seeds.

## Run and reproduce

### One-command setup on any machine

`run.py` is the cross-platform entry point. It checks before it installs anything: it finds a Python 3.11+ interpreter, reuses an existing `.venv`, reads `requirements.txt`, installs only the packages that are missing or pinned to a different version, configures the PyTensor C++ backend (or falls back to pure-Python mode), exports deterministic runtime settings, registers the Jupyter kernel, and then shows a demo menu. On a machine that is already set up it starts immediately without reinstalling anything.

```bash
python run.py             # setup (only what is missing) + demo menu
python run.py --setup     # check, install, configure, then stop
python run.py --demo      # one live ITS fit (about 40 s)
python run.py --verify    # saved-result consistency checks
python run.py --serve     # serve docs/ on http://127.0.0.1:8766
```

The same runner is linked from the website's Reproduce section. Python itself must already be present; on Windows, `run.bat` can install Python 3.12 automatically when it is missing.

### Windows quick demo

`run.bat` is the recommended entry point. It keeps submitted figures, notebooks, and results unchanged by placing editable or long-running work in safe working folders.

```bat
run.bat 1    :: open selected saved figures and the report
run.bat 2    :: fit one live ITS model for E2 Pakistan (about 40 seconds)
run.bat 3    :: open notebooks from a safe Jupyter working copy
```

### Environment setup

The project was tested with Python 3.13.5 on Linux and documents a Windows conda setup. For a manual setup:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The raw data are already included, so notebooks can run offline. `run_all.sh` executes the full notebook sequence but is intentionally slower than the demo because it re-fits all models.

### Fast saved-result verification

The dependency-free verification test checks study-event coverage and consistency of the committed Bayesian result summaries without re-fitting models:

```bash
python -m unittest tests/test_saved_results.py
```

### Reviewer summary command

This lightweight console briefing reads the saved evidence without importing PyMC or refitting a model:

```bash
python src/project_summary.py
```

## Verification and evidence integrity

The project keeps results and validation intentionally separate. Model notebooks create the saved CSV/JSON summaries under `results/`; the focused test suite reads those summaries to confirm that the evidence used in the README, figure gallery, and report still reconciles.

| Check | What is verified | Evidence used |
| :-- | :-- | :-- |
| Event coverage | All four reported events are represented | ITS and HMM saved summaries |
| ITS diagnostics | 22 series, finite convergence values, and zero saved divergences | `results/its_summary.json` |
| HMM diagnostics | 20 saved series and reconciliation of convergence totals | `results/hmm_summary.json` |
| Robustness agreement | Positive ITS/BNN relationship and recorded interval overlap | `results/bnn_summary.json` |
| Error structure | Positive evidence for AR(1) over independent errors | `results/bayes_factor_ar.json` |

Run the fast check without modifying result files:

```bash
python -m unittest tests.test_saved_results
```

This is a consistency check for committed evidence. Re-fitting the full Bayesian models is a separate, computationally heavier workflow.

### Verified local checks

The quick-demo asset check (`run.bat 1` with viewers disabled) completed successfully. `demo_compare.py` compared the saved ITS result file with itself: **22 series, maximum difference 0.00 percentage points**, with the saved diagnostic summary of R-hat 1.000, minimum bulk ESS 875, and zero divergences.

## Notebook map and runtime

| Notebook | Produces | Approx. runtime |
| :-- | :-- | :-- |
| `01_data_and_preprocessing.py` | Hourly series, event windows, data inventory | under 1 min |
| `02_ITS_counterfactual_RQ1_RQ3.py` | 22 counterfactual fits, impact and recovery, E4 extra check | ≈ 2.4 min |
| `03_hierarchical_provinces_RQ2.py` | Province and event effects, shrinkage, PSIS-LOO | ≈ 2.5 min |
| `04_HMM_detection_RQ4.py` | 20 label-free detection fits, episode and summary tables | ≈ 17.5 min |
| `05_BNN_ADVI_vs_ITS.py` | Hold-out, PSIS-LOO, and impact comparisons | ≈ 15 min |

Runtimes are measured on an 8-core CPU; the full `run_all.sh` sequence re-fits every model and is therefore much slower than the demo.

## Deliverables

| Deliverable | Location | Why it matters |
| :-- | :-- | :-- |
| Final report (PDF + LaTeX) | [`report/`](report/) | Full methodology, diagnostics, tables, and sources |
| Results summary | [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) | Every table, interval, and caveat behind the README and site |
| 20-minute presentation | [`slides/`](slides/) | Defence deck plus contact sheet |
| Website | [`docs/index.html`](docs/index.html) | Same 24 panels, captions, and order as below |
| Analysis source | [`src/`](src/) | Data preparation, ITS/BNN, hierarchy, HMM, plotting |
| Saved evidence | [`results/`](results/) | 22 committed CSV/JSON summaries read by tests and report |
| Speaker scripts | [`docs/presentation_scripts/`](docs/presentation_scripts/) | Delivery material preserved with the project |

## Folder structure

```text
Pakistan_Shutdowns_Bayes/
├── data/                         # raw IODA JSON and processed hourly series
├── docs/                         # GitHub Pages site, gallery assets, delivery material
├── figures/                      # original analysis figures produced by notebooks
├── notebooks/                    # executed notebooks and maintained Python sources
│   └── py/
├── report/                       # LaTeX source, tables, and final PDF
├── results/                      # committed CSV and JSON result summaries
├── slides/                       # 20-minute final presentation and contact sheet
├── src/                          # reusable data, model, HMM, hierarchy, and plot code
├── tests/                        # fast checks for saved data and result consistency
├── tools/build_figure_gallery.py # regenerates 24 website/README evidence panels
├── run.bat                       # Windows menu and safe demo entry point
├── run.py                        # cross-platform check-then-install launcher
├── run_all.sh                    # ordered notebook execution workflow
├── requirements.txt              # pinned analysis dependencies
├── RESULTS_SUMMARY.md            # methods, findings, diagnostics, references
└── README.md
```

## Evidence figures

The same 24 panels, captions, and order appear on the [project website](docs/index.html#figures). Each image below is the full 1440 × 900 panel rather than the small preview, so axis labels and posterior summaries stay readable inline; select one to open the original file. On the website, open a figure and use +/− or pinch to zoom, drag to inspect details, and reset to 100% before moving to another figure.

### 01. Signal inventory
<p align="left"><a href="docs/assets/figures/full/01_01_signals_overview.png"><img src="docs/assets/figures/full/01_01_signals_overview.png" alt="Signal inventory" width="90%"></a></p>

IODA connectivity signals across all four study windows.

### 02. Provincial ping signal
<p align="left"><a href="docs/assets/figures/full/02_02_ping_by_province.png"><img src="docs/assets/figures/full/02_02_ping_by_province.png" alt="Provincial ping signal" width="90%"></a></p>

Hourly ping-responsive /24 blocks by province and event window.

### 03. National counterfactuals
<p align="left"><a href="docs/assets/figures/full/03_03_counterfactual_national_E1_E2.png"><img src="docs/assets/figures/full/03_03_counterfactual_national_E1_E2.png" alt="National counterfactuals" width="90%"></a></p>

Observed signals against Bayesian no-shutdown forecasts for E1 and E2.

### 04. E1 provincial counterfactuals
<p align="left"><a href="docs/assets/figures/full/04_04_counterfactual_provinces_E1.png"><img src="docs/assets/figures/full/04_04_counterfactual_provinces_E1.png" alt="E1 provincial counterfactuals" width="90%"></a></p>

May 2023 event estimates across the study provinces.

### 05. E2 provincial counterfactuals
<p align="left"><a href="docs/assets/figures/full/05_05_counterfactual_provinces_E2.png"><img src="docs/assets/figures/full/05_05_counterfactual_provinces_E2.png" alt="E2 provincial counterfactuals" width="90%"></a></p>

Election-day estimates across the study provinces.

### 06. E3 and E4 counterfactuals
<p align="left"><a href="docs/assets/figures/full/06_06_counterfactual_E3_E4.png"><img src="docs/assets/figures/full/06_06_counterfactual_E3_E4.png" alt="E3 and E4 counterfactuals" width="90%"></a></p>

Later event windows and their uncertainty bands.

### 07. Impact forest plot
<p align="left"><a href="docs/assets/figures/full/07_07_impact_forest.png"><img src="docs/assets/figures/full/07_07_impact_forest.png" alt="Impact forest plot" width="90%"></a></p>

Posterior percentage changes and 94% HDIs for analysed series.

### 08. Recovery posteriors
<p align="left"><a href="docs/assets/figures/full/08_08_recovery_posteriors.png"><img src="docs/assets/figures/full/08_08_recovery_posteriors.png" alt="Recovery posteriors" width="90%"></a></p>

Estimated recovery-time distributions after the reported event end.

### 09. Posterior predictive check
<p align="left"><a href="docs/assets/figures/full/09_09_its_ppc.png"><img src="docs/assets/figures/full/09_09_its_ppc.png" alt="Posterior predictive check" width="90%"></a></p>

ITS fit and posterior predictive check for a representative series.

### 10. ITS sampler trace
<p align="left"><a href="docs/assets/figures/full/10_10_its_trace.png"><img src="docs/assets/figures/full/10_10_its_trace.png" alt="ITS sampler trace" width="90%"></a></p>

NUTS sampling trace used to inspect mixing and convergence.

### 11. Prior predictive check
<p align="left"><a href="docs/assets/figures/full/11_11_its_prior_predictive.png"><img src="docs/assets/figures/full/11_11_its_prior_predictive.png" alt="Prior predictive check" width="90%"></a></p>

Prior behaviour before seeing observations.

### 12. Hierarchical model trace
<p align="left"><a href="docs/assets/figures/full/12_12_hier_trace.png"><img src="docs/assets/figures/full/12_12_hier_trace.png" alt="Hierarchical model trace" width="90%"></a></p>

Trace diagnostics for the partially pooled province-event model.

### 13. Hierarchical effects
<p align="left"><a href="docs/assets/figures/full/13_13_hier_province_event_effects.png"><img src="docs/assets/figures/full/13_13_hier_province_event_effects.png" alt="Hierarchical effects" width="90%"></a></p>

Province and event effects after partial pooling.

### 14. Unsupervised HMM detection
<p align="left"><a href="docs/assets/figures/full/14_14_hmm_state_probabilities.png"><img src="docs/assets/figures/full/14_14_hmm_state_probabilities.png" alt="Unsupervised HMM detection" width="90%"></a></p>

Posterior disruption probability without feeding shutdown labels to the model.

### 15. HMM sampler trace
<p align="left"><a href="docs/assets/figures/full/15_15_hmm_trace.png"><img src="docs/assets/figures/full/15_15_hmm_trace.png" alt="HMM sampler trace" width="90%"></a></p>

Trace diagnostics for the two-state hidden Markov model.

### 16. BNN and ITS hold-out
<p align="left"><a href="docs/assets/figures/full/16_16_bnn_vs_its_holdout.png"><img src="docs/assets/figures/full/16_16_bnn_vs_its_holdout.png" alt="BNN and ITS hold-out" width="90%"></a></p>

Held-out coverage and error comparison for the two counterfactual models.

### 17. Model scores
<p align="left"><a href="docs/assets/figures/full/17_17_bnn_vs_its_scores.png"><img src="docs/assets/figures/full/17_17_bnn_vs_its_scores.png" alt="Model scores" width="90%"></a></p>

Predictive-score comparison between Bayesian neural network and seasonal ITS.

### 18. Impact robustness
<p align="left"><a href="docs/assets/figures/full/18_18_bnn_vs_its_impact.png"><img src="docs/assets/figures/full/18_18_bnn_vs_its_impact.png" alt="Impact robustness" width="90%"></a></p>

ITS and BNN impact estimates compared across analysed series.

### 19. E4 alternative signals
<p align="left"><a href="docs/assets/figures/full/19_19_E4_alternative_signals.png"><img src="docs/assets/figures/full/19_19_E4_alternative_signals.png" alt="E4 alternative signals" width="90%"></a></p>

Additional Balochistan signals examined for the 2025 event.

### 20. Research questions and models
<p align="left"><a href="docs/assets/figures/full/20_research_questions_and_models.png"><img src="docs/assets/figures/full/20_research_questions_and_models.png" alt="Research questions and models" width="90%"></a></p>

Four complementary Bayesian analyses used in the study.

### 21. Saved sampling diagnostics
<p align="left"><a href="docs/assets/figures/full/21_saved_sampling_diagnostics.png"><img src="docs/assets/figures/full/21_saved_sampling_diagnostics.png" alt="Saved sampling diagnostics" width="90%"></a></p>

Committed diagnostics loaded from saved analysis summaries.

### 22. Verified national impacts
<p align="left"><a href="docs/assets/figures/full/22_verified_national_impacts.png"><img src="docs/assets/figures/full/22_verified_national_impacts.png" alt="Verified national impacts" width="90%"></a></p>

Saved national impact summaries for the first two events.

### 23. Robustness and model comparison
<p align="left"><a href="docs/assets/figures/full/23_robustness_and_model_comparison.png"><img src="docs/assets/figures/full/23_robustness_and_model_comparison.png" alt="Robustness and model comparison" width="90%"></a></p>

Saved ITS and BNN agreement plus AR(1) evidence.

### 24. Reproducible workflow
<p align="left"><a href="docs/assets/figures/full/24_reproducible_workflow.png"><img src="docs/assets/figures/full/24_reproducible_workflow.png" alt="Reproducible workflow" width="90%"></a></p>

How public data becomes figures, results, and report evidence.

## Limitations

- A reported event window is not a controlled experiment. Other simultaneous disruptions, holidays, protests, or behavioural changes can contribute to the observed difference.
- Connectivity signals are proxies. They do not directly measure the number of people who could not access the internet.
- Province-level active probing can miss a mobile-only disruption. E4 demonstrates a visibility limitation, not an absence of human impact.
- The hierarchical model has few province-event observations and its PSIS-LOO comparison has a Pareto-k warning.
- The HMM’s conservative disruption threshold reduces false alarms but cannot reliably identify shallow changes.
- ADVI is approximate, and PSIS-LOO for variational draws should be read cautiously.

## Project Team

**Mohammad Rohaan** (22I-2327), **Saifullah Imran** (22I-1310), and **Ayan Shahid** (22K-5082) prepared this Bayesian Data Analysis project at FAST-NUCES. The repository preserves maintainable source, public data snapshots, result summaries, final report, slides, and delivery context required to evaluate the work.
