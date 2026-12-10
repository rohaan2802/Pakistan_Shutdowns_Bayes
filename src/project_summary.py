"""Print a concise, evidence-backed briefing for a recruiter or project reviewer.

This module intentionally uses only Python's standard library. It reads the
committed result summaries rather than refitting a model, so it is useful on a
new machine before the full PyMC environment has been installed.

Usage:
    python src/project_summary.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_json(name: str) -> dict:
    """Load a committed JSON result summary from the project root."""
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def national_result(event: str, signal: str) -> dict:
    """Return the saved Pakistan-level ITS row for one event and signal."""
    path = ROOT / "results" / "its_impact_recovery.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        for row in rows:
            if row["event"] == event and row["entity"] == "Pakistan" and row["signal"] == signal:
                return row
    raise LookupError(f"No saved Pakistan result for {event} / {signal}")


def percent(value: str) -> str:
    """Format a saved percentage for a standard Windows terminal."""
    return f"{float(value):+.1f}%".replace("+", "")


def main() -> None:
    its = load_json("its_summary.json")
    hmm = load_json("hmm_summary.json")
    bnn = load_json("bnn_summary.json")
    bayes_factor = load_json("bayes_factor_ar.json")
    e1_ping = national_result("E1", "ping-slash24")
    e1_gtr = national_result("E1", "gtr")
    e2_ping = national_result("E2", "ping-slash24")
    e2_gtr = national_result("E2", "gtr")

    print("=" * 70)
    print("Pakistan Shutdowns - Bayesian Analysis | Reviewer Briefing")
    print("=" * 70)
    print("Purpose: quantify reported shutdown impacts with uncertainty-aware")
    print("Bayesian counterfactuals, then cross-check the conclusion with")
    print("hierarchical pooling, label-free HMM detection, and a BNN comparison.\n")

    print("Study evidence")
    print(f"  - ITS: {its['n_series']} saved series | max R-hat {its['max_rhat']:.2f} | "
          f"{its['total_divergences']} divergences")
    print(f"  - HMM: {hmm['n_series']} saved series | {hmm['n_converged']} converged | "
          f"{hmm['total_divergences']} divergences")
    print(f"  - AR(1) evidence: log Bayes factor {bayes_factor['log_BF_AR_vs_independent']:.1f}")
    print(f"  - Robustness: ITS/BNN impact correlation {bnn['impact_corr']:.3f}; "
          f"94% HDIs overlap in {bnn['impact_hdi_overlap']} saved comparisons\n")

    print("Selected national estimates versus no-shutdown counterfactual")
    print(f"  - E1 May 2023: ping {percent(e1_ping['pct_mean'])}; Google traffic {percent(e1_gtr['pct_mean'])}")
    print(f"  - E2 Feb 2024: ping {percent(e2_ping['pct_mean'])}; Google traffic {percent(e2_gtr['pct_mean'])}\n")

    print("Review route")
    print("  1. README.md - project story, methods, limitations, and 24 evidence panels")
    print("  2. src/models.py - maintained ITS and BNN implementation")
    print("  3. src/hmm_model.py - unsupervised detection implementation")
    print("  4. results/ - committed CSV and JSON evidence")
    print("  5. run.bat 1 - open the safe visual demo on Windows")
    print("  6. python -m unittest tests.test_saved_results - fast evidence checks")


if __name__ == "__main__":
    main()
