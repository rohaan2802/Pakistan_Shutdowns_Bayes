"""Fast, dependency-free checks for committed data and result artifacts.

These tests do not refit the Bayesian models. They make sure the repository's
saved evidence stays internally consistent when documentation or site assets
are updated.
"""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SavedResultTests(unittest.TestCase):
    def read_json(self, name: str) -> dict:
        return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

    def test_event_table_has_four_study_events(self) -> None:
        with (ROOT / "data" / "processed" / "events.csv").open(encoding="utf-8", newline="") as handle:
            events = list(csv.DictReader(handle))
        self.assertEqual([row["event"] for row in events], ["E1", "E2", "E3", "E4"])

    def test_its_diagnostics_are_saved_for_all_series(self) -> None:
        summary = self.read_json("its_summary.json")
        self.assertEqual(summary["n_series"], 22)
        self.assertEqual(summary["max_rhat"], 1.0)
        self.assertEqual(summary["total_divergences"], 0)

    def test_hmm_summary_reconciles_convergence_counts(self) -> None:
        summary = self.read_json("hmm_summary.json")
        self.assertEqual(summary["n_series"], 20)
        self.assertEqual(summary["n_converged"] + len(summary["not_converged"]), 20)
        self.assertEqual(summary["total_divergences"], 0)

    def test_bnn_robustness_summary_has_expected_comparisons(self) -> None:
        summary = self.read_json("bnn_summary.json")
        self.assertEqual(summary["impact_hdi_overlap"], 22)
        self.assertGreater(summary["impact_corr"], 0.9)

    def test_ar_error_model_has_positive_bayes_evidence(self) -> None:
        summary = self.read_json("bayes_factor_ar.json")
        self.assertGreater(summary["log_BF_AR_vs_independent"], 0)


if __name__ == "__main__":
    unittest.main()
