"""Create consistently framed evidence figures for the README and static site.

The first 19 panels preserve the project's real analysis plots. The final five are
traceable summary cards made from the saved results and documented workflow. All
full panels are 1440 x 900 and all previews are 960 x 600.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures"
FULL = ROOT / "docs" / "assets" / "figures" / "full"
PREVIEW = ROOT / "docs" / "assets" / "figures" / "previews"
W, H = 1440, 900

PLOTS = [
    ("fig01_signals_overview.png", "Signal inventory", "IODA connectivity signals across all four study windows."),
    ("fig02_ping_by_province.png", "Provincial ping signal", "Hourly ping-responsive /24 blocks by province and event window."),
    ("fig03_counterfactual_national_E1_E2.png", "National counterfactuals", "Observed signals against Bayesian no-shutdown forecasts for E1 and E2."),
    ("fig04_counterfactual_provinces_E1.png", "E1 provincial counterfactuals", "May 2023 event estimates across the study provinces."),
    ("fig05_counterfactual_provinces_E2.png", "E2 provincial counterfactuals", "Election-day estimates across the study provinces."),
    ("fig06_counterfactual_E3_E4.png", "E3 and E4 counterfactuals", "Later event windows and their uncertainty bands."),
    ("fig07_impact_forest.png", "Impact forest plot", "Posterior percentage changes and 94% HDIs for analysed series."),
    ("fig08_recovery_posteriors.png", "Recovery posteriors", "Estimated recovery-time distributions after the reported event end."),
    ("fig09_its_ppc.png", "Posterior predictive check", "ITS fit and posterior predictive check for a representative series."),
    ("fig10_its_trace.png", "ITS sampler trace", "NUTS sampling trace used to inspect mixing and convergence."),
    ("fig11_its_prior_predictive.png", "Prior predictive check", "Prior behaviour before seeing observations."),
    ("fig12_hier_trace.png", "Hierarchical model trace", "Trace diagnostics for the partially pooled province-event model."),
    ("fig13_hier_province_event_effects.png", "Hierarchical effects", "Province and event effects after partial pooling."),
    ("fig14_hmm_state_probabilities.png", "Unsupervised HMM detection", "Posterior disruption probability without feeding shutdown labels to the model."),
    ("fig15_hmm_trace.png", "HMM sampler trace", "Trace diagnostics for the two-state hidden Markov model."),
    ("fig16_bnn_vs_its_holdout.png", "BNN and ITS hold-out", "Held-out coverage and error comparison for the two counterfactual models."),
    ("fig17_bnn_vs_its_scores.png", "Model scores", "Predictive-score comparison between Bayesian neural network and seasonal ITS."),
    ("fig18_bnn_vs_its_impact.png", "Impact robustness", "ITS and BNN impact estimates compared across analysed series."),
    ("fig19_E4_alternative_signals.png", "E4 alternative signals", "Additional Balochistan signals examined for the 2025 event."),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = [
        "C:/Windows/Fonts/seguib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


TITLE = font(38, True)
BODY = font(25)
SMALL = font(20)


def wrap(draw: ImageDraw.ImageDraw, text: str, max_width: int, current_font) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        candidate = (line + " " + word).strip()
        if draw.textbbox((0, 0), candidate, font=current_font)[2] <= max_width:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def base_canvas(number: int, title: str, caption: str) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    canvas = Image.new("RGB", (W, H), "#0d1e2a")
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((34, 28, W - 34, H - 28), radius=28, fill="#102a3a", outline="#2f9e8f", width=2)
    draw.text((78, 69), f"EVIDENCE {number:02d}", font=SMALL, fill="#63e6be")
    draw.text((78, 107), title, font=TITLE, fill="#f3fbf9")
    lines = wrap(draw, caption, W - 200, BODY)
    y = 163
    for line in lines:
        draw.text((78, y), line, font=BODY, fill="#c6d9df")
        y += 33
    return canvas, draw, y + 24


def save_pair(image: Image.Image, file_name: str) -> None:
    image.save(FULL / file_name, optimize=True)
    image.resize((960, 600), Image.Resampling.LANCZOS).save(PREVIEW / file_name, optimize=True)


def make_plot_panel(number: int, source_name: str, title: str, caption: str) -> None:
    canvas, draw, top = base_canvas(number, title, caption)
    source = Image.open(SOURCE / source_name).convert("RGB")
    area_w, area_h = W - 156, H - top - 78
    scale = min(area_w / source.width, area_h / source.height)
    size = (max(1, int(source.width * scale)), max(1, int(source.height * scale)))
    source.thumbnail(size, Image.Resampling.LANCZOS)
    x = (W - source.width) // 2
    y = top + (area_h - source.height) // 2
    draw.rounded_rectangle((x - 14, y - 14, x + source.width + 14, y + source.height + 14), radius=16, fill="#f7fbfa")
    canvas.paste(source, (x, y))
    save_pair(canvas, f"{number:02d}_{source_name.replace('fig', '').replace('.png', '')}.png")


def make_summary_panel(number: int, title: str, caption: str, blocks: list[tuple[str, str]]) -> None:
    canvas, draw, top = base_canvas(number, title, caption)
    card_w = (W - 210) // 2
    card_h = 172
    for idx, (label, value) in enumerate(blocks):
        col, row = idx % 2, idx // 2
        x, y = 78 + col * (card_w + 54), top + row * (card_h + 28)
        draw.rounded_rectangle((x, y, x + card_w, y + card_h), radius=18, fill="#16384b", outline="#2f9e8f", width=2)
        draw.text((x + 26, y + 24), label, font=SMALL, fill="#80edc7")
        text_y = y + 62
        for line in wrap(draw, value, card_w - 52, BODY):
            draw.text((x + 26, text_y), line, font=BODY, fill="#f3fbf9")
            text_y += 31
    save_pair(canvas, f"{number:02d}_{title.lower().replace(' ', '_').replace('/', '_')}.png")


def main() -> None:
    FULL.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    for n, item in enumerate(PLOTS, 1):
        make_plot_panel(n, *item)

    its = json.loads((ROOT / "results" / "its_summary.json").read_text())
    hmm = json.loads((ROOT / "results" / "hmm_summary.json").read_text())
    bnn = json.loads((ROOT / "results" / "bnn_summary.json").read_text())
    bf = json.loads((ROOT / "results" / "bayes_factor_ar.json").read_text())

    make_summary_panel(20, "Research questions and models", "Four complementary Bayesian analyses applied to the same public connectivity evidence.", [
        ("RQ1", "How much connectivity was lost? Bayesian interrupted time series counterfactuals."),
        ("RQ2", "Do effects differ by province? Hierarchical partial pooling."),
        ("RQ3", "How long did recovery take? Posterior recovery distributions."),
        ("RQ4", "Can events be found without labels? Two-state hidden Markov model."),
    ])
    make_summary_panel(21, "Saved sampling diagnostics", "Values loaded from the committed result summaries produced by the full analysis.", [
        ("ITS series", f"{its['n_series']} fits · max R-hat {its['max_rhat']:.2f} · {its['total_divergences']} divergences"),
        ("HMM series", f"{hmm['n_series']} fits · max R-hat {hmm['max_rhat']:.2f} · {hmm['total_divergences']} divergences"),
        ("ITS effective sample size", f"Minimum bulk ESS: {its['min_ess_bulk']:.0f}; tail ESS: {its['min_ess_tail']:.0f}"),
        ("HMM detections", f"{hmm['events_detected_converged']} detected among converged study series"),
    ])
    make_summary_panel(22, "Verified national impacts", "Saved posterior summaries for national connectivity signals during the first two reported shutdowns.", [
        ("E1 · May 2023", "Pakistan ping: −9.4%; Google traffic: −25.8% versus counterfactual."),
        ("E2 · Election day", "Pakistan ping: −4.6%; Google traffic: −33.8% versus counterfactual."),
        ("Interpretation", "Signals measure different aspects of connectivity; they are not interchangeable."),
        ("Uncertainty", "Reported effects use 94% highest-density intervals in the saved results."),
    ])
    make_summary_panel(23, "Robustness and model comparison", "Saved Part B comparison between the seasonal ITS and Bayesian neural-network counterfactuals.", [
        ("Impact agreement", f"Same sign in {bnn['impact_same_sign']} series; 94% HDIs overlap in {bnn['impact_hdi_overlap']}."),
        ("Posterior-mean correlation", f"ITS vs BNN impact correlation: {bnn['impact_corr']:.3f}."),
        ("AR(1) evidence", f"log Bayes factor: {bf['log_BF_AR_vs_independent']:.1f} for autocorrelated errors."),
        ("Caution", "ADVI and PSIS-LOO are approximate for the BNN; limitations are documented."),
    ])
    make_summary_panel(24, "Reproducible workflow", "The project keeps raw IODA responses, processed series, source notebooks, results, figures, and report together.", [
        ("1 · Data", "Raw public IODA JSON → processed hourly CSV event windows."),
        ("2 · Models", "ITS, hierarchical model, HMM, and BNN execute from notebook sources."),
        ("3 · Evidence", "Results CSV/JSON, figures, diagnostics, report, and presentation are saved."),
        ("4 · Demo", "run.bat offers a safe quick demo and a live single-model ITS run."),
    ])


if __name__ == "__main__":
    main()
