# Dashboard screenshots

All screenshots are captured from the local Streamlit dashboard reading the
included run artifact (`artifacts/experiments/latest.json`).

## Overview

Headline metrics, verdict, sample composition and research protocol.

![Overview](assets/dashboard_overview.png)

## Market Microstructure

Prices, quoted spread, order-flow imbalance, queue imbalance, microprice and
banded depth for a selected real dataset.

![Market Microstructure](assets/dashboard_microstructure.png)

## Research Experiments

Full experiment grid, confidence intervals, multiple-testing adjustment,
persistence, walk-forward folds and sensitivity.

![Research Experiments](assets/dashboard_experiments.png)

## Model Analysis

Selected model, feature information, prediction diagnostics and regime
dependence.

![Model Analysis](assets/dashboard_models.png)

## Execution Analysis

Cost bridge, implementation shortfall, cost sensitivity, drift benchmarks,
selection-risk diagnostics and simulated equity curve.

![Execution Analysis](assets/dashboard_execution.png)

## Robustness Laboratory

Negative controls, synthetic power, distribution shift, Hawkes arrivals and
the automated test summary.

![Robustness Laboratory](assets/dashboard_robustness.png)

## Research Reports

Generated Markdown/PDF report, figure gallery and one-click regeneration.

![Research Reports](assets/dashboard_reports.png)

To recapture after UI changes (requires a local Chrome installation and a
running dashboard at `http://127.0.0.1:8501`):

```bash
.venv/bin/python scripts/capture_screenshots.py
```
