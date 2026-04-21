# CS 439 Final Project

This repository contains our CS 439 final project codebase.

The current project direction studies token optimization for budget-constrained
text classification. We compare multiple prompt-compression strategies on two
support-ticket routing benchmarks and measure how much downstream performance is
preserved under tight token budgets.

## Current Project Question

How should we compress long text inputs when we only have a small token budget?

We currently compare:

- full-text classification
- head truncation
- tail truncation
- keyword-based compression

We currently evaluate these on:

- `late_signal`: important label words appear late in the message
- `noisy_mixed`: issue phrases move around and distractor content is added

## Repository Layout

- `src/final_project/` core dataset, compression, and experiment code
- `tests/` lightweight regression tests
- `results/` generated CSVs and charts
- `docs/` paper-ready artifacts or notes

## Quick Start

```bash
cd /Users/tejashariharan/Downloads/cs439-final-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python3 -m final_project.cli run
```

This generates:

- `results/token_results.csv`
- `results/token_budget_sweep.csv`
- `results/token_summary.csv`
- `results/token_examples.csv`
- `results/late_signal_results.csv`
- `results/noisy_mixed_results.csv`
- `results/token_accuracy_chart.png`
- `results/token_budget_curve.png`

## Run Tests

```bash
cd /Users/tejashariharan/Downloads/cs439-final-project
PYTHONPATH=src python3 -m unittest tests/test_pipeline.py
```

## Notes

- The repo name is intentionally generic so the team can pivot project scope if
  needed without renaming the submission repository.
- The current code is modular enough to support replacing the synthetic
  benchmarks with a real dataset later.
