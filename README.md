# Website A/B Testing for Conversion Optimization

A Python statistical experimentation project evaluating whether a redesigned checkout funnel (Variant B) improves conversion rates over an existing baseline (Variant A) using confidence intervals, two-proportion Z-testing, and sequential batch simulation.

## Project Overview

This project combines a reproducible statistical analysis notebook (`Sneha_Dixit_AB_Website_Testing.ipynb`) with a tested Python module (`src/ab_testing.py`) covering:

- **Binomial Traffic Simulation**: Simulates 40,000 visitors per variant (`p_A = 0.10`, `p_B = 0.12`, `np.random.seed(42)`).
- **Confidence Intervals**: Computes 95% Wald and Wilson score confidence intervals for variant conversion rates.
- **Hypothesis Testing**: Runs a one-sided two-proportion Z-test (`H0: p_B <= p_A` vs `H1: p_B > p_A`) via `statsmodels.stats.proportion.proportions_ztest`.
- **Sequential Batch Monitoring**: Simulates 60 sequential batches of 100 visitors per arm to inspect how conversion lift and unadjusted p-values stabilize as sample size grows.

## Verified Notebook Results (`seed = 42`, `n = 40,000` per arm)

| Metric | Variant A (Control) | Variant B (Treatment) |
| --- | --- | --- |
| Visitors | 40,000 | 40,000 |
| Conversions | 3,943 | 4,853 |
| Observed Conversion Rate | 9.86% (`0.098575`) | 12.13% (`0.121325`) |
| 95% Wald Confidence Interval | `[9.57%, 10.15%]` | `[11.81%, 12.45%]` |

- **One-sided Two-Proportion Z-test:** `Z = 10.285`, `p < 0.0001` (reject `H0` at `alpha = 0.05`).
- **Sequential Batch Run (60 batches x 100 visitors/arm = 6,000 per arm):** Final observed conversion rates of `9.567%` (Variant A) and `11.900%` (Variant B), observed lift `+2.333%`, `Z = 4.13`, `p < 0.0001`.

## Methodological Notes & Limitations

- **Fixed-Horizon vs. Sequential Peeking**: Evaluating a fixed `alpha = 0.05` threshold after every batch inflates Type I error (false positive rate) when used as an early-stopping rule. Production sequential testing should use pre-registered sample sizes, alpha-spending functions (e.g., O'Brien-Fleming), or always-valid p-values.
- **Simulated Data**: Outcomes are generated synthetically via binomial sampling rather than observed production telemetry.

## Repository Structure

```text
A-B-Testing-for-Conversion-Optimization/
├── .github/workflows/ci.yml               # Ruff lint and pytest CI
├── src/ab_testing.py                      # Reusable CI, Z-test, and simulation functions
├── tests/test_ab_testing.py               # Unit tests for CIs, Z-test, and reproducibility
├── Sneha_Dixit_AB_Website_Testing.ipynb   # Interactive analysis and visualization notebook
├── requirements.txt
└── README.md
```

## Setup & Verification

```bash
python -m venv .venv
# Activate virtual environment, then:
pip install -r requirements.txt pytest ruff
ruff check src/ tests/
pytest tests/ -v
```

To open and run the notebook:

```bash
jupyter notebook Sneha_Dixit_AB_Website_Testing.ipynb
```
