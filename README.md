# Website A/B Testing for Conversion Optimization

An installable Python experimentation and statistical testing package evaluating conversion optimization across control (Variant A) and treatment (Variant B) arms using frequentist hypothesis testing, Bayesian Beta-Binomial inference, power/MDE sample sizing, and sequential stopping boundaries.

## Key Capabilities

- **Frequentist Confidence Intervals & Z-Testing**: Computes 95% Wald and Wilson score confidence intervals alongside one-sided two-proportion Z-tests (`src/ab_testing.py`).
- **Power Analysis & MDE Sample Sizing**: Calculates required sample size per arm for a given baseline conversion rate, minimum detectable lift, alpha, and statistical power (`required_sample_size_per_arm`).
- **Bayesian Beta-Binomial Evaluation**: Estimates posterior probability `P(p_B > p_A)` and expected conversion loss for each rollout decision (`bayesian_beta_binomial_test`).
- **Sample Ratio Mismatch (SRM) Audit**: Runs a chi-square goodness-of-fit check (`sample_ratio_mismatch_check`) against expected allocation splits before interpreting conversion lift.
- **Sequential Peeking Guard**: Implements O'Brien-Fleming interim stopping boundaries (`obrien_fleming_alpha_boundary`) to prevent Type I error inflation during continuous monitoring.
- **Reproducible CLI Pipeline (`ab-test`)**: Outputs frequentist, Bayesian, SRM, and power results to `outputs/ab_report.json` alongside publication-ready PNGs in `visuals/`. Note: the notebook uses `np.random.seed(1)` (`9.86%` vs `12.13%`), while `src.cli` defaults to `--seed 42` (`9.73%` vs `11.90%`, `Z = 9.892`, SRM `p = 1.0000`).

## Verified Notebook Results (`seed = 42`, `n = 40,000` per arm)

| Metric | Variant A (Control) | Variant B (Treatment) |
| --- | --- | --- |
| Visitors | 40,000 | 40,000 |
| Conversions | 3,943 | 4,853 |
| Observed Conversion Rate | 9.86% (`0.098575`) | 12.13% (`0.121325`) |
| 95% Wald Confidence Interval | `[9.57%, 10.15%]` | `[11.81%, 12.45%]` |

- **One-sided Two-Proportion Z-test:** `Z = 10.285`, `p < 0.0001` (reject `H0` at `alpha = 0.05`).
- **Sequential Batch Run (60 batches x 100 visitors/arm = 6,000 per arm):** Final observed conversion rates of `9.567%` (Variant A) and `11.900%` (Variant B), observed lift `+2.333%`, `Z = 4.13`, `p < 0.0001`.

## Project Structure

```text
A-B-Testing-for-Conversion-Optimization/
├── .github/workflows/ci.yml               # Ruff lint and pytest CI
├── src/
│   ├── ab_testing.py                      # Frequentist, Bayesian, Power/MDE & O'Brien-Fleming functions
│   └── cli.py                             # CLI pipeline generating JSON experiment reports
├── tests/test_ab_testing.py               # Unit and CLI tests
├── tests/test_ab_testing.py               # Unit and CLI integration tests
├── visuals/                               # Generated Wilson CI and O'Brien-Fleming sequential plots
├── Sneha_Dixit_AB_Website_Testing.ipynb   # Interactive analysis and visualization notebook
├── pyproject.toml                         # Installable package & tool config
├── requirements.txt
```

## Installation & Usage

```bash
python -m venv .venv
# Activate virtual environment, then:
pip install -e . pytest ruff

# Run CLI experiment report
python -m src.cli --visitors-a 40000 --rate-a 0.10 --visitors-b 40000 --rate-b 0.12 --output-dir outputs --visuals-dir visuals

# Verify code quality and tests
ruff check src/ tests/
python -m pytest tests/ -v
```

## Visuals

![A/B Conversion Rates with 95% Wilson Confidence Intervals](visuals/conversion_rates_ci.png)

![O'Brien-Fleming Sequential Peeking Boundaries](visuals/sequential_alpha_spending.png)
