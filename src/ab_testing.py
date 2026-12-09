from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint, proportions_ztest


@dataclass(frozen=True)
class VariantSummary:
    name: str
    visitors: int
    conversions: int
    conversion_rate: float
    ci_low: float
    ci_high: float


def proportion_wald_ci(
    successes: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute sample proportion and two-sided Wald confidence interval."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if not (0 <= successes <= n):
        raise ValueError("successes must be between 0 and n.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")

    p_hat = successes / n
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / n))
    return p_hat, max(0.0, p_hat - z * se), min(1.0, p_hat + z * se)


def proportion_wilson_ci(
    successes: int,
    n: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute sample proportion and Wilson score interval (accurate near 0 or 1)."""
    if n <= 0:
        raise ValueError("Sample size n must be positive.")
    if not (0 <= successes <= n):
        raise ValueError("successes must be between 0 and n.")
    p_hat = successes / n
    low, high = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return p_hat, float(low), float(high)


def two_proportion_z_test(
    conversions_a: int,
    visitors_a: int,
    conversions_b: int,
    visitors_b: int,
    alternative: str = "larger",
) -> tuple[float, float]:
    """
    Run a two-proportion Z-test comparing Variant B against Variant A.
    With alternative='larger', tests H0: p_B <= p_A vs H1: p_B > p_A.
    """
    if visitors_a <= 0 or visitors_b <= 0:
        raise ValueError("Visitor counts must be positive.")
    count = np.array([conversions_b, conversions_a], dtype=int)
    nobs = np.array([visitors_b, visitors_a], dtype=int)
    z_stat, p_value = proportions_ztest(count, nobs, alternative=alternative)
    return float(z_stat), float(p_value)


def simulate_ab_experiment(
    visitors_a: int = 40_000,
    true_rate_a: float = 0.10,
    visitors_b: int = 40_000,
    true_rate_b: float = 0.12,
    seed: int = 42,
) -> tuple[VariantSummary, VariantSummary, float, float]:
    """Simulate a two-arm binomial A/B test and return summaries plus Z-test stats."""
    rng = np.random.default_rng(seed)
    conv_a = int(rng.binomial(visitors_a, true_rate_a))
    conv_b = int(rng.binomial(visitors_b, true_rate_b))

    p_a, low_a, high_a = proportion_wilson_ci(conv_a, visitors_a)
    p_b, low_b, high_b = proportion_wilson_ci(conv_b, visitors_b)
    z_stat, p_val = two_proportion_z_test(conv_a, visitors_a, conv_b, visitors_b)

    return (
        VariantSummary("A", visitors_a, conv_a, p_a, low_a, high_a),
        VariantSummary("B", visitors_b, conv_b, p_b, low_b, high_b),
        z_stat,
        p_val,
    )
