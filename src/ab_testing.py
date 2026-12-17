from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    proportion_confint,
    proportion_effectsize,
    proportions_ztest,
)


@dataclass(frozen=True)
class VariantSummary:
    name: str
    visitors: int
    conversions: int
    conversion_rate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class BayesianResult:
    prob_b_beats_a: float
    expected_loss_choosing_b: float
    expected_loss_choosing_a: float


@dataclass(frozen=True)
class SrmResult:
    observed_a: int
    observed_b: int
    expected_a: float
    expected_b: float
    chi2_stat: float
    p_value: float
    srm_detected: bool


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


def required_sample_size_per_arm(
    baseline_rate: float,
    min_detectable_lift: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "larger",
) -> int:
    """Compute minimum visitors per variant to detect min_detectable_lift at given power."""
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must be in (0, 1).")
    target_rate = baseline_rate + min_detectable_lift
    if not (0.0 < target_rate < 1.0):
        raise ValueError("baseline_rate + min_detectable_lift must be in (0, 1).")
    if not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        raise ValueError("alpha and power must be in (0, 1).")

    effect = float(proportion_effectsize(target_rate, baseline_rate))
    n_arm = NormalIndPower().solve_power(
        effect_size=effect,
        power=power,
        alpha=alpha,
        ratio=1.0,
        alternative=alternative,
    )
    return int(math.ceil(float(n_arm)))


def bayesian_beta_binomial_test(
    conversions_a: int,
    visitors_a: int,
    conversions_b: int,
    visitors_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    samples: int = 50_000,
    seed: int = 42,
) -> BayesianResult:
    """Estimate P(p_B > p_A) and expected conversion loss using Beta-Binomial posteriors."""
    if visitors_a <= 0 or visitors_b <= 0:
        raise ValueError("Visitor counts must be positive.")
    rng = np.random.default_rng(seed)
    post_a = rng.beta(prior_alpha + conversions_a, prior_beta + (visitors_a - conversions_a), samples)
    post_b = rng.beta(prior_alpha + conversions_b, prior_beta + (visitors_b - conversions_b), samples)
    diff = post_b - post_a
    prob_b = float(np.mean(diff > 0.0))
    loss_b = float(np.mean(np.maximum(post_a - post_b, 0.0)))
    loss_a = float(np.mean(np.maximum(post_b - post_a, 0.0)))
    return BayesianResult(
        prob_b_beats_a=prob_b,
        expected_loss_choosing_b=loss_b,
        expected_loss_choosing_a=loss_a,
    )


def obrien_fleming_alpha_boundary(
    info_fraction: float,
    overall_alpha: float = 0.05,
) -> float:
    """
    Compute O'Brien-Fleming one-sided p-value stopping threshold at interim fraction t in (0, 1].
    Early interim looks require much stricter significance to control family-wise Type I error.
    """
    if not (0.0 < info_fraction <= 1.0):
        raise ValueError("info_fraction must be in (0, 1].")
    if not (0.0 < overall_alpha < 1.0):
        raise ValueError("overall_alpha must be in (0, 1).")
    z_final = float(stats.norm.ppf(1.0 - overall_alpha))
    z_boundary = z_final / math.sqrt(info_fraction)
    return float(stats.norm.sf(z_boundary))


def sample_ratio_mismatch_check(
    visitors_a: int,
    visitors_b: int,
    expected_ratio_a: float = 0.5,
    alpha: float = 0.001,
) -> SrmResult:
    """Test whether traffic split deviates significantly from intended randomization ratio."""
    if visitors_a <= 0 or visitors_b <= 0:
        raise ValueError("Visitor counts must be positive.")
    if not (0.0 < expected_ratio_a < 1.0):
        raise ValueError("expected_ratio_a must be in (0, 1).")

    total = visitors_a + visitors_b
    exp_a = total * expected_ratio_a
    exp_b = total * (1.0 - expected_ratio_a)
    chi2_stat, p_val = stats.chisquare([visitors_a, visitors_b], f_exp=[exp_a, exp_b])
    return SrmResult(
        observed_a=visitors_a,
        observed_b=visitors_b,
        expected_a=float(exp_a),
        expected_b=float(exp_b),
        chi2_stat=float(chi2_stat),
        p_value=float(p_val),
        srm_detected=bool(float(p_val) < alpha),
    )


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
