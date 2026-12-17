from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ab_testing import (
    VariantSummary,
    bayesian_beta_binomial_test,
    obrien_fleming_alpha_boundary,
    required_sample_size_per_arm,
    sample_ratio_mismatch_check,
    simulate_ab_experiment,
)


def export_visuals(
    arm_a: VariantSummary,
    arm_b: VariantSummary,
    alpha: float,
    visuals_dir: Path,
) -> None:
    """Save conversion rate 95% CI bars and O'Brien-Fleming sequential alpha thresholds."""
    visuals_dir.mkdir(parents=True, exist_ok=True)

    # 1. Conversion Rate Bar Plot with 95% Wilson CIs
    fig1, ax1 = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    rates = [arm_a.conversion_rate * 100.0, arm_b.conversion_rate * 100.0]
    yerr_low = [
        (arm_a.conversion_rate - arm_a.ci_low) * 100.0,
        (arm_b.conversion_rate - arm_b.ci_low) * 100.0,
    ]
    yerr_high = [
        (arm_a.ci_high - arm_a.conversion_rate) * 100.0,
        (arm_b.ci_high - arm_b.conversion_rate) * 100.0,
    ]
    bars = ax1.bar(
        ["Control (Variant A)", "Treatment (Variant B)"],
        rates,
        yerr=[yerr_low, yerr_high],
        capsize=6,
        color=["#47443e", "#a8432a"],
        width=0.52,
    )
    for bar, r in zip(bars, rates, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.55,
            f"{r:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(rates) + 2.5)
    ax1.set_ylabel("Conversion Rate (%)")
    ax1.set_title("A/B Conversion Rates with 95% Wilson Confidence Intervals")
    ax1.grid(axis="y", alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(visuals_dir / "conversion_rates_ci.png", bbox_inches="tight")
    plt.close(fig1)

    # 2. O'Brien-Fleming Sequential Alpha Spending Boundary Curve
    fracs = np.linspace(0.2, 1.0, 9)
    boundaries = [obrien_fleming_alpha_boundary(float(f), overall_alpha=alpha) for f in fracs]
    fig2, ax2 = plt.subplots(figsize=(8.0, 4.2), dpi=150)
    ax2.plot(fracs * 100.0, boundaries, "o-", color="#a8432a", linewidth=2, label="O'Brien-Fleming p-threshold")
    ax2.axhline(alpha, color="#171715", linestyle="--", label=f"Fixed Horizon alpha={alpha:.2f}")
    ax2.set_xlabel("Information Fraction (% of Target Sample)")
    ax2.set_ylabel("One-Sided Stopping p-value")
    ax2.set_title("O'Brien-Fleming Sequential Peeking Boundaries")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig(visuals_dir / "sequential_alpha_spending.png", bbox_inches="tight")
    plt.close(fig2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run frequentist, Bayesian, SRM, and power-analysis A/B conversion testing."
    )
    parser.add_argument("--visitors-a", type=int, default=40_000)
    parser.add_argument("--rate-a", type=float, default=0.10)
    parser.add_argument("--visitors-b", type=int, default=40_000)
    parser.add_argument("--rate-b", type=float, default=0.12)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--visuals-dir", default="visuals")
    args = parser.parse_args(argv)

    arm_a, arm_b, z_stat, p_val = simulate_ab_experiment(
        visitors_a=args.visitors_a,
        true_rate_a=args.rate_a,
        visitors_b=args.visitors_b,
        true_rate_b=args.rate_b,
        seed=args.seed,
    )
    bayes = bayesian_beta_binomial_test(
        arm_a.conversions,
        arm_a.visitors,
        arm_b.conversions,
        arm_b.visitors,
        seed=args.seed,
    )
    srm = sample_ratio_mismatch_check(arm_a.visitors, arm_b.visitors)
    n_req = required_sample_size_per_arm(
        baseline_rate=args.rate_a,
        min_detectable_lift=max(0.005, args.rate_b - args.rate_a),
        alpha=args.alpha,
        power=args.power,
    )

    report = {
        "variant_a": asdict(arm_a),
        "variant_b": asdict(arm_b),
        "srm_check": asdict(srm),
        "frequentist": {"z_statistic": z_stat, "p_value": p_val, "alpha": args.alpha},
        "bayesian": asdict(bayes),
        "power_analysis": {"required_visitors_per_arm": n_req, "target_power": args.power},
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ab_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.visuals_dir:
        export_visuals(arm_a, arm_b, args.alpha, Path(args.visuals_dir))

    print(f"A: {arm_a.conversions}/{arm_a.visitors} ({arm_a.conversion_rate:.2%})")
    print(f"B: {arm_b.conversions}/{arm_b.visitors} ({arm_b.conversion_rate:.2%})")
    print(f"Z={z_stat:.3f}, p={p_val:.6f} | Bayesian P(B>A)={bayes.prob_b_beats_a:.4%}")
    print(f"SRM detected (alpha=0.001): {srm.srm_detected} (p={srm.p_value:.4f})")
    print(f"Required sample size per arm (power={args.power:.0%}): {n_req}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
