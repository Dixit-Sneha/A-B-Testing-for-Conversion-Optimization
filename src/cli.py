from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.ab_testing import (
    bayesian_beta_binomial_test,
    required_sample_size_per_arm,
    simulate_ab_experiment,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run frequentist, Bayesian, and power-analysis A/B conversion testing."
    )
    parser.add_argument("--visitors-a", type=int, default=40_000)
    parser.add_argument("--rate-a", type=float, default=0.10)
    parser.add_argument("--visitors-b", type=int, default=40_000)
    parser.add_argument("--rate-b", type=float, default=0.12)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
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
    n_req = required_sample_size_per_arm(
        baseline_rate=args.rate_a,
        min_detectable_lift=max(0.005, args.rate_b - args.rate_a),
        alpha=args.alpha,
        power=args.power,
    )

    report = {
        "variant_a": asdict(arm_a),
        "variant_b": asdict(arm_b),
        "frequentist": {"z_statistic": z_stat, "p_value": p_val, "alpha": args.alpha},
        "bayesian": asdict(bayes),
        "power_analysis": {"required_visitors_per_arm": n_req, "target_power": args.power},
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ab_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"A: {arm_a.conversions}/{arm_a.visitors} ({arm_a.conversion_rate:.2%})")
    print(f"B: {arm_b.conversions}/{arm_b.visitors} ({arm_b.conversion_rate:.2%})")
    print(f"Z={z_stat:.3f}, p={p_val:.6f} | Bayesian P(B>A)={bayes.prob_b_beats_a:.4%}")
    print(f"Required sample size per arm (power={args.power:.0%}): {n_req}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
