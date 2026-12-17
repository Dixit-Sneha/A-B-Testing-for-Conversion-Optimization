from __future__ import annotations

import json
import pathlib

import pytest

from src.ab_testing import (
    bayesian_beta_binomial_test,
    obrien_fleming_alpha_boundary,
    proportion_wald_ci,
    proportion_wilson_ci,
    required_sample_size_per_arm,
    sample_ratio_mismatch_check,
    simulate_ab_experiment,
    two_proportion_z_test,
)
from src.cli import main as cli_main


def test_wald_and_wilson_ci_match_known_values() -> None:
    p_wald, low_w, high_w = proportion_wald_ci(3943, 40_000)
    p_wilson, low_wi, high_wi = proportion_wilson_ci(3943, 40_000)

    assert p_wald == pytest.approx(0.098575)
    assert p_wilson == pytest.approx(0.098575)
    assert low_w == pytest.approx(0.095654, abs=1e-4)
    assert high_w == pytest.approx(0.101496, abs=1e-4)
    assert 0.0 <= low_wi < p_wilson < high_wi <= 1.0


def test_two_proportion_z_test_detects_notebook_lift() -> None:
    z_stat, p_val = two_proportion_z_test(3943, 40_000, 4853, 40_000, alternative="larger")
    assert z_stat == pytest.approx(10.285, abs=1e-2)
    assert p_val < 1e-20


def test_power_bayesian_and_obrien_fleming() -> None:
    n_req = required_sample_size_per_arm(0.10, 0.02, alpha=0.05, power=0.80)
    assert 2_500 <= n_req <= 4_000

    bayes = bayesian_beta_binomial_test(3943, 40_000, 4853, 40_000)
    assert bayes.prob_b_beats_a > 0.999
    assert bayes.expected_loss_choosing_b < 1e-5

    early = obrien_fleming_alpha_boundary(0.25, overall_alpha=0.05)
    mid = obrien_fleming_alpha_boundary(0.50, overall_alpha=0.05)
    final = obrien_fleming_alpha_boundary(1.00, overall_alpha=0.05)
    assert early < mid < final == pytest.approx(0.05, abs=1e-6)


def test_simulate_ab_experiment_is_reproducible() -> None:
    a1, b1, z1, p1 = simulate_ab_experiment(seed=42)
    a2, b2, z2, p2 = simulate_ab_experiment(seed=42)
    assert a1 == a2
    assert b1 == b2
    assert z1 == z2
    assert p1 == p2
    assert b1.conversion_rate > a1.conversion_rate


def test_sample_ratio_mismatch_check_detects_imbalance() -> None:
    ok = sample_ratio_mismatch_check(40_050, 39_950)
    assert ok.srm_detected is False
    assert ok.p_value > 0.05

    bad = sample_ratio_mismatch_check(40_000, 37_500)
    assert bad.srm_detected is True
    assert bad.p_value < 0.001


def test_cli_generates_json_report_and_visuals(tmp_path: pathlib.Path) -> None:
    out_dir = tmp_path / "out"
    vis_dir = tmp_path / "visuals"
    rc = cli_main(["--output-dir", str(out_dir), "--visuals-dir", str(vis_dir)])
    assert rc == 0
    report = json.loads((out_dir / "ab_report.json").read_text(encoding="utf-8"))
    assert report["frequentist"]["p_value"] < 0.05
    assert report["bayesian"]["prob_b_beats_a"] > 0.99
    assert report["srm_check"]["srm_detected"] is False
    assert (vis_dir / "conversion_rates_ci.png").exists()
    assert (vis_dir / "sequential_alpha_spending.png").exists()


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        proportion_wald_ci(10, 0)
    with pytest.raises(ValueError):
        proportion_wald_ci(11, 10)
    with pytest.raises(ValueError):
        two_proportion_z_test(1, 0, 1, 100)
