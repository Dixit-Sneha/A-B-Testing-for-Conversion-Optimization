from __future__ import annotations

import pytest

from src.ab_testing import (
    proportion_wald_ci,
    proportion_wilson_ci,
    simulate_ab_experiment,
    two_proportion_z_test,
)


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


def test_simulate_ab_experiment_is_reproducible() -> None:
    a1, b1, z1, p1 = simulate_ab_experiment(seed=42)
    a2, b2, z2, p2 = simulate_ab_experiment(seed=42)
    assert a1 == a2
    assert b1 == b2
    assert z1 == z2
    assert p1 == p2
    assert b1.conversion_rate > a1.conversion_rate


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        proportion_wald_ci(10, 0)
    with pytest.raises(ValueError):
        proportion_wald_ci(11, 10)
    with pytest.raises(ValueError):
        two_proportion_z_test(1, 0, 1, 100)
