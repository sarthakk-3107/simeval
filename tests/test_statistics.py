"""Sanity tests for the statistical code.

Run with: pytest tests/
"""
from __future__ import annotations

import numpy as np

from simeval.ab_test import _paired_bootstrap_ci, _paired_permutation_pvalue
from simeval.gap_analysis import (
    chi_square_tool_distribution,
    ks_test_query_lengths,
    mmd_permutation_test,
    mmd_squared_unbiased,
)


def test_mmd_zero_when_same_distribution():
    """MMD^2 should be near zero and p-value should be large when X and Y are from the same distribution."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 8))
    Y = rng.standard_normal((60, 8))
    result = mmd_permutation_test(X, Y, num_permutations=200, seed=1)
    assert abs(result["mmd_squared"]) < 0.05, f"MMD^2 should be small, got {result['mmd_squared']}"
    assert result["p_value"] > 0.05, f"p-value should be > 0.05 for same dist, got {result['p_value']}"


def test_mmd_detects_different_distributions():
    """MMD^2 should reject null when distributions differ clearly."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 8))
    Y = rng.standard_normal((60, 8)) + 2.0  # shifted mean
    result = mmd_permutation_test(X, Y, num_permutations=200, seed=1)
    assert result["mmd_squared"] > 0.1, f"MMD^2 should be large, got {result['mmd_squared']}"
    assert result["p_value"] < 0.05, f"p-value should be < 0.05, got {result['p_value']}"


def test_mmd_unbiased_symmetric():
    """MMD should be (approximately) symmetric: MMD(X,Y) ~ MMD(Y,X)."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((30, 5))
    Y = rng.standard_normal((30, 5)) + 0.5
    m1 = mmd_squared_unbiased(X, Y, sigma=1.0)
    m2 = mmd_squared_unbiased(Y, X, sigma=1.0)
    assert abs(m1 - m2) < 1e-6


def test_ks_test_same_length_dist():
    """KS should give high p-value when query lengths are similar."""
    syn = ["hi there how are you"] * 20
    real = ["hi there how are you"] * 20
    result = ks_test_query_lengths(syn, real)
    assert result["p_value"] > 0.5


def test_ks_test_different_length_dist():
    """KS should reject when lengths differ clearly."""
    syn = ["a b c"] * 20
    real = ["this is a much much longer sentence with many more words indeed"] * 20
    result = ks_test_query_lengths(syn, real)
    assert result["p_value"] < 0.05


def test_chi_square_balanced():
    syn_records = [{"expected_tool": "a"}] * 10 + [{"expected_tool": "b"}] * 10
    real_records = [{"expected_tool": "a"}] * 10 + [{"expected_tool": "b"}] * 10
    result = chi_square_tool_distribution(syn_records, real_records)
    assert result["p_value"] > 0.5


def test_chi_square_imbalanced():
    syn_records = [{"expected_tool": "a"}] * 30 + [{"expected_tool": "b"}] * 2
    real_records = [{"expected_tool": "a"}] * 2 + [{"expected_tool": "b"}] * 30
    result = chi_square_tool_distribution(syn_records, real_records)
    assert result["p_value"] < 0.01


def test_bootstrap_ci_contains_true_mean_diff():
    """Bootstrap CI should cover the true difference most of the time."""
    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.5, size=100)
    b = rng.binomial(1, 0.7, size=100)
    lo, hi = _paired_bootstrap_ci(a, b, num_bootstrap=500, confidence_level=0.95, seed=1)
    true_diff = b.mean() - a.mean()
    assert lo <= true_diff <= hi


def test_permutation_pvalue_large_when_no_effect():
    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.5, size=50).astype(float)
    b = rng.binomial(1, 0.5, size=50).astype(float)
    p = _paired_permutation_pvalue(a, b, num_perms=500, seed=1)
    assert p > 0.1


def test_permutation_pvalue_small_with_effect():
    rng = np.random.default_rng(0)
    a = np.zeros(50)
    b = np.ones(50)
    p = _paired_permutation_pvalue(a, b, num_perms=500, seed=1)
    assert p < 0.05
