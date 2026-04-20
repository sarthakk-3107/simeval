"""Sim-to-real distributional gap analysis.

Implements:
- Maximum Mean Discrepancy (MMD) with Gaussian RBF kernel and permutation test
- Kolmogorov-Smirnov test on query-length distributions
- Chi-square test on tool-call frequency distributions
- Embedding-space visualization via UMAP-like 2D projection (PCA fallback)

References:
- Gretton et al. (2012). A Kernel Two-Sample Test. JMLR 13.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA

from .utils import load_config, setup_logging

log = setup_logging()


# ---------------------------------------------------------------------------
# MMD
# ---------------------------------------------------------------------------
def _rbf_kernel_matrix(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    """Compute the Gaussian RBF kernel matrix K(X, Y)."""
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y
    xx = np.sum(X * X, axis=1)[:, None]
    yy = np.sum(Y * Y, axis=1)[None, :]
    xy = X @ Y.T
    dists_sq = xx + yy - 2 * xy
    dists_sq = np.maximum(dists_sq, 0.0)
    return np.exp(-dists_sq / (2 * sigma**2))


def _median_heuristic_sigma(X: np.ndarray, Y: np.ndarray) -> float:
    """Median pairwise distance heuristic for RBF bandwidth."""
    Z = np.vstack([X, Y])
    # subsample for speed when large
    if Z.shape[0] > 500:
        rng = np.random.default_rng(0)
        idx = rng.choice(Z.shape[0], size=500, replace=False)
        Z = Z[idx]
    diffs = Z[:, None, :] - Z[None, :, :]
    dists = np.sqrt(np.sum(diffs**2, axis=-1))
    # upper triangle, exclude diagonal
    iu = np.triu_indices(Z.shape[0], k=1)
    med = float(np.median(dists[iu]))
    return max(med, 1e-6)


def mmd_squared_unbiased(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """Unbiased estimate of MMD^2 with RBF kernel (Gretton et al. 2012)."""
    m = X.shape[0]
    n = Y.shape[0]
    Kxx = _rbf_kernel_matrix(X, X, sigma)
    Kyy = _rbf_kernel_matrix(Y, Y, sigma)
    Kxy = _rbf_kernel_matrix(X, Y, sigma)
    # Remove diagonals for the unbiased estimator
    sum_xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
    sum_yy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
    sum_xy = Kxy.sum() / (m * n)
    return float(sum_xx + sum_yy - 2 * sum_xy)


def mmd_permutation_test(
    X: np.ndarray,
    Y: np.ndarray,
    num_permutations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Permutation test for MMD^2. Returns statistic, p-value, null distribution."""
    sigma = _median_heuristic_sigma(X, Y)
    observed = mmd_squared_unbiased(X, Y, sigma)

    combined = np.vstack([X, Y])
    m = X.shape[0]
    rng = np.random.default_rng(seed)
    null_stats = np.empty(num_permutations, dtype=np.float64)

    for i in range(num_permutations):
        perm = rng.permutation(combined.shape[0])
        X_perm = combined[perm[:m]]
        Y_perm = combined[perm[m:]]
        null_stats[i] = mmd_squared_unbiased(X_perm, Y_perm, sigma)

    # one-sided p-value
    p_value = float((np.sum(null_stats >= observed) + 1) / (num_permutations + 1))

    return {
        "mmd_squared": observed,
        "p_value": p_value,
        "num_permutations": num_permutations,
        "sigma": sigma,
        "null_mean": float(null_stats.mean()),
        "null_std": float(null_stats.std()),
    }


# ---------------------------------------------------------------------------
# KS-test on query lengths
# ---------------------------------------------------------------------------
def ks_test_query_lengths(
    synthetic_queries: list[str], real_queries: list[str]
) -> dict[str, Any]:
    syn_lens = np.array([len(q.split()) for q in synthetic_queries])
    real_lens = np.array([len(q.split()) for q in real_queries])
    ks = stats.ks_2samp(syn_lens, real_lens)
    return {
        "statistic": float(ks.statistic),
        "p_value": float(ks.pvalue),
        "synthetic_mean_len": float(syn_lens.mean()),
        "real_mean_len": float(real_lens.mean()),
        "synthetic_std_len": float(syn_lens.std()),
        "real_std_len": float(real_lens.std()),
    }


# ---------------------------------------------------------------------------
# Chi-square on tool-call distributions
# ---------------------------------------------------------------------------
def chi_square_tool_distribution(
    synthetic_records: list[dict], real_records: list[dict]
) -> dict[str, Any]:
    tools = sorted({r["expected_tool"] for r in synthetic_records + real_records})
    syn_counts = np.array([sum(1 for r in synthetic_records if r["expected_tool"] == t) for t in tools])
    real_counts = np.array([sum(1 for r in real_records if r["expected_tool"] == t) for t in tools])

    # Build 2xK contingency table; add 1 to avoid zero expected frequencies (continuity)
    table = np.vstack([syn_counts, real_counts]) + 1
    chi2, p, dof, expected = stats.chi2_contingency(table)

    return {
        "chi2_statistic": float(chi2),
        "p_value": float(p),
        "degrees_of_freedom": int(dof),
        "tools": tools,
        "synthetic_counts": syn_counts.tolist(),
        "real_counts": real_counts.tolist(),
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_gap_visualizations(
    synth_emb: np.ndarray,
    real_emb: np.ndarray,
    synthetic_records: list[dict],
    real_records: list[dict],
    out_path: Path,
) -> None:
    """Produce a 2x2 grid: PCA scatter, length histograms, tool distributions, MMD null dist."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (1) PCA scatter
    pca = PCA(n_components=2, random_state=42)
    all_emb = np.vstack([synth_emb, real_emb])
    proj = pca.fit_transform(all_emb)
    n_syn = synth_emb.shape[0]
    axes[0, 0].scatter(proj[:n_syn, 0], proj[:n_syn, 1], alpha=0.5, s=18, label="synthetic", color="#4C72B0")
    axes[0, 0].scatter(proj[n_syn:, 0], proj[n_syn:, 1], alpha=0.8, s=30, label="real", color="#DD8452", marker="^")
    axes[0, 0].set_title("Query embeddings (PCA 2D)")
    axes[0, 0].set_xlabel("PC1")
    axes[0, 0].set_ylabel("PC2")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # (2) Query length histograms
    syn_lens = [len(r["query"].split()) for r in synthetic_records]
    real_lens = [len(r["query"].split()) for r in real_records]
    max_len = max(max(syn_lens), max(real_lens))
    bins = np.arange(0, max_len + 3)
    axes[0, 1].hist(syn_lens, bins=bins, alpha=0.6, label="synthetic", color="#4C72B0", density=True)
    axes[0, 1].hist(real_lens, bins=bins, alpha=0.6, label="real", color="#DD8452", density=True)
    axes[0, 1].set_title("Query length distribution (words)")
    axes[0, 1].set_xlabel("words per query")
    axes[0, 1].set_ylabel("density")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # (3) Tool distribution
    tools = sorted({r["expected_tool"] for r in synthetic_records + real_records})
    syn_prop = [sum(1 for r in synthetic_records if r["expected_tool"] == t) / len(synthetic_records) for t in tools]
    real_prop = [sum(1 for r in real_records if r["expected_tool"] == t) / len(real_records) for t in tools]
    x = np.arange(len(tools))
    width = 0.38
    axes[1, 0].bar(x - width / 2, syn_prop, width, label="synthetic", color="#4C72B0")
    axes[1, 0].bar(x + width / 2, real_prop, width, label="real", color="#DD8452")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(tools, rotation=25, ha="right")
    axes[1, 0].set_title("Tool-call frequency (proportion)")
    axes[1, 0].set_ylabel("proportion")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3, axis="y")

    # (4) Complexity distribution
    complexities = ["simple", "medium", "complex"]
    syn_c = [sum(1 for r in synthetic_records if r.get("complexity") == c) / len(synthetic_records) for c in complexities]
    real_c = [sum(1 for r in real_records if r.get("complexity") == c) / len(real_records) for c in complexities]
    x = np.arange(len(complexities))
    axes[1, 1].bar(x - width / 2, syn_c, width, label="synthetic", color="#4C72B0")
    axes[1, 1].bar(x + width / 2, real_c, width, label="real", color="#DD8452")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(complexities)
    axes[1, 1].set_title("Query complexity distribution")
    axes[1, 1].set_ylabel("proportion")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3, axis="y")

    fig.suptitle("Sim-to-Real Gap: Synthetic vs Hand-Curated Real Queries", fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved gap charts -> %s", out_path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_gap_analysis(
    synthetic_records: list[dict],
    real_records: list[dict],
    synth_emb: np.ndarray,
    real_emb: np.ndarray,
    out_json: Path,
    out_png: Path,
) -> dict[str, Any]:
    cfg = load_config()["statistics"]

    log.info("Running MMD permutation test (%d perms)...", cfg["mmd_permutations"])
    mmd = mmd_permutation_test(
        synth_emb, real_emb,
        num_permutations=cfg["mmd_permutations"],
        seed=cfg["random_seed"],
    )

    log.info("Running KS-test on query lengths...")
    ks = ks_test_query_lengths(
        [r["query"] for r in synthetic_records],
        [r["query"] for r in real_records],
    )

    log.info("Running chi-square on tool distributions...")
    chi2 = chi_square_tool_distribution(synthetic_records, real_records)

    results = {
        "n_synthetic": len(synthetic_records),
        "n_real": len(real_records),
        "mmd": mmd,
        "ks_query_length": ks,
        "chi2_tool_distribution": chi2,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info("Saved gap JSON -> %s", out_json)

    plot_gap_visualizations(synth_emb, real_emb, synthetic_records, real_records, out_png)
    return results
