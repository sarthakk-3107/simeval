"""A/B test between two prompting variants on a held-out real subset.

Variant A: zero-shot system prompt
Variant B: few-shot with synthetic examples as in-context exemplars

Reports:
- accuracy on overall_grounded for each variant
- absolute lift
- bootstrap 95% CI for the lift (paired, since same samples seen by both variants)
- permutation p-value under H0: variants are equivalent

H0: few-shot (B) provides no improvement over zero-shot (A) on real queries.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import load_config, setup_logging

log = setup_logging()


def _paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    num_bootstrap: int,
    confidence_level: float,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap CI for mean(b) - mean(a) on paired samples."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(num_bootstrap)
    for i in range(num_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[i] = b[idx].mean() - a[idx].mean()
    alpha = (1 - confidence_level) / 2
    return float(np.quantile(diffs, alpha)), float(np.quantile(diffs, 1 - alpha))


def _paired_permutation_pvalue(
    a: np.ndarray, b: np.ndarray, num_perms: int = 5000, seed: int = 42
) -> float:
    """Two-sided paired permutation test on mean difference.

    Under H0 the sign of each (b_i - a_i) is random: permute by flipping signs.
    """
    rng = np.random.default_rng(seed)
    diffs = b - a
    observed = float(diffs.mean())
    n = len(diffs)
    null = np.empty(num_perms)
    for i in range(num_perms):
        signs = rng.choice([-1, 1], size=n)
        null[i] = float((signs * diffs).mean())
    p = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (num_perms + 1))
    return p


def run_ab_test(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    variant_a_label: str,
    variant_b_label: str,
    out_md: Path,
) -> dict:
    """Compare two evaluation DataFrames on the `overall_grounded` metric.

    Assumes df_a and df_b cover the same sample ids (paired).
    """
    cfg = load_config()["ab_test"]
    merged = df_a[["id", "overall_grounded"]].merge(
        df_b[["id", "overall_grounded"]], on="id", suffixes=("_a", "_b")
    )

    a = merged["overall_grounded_a"].astype(int).to_numpy()
    b = merged["overall_grounded_b"].astype(int).to_numpy()

    mean_a = float(a.mean())
    mean_b = float(b.mean())
    lift = mean_b - mean_a

    ci_lo, ci_hi = _paired_bootstrap_ci(
        a, b,
        num_bootstrap=cfg["num_bootstrap"],
        confidence_level=cfg["confidence_level"],
    )
    p_value = _paired_permutation_pvalue(a.astype(float), b.astype(float))

    # Also do tool_correct as a secondary metric
    merged_tool = df_a[["id", "tool_correct"]].merge(
        df_b[["id", "tool_correct"]], on="id", suffixes=("_a", "_b")
    )
    ta = merged_tool["tool_correct_a"].astype(int).to_numpy()
    tb = merged_tool["tool_correct_b"].astype(int).to_numpy()
    tool_lift = float(tb.mean() - ta.mean())
    tool_ci = _paired_bootstrap_ci(
        ta, tb,
        num_bootstrap=cfg["num_bootstrap"],
        confidence_level=cfg["confidence_level"],
    )

    result = {
        "n_samples": int(len(merged)),
        "variant_a": {"label": variant_a_label, "grounded_rate": mean_a, "tool_accuracy": float(ta.mean())},
        "variant_b": {"label": variant_b_label, "grounded_rate": mean_b, "tool_accuracy": float(tb.mean())},
        "grounded_lift": lift,
        "grounded_lift_ci_95": [ci_lo, ci_hi],
        "grounded_lift_p_value": p_value,
        "tool_accuracy_lift": tool_lift,
        "tool_accuracy_lift_ci_95": list(tool_ci),
        "null_hypothesis": f"{variant_b_label} provides no improvement over {variant_a_label} on overall_grounded",
        "reject_null_at_0.05": bool(p_value < 0.05),
    }

    # --- Markdown report ---
    lines = []
    lines.append("# A/B Test: Prompting Variants on Real-Data Holdout\n")
    lines.append(
        "**Null hypothesis (H0):** few-shot prompting with synthetic exemplars provides "
        "no improvement over zero-shot prompting on `overall_grounded` for real queries.\n"
    )
    lines.append(f"**Samples (held-out real queries):** {result['n_samples']}\n")

    lines.append("\n## Primary metric: overall_grounded\n")
    lines.append("| variant | grounded rate |")
    lines.append("|---------|---------------|")
    lines.append(f"| A ({variant_a_label}) | {mean_a:.3f} |")
    lines.append(f"| B ({variant_b_label}) | {mean_b:.3f} |")
    lines.append(f"\n- **Lift (B - A):** {lift:+.3f}")
    lines.append(f"- **95% bootstrap CI:** [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    lines.append(f"- **Paired permutation p-value:** {p_value:.4f}")
    lines.append(f"- **Reject H0 at α=0.05?** {'Yes' if p_value < 0.05 else 'No'}")

    lines.append("\n## Secondary metric: tool_correct\n")
    lines.append("| variant | tool accuracy |")
    lines.append("|---------|---------------|")
    lines.append(f"| A ({variant_a_label}) | {ta.mean():.3f} |")
    lines.append(f"| B ({variant_b_label}) | {tb.mean():.3f} |")
    lines.append(f"\n- **Lift (B - A):** {tool_lift:+.3f}")
    lines.append(f"- **95% bootstrap CI:** [{tool_ci[0]:+.3f}, {tool_ci[1]:+.3f}]")

    lines.append("\n## Interpretation\n")
    if p_value < 0.05:
        direction = "improves" if lift > 0 else "degrades"
        lines.append(
            f"We reject the null: few-shot prompting with synthetic exemplars **{direction}** "
            f"real-data grounding accuracy by {abs(lift)*100:.1f} percentage points "
            f"(95% CI [{ci_lo*100:+.1f}, {ci_hi*100:+.1f}] pp, p={p_value:.3f})."
        )
    else:
        lines.append(
            f"We fail to reject the null. Few-shot prompting with synthetic exemplars "
            f"does not produce a statistically significant change in grounding accuracy on real queries "
            f"(lift={lift:+.3f}, 95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}], p={p_value:.3f}). "
            f"With only n={result['n_samples']} held-out samples, this test is underpowered; "
            f"a real deployment would need a larger holdout to detect small effects."
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    (out_md.with_suffix(".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("Saved A/B test -> %s", out_md)
    return result
