"""Builds the final REPORT.md tying every stage together."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .utils import REPORTS_DIR, setup_logging

log = setup_logging()


def build_report(
    n_synthetic: int,
    n_real: int,
    gap_json_path: Path,
    eval_csv_path: Path,
    ab_json_path: Path,
    out_md: Path,
) -> None:
    with open(gap_json_path, encoding="utf-8") as f:
        gap = json.load(f)
    with open(ab_json_path, encoding="utf-8") as f:
        ab = json.load(f)
    df = pd.read_csv(eval_csv_path)

    # Eval summary
    zero = df[df["variant"] == "zero_shot"]
    agg = (
        zero.groupby("source")
        .agg(
            n=("id", "count"),
            tool_acc=("tool_correct", "mean"),
            args_f1=("args_f1", "mean"),
            grounded=("overall_grounded", "mean"),
        )
        .round(3)
    )

    lines: list[str] = []
    lines.append("# SimEval — Final Report\n")
    lines.append(
        "Sim-to-real gap analysis and agentic evaluation for a visual assistant with 5 tools "
        "(`extract_receipt`, `split_bill`, `find_product_price`, `explain_ui_element`, "
        "`summarize_screen`).\n"
    )

    lines.append("## Dataset\n")
    lines.append(f"- Synthetic queries (GPT-4o, JSON-mode generation): **{n_synthetic}**")
    lines.append(f"- Real queries (hand-curated): **{n_real}**")

    lines.append("\n## 1. Sim-to-Real Gap Analysis\n")
    mmd = gap["mmd"]
    ks = gap["ks_query_length"]
    chi2 = gap["chi2_tool_distribution"]
    lines.append("| test | statistic | p-value | interpretation |")
    lines.append("|------|-----------|---------|----------------|")
    lines.append(
        f"| MMD² (RBF, median-heuristic σ, {mmd['num_permutations']} perms) | "
        f"{mmd['mmd_squared']:.4f} | {mmd['p_value']:.4f} | "
        f"{'significant distributional gap' if mmd['p_value'] < 0.05 else 'no significant gap'} |"
    )
    lines.append(
        f"| KS-test on query length | {ks['statistic']:.3f} | {ks['p_value']:.4f} | "
        f"synth mean = {ks['synthetic_mean_len']:.1f} words, real mean = {ks['real_mean_len']:.1f} |"
    )
    lines.append(
        f"| χ² on tool distribution | {chi2['chi2_statistic']:.3f} | {chi2['p_value']:.4f} | "
        f"dof = {chi2['degrees_of_freedom']} |"
    )
    lines.append("\n![Gap Charts](gap_charts.png)\n")

    lines.append("## 2. Agent Evaluation (zero-shot)\n")
    lines.append("Evaluator: `gpt-4o-mini` with tool-calling. Judge: `gpt-4o-mini` as LLM-as-Judge.\n")
    lines.append(agg.to_markdown())

    lines.append("\n\n## 3. Failure Taxonomy\n")
    lines.append("See [`failure_taxonomy.md`](failure_taxonomy.md) for full breakdown by domain, "
                 "complexity, expected tool, confusion pairs, and representative examples.\n")

    lines.append("## 4. A/B Test: Zero-shot vs Few-shot (synthetic exemplars)\n")
    lines.append(f"- **Holdout size:** {ab['n_samples']} real queries")
    lines.append(f"- **Variant A ({ab['variant_a']['label']}):** grounded = {ab['variant_a']['grounded_rate']:.3f}")
    lines.append(f"- **Variant B ({ab['variant_b']['label']}):** grounded = {ab['variant_b']['grounded_rate']:.3f}")
    lines.append(
        f"- **Lift:** {ab['grounded_lift']:+.3f}  |  "
        f"**95% CI:** [{ab['grounded_lift_ci_95'][0]:+.3f}, {ab['grounded_lift_ci_95'][1]:+.3f}]  |  "
        f"**p-value:** {ab['grounded_lift_p_value']:.4f}"
    )
    lines.append(f"- **Reject H0 at α=0.05?** {'Yes' if ab['reject_null_at_0.05'] else 'No'}")
    lines.append(f"\nFull report: [`ab_test.md`](ab_test.md)\n")

    lines.append("## 5. Reproducibility\n")
    lines.append("- Fixed seeds for generation (`generation.seed=42`), MMD permutations, "
                 "and bootstrap (`ab_test.num_bootstrap=1000`).")
    lines.append("- All API calls use `temperature=0.0` except synthetic-query generation (`0.9`).")
    lines.append("- Embedding cache at `data/embeddings.npz` avoids recomputation.")

    lines.append("\n## Files produced\n")
    lines.append("- `data/synthetic.jsonl` — generated synthetic queries")
    lines.append("- `data/real.jsonl` — hand-curated real queries")
    lines.append("- `reports/gap_analysis.json` — statistical gap metrics")
    lines.append("- `reports/gap_charts.png` — visual gap charts (PCA, histograms, distributions)")
    lines.append("- `reports/eval_results.csv` — per-sample agent + judge outputs")
    lines.append("- `reports/failure_taxonomy.md` — failure taxonomy")
    lines.append("- `reports/ab_test.md` — A/B test results")
    lines.append("- `reports/ab_test.json` — A/B test machine-readable results")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    log.info("Saved final report -> %s", out_md)
