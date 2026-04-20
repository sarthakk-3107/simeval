"""Failure taxonomy: cluster agent failures by domain, complexity, and tool.

Produces a markdown report with failure rates broken down across multiple axes
plus representative failure examples.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import setup_logging

log = setup_logging()


def _fmt_pct(num: float, denom: float) -> str:
    if denom == 0:
        return "n/a"
    return f"{num / denom * 100:5.1f}%  ({int(num)}/{int(denom)})"


def build_failure_taxonomy(df: pd.DataFrame, out_md: Path) -> None:
    """Build a markdown failure taxonomy from the eval DataFrame."""
    # Use only real-data rows and only the zero-shot variant for the canonical
    # taxonomy, since that represents "how does the agent do on real queries
    # without any help from synthetic exemplars?"
    real = df[(df["source"] == "real") & (df["variant"] == "zero_shot")]

    lines: list[str] = []
    lines.append("# Failure Taxonomy\n")
    lines.append(
        "Agent failures on the real-data subset (zero-shot variant), broken down by "
        "multiple axes. A \"failure\" here means `overall_grounded == False`.\n"
    )

    n_total = len(real)
    n_fail = int((~real["overall_grounded"]).sum())
    lines.append(f"**Total real samples:** {n_total}  |  **Failures:** {n_fail}  ({n_fail/max(n_total,1)*100:.1f}%)\n")

    # By domain
    lines.append("\n## Failures by domain\n")
    lines.append("| domain | failure rate |")
    lines.append("|--------|--------------|")
    for dom, sub in real.groupby("domain"):
        fails = int((~sub["overall_grounded"]).sum())
        lines.append(f"| {dom} | {_fmt_pct(fails, len(sub))} |")

    # By complexity
    lines.append("\n## Failures by complexity\n")
    lines.append("| complexity | failure rate |")
    lines.append("|-----------|--------------|")
    for cx, sub in real.groupby("complexity"):
        fails = int((~sub["overall_grounded"]).sum())
        lines.append(f"| {cx} | {_fmt_pct(fails, len(sub))} |")

    # By expected tool
    lines.append("\n## Failures by expected tool\n")
    lines.append("| expected_tool | failure rate |")
    lines.append("|--------------|--------------|")
    for tool, sub in real.groupby("expected_tool"):
        fails = int((~sub["overall_grounded"]).sum())
        lines.append(f"| {tool} | {_fmt_pct(fails, len(sub))} |")

    # Wrong-tool confusion pairs
    lines.append("\n## Most common wrong-tool confusions\n")
    wrong = real[~real["tool_correct"]]
    if len(wrong) == 0:
        lines.append("_No wrong-tool errors on real data._")
    else:
        confusion = (
            wrong.groupby(["expected_tool", "predicted_tool"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        lines.append("| expected | predicted | count |")
        lines.append("|----------|-----------|-------|")
        for _, row in confusion.iterrows():
            lines.append(f"| {row['expected_tool']} | {row['predicted_tool']} | {row['count']} |")

    # Representative examples
    lines.append("\n## Representative failures\n")
    fails_df = real[~real["overall_grounded"]].head(5)
    if len(fails_df) == 0:
        lines.append("_No failures on real data._")
    else:
        for i, (_, row) in enumerate(fails_df.iterrows(), 1):
            lines.append(f"\n### Failure {i}: `{row['id']}` ({row['domain']}, {row['complexity']})")
            lines.append(f"- **Query:** {row['query']}")
            lines.append(f"- **Expected tool:** `{row['expected_tool']}`")
            lines.append(f"- **Predicted tool:** `{row['predicted_tool']}`")
            lines.append(f"- **Args F1:** {row['args_f1']:.2f}")
            lines.append(f"- **Judge rationale:** {row['judge_rationale']}")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    log.info("Saved failure taxonomy -> %s", out_md)
