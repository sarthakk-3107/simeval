"""Evaluation orchestrator.

Runs the agent on both synthetic and real samples, judges outputs, and saves
per-sample results to reports/eval_results.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .agent import make_client, run_agent_on_query
from .judge import judge_sample
from .utils import setup_logging

log = setup_logging()


def evaluate(
    records: list[dict],
    out_csv: Path,
    few_shot_examples: list[dict] | None = None,
    label: str = "zero_shot",
) -> pd.DataFrame:
    """Run agent + judge on all records, save CSV, return DataFrame."""
    client = make_client()
    rows: list[dict] = []

    for rec in tqdm(records, desc=f"Evaluating ({label})"):
        agent_out = run_agent_on_query(
            client,
            rec["query"],
            few_shot_examples=few_shot_examples,
        )
        judgment = judge_sample(
            client,
            query=rec["query"],
            expected_tool=rec["expected_tool"],
            expected_args=rec["expected_args"],
            predicted_tool=agent_out["tool"],
            predicted_args=agent_out["args"],
        )
        rows.append(
            {
                "id": rec["id"],
                "source": rec.get("source", "real"),
                "domain": rec.get("domain", ""),
                "complexity": rec.get("complexity", ""),
                "query": rec["query"],
                "expected_tool": rec["expected_tool"],
                "predicted_tool": agent_out["tool"],
                "agent_error": agent_out.get("error"),
                "tool_correct": judgment["tool_correct"],
                "args_f1": judgment["args_f1"],
                "args_reasonable": judgment["args_reasonable"],
                "overall_grounded": judgment["overall_grounded"],
                "judge_rationale": judgment["judge_rationale"],
                "variant": label,
            }
        )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info(
        "[%s] tool_acc=%.3f args_f1=%.3f grounded=%.3f",
        label,
        df["tool_correct"].mean(),
        df["args_f1"].mean(),
        df["overall_grounded"].mean(),
    )
    log.info("Saved eval results -> %s", out_csv)
    return df
