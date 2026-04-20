"""SimEval: single-command pipeline.

Usage:
    python run.py              # full pipeline
    python run.py --skip-gen   # reuse existing data/synthetic.jsonl
    python run.py --dry-run    # test scaffolding with zero API calls

Pipeline stages:
  1. Generate synthetic queries      (GPT-4o, JSON mode)
  2. Embed synthetic + real queries  (text-embedding-3-small, cached)
  3. Sim-to-real gap analysis        (MMD permutation test, KS, χ²)
  4. Agent evaluation — zero-shot    (gpt-4o-mini tool-calling + LLM judge)
  5. Agent evaluation — few-shot     (same, with 5 synthetic exemplars)
  6. Failure taxonomy
  7. A/B test with bootstrap CIs + permutation p-value
  8. Final REPORT.md
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from simeval import ab_test as ab_module
from simeval import evaluate as eval_module
from simeval import failure_analysis, gap_analysis, generate, report
from simeval.embed import embed_texts
from simeval.utils import (
    DATA_DIR,
    REPORTS_DIR,
    ensure_reports_dir,
    load_config,
    load_env,
    read_jsonl,
    setup_logging,
    write_jsonl,
)

log = setup_logging()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SimEval pipeline")
    p.add_argument("--skip-gen", action="store_true",
                   help="Reuse existing data/synthetic.jsonl instead of regenerating")
    p.add_argument("--skip-eval", action="store_true",
                   help="Reuse existing reports/eval_results.csv (debugging only)")
    p.add_argument("--dry-run", action="store_true",
                   help="Run with no API calls; uses only real.jsonl and synthetic stub")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_reports_dir()
    t0 = time.time()

    # ---- verify API key upfront unless dry-run ----
    if not args.dry_run:
        try:
            load_env()
        except RuntimeError as e:
            log.error(str(e))
            return 1

    config = load_config()
    synth_path = DATA_DIR / "synthetic.jsonl"
    real_path = DATA_DIR / "real.jsonl"
    real_records = read_jsonl(real_path)
    for r in real_records:
        r.setdefault("source", "real")
    log.info("Loaded %d real queries", len(real_records))

    # ---- Stage 1: synthetic generation ----
    if args.dry_run:
        log.warning("[DRY RUN] Creating a 10-row synthetic stub (no API call)")
        stub = [
            {
                "id": f"synth_{i:04d}",
                "query": f"synthetic stub query #{i}",
                "domain": "receipt",
                "expected_tool": "extract_receipt",
                "expected_args": {"currency": "USD"},
                "complexity": "simple",
                "source": "synthetic",
            }
            for i in range(1, 11)
        ]
        write_jsonl(synth_path, stub)
    elif args.skip_gen and synth_path.exists():
        log.info("--skip-gen set and %s exists; reusing", synth_path)
    else:
        log.info("=== Stage 1: generating synthetic queries ===")
        generate.run()

    synthetic_records = read_jsonl(synth_path)
    for r in synthetic_records:
        r.setdefault("source", "synthetic")
    log.info("Synthetic dataset: %d queries", len(synthetic_records))

    # ---- Stage 2: embeddings ----
    log.info("=== Stage 2: embedding queries ===")
    if args.dry_run:
        import numpy as np
        rng = np.random.default_rng(0)
        synth_emb = rng.standard_normal((len(synthetic_records), 32)).astype("float32")
        real_emb = rng.standard_normal((len(real_records), 32)).astype("float32")
    else:
        synth_emb = embed_texts([r["query"] for r in synthetic_records])
        real_emb = embed_texts([r["query"] for r in real_records])

    # ---- Stage 3: gap analysis ----
    log.info("=== Stage 3: sim-to-real gap analysis ===")
    gap_json = REPORTS_DIR / "gap_analysis.json"
    gap_png = REPORTS_DIR / "gap_charts.png"
    gap_analysis.run_gap_analysis(
        synthetic_records, real_records, synth_emb, real_emb, gap_json, gap_png
    )

    # ---- Stage 4 & 5: agent evaluation (paired on real queries) ----
    # We hold out a real-query subset, evaluate BOTH variants on the SAME holdout
    # so the A/B test is properly paired.
    holdout_size = config["evaluation"]["holdout_size"]
    random.seed(42)
    shuffled_real = list(real_records)
    random.shuffle(shuffled_real)
    real_holdout = shuffled_real[:holdout_size]
    log.info("Held out %d real queries for A/B test", len(real_holdout))

    # For the eval CSV we run zero-shot on: synthetic + all real
    # few-shot only on: real_holdout
    eval_csv = REPORTS_DIR / "eval_results.csv"

    if args.dry_run:
        log.warning("[DRY RUN] Skipping actual agent/judge API calls; fabricating eval CSV")
        import pandas as pd
        rows = []
        for r in synthetic_records + real_records:
            rows.append({
                "id": r["id"], "source": r["source"],
                "domain": r.get("domain", ""), "complexity": r.get("complexity", ""),
                "query": r["query"], "expected_tool": r["expected_tool"],
                "predicted_tool": r["expected_tool"], "agent_error": None,
                "tool_correct": True, "args_f1": 0.9,
                "args_reasonable": True, "overall_grounded": True,
                "judge_rationale": "dry-run", "variant": "zero_shot",
            })
        for r in real_holdout:
            rows.append({
                "id": r["id"], "source": "real",
                "domain": r.get("domain", ""), "complexity": r.get("complexity", ""),
                "query": r["query"], "expected_tool": r["expected_tool"],
                "predicted_tool": r["expected_tool"], "agent_error": None,
                "tool_correct": True, "args_f1": 0.95,
                "args_reasonable": True, "overall_grounded": True,
                "judge_rationale": "dry-run", "variant": "few_shot",
            })
        pd.DataFrame(rows).to_csv(eval_csv, index=False)
        df_zero = pd.DataFrame([r for r in rows if r["variant"] == "zero_shot"])
        df_few = pd.DataFrame([r for r in rows if r["variant"] == "few_shot"])
    elif args.skip_eval and eval_csv.exists():
        log.info("--skip-eval set; reusing %s", eval_csv)
        import pandas as pd
        full = pd.read_csv(eval_csv)
        df_zero = full[full["variant"] == "zero_shot"]
        df_few = full[full["variant"] == "few_shot"]
    else:
        log.info("=== Stage 4: agent evaluation (zero-shot) ===")
        all_eval_records = synthetic_records + real_records
        df_zero = eval_module.evaluate(
            all_eval_records,
            out_csv=REPORTS_DIR / "eval_zero_shot.csv",
            few_shot_examples=None,
            label="zero_shot",
        )

        log.info("=== Stage 5: agent evaluation (few-shot, A/B variant) ===")
        # Pick 5 deterministic synthetic exemplars as in-context examples
        random.seed(123)
        few_shot = random.sample(synthetic_records, k=min(5, len(synthetic_records)))
        df_few = eval_module.evaluate(
            real_holdout,
            out_csv=REPORTS_DIR / "eval_few_shot.csv",
            few_shot_examples=few_shot,
            label="few_shot",
        )

        # Combined eval CSV
        import pandas as pd
        pd.concat([df_zero, df_few], ignore_index=True).to_csv(eval_csv, index=False)

    # ---- Stage 6: failure taxonomy ----
    log.info("=== Stage 6: failure taxonomy ===")
    import pandas as pd
    full_df = pd.read_csv(eval_csv)
    failure_analysis.build_failure_taxonomy(full_df, REPORTS_DIR / "failure_taxonomy.md")

    # ---- Stage 7: A/B test ----
    log.info("=== Stage 7: A/B test ===")
    # Restrict zero-shot to the holdout ids for a paired comparison
    holdout_ids = {r["id"] for r in real_holdout}
    df_zero_holdout = df_zero[df_zero["id"].isin(holdout_ids)].copy()
    ab_md = REPORTS_DIR / "ab_test.md"
    ab_module.run_ab_test(
        df_zero_holdout, df_few,
        variant_a_label="zero_shot",
        variant_b_label="few_shot_synthetic",
        out_md=ab_md,
    )

    # ---- Stage 8: final report ----
    log.info("=== Stage 8: final report ===")
    report.build_report(
        n_synthetic=len(synthetic_records),
        n_real=len(real_records),
        gap_json_path=REPORTS_DIR / "gap_analysis.json",
        eval_csv_path=eval_csv,
        ab_json_path=REPORTS_DIR / "ab_test.json",
        out_md=REPORTS_DIR / "REPORT.md",
    )

    dt = time.time() - t0
    log.info("✓ Pipeline complete in %.1fs. See reports/REPORT.md", dt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
