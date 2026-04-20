# SimEval

**Sim-to-Real Gap Analysis for Agentic Visual Assistants.**

A self-contained pipeline that (1) generates synthetic user queries for a tool-calling visual assistant, (2) statistically quantifies the distributional gap between synthetic and real-user queries, (3) evaluates an agentic LLM on both distributions, and (4) A/B-tests prompting strategies with proper bootstrap CIs and permutation testing.

Built to study a core problem in production agentic AI: **when we train or evaluate agents on simulated data, how well does performance transfer to real users?**

---

## Why this exists

Teams building agentic assistants almost always bootstrap with synthetic data — LLM-generated queries, programmatic tool calls, simulated scenarios. The question that rarely gets answered rigorously: *is your synthetic distribution actually close to your users' distribution?* And when you evaluate on synthetic data, do the numbers transfer?

SimEval answers both with explicit statistical tests:

- **MMD² permutation test** (Gretton et al. 2012) on query embeddings for overall distributional divergence
- **KS-test** on query-length marginals
- **χ²** on tool-call frequency distributions
- **Paired bootstrap CI + permutation p-value** for A/B comparisons

---

## Pipeline

```
                     ┌───────────────────────┐
                     │ config/tool_schema.json
                     │ 5-tool visual assistant
                     └───────────┬───────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
  [1] GPT-4o         [hand-curated 30 queries]   [OpenAI embeddings]
  synthetic gen       data/real.jsonl              text-embedding-3-small
  (JSON mode)                    │                       │
         │                       │                       │
         └────────┬──────────────┴───────────────────────┘
                  ▼
        [2] Sim-to-real gap analysis
          MMD²(1000 perms) | KS | χ²
                  │
                  ▼
        [3] Agent evaluation: gpt-4o-mini tool-calling
                  │         + LLM-as-Judge scoring
                  ▼
        [4] Failure taxonomy
          by domain × complexity × tool × confusion pair
                  │
                  ▼
        [5] A/B test: zero-shot vs few-shot-with-synthetic-exemplars
          paired bootstrap 95% CI + permutation p-value
                  │
                  ▼
           reports/REPORT.md
```

## The 5-tool visual assistant

A hypothetical assistant that operates on images (receipts, products, UI screenshots) and calls exactly one of:

| tool | purpose |
|------|---------|
| `extract_receipt` | Parse receipt line items, tax, total |
| `split_bill` | Split a total across N people with tip/strategy |
| `find_product_price` | Price-check a product across retailers |
| `explain_ui_element` | Explain a specific element in a screenshot |
| `summarize_screen` | Summarize an entire screen's content or actions |

Tool schemas follow the OpenAI function-calling spec. Each tool has required and optional parameters with typed values.

---

## Quickstart

```bash
# 1. Clone and install
pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env
# edit .env and paste your OPENAI_API_KEY

# 3. Run the full pipeline (~8-12 min, ~$3-5 of API spend)
python run.py

# 4. Read the results
open reports/REPORT.md
```

### Flags

```bash
python run.py --dry-run    # smoke-test the scaffolding, zero API calls
python run.py --skip-gen   # reuse data/synthetic.jsonl from prior run
python run.py --skip-eval  # reuse reports/eval_results.csv (debug only)
```

### Run tests

```bash
pip install pytest
pytest tests/ -v
```

Tests verify the statistical code: MMD has correct null behavior, KS detects length shifts, chi-square catches tool imbalance, bootstrap CIs cover true effects, permutation p-values behave correctly under null and alternative.

---

## What you get

After a successful run:

```
reports/
├── REPORT.md                 ← top-level synthesis (start here)
├── gap_analysis.json         ← MMD, KS, chi-square machine-readable
├── gap_charts.png            ← 4-panel: PCA scatter, length hist, tool dist, complexity
├── eval_results.csv          ← per-sample agent predictions + judge scores
├── failure_taxonomy.md       ← failure breakdown + representative examples
├── ab_test.md                ← A/B narrative with CIs and p-values
└── ab_test.json              ← A/B machine-readable
```

---

## Design decisions

**Why hand-curate real queries instead of scraping them?**
For a 1-night project, 30 carefully written queries in deliberately varied registers (terse, casual, typo-laden, polite, demanding) are more controllable than a noisy scrape. They're stored in `data/real.jsonl` with ground-truth tool calls and arguments. In a production setting these would be replaced by a sample of real-user telemetry.

**Why `gpt-4o-mini` as both agent and judge?**
Budget. The full pipeline costs roughly $3-5 with mini; swapping to `gpt-4o` for the judge would roughly quadruple cost for marginal gain on this task. The judge is only asked subjective yes/no questions (args reasonable? overall grounded?) — mini is sufficient. Tool correctness is computed programmatically, not via LLM.

**Why permutation testing on MMD?**
MMD² is a U-statistic; under H0 its null distribution has no closed form useful at small sample sizes. A 1000-permutation test gives a calibrated p-value and costs ~1 second.

**Why paired bootstrap for the A/B?**
Both variants see the same held-out real queries, so paired comparison has lower variance than independent-samples bootstrap. Permutation p-value is computed by sign-flipping per-sample differences under H0.

**Why hold out real queries before any analysis?**
10 real queries are held out *before* the gap analysis so the A/B test evaluates on data neither variant has seen. The remaining 20 are used in the zero-shot baseline on "all real data" (reported separately).

---

## Methodology notes

**MMD² bandwidth** is selected via the median-heuristic: σ = median pairwise distance of the pooled sample, capped at 500 points for speed.

**Chi-square contingency** adds a +1 continuity correction to avoid zero expected counts when a tool never appears in one distribution.

**Argument F1** is a simple set-of-key-value-pairs F1 after lowercasing values. It's a sanity metric; the LLM judge handles semantic equivalence (e.g. `4` vs `four`).

**Reproducibility:** seeds are fixed for synthetic generation (`42`), MMD permutations (`42`), holdout sampling (`42`), bootstrap (`42`), few-shot exemplar sampling (`123`). Agent temperature is 0.0; generator temperature is 0.9 for query diversity.

---

## Project layout

```
simeval/
├── README.md
├── requirements.txt
├── .env.example
├── run.py                     ← single-command orchestrator
├── config/
│   ├── tool_schema.json       ← 5 tools, OpenAI function-calling format
│   └── scenarios.yaml         ← domain counts, complexity mix, seeds
├── data/
│   ├── real.jsonl             ← 30 hand-curated real queries (shipped)
│   └── synthetic.jsonl        ← generated at runtime
├── simeval/
│   ├── utils.py               ← config, IO, logging
│   ├── generate.py            ← GPT-4o synthetic query generator
│   ├── embed.py               ← OpenAI embeddings + disk cache
│   ├── gap_analysis.py        ← MMD, KS, χ², visualizations
│   ├── agent.py               ← tool-calling agent (zero / few-shot)
│   ├── judge.py               ← LLM-as-Judge + programmatic metrics
│   ├── evaluate.py            ← eval orchestrator
│   ├── failure_analysis.py    ← failure taxonomy builder
│   ├── ab_test.py             ← paired bootstrap + permutation test
│   └── report.py              ← final REPORT.md composer
└── tests/
    └── test_statistics.py     ← pytest sanity tests for all statistical code
```

---

## References

- Gretton, A. et al. (2012). *A Kernel Two-Sample Test*. JMLR 13.
- Efron, B. & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- OpenAI function-calling guide: https://platform.openai.com/docs/guides/function-calling

## License

MIT.
