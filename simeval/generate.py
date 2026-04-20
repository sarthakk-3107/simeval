"""Synthetic query generator using GPT-4o.

Generates (query, expected_tool, expected_args, domain, complexity) triplets
for a visual assistant with a fixed tool schema. Uses JSON mode for reliable
structured output.
"""
from __future__ import annotations

import json
import random
from typing import Any

from openai import OpenAI
from tqdm import tqdm

from .utils import (
    DATA_DIR,
    load_config,
    load_env,
    load_tool_schema,
    setup_logging,
    write_jsonl,
)

log = setup_logging()


SYSTEM_PROMPT = """You generate realistic synthetic user queries for a visual assistant.

The assistant looks at images (receipts, products, UI screenshots) and calls one of these tools:
{tool_list}

Your task: given a scenario (domain + complexity), produce one realistic user query that a person would actually type or speak to this assistant, along with the correct tool call and arguments.

Guidelines:
- Queries should sound like real users: a bit terse, some casual, some precise
- Vary phrasing, punctuation, capitalization naturally
- Match the complexity level: simple = one clear intent; medium = one intent with constraint; complex = multiple constraints or ambiguity
- The expected_tool MUST be one of the tool names listed above
- The expected_args MUST only use parameters defined in that tool's schema
- When the query doesn't specify a required argument (e.g. product name but there's no image), use "unknown_from_image" as the value

Return strict JSON with keys: query, expected_tool, expected_args, rationale
"""


def _build_tool_list(schema: dict) -> str:
    lines = []
    for t in schema["tools"]:
        params = ", ".join(t["parameters"].get("properties", {}).keys())
        lines.append(f"- {t['name']}({params}): {t['description']}")
    return "\n".join(lines)


def _generate_one(
    client: OpenAI,
    model: str,
    system_prompt: str,
    domain: str,
    complexity: str,
    scenario_desc: str,
    typical_tools: list[str],
    temperature: float,
) -> dict[str, Any] | None:
    """Generate a single synthetic query. Returns None on failure."""
    user_prompt = (
        f"Scenario domain: {domain}\n"
        f"Scenario description: {scenario_desc}\n"
        f"Target complexity: {complexity}\n"
        f"Typical tools for this domain: {typical_tools}\n\n"
        f"Generate one realistic user query. Return JSON."
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content
        data = json.loads(content)
        required = {"query", "expected_tool", "expected_args"}
        if not required.issubset(data.keys()):
            log.warning("Missing keys in generated sample. Got keys: %s | Raw: %s", list(data.keys()), content[:300])
            return None
        return data
    except Exception as e:  # noqa: BLE001
        log.warning("Generation failed: %s | Raw content: %s", e, content[:300] if 'content' in dir() else 'N/A')
        return None


def generate_synthetic_dataset() -> list[dict]:
    """Generate the full synthetic dataset per config/scenarios.yaml."""
    config = load_config()
    schema = load_tool_schema()
    api_key = load_env()
    client = OpenAI(api_key=api_key)

    valid_tools = {t["name"] for t in schema["tools"]}
    tool_list = _build_tool_list(schema)
    system_prompt = SYSTEM_PROMPT.format(tool_list=tool_list)

    gen_cfg = config["generation"]
    random.seed(gen_cfg["seed"])
    scenarios = {s["domain"]: s for s in config["scenarios"]}

    records: list[dict] = []
    idx = 0

    pbar_total = sum(gen_cfg["queries_per_scenario"].values())
    pbar = tqdm(total=pbar_total, desc="Generating synthetic queries")

    for domain, count in gen_cfg["queries_per_scenario"].items():
        sc = scenarios[domain]
        complexities = list(sc["complexity_distribution"].keys())
        weights = list(sc["complexity_distribution"].values())

        for _ in range(count):
            complexity = random.choices(complexities, weights=weights, k=1)[0]
            sample = _generate_one(
                client=client,
                model=gen_cfg["model"],
                system_prompt=system_prompt,
                domain=domain,
                complexity=complexity,
                scenario_desc=sc["description"],
                typical_tools=sc["typical_tools"],
                temperature=gen_cfg["temperature"],
            )
            pbar.update(1)
            if sample is None:
                continue
            if sample["expected_tool"] not in valid_tools:
                log.warning("Skipping invalid tool: '%s' | Valid: %s | Query: %s",
                            sample["expected_tool"], valid_tools, sample.get("query", "")[:80])
                continue
            idx += 1
            records.append(
                {
                    "id": f"synth_{idx:04d}",
                    "query": sample["query"],
                    "domain": domain,
                    "expected_tool": sample["expected_tool"],
                    "expected_args": sample["expected_args"],
                    "complexity": complexity,
                    "source": "synthetic",
                    "rationale": sample.get("rationale", ""),
                }
            )

    pbar.close()
    log.info("Generated %d synthetic samples", len(records))
    return records


def run() -> None:
    """CLI entry point: generate and save to data/synthetic.jsonl."""
    records = generate_synthetic_dataset()
    out_path = DATA_DIR / "synthetic.jsonl"
    write_jsonl(out_path, records)
    log.info("Wrote %s", out_path)


if __name__ == "__main__":
    run()
