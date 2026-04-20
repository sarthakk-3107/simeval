"""LLM-as-Judge for scoring agent outputs on grounding and correctness.

Given (query, expected_tool, expected_args, predicted_tool, predicted_args),
the judge assigns binary scores on three dimensions:
- tool_correct: did the agent pick the right tool?
- args_reasonable: are the arguments plausibly correct given the query?
- overall_grounded: does the overall response make sense for the query?

We compute tool_correct programmatically (cheap, exact) and use the LLM only
for the subjective args_reasonable and overall_grounded judgments.
"""
from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from .utils import load_config, setup_logging

log = setup_logging()


JUDGE_SYSTEM = """You are an expert evaluator of AI assistant tool calls.

You will see:
- A user query
- The expected tool and arguments (ground truth)
- The agent's predicted tool and arguments

Judge TWO things, returning strict JSON:
1. args_reasonable (bool): Are the predicted arguments reasonable for this query,
   even if not identical to the expected ones? Semantically equivalent values (e.g. 4 vs four)
   are fine. Missing optional args are fine if the tool would still work.
2. overall_grounded (bool): Overall, does the agent's response correctly address the user's query?

Return: {"args_reasonable": bool, "overall_grounded": bool, "rationale": str}
"""


def _tool_correct(expected: str, predicted: str | None) -> bool:
    return predicted is not None and expected == predicted


def _args_f1(expected: dict, predicted: dict) -> float:
    """Simple F1 over argument key-value pairs.

    Values compared by string equality after lowercasing. Primarily a sanity
    metric — the LLM-as-Judge handles the harder semantic cases.
    """
    def pairs(d: dict) -> set[tuple[str, str]]:
        return {(k, str(v).lower().strip()) for k, v in d.items()}

    exp_pairs = pairs(expected)
    pred_pairs = pairs(predicted)
    if not exp_pairs and not pred_pairs:
        return 1.0
    if not exp_pairs or not pred_pairs:
        return 0.0
    tp = len(exp_pairs & pred_pairs)
    if tp == 0:
        return 0.0
    precision = tp / len(pred_pairs)
    recall = tp / len(exp_pairs)
    return 2 * precision * recall / (precision + recall)


def judge_sample(
    client: OpenAI,
    query: str,
    expected_tool: str,
    expected_args: dict,
    predicted_tool: str | None,
    predicted_args: dict,
    model: str | None = None,
) -> dict[str, Any]:
    """Full per-sample judgment: programmatic + LLM."""
    if model is None:
        model = load_config()["evaluation"]["judge_model"]

    tool_ok = _tool_correct(expected_tool, predicted_tool)
    f1 = _args_f1(expected_args, predicted_args)

    # If the tool is wrong, skip the LLM judgment to save budget
    if not tool_ok or predicted_tool is None:
        return {
            "tool_correct": tool_ok,
            "args_f1": f1,
            "args_reasonable": False,
            "overall_grounded": False,
            "judge_rationale": "Skipped LLM judgment: tool mismatch.",
        }

    user_msg = json.dumps(
        {
            "query": query,
            "expected_tool": expected_tool,
            "expected_args": expected_args,
            "predicted_tool": predicted_tool,
            "predicted_args": predicted_args,
        },
        indent=2,
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )
        data = json.loads(resp.choices[0].message.content)
        return {
            "tool_correct": tool_ok,
            "args_f1": f1,
            "args_reasonable": bool(data.get("args_reasonable", False)),
            "overall_grounded": bool(data.get("overall_grounded", False)),
            "judge_rationale": data.get("rationale", ""),
        }
    except Exception as e:  # noqa: BLE001
        log.warning("Judge call failed: %s", e)
        return {
            "tool_correct": tool_ok,
            "args_f1": f1,
            "args_reasonable": False,
            "overall_grounded": False,
            "judge_rationale": f"Judge error: {e}",
        }
