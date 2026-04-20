"""Tool-calling agent built on GPT-4o-mini.

Given a user query and a tool schema, returns the model's chosen tool name and
argument dict. Supports a `few_shot_examples` parameter for A/B testing of
prompting strategies.
"""
from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from .utils import load_config, load_env, setup_logging, tool_schema_for_openai

log = setup_logging()


BASE_SYSTEM_PROMPT = """You are a visual assistant that helps users with receipts, products, and UI screenshots.

When the user asks a question, choose exactly one tool from your tool list and produce its arguments.
If the user doesn't specify a required argument, make a reasonable inference or use a sentinel like "unknown_from_image".
Always call a tool; never respond with plain text."""


def _build_messages(
    query: str,
    few_shot_examples: list[dict] | None,
) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
    if few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": ex["query"]})
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_ex_{hash(ex['query']) & 0xFFFF:x}",
                            "type": "function",
                            "function": {
                                "name": ex["expected_tool"],
                                "arguments": json.dumps(ex["expected_args"]),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_ex_{hash(ex['query']) & 0xFFFF:x}",
                    "content": "ok",
                }
            )
    messages.append({"role": "user", "content": query})
    return messages


def run_agent_on_query(
    client: OpenAI,
    query: str,
    few_shot_examples: list[dict] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Run the agent on a single query. Returns {tool, args, raw_response, error}."""
    if model is None:
        model = load_config()["evaluation"]["agent_model"]

    tools = tool_schema_for_openai()
    messages = _build_messages(query, few_shot_examples)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="required",
            temperature=0.0,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return {"tool": None, "args": {}, "error": "no_tool_call"}

        call = msg.tool_calls[0]
        try:
            args = json.loads(call.function.arguments)
        except json.JSONDecodeError:
            args = {}
        return {
            "tool": call.function.name,
            "args": args,
            "error": None,
        }
    except Exception as e:  # noqa: BLE001
        log.warning("Agent call failed: %s", e)
        return {"tool": None, "args": {}, "error": str(e)}


def make_client() -> OpenAI:
    return OpenAI(api_key=load_env())
