"""Shared utilities for config loading, JSONL IO, and logging."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable

import yaml
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger with a clean format."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("simeval")


def load_env() -> str:
    """Load .env and return the OpenAI API key, failing fast if missing."""
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key or key == "sk-your-key-here":
        raise RuntimeError(
            "OPENAI_API_KEY missing. Copy .env.example to .env and paste your key."
        )
    return key


def load_config() -> dict[str, Any]:
    """Load scenarios.yaml."""
    with open(CONFIG_DIR / "scenarios.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_tool_schema() -> dict[str, Any]:
    """Load tool_schema.json."""
    with open(CONFIG_DIR / "tool_schema.json", encoding="utf-8") as f:
        return json.load(f)


def tool_schema_for_openai() -> list[dict[str, Any]]:
    """Convert the internal tool schema to OpenAI tool-calling format."""
    schema = load_tool_schema()
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in schema["tools"]
    ]


def read_jsonl(path: Path | str) -> list[dict]:
    """Read a JSONL file into a list of dicts."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path | str, records: Iterable[dict]) -> None:
    """Write an iterable of dicts as JSONL."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ensure_reports_dir() -> Path:
    """Ensure reports/ exists and return its path."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return REPORTS_DIR
