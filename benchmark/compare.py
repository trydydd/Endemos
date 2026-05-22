"""Benchmark token usage for traditional vs Endemos tool result handling."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

TRADITIONAL_ECHO_BYTES = 2000


@dataclass
class ModeTotals:
    """Aggregated token totals for a benchmark mode."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage: dict[str, Any]) -> None:
        """Add one usage sample to totals."""
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.total_tokens += int(usage.get("total_tokens", 0))


def load_prompts(path: Path) -> list[dict[str, Any]]:
    """Load benchmark scenarios."""
    return json.loads(path.read_text(encoding="utf-8"))


def call_model(endpoint: str, model_name: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    """Call the same local model instance used by both modes."""
    response = requests.post(
        endpoint,
        json={"model": model_name, "messages": messages, "temperature": 0},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def run_mode(
    endpoint: str,
    model_name: str,
    scenarios: list[dict[str, Any]],
    mode: str,
) -> tuple[ModeTotals, list[dict[str, Any]]]:
    """Run all scenarios under one tool-result handling mode."""
    totals = ModeTotals()
    turn_logs: list[dict[str, Any]] = []

    for scenario in scenarios:
        history: list[dict[str, str]] = []
        for index, prompt in enumerate(scenario["turns"], start=1):
            history.append({"role": "user", "content": prompt})
            data = call_model(endpoint=endpoint, model_name=model_name, messages=history)
            usage = data.get("usage", {})
            totals.add(usage)
            turn_logs.append(
                {
                    "mode": mode,
                    "scenario": scenario["name"],
                    "turn": index,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                }
            )

            assistant = data["choices"][0]["message"]["content"]
            history.append({"role": "assistant", "content": assistant})

            if mode == "traditional":
                history.append(
                    {
                        "role": "user",
                        "content": "Tool result: file content echoed in full\n"
                        + ("x" * TRADITIONAL_ECHO_BYTES),
                    }
                )
            else:
                history.append(
                    {
                        "role": "user",
                        "content": '{"ok":true,"hash":"abc12"}',
                    }
                )

    return totals, turn_logs


def print_summary(traditional: ModeTotals, endemos: ModeTotals) -> None:
    """Print benchmark comparison table."""
    diff = traditional.total_tokens - endemos.total_tokens
    pct_text = f"{(diff / traditional.total_tokens * 100):.2f}%" if traditional.total_tokens else "N/A"
    print("\nToken usage summary")
    print(f"{'mode':<12}{'prompt':>12}{'completion':>14}{'total':>12}")
    print(f"{'traditional':<12}{traditional.prompt_tokens:>12}{traditional.completion_tokens:>14}{traditional.total_tokens:>12}")
    print(f"{'endemos':<12}{endemos.prompt_tokens:>12}{endemos.completion_tokens:>14}{endemos.total_tokens:>12}")
    print(f"{'difference':<12}{'-':>12}{'-':>14}{f'{diff} ({pct_text})':>12}")


def main() -> None:
    """Run benchmark and write per-turn logs."""
    root = Path(__file__).resolve().parents[1]
    endpoint = os.getenv("LLAMA_ENDPOINT", "http://localhost:8080/v1/chat/completions")
    model_name = os.getenv("MODEL_NAME", "qwen2.5-coder-7b-q4_k_m")

    scenarios = load_prompts(root / "benchmark" / "prompts.json")
    traditional_totals, traditional_logs = run_mode(endpoint, model_name, scenarios, "traditional")
    endemos_totals, endemos_logs = run_mode(endpoint, model_name, scenarios, "endemos")

    out_path = root / "benchmark" / "benchmark_results.json"
    out_path.write_text(json.dumps(traditional_logs + endemos_logs, indent=2), encoding="utf-8")
    print_summary(traditional_totals, endemos_totals)


if __name__ == "__main__":
    main()
