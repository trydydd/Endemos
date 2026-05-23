"""Benchmark token usage: traditional (full-echo) vs Endemos (minimal-ack) modes.

Both modes use the same model instance, the same GBNF grammar, and the same
prompts.  The only difference is what gets returned to the model after a
mutating tool call (write_file / patch_file / delete_file / move_file):

  Traditional  — echoes the full file content back in the tool result,
                 simulating tools like Aider or Claude Code.
  Endemos      — returns a 5-token ack {"ok":true,"hash":"<hash>"}.

Non-mutating tools (read_file, list_dir, run_cmd) return their full result in
both modes, because the model needs the data to reason about it.

Token counts are read from the `usage` field of every llama.cpp response —
no estimates, no guessing.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

# Make orchestrator modules importable without installing them as a package.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "orchestrator"))

from git_manager import GitManager  # noqa: E402
from tools import ToolError, ToolExecutor  # noqa: E402

# ── constants ────────────────────────────────────────────────────────────────

THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
TOOL_RE = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)
RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)
MUTATING_TOOLS = {"write_file", "patch_file", "delete_file", "move_file"}

# Safety cap: maximum tool calls per user turn to prevent infinite loops.
MAX_TOOL_CALLS_PER_TURN = 15


# ── data classes ─────────────────────────────────────────────────────────────


@dataclass
class TurnRecord:
    """Token usage for a single model call."""

    mode: str
    scenario: str
    user_turn: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class ModeTotals:
    """Aggregated token totals across all scenarios for one mode."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage: dict[str, Any]) -> None:
        """Accumulate one response's usage."""
        self.prompt_tokens += int(usage.get("prompt_tokens", 0))
        self.completion_tokens += int(usage.get("completion_tokens", 0))
        self.total_tokens += int(usage.get("total_tokens", 0))


# ── helpers ──────────────────────────────────────────────────────────────────


def call_model(
    endpoint: str,
    model_name: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
) -> dict[str, Any]:
    """POST to llama.cpp's OpenAI-compatible endpoint.

    Grammar is applied server-side via --grammar-file at startup
    and is not sent in the request payload.
    """
    resp = requests.post(
        endpoint,
        json={
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def parse_output(content: str) -> tuple[str, Any]:
    """Return ('tool', payload_dict) or ('response', text)."""
    cleaned = THINK_RE.sub("", content).strip()
    tool_match = TOOL_RE.search(cleaned)
    response_match = RESPONSE_RE.search(cleaned)
    if tool_match:
        try:
            return "tool", json.loads(tool_match.group(1).strip())
        except json.JSONDecodeError:
            pass
    if response_match:
        return "response", response_match.group(1).strip()
    return "response", content  # fallback: treat whole output as prose


def build_system_prompt(template: str, git_manager: GitManager) -> str:
    """Inject current git context into the chat template."""
    status = git_manager.status_short() or "(clean)"
    diff = git_manager.diff_stat() or "(no unstaged diff)"
    git_ctx = f"git status --short:\n{status}\n\ngit diff --stat:\n{diff}"
    return template.replace("{{ git_context }}", git_ctx)


def make_ack(
    mode: str,
    tool_name: str,
    result: dict[str, Any],
    commit_hash: str,
    tools: ToolExecutor,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Build the tool-result ack that goes back into the conversation.

    Traditional mode re-echoes file content for every mutating operation,
    simulating the round-trip overhead of remote tools.  Endemos mode returns
    a minimal commit hash — the model reads the file explicitly if it needs
    the content again.
    """
    if mode == "endemos":
        return {"ok": True, "hash": commit_hash}

    # Traditional: include full written/patched content in the ack.
    ack: dict[str, Any] = {"ok": True, "hash": commit_hash, "result": result}
    if tool_name in ("write_file", "patch_file") and "path" in payload:
        try:
            file_result = tools.read_file(payload["path"])
            ack["content"] = file_result["content"]
        except ToolError:
            pass
    return ack


# ── core benchmark loop ───────────────────────────────────────────────────────


def run_scenario(
    endpoint: str,
    model_name: str,
    template: str,
    scenario: dict[str, Any],
    mode: str,
    temperature: float = 0.2,
) -> tuple[list[TurnRecord], ModeTotals]:
    """Run one scenario in an isolated temporary workspace.

    Each scenario gets a fresh workspace and git repo so runs are independent
    and fixture state is clean.  Returns per-call token records and totals.
    """
    totals = ModeTotals()
    records: list[TurnRecord] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        workspace = Path(tmpdir) / "workspace"
        workspace.mkdir()
        tools = ToolExecutor(workspace=workspace)
        git = GitManager(repo_path=workspace)

        # Write any fixture files the scenario requires.
        fixtures: dict[str, str] = scenario.get("fixtures", {})
        for rel_path, content in fixtures.items():
            tools.write_file(rel_path, content)
        if fixtures:
            git.commit_all("benchmark: write fixtures")

        conversation: list[dict[str, str]] = []

        for user_turn_index, user_prompt in enumerate(scenario["turns"], start=1):
            conversation.append({"role": "user", "content": user_prompt})

            tool_calls_this_turn = 0
            while True:
                system_prompt = build_system_prompt(template, git)
                messages = [{"role": "system", "content": system_prompt}, *conversation]

                data = call_model(endpoint, model_name, messages, temperature)
                usage = data.get("usage", {})
                totals.add(usage)
                records.append(
                    TurnRecord(
                        mode=mode,
                        scenario=scenario["name"],
                        user_turn=user_turn_index,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                        total_tokens=int(usage.get("total_tokens", 0)),
                    )
                )

                raw_content = data["choices"][0]["message"]["content"]
                kind, payload = parse_output(raw_content)
                conversation.append({"role": "assistant", "content": raw_content})

                if kind == "response":
                    break  # Model finished this user turn

                # ── execute tool ──────────────────────────────────────────
                tool_calls_this_turn += 1
                tool_name = str(payload.get("tool", ""))
                try:
                    result = tools.execute(payload)
                    if tool_name in MUTATING_TOOLS:
                        commit_hash = git.commit_all(f"tool:{tool_name}")
                        ack = make_ack(mode, tool_name, result, commit_hash, tools, payload)
                    else:
                        # Non-mutating: both modes return the full result.
                        ack = {"ok": True, "result": result}
                except (ToolError, RuntimeError, KeyError, ValueError) as exc:
                    ack = {"ok": False, "error": str(exc)}

                conversation.append(
                    {
                        "role": "user",
                        "content": json.dumps({"tool_result": ack}, ensure_ascii=False),
                    }
                )

                if tool_calls_this_turn >= MAX_TOOL_CALLS_PER_TURN:
                    print(
                        f"  [warn] hit {MAX_TOOL_CALLS_PER_TURN}-call limit in "
                        f"scenario '{scenario['name']}' turn {user_turn_index}"
                    )
                    break

    return records, totals


# ── output ────────────────────────────────────────────────────────────────────


def print_summary(
    traditional: ModeTotals,
    endemos: ModeTotals,
    all_records: list[TurnRecord],
) -> None:
    """Print per-scenario breakdown and overall totals."""
    # Per-scenario totals
    from collections import defaultdict

    scenario_totals: dict[str, dict[str, ModeTotals]] = defaultdict(dict)
    for rec in all_records:
        if rec.mode not in scenario_totals[rec.scenario]:
            scenario_totals[rec.scenario][rec.mode] = ModeTotals()
        t = scenario_totals[rec.scenario][rec.mode]
        t.prompt_tokens += rec.prompt_tokens
        t.completion_tokens += rec.completion_tokens
        t.total_tokens += rec.total_tokens

    print("\n── per-scenario token totals ─────────────────────────────────────")
    print(f"{'scenario':<36}{'mode':<14}{'prompt':>10}{'compl':>10}{'total':>10}")
    print("─" * 80)
    for scenario_name, modes in scenario_totals.items():
        for m in ("traditional", "endemos"):
            t = modes.get(m, ModeTotals())
            print(f"{scenario_name:<36}{m:<14}{t.prompt_tokens:>10}{t.completion_tokens:>10}{t.total_tokens:>10}")
        print()

    print("── overall totals ────────────────────────────────────────────────")
    diff = traditional.total_tokens - endemos.total_tokens
    pct = f"{diff / traditional.total_tokens * 100:.1f}%" if traditional.total_tokens else "N/A"
    print(f"{'mode':<14}{'prompt':>12}{'completion':>14}{'total':>12}")
    print(f"{'traditional':<14}{traditional.prompt_tokens:>12}{traditional.completion_tokens:>14}{traditional.total_tokens:>12}")
    print(f"{'endemos':<14}{endemos.prompt_tokens:>12}{endemos.completion_tokens:>14}{endemos.total_tokens:>12}")
    print(f"{'saved':<14}{'—':>12}{'—':>14}{f'{diff} ({pct})':>12}")


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    """Run both modes against every scenario and print a comparison table."""
    import argparse
    import datetime

    parser = argparse.ArgumentParser(
        description="Token benchmark: traditional (full-echo) vs Endemos (minimal-ack).",
    )
    parser.add_argument(
        "--summary-file",
        metavar="PATH",
        default=None,
        help=(
            "Write a structured JSON summary to PATH in addition to stdout. "
            "Used by run_benchmark.py to collect results for aggregation."
        ),
    )
    args = parser.parse_args()

    endpoint = os.getenv("LLAMA_ENDPOINT", "http://localhost:8080/v1/chat/completions")
    model_name = os.getenv("MODEL_NAME", "Qwen_Qwen3.5-9B-Q4_K_M")
    temperature = float(os.getenv("TEMPERATURE", "0.2"))

    template = (_REPO_ROOT / "templates" / "chat_template.jinja").read_text(encoding="utf-8")
    scenarios = json.loads((_REPO_ROOT / "benchmark" / "prompts.json").read_text(encoding="utf-8"))

    all_records: list[TurnRecord] = []
    trad_totals = ModeTotals()
    end_totals = ModeTotals()

    for mode, mode_totals in (("traditional", trad_totals), ("endemos", end_totals)):
        print(f"\n── running mode: {mode} ──")
        for scenario in scenarios:
            print(f"  scenario: {scenario['name']}")
            records, totals = run_scenario(endpoint, model_name, template, scenario, mode, temperature)
            all_records.extend(records)
            mode_totals.prompt_tokens += totals.prompt_tokens
            mode_totals.completion_tokens += totals.completion_tokens
            mode_totals.total_tokens += totals.total_tokens
            print(f"    tokens: {totals.total_tokens}")

    # Persist per-call records
    out_path = _REPO_ROOT / "benchmark" / "benchmark_results.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec.__dict__) + "\n")
    print(f"\nPer-call records written to {out_path}")

    print_summary(trad_totals, end_totals, all_records)

    if args.summary_file:
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        diff = trad_totals.total_tokens - end_totals.total_tokens
        pct = round(diff / trad_totals.total_tokens * 100, 1) if trad_totals.total_tokens else 0.0
        payload = {
            "schema_version": 1,
            "suite": "compare",
            "model": model_name,
            "timestamp": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "traditional": {
                "prompt_tokens": trad_totals.prompt_tokens,
                "completion_tokens": trad_totals.completion_tokens,
                "total_tokens": trad_totals.total_tokens,
            },
            "endemos": {
                "prompt_tokens": end_totals.prompt_tokens,
                "completion_tokens": end_totals.completion_tokens,
                "total_tokens": end_totals.total_tokens,
            },
            "savings": {
                "total_tokens": diff,
                "percent": pct,
            },
        }
        summary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
