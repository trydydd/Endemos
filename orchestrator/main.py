"""CLI orchestrator for grammar-constrained Endemos tool execution."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import requests

from git_manager import GitManager
from token_logger import TokenLogger
from tools import ToolError, ToolExecutor

THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
TOOL_RE = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)
RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)
MUTATING_TOOLS = {"write_file", "patch_file", "delete_file", "move_file"}


def load_text(path: Path) -> str:
    """Read a UTF-8 text file."""
    return path.read_text(encoding="utf-8")


def parse_model_output(content: str) -> tuple[str, dict[str, Any] | str]:
    """Extract either a tool payload or a chat response from model output."""
    cleaned = THINK_RE.sub("", content).strip()
    tool_match = TOOL_RE.search(cleaned)
    response_match = RESPONSE_RE.search(cleaned)

    if tool_match:
        payload = json.loads(tool_match.group(1).strip())
        return "tool", payload
    if response_match:
        return "response", response_match.group(1).strip()
    raise ValueError("Model output missing <tool> or <response> block")


def render_system_prompt(template: str, git_context: str) -> str:
    """Inject git context into the template without extra dependencies."""
    return template.replace("{{ git_context }}", git_context)


def build_git_context(git_manager: GitManager) -> str:
    """Collect git status and diff stats for prompt context."""
    status = git_manager.status_short() or "(clean)"
    diff = git_manager.diff_stat() or "(no unstaged diff)"
    return f"git status --short:\n{status}\n\ngit diff --stat:\n{diff}"


def call_model(
    endpoint: str,
    model_name: str,
    grammar: str,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    """Call llama.cpp OpenAI-compatible chat completions endpoint."""
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0,
        "grammar": grammar,
    }
    response = requests.post(endpoint, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def run() -> None:
    """Run the interactive Endemos CLI tool loop."""
    root = Path(__file__).resolve().parents[1]
    workspace = Path(os.getenv("WORKSPACE_DIR", "/workspace"))
    endpoint = os.getenv("LLAMA_ENDPOINT", "http://localhost:8080/v1/chat/completions")
    model_name = os.getenv("MODEL_NAME", "qwen2.5-coder-7b-q4_k_m")

    grammar = load_text(root / "grammar" / "tools.gbnf")
    template = load_text(root / "templates" / "chat_template.jinja")

    tools = ToolExecutor(workspace=workspace)
    git_manager = GitManager(repo_path=workspace)
    token_logger = TokenLogger(log_path=root / "token_usage.json")

    conversation: list[dict[str, str]] = []
    turn = 0

    print("Endemos ready. Type /history, /rollback, or /exit.")

    while True:
        user_input = input("\n> ").strip()
        if not user_input:
            continue
        if user_input == "/exit":
            break
        if user_input == "/history":
            print(git_manager.history())
            continue
        if user_input.startswith("/rollback"):
            parts = user_input.split()
            steps = int(parts[1]) if len(parts) > 1 else 1
            commit_hash = git_manager.rollback(steps=steps)
            print(f"Rolled back to {commit_hash}")
            continue

        conversation.append({"role": "user", "content": user_input})

        while True:
            turn += 1
            git_context = build_git_context(git_manager)
            system_prompt = render_system_prompt(template, git_context)
            messages = [{"role": "system", "content": system_prompt}, *conversation]

            model_json = call_model(endpoint=endpoint, model_name=model_name, grammar=grammar, messages=messages)
            usage = model_json.get("usage", {})
            token_logger.log(usage=usage, mode="chat", turn=turn)

            content = model_json["choices"][0]["message"]["content"]
            kind, payload = parse_model_output(content)
            conversation.append({"role": "assistant", "content": content})

            if kind == "response":
                print(payload)
                break

            tool_payload = payload
            tool_name = str(tool_payload.get("tool", "unknown"))
            try:
                result = tools.execute(tool_payload)
                if tool_name in MUTATING_TOOLS:
                    commit_hash = git_manager.commit_all(f"tool:{tool_name}")
                    ack = {"ok": True, "hash": commit_hash}
                else:
                    ack = {"ok": True, "result": result}
            except subprocess.TimeoutExpired:
                ack = {"ok": False, "error": "Command timed out after 30 seconds"}
            except (ToolError, RuntimeError, KeyError, ValueError) as exc:
                ack = {"ok": False, "error": str(exc)}

            conversation.append(
                {
                    "role": "user",
                    "content": json.dumps({"tool_result": ack}, ensure_ascii=False),
                }
            )


if __name__ == "__main__":
    run()
