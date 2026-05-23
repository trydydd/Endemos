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

# Prune conversation when total character count exceeds this threshold.
# At ~4 chars/token and 8192-token context this leaves ~2k tokens for system
# prompt + current completion while keeping ~6k tokens of history.
MAX_HISTORY_CHARS = 20_000


def load_text(path: Path) -> str:
    """Read a UTF-8 text file."""
    return path.read_text(encoding="utf-8")


def parse_model_output(content: str) -> tuple[str, dict[str, Any] | str]:
    """Extract either a tool payload or a chat response from model output."""
    cleaned = THINK_RE.sub("", content).strip()
    tool_match = TOOL_RE.search(cleaned)
    response_match = RESPONSE_RE.search(cleaned)

    if tool_match:
        try:
            payload = json.loads(tool_match.group(1).strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed tool JSON: {exc}") from exc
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


def prune_conversation(conversation: list[dict[str, str]]) -> None:
    """Drop the oldest message pairs when history grows too large.

    Operates in-place. Removes two messages at a time (user + assistant) from
    the front of the list to preserve the conversational pairing structure.
    """
    while len(conversation) >= 2:
        total_chars = sum(len(m["content"]) for m in conversation)
        if total_chars <= MAX_HISTORY_CHARS:
            break
        conversation.pop(0)
        conversation.pop(0)


def call_model(
    endpoint: str,
    model_name: str,
    grammar: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Call llama.cpp OpenAI-compatible chat completions endpoint."""
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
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
    temperature = float(os.getenv("TEMPERATURE", "0.2"))

    grammar_file = os.getenv("GRAMMAR_FILE", "tools.gbnf")
    grammar = load_text(root / "grammar" / grammar_file)
    template = load_text(root / "templates" / "chat_template.jinja")
    system_role = os.getenv("SYSTEM_ROLE", "system")

    tools = ToolExecutor(workspace=workspace)
    git_manager = GitManager(repo_path=workspace)
    token_logger = TokenLogger(log_path=root / "token_usage.jsonl")

    conversation: list[dict[str, str]] = []
    turn = 0

    print("Endemos ready. Type /history, /rollback [N], or /exit.")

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
            try:
                steps = int(parts[1]) if len(parts) > 1 else 1
                if steps < 1:
                    raise ValueError
            except (ValueError, IndexError):
                print("Usage: /rollback [N]  — N must be a positive integer")
                continue
            try:
                commit_hash = git_manager.rollback(steps=steps)
                print(f"Rolled back {steps} commit(s) to {commit_hash}")
            except RuntimeError as exc:
                print(f"Rollback failed: {exc}")
            continue

        conversation.append({"role": "user", "content": user_input})

        while True:
            turn += 1
            prune_conversation(conversation)
            git_context = build_git_context(git_manager)
            system_prompt = render_system_prompt(template, git_context)
            messages = [{"role": system_role, "content": system_prompt}, *conversation]

            model_json = call_model(endpoint=endpoint, model_name=model_name, grammar=grammar, messages=messages, temperature=temperature)
            usage = model_json.get("usage", {})
            token_logger.log(usage=usage, mode="chat", turn=turn)

            content = model_json["choices"][0]["message"]["content"]
            try:
                kind, payload = parse_model_output(content)
            except ValueError as exc:
                print(f"[parse error] {exc}")
                break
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
