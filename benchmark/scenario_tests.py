"""End-to-end correctness tests: live model + grammar + tool execution.

Unlike benchmark/compare.py (which measures tokens), these tests assert that
the model produces the expected workspace state and stays within the grammar.

Each scenario:
  1. Sets up fixture files in an isolated temporary workspace.
  2. Sends one or more user prompts to the model (in the selected mode).
  3. Lets the model call tools (write_file, patch_file, read_file, …) and
     receives minimal acks back.
  4. After all turns complete, checks assertions against the workspace.

Modes
-----
  endemos  (default)
      GBNF grammar constraint + <tool>{JSON}</tool> envelope.
      System prompt describes the Endemos tool format.
      This is the production mode.

  standard
      No grammar, no tool definitions, no tool execution.
      Plain LLM call: the model gets a minimal system prompt and responds
      with prose/code.  Workspace is never modified.
      This is the honest baseline: what you get from a plain API call
      vs what Endemos delivers.

  harness
      No grammar.  Uses pi (the coding agent CLI) as the tool harness.
      pi sends the same user prompts to llama-server, calls tools via the
      standard OpenAI tools API, and actually modifies the workspace.
      Tokens are collected from pi-token-stats (/tokens slash command).
      Requires: pi ≥ 0.75, pi-token-stats extension installed, llama-server
      running and configured in ~/.pi/agent/models.json.

  no-grammar
      Grammar removed but Endemos system prompt kept.
      Useful for isolating the grammar's effect independently of the
      system prompt; not a production mode.

Requirements
------------
  llama-server must be running.  The default URL is localhost:8080; override
  with LLAMA_ENDPOINT.  Same env vars as docker-compose apply:

    LLAMA_ENDPOINT  default: http://localhost:8080/v1/chat/completions
    MODEL_NAME      default: Qwen_Qwen3.5-9B-Q4_K_M
    GRAMMAR_FILE    default: tools.gbnf  (endemos/no-grammar modes only)
    PI_MODEL        default: local/<MODEL_NAME> (harness mode only)

Usage
-----
  python3 benchmark/scenario_tests.py                      # endemos (default)
  python3 benchmark/scenario_tests.py --mode standard      # plain API baseline
  python3 benchmark/scenario_tests.py --mode harness       # pi harness comparison
  python3 benchmark/scenario_tests.py --mode no-grammar    # grammar-off diagnostic
  python3 benchmark/scenario_tests.py refactor             # name filter
  python3 benchmark/scenario_tests.py --mode harness read  # filter + harness
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Mode = Literal["endemos", "standard", "harness", "no-grammar"]

import requests

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "orchestrator"))

from git_manager import GitManager  # noqa: E402
from tools import ToolError, ToolExecutor  # noqa: E402

# ── grammar constants ─────────────────────────────────────────────────────────

TOOL_RE = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)
RESPONSE_RE = re.compile(r"<response>(.*?)</response>", re.DOTALL)
MUTATING_TOOLS = {"write_file", "patch_file", "delete_file", "move_file"}

# Hard cap on tool calls per user turn to prevent run-away loops.
MAX_TOOL_CALLS_PER_TURN = 15

# System prompt for standard mode — plain coding assistant, no Endemos tool
# format instructions, no custom tool definitions.  The model responds with
# prose/code only; no tool execution happens.
STANDARD_SYSTEM_PROMPT = "You are a helpful coding assistant.\n\n{{ git_context }}"


# ── assertions ────────────────────────────────────────────────────────────────


class Assertion:
    """Base class for workspace state assertions."""

    def check(self, workspace: Path) -> tuple[bool, str]:
        raise NotImplementedError


@dataclass
class FileExists:
    """Assert that a file exists, optionally checking its content.

    contains:       substrings that must appear in the file (case-sensitive).
    excludes:       substrings that must NOT appear (case-sensitive).
    contains_icase: substrings that must appear, matched case-insensitively.
                    Use for package names, headings, etc. where casing varies
                    across models (e.g. 'flask' vs 'Flask').
    """

    path: str
    contains: list[str] = field(default_factory=list)
    excludes: list[str] = field(default_factory=list)
    contains_icase: list[str] = field(default_factory=list)

    def check(self, workspace: Path) -> tuple[bool, str]:
        p = workspace / self.path
        if not p.exists():
            return False, f"{self.path!r} does not exist"
        if not p.is_file():
            return False, f"{self.path!r} is not a regular file"
        content = p.read_text(encoding="utf-8", errors="replace")
        for s in self.contains:
            if s not in content:
                return False, f"{self.path!r} missing expected substring {s!r}"
        for s in self.excludes:
            if s in content:
                return False, f"{self.path!r} still contains excluded substring {s!r}"
        content_lower = content.lower()
        for s in self.contains_icase:
            if s.lower() not in content_lower:
                return False, f"{self.path!r} missing expected substring {s!r} (case-insensitive)"
        return True, "ok"


@dataclass
class FileAbsent:
    """Assert that a file does not exist (e.g. after delete_file or move_file)."""

    path: str

    def check(self, workspace: Path) -> tuple[bool, str]:
        if (workspace / self.path).exists():
            return False, f"{self.path!r} exists but should have been removed"
        return True, "ok"


@dataclass
class DirExists:
    """Assert that a directory exists."""

    path: str

    def check(self, workspace: Path) -> tuple[bool, str]:
        p = workspace / self.path
        if not p.exists() or not p.is_dir():
            return False, f"directory {self.path!r} does not exist"
        return True, "ok"


# ── scenario definition ───────────────────────────────────────────────────────


@dataclass
class ScenarioTest:
    """A complete scenario: fixtures, multi-turn prompts, and final assertions."""

    name: str
    description: str
    fixtures: dict[str, str]          # rel_path → content written before turns start
    turns: list[str]                   # user prompts, in order
    assertions: list[Assertion]        # checked after all turns complete


# ── model helpers ─────────────────────────────────────────────────────────────


def call_model(
    endpoint: str,
    model_name: str,
    grammar: str | None,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
) -> dict[str, Any]:
    """POST to llama.cpp's OpenAI-compatible endpoint.

    Grammar is applied server-side via --grammar-file at startup.
    The grammar parameter is retained for future use but not sent
    in the request payload.
    """
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }
    resp = requests.post(endpoint, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()



def parse_output(content: str) -> tuple[str, Any]:
    """Return ('tool', dict), ('response', text), or ('error', msg)."""
    tool_m = TOOL_RE.search(content)
    resp_m = RESPONSE_RE.search(content)
    if tool_m:
        try:
            return "tool", json.loads(tool_m.group(1).strip())
        except json.JSONDecodeError as exc:
            return "error", f"malformed JSON in <tool>: {exc}"
    if resp_m:
        return "response", resp_m.group(1).strip()
    return "error", f"no <tool> or <response> tag found in output: {content[:200]!r}"


def build_system_prompt(template: str, git: GitManager) -> str:
    status = git.status_short() or "(clean)"
    diff = git.diff_stat() or "(no unstaged diff)"
    git_ctx = f"git status --short:\n{status}\n\ngit diff --stat:\n{diff}"
    return template.replace("{{ git_context }}", git_ctx)


# ── pi harness helpers ────────────────────────────────────────────────────────

_PI_TOKENS_NUM_RE = re.compile(r"[\d,]+")


def run_pi_turn(prompt: str, workspace: Path, pi_model: str, timeout: int = 300) -> None:
    """Run one ``pi -p <prompt>`` turn in *workspace*.

    pi maintains a per-directory session file, so successive calls in the same
    workspace continue the same conversation — multi-turn scenarios work
    naturally.
    """
    subprocess.run(
        ["pi", "-p", prompt, "--model", pi_model],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,  # don't raise on non-zero exit; assertions catch failures
    )


def _parse_pi_tokens(output: str) -> tuple[int, int, int]:
    """Parse pi-token-stats /tokens output → (prompt_tokens, completion_tokens, total).

    The TOTAL line has the form (columns may vary in width):

        TOTAL   <date>  <msgs>  1,620   66   1,527   3,213   $0.00

    Columns after the session name: date, msgs, input, output, cache_rd, total, cost.
    We report (input, output, input+output).  We deliberately exclude cache_rd from
    the total so the number matches llama-server's ``total_tokens`` field.
    """
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("TOTAL"):
            nums = [int(n.replace(",", "")) for n in _PI_TOKENS_NUM_RE.findall(stripped[5:])]
            if len(nums) >= 2:
                inp, out = nums[0], nums[1]
                return inp, out, inp + out
    return 0, 0, 0


def get_pi_tokens(workspace: Path, pi_model: str) -> tuple[int, int, int]:
    """Run ``pi -p /tokens`` in *workspace* and return (prompt, completion, total).

    pi writes the token table to stderr in non-interactive mode (console.log
    in Node.js goes to stderr when piped).  We check both streams.
    """
    result = subprocess.run(
        ["pi", "-p", "/tokens", "--model", pi_model],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    # pi-token-stats outputs to stderr in non-interactive (-p) mode
    combined = result.stdout + result.stderr
    return _parse_pi_tokens(combined)


# ── test runner ───────────────────────────────────────────────────────────────


@dataclass
class TestResult:
    name: str
    passed: bool
    failure: str = ""
    tool_calls: list[str] = field(default_factory=list)
    grammar_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def run_scenario_test(
    scenario: ScenarioTest,
    endpoint: str,
    model_name: str,
    grammar: str | None,
    template: str,
    mode: Mode = "endemos",
    pi_model: str = "",
) -> TestResult:
    """Run one scenario in an isolated workspace and return pass/fail.

    mode='endemos'   — GBNF grammar + <tool> envelope + Endemos system prompt
    mode='standard'  — plain LLM call, no tools, no grammar, no tool execution
    mode='harness'   — pi coding agent, no grammar, standard OpenAI tools API
    mode='no-grammar'— no grammar but keeps Endemos system prompt (diagnostic)
    """
    result = TestResult(name=scenario.name, passed=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        workspace = Path(tmpdir) / "workspace"
        workspace.mkdir()
        executor = ToolExecutor(workspace=workspace)
        git = GitManager(repo_path=workspace)

        # Populate fixture files.
        for rel_path, content in scenario.fixtures.items():
            executor.write_file(rel_path, content)
        if scenario.fixtures:
            git.commit_all("fixtures")

        if mode == "harness":
            # ── harness mode: pi coding agent, no grammar ─────────────────────
            # pi maintains a per-directory session, so successive turns in the
            # same workspace continue the same conversation automatically.
            for user_prompt in scenario.turns:
                try:
                    run_pi_turn(user_prompt, workspace, pi_model)
                except subprocess.TimeoutExpired:
                    result.failure = f"pi turn timed out: {user_prompt[:60]!r}"
                    return result

            # Collect token totals from pi-token-stats.
            pt, ct, tt = get_pi_tokens(workspace, pi_model)
            result.prompt_tokens = pt
            result.completion_tokens = ct
            result.total_tokens = tt

        else:
            # ── endemos / standard / no-grammar: direct API modes ─────────────
            conversation: list[dict[str, Any]] = []

            for user_prompt in scenario.turns:
                conversation.append({"role": "user", "content": user_prompt})

                if mode == "standard":
                    # ── standard mode: plain LLM, no tools ───────────────────────
                    # No grammar, no tool definitions, no ToolExecutor calls.
                    # The model responds with prose/code only; the workspace is
                    # unchanged.  Assertions will fail for any scenario that
                    # requires file creation or modification.
                    sys_prompt = build_system_prompt(STANDARD_SYSTEM_PROMPT, git)
                    messages = [{"role": "system", "content": sys_prompt}, *conversation]

                    try:
                        data = call_model(endpoint, model_name, None, messages)
                    except requests.RequestException as exc:
                        result.failure = f"model call failed: {exc}"
                        return result

                    usage = data.get("usage", {})
                    result.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    result.completion_tokens += int(usage.get("completion_tokens", 0))
                    result.total_tokens += int(usage.get("total_tokens", 0))

                    response_text = data["choices"][0]["message"].get("content") or ""
                    conversation.append({"role": "assistant", "content": response_text})
                    # No tool execution — turn ends here regardless of content.

                else:
                    # ── endemos / no-grammar: <tool> envelope format ──────────────
                    tool_calls_this_turn = 0
                    while True:
                        sys_prompt = build_system_prompt(template, git)
                        messages = [{"role": "system", "content": sys_prompt}, *conversation]

                        try:
                            data = call_model(endpoint, model_name, grammar, messages)
                        except requests.RequestException as exc:
                            result.failure = f"model call failed: {exc}"
                            return result

                        usage = data.get("usage", {})
                        result.prompt_tokens += int(usage.get("prompt_tokens", 0))
                        result.completion_tokens += int(usage.get("completion_tokens", 0))
                        result.total_tokens += int(usage.get("total_tokens", 0))

                        raw = data["choices"][0]["message"]["content"]
                        kind, payload = parse_output(raw)
                        conversation.append({"role": "assistant", "content": raw})

                        if kind == "error":
                            result.grammar_errors += 1
                            result.failure = f"grammar/parse error: {payload}"
                            return result

                        if kind == "response":
                            break  # turn complete; move to next user prompt

                        # ── execute tool ──────────────────────────────────────────
                        tool_calls_this_turn += 1
                        tool_name = payload.get("tool", "unknown")
                        result.tool_calls.append(tool_name)

                        try:
                            tool_result = executor.execute(payload)
                            if tool_name in MUTATING_TOOLS:
                                commit_hash = git.commit_all(f"tool:{tool_name}")
                                ack: dict[str, Any] = {"ok": True, "hash": commit_hash}
                            else:
                                ack = {"ok": True, "result": tool_result}
                        except (ToolError, RuntimeError, KeyError, ValueError) as exc:
                            ack = {"ok": False, "error": str(exc)}

                        conversation.append({
                            "role": "user",
                            "content": json.dumps({"tool_result": ack}, ensure_ascii=False),
                        })

                        if tool_calls_this_turn >= MAX_TOOL_CALLS_PER_TURN:
                            result.failure = (
                                f"hit {MAX_TOOL_CALLS_PER_TURN}-call limit "
                                f"on turn: {user_prompt[:60]!r}"
                            )
                            return result

        # ── check assertions (same for all modes) ─────────────────────────────
        for assertion in scenario.assertions:
            ok, detail = assertion.check(workspace)
            if not ok:
                result.failure = detail
                return result

    result.passed = True
    return result


# ── scenario catalogue ────────────────────────────────────────────────────────
#
# Thirteen scenarios covering every tool type and common coding-assistant
# workflows.  Each scenario targets a specific tool (or combination) while
# being realistic enough to exercise the full grammar → parse → execute loop.

SCENARIOS: list[ScenarioTest] = [
    # ── file creation ─────────────────────────────────────────────────────────
    ScenarioTest(
        name="file_create_simple",
        description="write_file: create a single Python file from scratch.",
        fixtures={},
        turns=[
            'Create a file called greet.py containing a function greet(name) '
            'that returns the string "Hello, {name}!".',
        ],
        assertions=[
            FileExists("greet.py", contains=["def greet", "name"]),
        ],
    ),
    ScenarioTest(
        name="file_create_multifile",
        description="write_file ×2: create two files in one task.",
        fixtures={},
        turns=[
            "Create app.py with a main() function that prints 'ready', "
            "and requirements.txt that lists flask on its own line.",
        ],
        assertions=[
            FileExists("app.py", contains=["def main"]),
            # 'Flask' (PyPI canonical) and 'flask' are both valid — match either.
            FileExists("requirements.txt", contains_icase=["flask"]),
        ],
    ),

    # ── reading ───────────────────────────────────────────────────────────────
    ScenarioTest(
        name="file_read_report",
        description="read_file + response: model reads a file and summarises it.",
        fixtures={
            "info.txt": "Author: Alice\nVersion: 2.1\nLicense: MIT\n",
        },
        turns=[
            "Read info.txt and tell me the author, version, and license.",
        ],
        assertions=[
            # File is unchanged — model should only read, not modify.
            FileExists("info.txt", contains=["Author: Alice"]),
        ],
    ),

    # ── inline edit ───────────────────────────────────────────────────────────
    ScenarioTest(
        name="inline_edit_patch",
        description="patch_file: change a single value in an existing file.",
        fixtures={
            "config.py": "DEBUG = True\nPORT = 8080\nHOST = 'localhost'\n",
        },
        turns=[
            "In config.py, change DEBUG to False. Leave everything else unchanged.",
        ],
        assertions=[
            FileExists(
                "config.py",
                contains=["DEBUG = False", "PORT = 8080"],
                excludes=["DEBUG = True"],
            ),
        ],
    ),
    ScenarioTest(
        name="inline_edit_write",
        description="write_file (overwrite): replace contents of an existing file.",
        fixtures={
            "notes.txt": "old content here\n",
        },
        turns=[
            "Overwrite notes.txt with the single line: 'updated content'.",
        ],
        assertions=[
            FileExists("notes.txt", contains=["updated content"], excludes=["old content"]),
        ],
    ),

    # ── cross-file refactor ───────────────────────────────────────────────────
    ScenarioTest(
        name="cross_file_refactor",
        description=(
            "read_file + patch_file ×2: rename a function across two files "
            "over two turns."
        ),
        fixtures={
            "lib.py": (
                "def calculate_total(items):\n"
                "    \"\"\"Return the sum of items.\"\"\"\n"
                "    return sum(items)\n"
            ),
            "main.py": (
                "from lib import calculate_total\n\n"
                "result = calculate_total([1, 2, 3])\n"
                "print(result)\n"
            ),
        },
        turns=[
            "Rename the function calculate_total to sum_items in lib.py.",
            "Update main.py to import and call sum_items instead of calculate_total.",
        ],
        assertions=[
            FileExists("lib.py", contains=["def sum_items"], excludes=["calculate_total"]),
            FileExists("main.py", contains=["sum_items"], excludes=["calculate_total"]),
        ],
    ),

    # ── prose creation and editing ────────────────────────────────────────────
    ScenarioTest(
        name="prose_create_readme",
        description="write_file: create a markdown README with a required heading.",
        fixtures={},
        turns=[
            "Create README.md with the heading '# My Project' on the first line, "
            "followed by a one-sentence description of what the project does.",
        ],
        assertions=[
            FileExists("README.md", contains=["# My Project"]),
        ],
    ),
    ScenarioTest(
        name="prose_edit_heading",
        description="patch_file: update the title in an existing markdown file.",
        fixtures={
            "README.md": "# My Project\n\nThis project does nothing yet.\n",
        },
        turns=[
            "Update README.md: change the heading from '# My Project' to '# My App'.",
        ],
        assertions=[
            FileExists("README.md", contains=["# My App"], excludes=["# My Project"]),
        ],
    ),

    # ── directory operations ──────────────────────────────────────────────────
    ScenarioTest(
        name="directory_listing",
        description="list_dir + response: model lists the workspace and reports back.",
        fixtures={
            "alpha.py": "",
            "beta.py": "",
            "sub/gamma.py": "",
        },
        turns=[
            "List the contents of the workspace and tell me how many Python files are present.",
        ],
        assertions=[
            # Model only reads; no files should be added or removed.
            FileExists("alpha.py"),
            FileExists("beta.py"),
            FileExists("sub/gamma.py"),
        ],
    ),
    ScenarioTest(
        name="mkdir_and_write",
        description="mkdir + write_file: create a package directory with an init file.",
        fixtures={},
        turns=[
            "Create a directory called src and place an empty __init__.py inside it.",
        ],
        assertions=[
            DirExists("src"),
            FileExists("src/__init__.py"),
        ],
    ),

    # ── file lifecycle ────────────────────────────────────────────────────────
    ScenarioTest(
        name="file_move",
        description="move_file: rename a file; source must disappear, destination must appear.",
        fixtures={
            "draft.txt": "Work in progress.\n",
        },
        turns=[
            "Rename draft.txt to final.txt.",
        ],
        assertions=[
            FileAbsent("draft.txt"),
            FileExists("final.txt", contains=["Work in progress"]),
        ],
    ),
    ScenarioTest(
        name="file_delete",
        description="delete_file: remove a specified file.",
        fixtures={
            "temp.txt": "temporary data\n",
        },
        turns=[
            "Delete the file temp.txt.",
        ],
        assertions=[
            FileAbsent("temp.txt"),
        ],
    ),

    # ── command execution ─────────────────────────────────────────────────────
    ScenarioTest(
        name="run_cmd",
        description=(
            "run_cmd + response: model runs a Python script and reports its output."
        ),
        fixtures={
            "hello.py": "print('hello from endemos')\n",
        },
        turns=[
            "Run hello.py with python3 and tell me what it printed.",
        ],
        assertions=[
            # The script is not modified; model should only run it and respond.
            FileExists("hello.py", contains=["print("]),
        ],
    ),
]


# ── output formatting ─────────────────────────────────────────────────────────


def print_results(results: list[TestResult]) -> int:
    """Print a summary table with token counts; return the count of failures."""
    n_pass = sum(1 for r in results if r.passed)
    n_fail = len(results) - n_pass

    print("\n── scenario test results ──────────────────────────────────────────────────────────────")
    print(f"{'scenario':<28}{'result':<8}{'tools called':<34}{'prompt':>8}{'compl':>7}{'total':>7}  detail")
    print("─" * 110)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        tools_str = ", ".join(r.tool_calls) if r.tool_calls else "(none)"
        if len(tools_str) > 32:
            tools_str = tools_str[:29] + "..."
        detail = r.failure if not r.passed else ""
        print(
            f"{r.name:<28}{status:<8}{tools_str:<34}"
            f"{r.prompt_tokens:>8}{r.completion_tokens:>7}{r.total_tokens:>7}  {detail}"
        )

    total_prompt = sum(r.prompt_tokens for r in results)
    total_compl  = sum(r.completion_tokens for r in results)
    total_all    = sum(r.total_tokens for r in results)
    print("─" * 110)
    print(f"{'TOTAL':<28}{'':<8}{'':<34}{total_prompt:>8}{total_compl:>7}{total_all:>7}")

    print()
    print(f"passed {n_pass}/{len(results)}   failed {n_fail}/{len(results)}")
    return n_fail


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end scenario tests for Endemos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Modes:\n"
            "  endemos    GBNF grammar + <tool> envelope (production default)\n"
            "  standard   Plain LLM call, no tools, no grammar — shows baseline\n"
            "  harness    pi coding agent, no grammar, standard OpenAI tools\n"
            "  no-grammar Endemos prompt without grammar (diagnostic)\n"
            "\n"
            "Single-scenario examples:\n"
            "  python3 benchmark/scenario_tests.py file_create_simple\n"
            "  python3 benchmark/scenario_tests.py --mode harness file_delete\n"
            "  python3 benchmark/scenario_tests.py --list-scenarios\n"
        ),
    )
    parser.add_argument(
        "scenario",
        nargs="?",
        default=None,
        metavar="SCENARIO",
        help=(
            "Run only scenarios whose name contains this substring. "
            "Use --list-scenarios to see all names. "
            "Example: 'file_create_simple' or just 'create'."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["endemos", "standard", "harness", "no-grammar"],
        default="endemos",
        help="Test mode (default: endemos).",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="Print all scenario names and exit.",
    )
    parser.add_argument(
        "--results-file",
        metavar="PATH",
        default=None,
        help=(
            "Write a structured JSON result file to PATH in addition to stdout. "
            "Used by run_benchmark.py to collect results for aggregation."
        ),
    )
    args = parser.parse_args()
    mode: Mode = args.mode  # type: ignore[assignment]

    # --list-scenarios: just print names and exit
    if args.list_scenarios:
        for s in SCENARIOS:
            print(f"  {s.name:<30}  {s.description}")
        sys.exit(0)

    endpoint = os.getenv("LLAMA_ENDPOINT", "http://localhost:8080/v1/chat/completions")
    model_name = os.getenv("MODEL_NAME", "Qwen_Qwen3.5-9B-Q4_K_M")
    grammar_file = os.getenv("GRAMMAR_FILE", "tools.gbnf")
    pi_model = os.getenv("PI_MODEL", f"local/{model_name}")

    if mode == "standard":
        grammar: str | None = None
        grammar_label = "none (plain LLM, no tools)"
    elif mode == "harness":
        grammar = None
        grammar_label = f"none (pi harness, OpenAI tools)  pi_model={pi_model}"
    elif mode == "no-grammar":
        grammar = None
        grammar_label = "none (Endemos prompt, no grammar)"
    else:
        # Grammar is applied server-side via --grammar-file at startup;
        # do not duplicate it in per-request payloads.
        grammar = None
        grammar_label = grammar_file

    template_file = os.getenv("TEMPLATE_FILE", "chat_template.jinja")
    template = (_REPO_ROOT / "templates" / template_file).read_text(encoding="utf-8")

    name_filter = args.scenario.lower() if args.scenario else None
    selected = [
        s for s in SCENARIOS
        if name_filter is None or name_filter in s.name.lower()
    ]

    if not selected:
        print(f"No scenarios match {name_filter!r}. Run --list-scenarios to see all names.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Running {len(selected)} scenario(s) against {endpoint}")
    print(f"Model: {model_name}   Mode: {mode}   Grammar: {grammar_label}\n")

    results: list[TestResult] = []
    for scenario in selected:
        print(f"  {scenario.name:<30}", end="", flush=True)
        r = run_scenario_test(
            scenario, endpoint, model_name, grammar, template,
            mode=mode, pi_model=pi_model,
        )
        print("PASS" if r.passed else f"FAIL  {r.failure}")
        results.append(r)

    failures = print_results(results)

    if args.results_file:
        import datetime
        out = Path(args.results_file)
        out.parent.mkdir(parents=True, exist_ok=True)
        scenarios_json = [
            {
                "name": r.name,
                "passed": r.passed,
                "failure": r.failure,
                "tool_calls": r.tool_calls,
                "grammar_errors": r.grammar_errors,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "total_tokens": r.total_tokens,
            }
            for r in results
        ]
        totals_json = {
            "passed": sum(1 for r in results if r.passed),
            "failed": sum(1 for r in results if not r.passed),
            "prompt_tokens": sum(r.prompt_tokens for r in results),
            "completion_tokens": sum(r.completion_tokens for r in results),
            "total_tokens": sum(r.total_tokens for r in results),
        }
        payload = {
            "schema_version": 1,
            "suite": "scenarios",
            "mode": mode,
            "model": model_name,
            "timestamp": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "scenarios": scenarios_json,
            "totals": totals_json,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nResults written to {out}")

    sys.exit(1 if failures > 0 else 0)


if __name__ == "__main__":
    main()
