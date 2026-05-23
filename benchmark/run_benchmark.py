"""Benchmark orchestrator — manages llama-server lifecycle and dispatches test suites.

Two execution paths:

  native   Start/stop llama-server locally, run scenario tests and compare directly.
           Suitable for the Claude Code sandbox and GitHub Actions.

  docker   Drive the Docker Compose workflow, capturing results to a mounted volume.
           Suitable for end-to-end Docker validation on hardware with a GPU.

Both paths write structured JSON results to --results-dir, then call aggregate.py
to produce report.json and report.md.

Usage
-----
  # Single scenario, grammar on (quick smoke-test):
  python3 benchmark/run_benchmark.py native \\
      --scenario file_create_simple --skip-compare --skip-harness

  # Full native run (requires llama-server binary and model):
  python3 benchmark/run_benchmark.py native

  # Full native run with custom binary/model paths:
  python3 benchmark/run_benchmark.py native \\
      --llama-server-bin /tmp/llama.cpp/build/bin/llama-server \\
      --model-path /tmp/models/Qwen3.5-4B-Q4_K_M.gguf

  # Docker run (endemos only):
  python3 benchmark/run_benchmark.py docker --skip-harness

Environment variables (native path only):
  LLAMA_ENDPOINT   override server URL (default: http://localhost:<port>/v1/chat/completions)
  MODEL_NAME       model identifier logged in records (default: derived from --model-path)
  TEMPERATURE      sampling temperature (default: 0.2)
  GRAMMAR_FILE     grammar filename under grammar/ (default: tools.gbnf)
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCHMARK_DIR = _REPO_ROOT / "benchmark"
_GRAMMAR_DIR = _REPO_ROOT / "grammar"

DEFAULT_SERVER_BIN = "/tmp/llama.cpp/build/bin/llama-server"
DEFAULT_MODEL_PATH = "/tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_GRAMMAR_FILE = str(_GRAMMAR_DIR / "tools.gbnf")
DEFAULT_PORT = 8080
HEALTH_TIMEOUT_SECS = 180  # max seconds to wait for server to become healthy


# ── server lifecycle ──────────────────────────────────────────────────────────


def start_server(
    bin_path: str,
    model_path: str,
    port: int,
    grammar_file: str | None,
    n_threads: int = 4,
    ctx_size: int = 8192,
) -> subprocess.Popen:
    """Start llama-server in the background, return the Popen handle."""
    import tempfile
    cmd = [
        bin_path,
        "-m", model_path,
        "-ngl", "0",
        "-t", str(n_threads),
        "-c", str(ctx_size),
        "--host", "0.0.0.0",
        "--port", str(port),
        "--reasoning", "off",
    ]
    if grammar_file:
        cmd += ["--grammar-file", grammar_file]

    grammar_label = grammar_file or "none"
    log_path = Path(tempfile.gettempdir()) / f"llama-server-{port}.log"
    print(f"[server] starting  port={port}  grammar={grammar_label}  log={log_path}")
    log_fh = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=log_fh,
    )
    # Stash the file handle on the process so stop_server can close it.
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def wait_for_server(port: int, proc: subprocess.Popen, timeout: int = HEALTH_TIMEOUT_SECS) -> bool:
    """Poll /health until the server is ready, the process exits, or timeout expires."""
    url = f"http://localhost:{port}/health"
    deadline = time.monotonic() + timeout
    dots = 0
    while time.monotonic() < deadline:
        # Fail fast if the server process has already exited.
        if proc.poll() is not None:
            print(f"\n[server] process exited early (code {proc.returncode})")
            log_path = Path(f"/tmp/llama-server-{port}.log")
            if log_path.exists():
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                print(f"[server] last 1000 chars of log:\n{tail}")
            return False
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200 and r.json().get("status") == "ok":
                print(f" ready ({int(time.monotonic() - (deadline - timeout))}s)")
                return True
        except requests.RequestException:
            pass
        if dots % 10 == 0:
            print("  waiting for server", end="", flush=True)
        print(".", end="", flush=True)
        dots += 1
        time.sleep(2)
    print(f"\n[server] timed out after {timeout}s")
    return False


def stop_server(proc: subprocess.Popen) -> None:
    """Gracefully stop the server process and close its log file."""
    if proc.poll() is None:
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log_fh = getattr(proc, "_log_fh", None)
    if log_fh is not None:
        try:
            log_fh.close()
        except OSError:
            pass
    print("[server] stopped")


# ── suite runners ─────────────────────────────────────────────────────────────


def run_scenario_suite(
    mode: str,
    results_dir: Path,
    endpoint: str,
    model_name: str,
    scenario_filter: str | None,
    extra_env: dict[str, str] | None = None,
) -> int:
    """Run scenario_tests.py for one mode; return exit code."""
    results_file = results_dir / f"scenarios_{mode}.json"
    cmd = [
        sys.executable,
        str(_BENCHMARK_DIR / "scenario_tests.py"),
        "--mode", mode,
        "--results-file", str(results_file),
    ]
    if scenario_filter:
        cmd.append(scenario_filter)

    env = os.environ.copy()
    env["LLAMA_ENDPOINT"] = endpoint
    env["MODEL_NAME"] = model_name
    if extra_env:
        env.update(extra_env)

    print(f"\n[suite] scenario tests — mode={mode}")
    result = subprocess.run(cmd, env=env)
    return result.returncode


def run_compare_suite(
    results_dir: Path,
    endpoint: str,
    model_name: str,
    extra_env: dict[str, str] | None = None,
) -> int:
    """Run compare.py; return exit code."""
    summary_file = results_dir / "compare_summary.json"
    cmd = [
        sys.executable,
        str(_BENCHMARK_DIR / "compare.py"),
        "--summary-file", str(summary_file),
    ]

    env = os.environ.copy()
    env["LLAMA_ENDPOINT"] = endpoint
    env["MODEL_NAME"] = model_name
    if extra_env:
        env.update(extra_env)

    print("\n[suite] token comparison (traditional vs endemos)")
    result = subprocess.run(cmd, env=env)
    return result.returncode


def run_aggregate(results_dir: Path) -> int:
    """Run aggregate.py; return exit code."""
    cmd = [
        sys.executable,
        str(_BENCHMARK_DIR / "aggregate.py"),
        "--results-dir", str(results_dir),
    ]
    print("\n[aggregate] building report")
    result = subprocess.run(cmd)
    return result.returncode


# ── native path ───────────────────────────────────────────────────────────────


def native(args: argparse.Namespace) -> int:
    """Run the full benchmark suite against a local llama-server."""
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    bin_path = args.llama_server_bin
    model_path = args.model_path
    port = args.port
    grammar_file = args.grammar_file
    endpoint = f"http://localhost:{port}/v1/chat/completions"

    # Derive model name from path if not overridden
    model_name = os.getenv(
        "MODEL_NAME",
        Path(model_path).stem,
    )

    exit_codes: list[int] = []

    # ── 1. Endemos scenarios (grammar on) ─────────────────────────────────────
    print("\n=== Step 1/3: endemos scenario tests (grammar on) ===")
    proc = start_server(bin_path, model_path, port, grammar_file)
    try:
        if not wait_for_server(port, proc):
            proc.kill()
            return 1
        ec = run_scenario_suite(
            mode="endemos",
            results_dir=results_dir,
            endpoint=endpoint,
            model_name=model_name,
            scenario_filter=args.scenario,
        )
        exit_codes.append(ec)
    finally:
        stop_server(proc)

    # ── 2. Harness scenarios (grammar off) ────────────────────────────────────
    if not args.skip_harness:
        print("\n=== Step 2/3: harness scenario tests (grammar off) ===")
        proc = start_server(bin_path, model_path, port, grammar_file=None)
        try:
            if not wait_for_server(port, proc):
                proc.kill()
                exit_codes.append(1)
            else:
                pi_model = os.getenv("PI_MODEL", f"local/{model_name}")
                ec = run_scenario_suite(
                    mode="harness",
                    results_dir=results_dir,
                    endpoint=endpoint,
                    model_name=model_name,
                    scenario_filter=args.scenario,
                    extra_env={"PI_MODEL": pi_model},
                )
                exit_codes.append(ec)
        finally:
            stop_server(proc)
    else:
        print("\n[skip] harness scenarios (--skip-harness)")

    # ── 3. Token comparison (grammar on) ─────────────────────────────────────
    if not args.skip_compare:
        print("\n=== Step 3/3: token comparison (traditional vs endemos) ===")
        proc = start_server(bin_path, model_path, port, grammar_file)
        try:
            if not wait_for_server(port, proc):
                proc.kill()
                exit_codes.append(1)
            else:
                ec = run_compare_suite(
                    results_dir=results_dir,
                    endpoint=endpoint,
                    model_name=model_name,
                )
                exit_codes.append(ec)
        finally:
            stop_server(proc)
    else:
        print("\n[skip] token comparison (--skip-compare)")

    # ── aggregate ─────────────────────────────────────────────────────────────
    run_aggregate(results_dir)

    overall = 1 if any(ec != 0 for ec in exit_codes) else 0
    print(f"\n{'✓ all suites passed' if overall == 0 else '✗ one or more suites had failures'}")
    return overall


# ── docker path ───────────────────────────────────────────────────────────────


def docker(args: argparse.Namespace) -> int:
    """Run the benchmark suites via Docker Compose with a shared results volume."""
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    compose_file = args.compose_file
    volume_mount = f"{results_dir}:/app/benchmark/results"

    exit_codes: list[int] = []

    # ── 1. Endemos mode (GRAMMAR_ENABLED=true) ─────────────────────────────────
    print("\n=== Docker step 1/2: endemos scenarios (grammar on) ===")
    endemos_cmd = [
        "docker", "compose",
        "-f", compose_file,
        "run", "--rm",
        "-v", volume_mount,
        "-e", "GRAMMAR_ENABLED=true",
        "endemos",
        "python3", "/app/benchmark/scenario_tests.py",
        "--mode", "endemos",
        "--results-file", "/app/benchmark/results/scenarios_endemos.json",
    ]
    if args.scenario:
        endemos_cmd.append(args.scenario)

    print(f"[docker] {' '.join(endemos_cmd)}")
    result = subprocess.run(endemos_cmd)
    exit_codes.append(result.returncode)

    # ── 2. Harness mode (GRAMMAR_ENABLED=false) ────────────────────────────────
    if not args.skip_harness:
        print("\n=== Docker step 2/2: harness scenarios (grammar off) ===")
        harness_cmd = [
            "docker", "compose",
            "-f", compose_file,
            "run", "--rm",
            "-v", volume_mount,
            "-e", "GRAMMAR_ENABLED=false",
            "endemos",
            "python3", "/app/benchmark/scenario_tests.py",
            "--mode", "harness",
            "--results-file", "/app/benchmark/results/scenarios_harness.json",
        ]
        if args.scenario:
            harness_cmd.append(args.scenario)

        print(f"[docker] {' '.join(harness_cmd)}")
        result = subprocess.run(harness_cmd)
        exit_codes.append(result.returncode)
    else:
        print("\n[skip] harness scenarios (--skip-harness)")

    # ── aggregate ─────────────────────────────────────────────────────────────
    run_aggregate(results_dir)

    overall = 1 if any(ec != 0 for ec in exit_codes) else 0
    print(f"\n{'✓ all suites passed' if overall == 0 else '✗ one or more suites had failures'}")
    return overall


# ── entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Endemos benchmark orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Quick smoke-test (one scenario, grammar on, no compare):\n"
            "  python3 benchmark/run_benchmark.py native \\\n"
            "      --scenario file_create_simple --skip-compare --skip-harness\n"
            "\n"
            "  # Full native run:\n"
            "  python3 benchmark/run_benchmark.py native\n"
            "\n"
            "  # Custom model path (e.g. 4B for CI):\n"
            "  python3 benchmark/run_benchmark.py native \\\n"
            "      --model-path /tmp/models/Qwen3.5-4B-Q4_K_M.gguf\n"
            "\n"
            "  # Docker (endemos only):\n"
            "  python3 benchmark/run_benchmark.py docker --skip-harness\n"
        ),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── native ────────────────────────────────────────────────────────────────
    native_p = subparsers.add_parser(
        "native",
        help="Run benchmarks against a locally managed llama-server.",
    )
    native_p.add_argument(
        "--llama-server-bin",
        metavar="PATH",
        default=DEFAULT_SERVER_BIN,
        help=f"Path to llama-server binary (default: {DEFAULT_SERVER_BIN}).",
    )
    native_p.add_argument(
        "--model-path",
        metavar="PATH",
        default=DEFAULT_MODEL_PATH,
        help=f"Path to the GGUF model file (default: {DEFAULT_MODEL_PATH}).",
    )
    native_p.add_argument(
        "--grammar-file",
        metavar="PATH",
        default=DEFAULT_GRAMMAR_FILE,
        help=f"Path to the GBNF grammar file (default: {DEFAULT_GRAMMAR_FILE}).",
    )
    native_p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port for llama-server (default: {DEFAULT_PORT}).",
    )
    native_p.add_argument(
        "--results-dir",
        metavar="PATH",
        default="benchmark/results",
        help="Directory to write result JSON files (default: benchmark/results).",
    )
    native_p.add_argument(
        "--skip-compare",
        action="store_true",
        help="Skip the traditional-vs-endemos token comparison run.",
    )
    native_p.add_argument(
        "--skip-harness",
        action="store_true",
        help="Skip the pi harness scenario run.",
    )
    native_p.add_argument(
        "--scenario",
        metavar="FILTER",
        default=None,
        help=(
            "Run only scenarios whose name contains FILTER. "
            "Applied to both endemos and harness runs."
        ),
    )

    # ── docker ────────────────────────────────────────────────────────────────
    docker_p = subparsers.add_parser(
        "docker",
        help="Run benchmarks via Docker Compose with a shared results volume.",
    )
    docker_p.add_argument(
        "--compose-file",
        metavar="PATH",
        default="docker-compose.yml",
        help="Docker Compose file to use (default: docker-compose.yml).",
    )
    docker_p.add_argument(
        "--results-dir",
        metavar="PATH",
        default="benchmark/results",
        help="Host directory mounted into the container for results (default: benchmark/results).",
    )
    docker_p.add_argument(
        "--skip-harness",
        action="store_true",
        help="Skip the harness (GRAMMAR_ENABLED=false) Docker run.",
    )
    docker_p.add_argument(
        "--scenario",
        metavar="FILTER",
        default=None,
        help="Run only scenarios matching this name fragment.",
    )

    args = parser.parse_args()

    if args.command == "native":
        sys.exit(native(args))
    elif args.command == "docker":
        sys.exit(docker(args))


if __name__ == "__main__":
    main()
