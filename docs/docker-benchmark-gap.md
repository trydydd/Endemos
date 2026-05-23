# Docker benchmark aggregation — resolved

## Status: resolved

The benchmark orchestrator (`benchmark/run_benchmark.py`) closes this gap.
It manages server lifecycle, dispatches test suites, and calls `benchmark/aggregate.py`
at the end regardless of individual suite exit codes.  Both Docker and native execution
paths are supported.

---

## Previous state

Running the full benchmark suite (Endemos mode + pi harness mode) in Docker
required two separate `docker compose run` invocations because each mode needs
a different server configuration:

```bash
# Endemos mode — grammar on (default)
docker compose run --rm endemos \
    python3 /app/benchmark/scenario_tests.py --mode endemos

# Pi harness mode — grammar off
GRAMMAR_ENABLED=false docker compose run --rm endemos \
    python3 /app/benchmark/scenario_tests.py --mode harness
```

Each container started its own `llama-server` instance, ran its tests, printed
results to stdout, and exited.  There was no automated step that combined the
two result sets into a single comparison table.

---

## Solution

### Orchestrator (`benchmark/run_benchmark.py`)

Manages the full lifecycle for both Docker and native paths:

```bash
# Docker — endemos + harness, aggregated:
python3 benchmark/run_benchmark.py docker

# Docker — endemos only:
python3 benchmark/run_benchmark.py docker --skip-harness

# Native (Claude Code sandbox / GitHub Actions):
python3 benchmark/run_benchmark.py native \
    --llama-server-bin /tmp/llama.cpp/build/bin/llama-server \
    --model-path /tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf
```

### Structured result files

Each suite writes a JSON file to `benchmark/results/`:

| File | Written by |
|------|-----------|
| `scenarios_endemos.json` | `scenario_tests.py --mode endemos --results-file ...` |
| `scenarios_harness.json` | `scenario_tests.py --mode harness --results-file ...` |
| `compare_summary.json`   | `compare.py --summary-file ...` |

### Aggregation (`benchmark/aggregate.py`)

Presence-based — reads whatever files exist and marks the rest as skipped.
Produces `benchmark/results/report.json` and `benchmark/results/report.md`.

```bash
# Re-run after any partial results:
python3 benchmark/aggregate.py --results-dir benchmark/results
```

### GitHub Actions

`.github/workflows/benchmark.yml` runs the native path on `ubuntu-latest`
using the Qwen3.5-4B Q4\_K\_M model (fits the 7 GB runner RAM limit).
The step summary displays `report.md` and all result files are uploaded
as a `benchmark-results` artifact (retained 90 days).

The native path remains the recommended workflow for Claude Code sandbox
testing where Docker is unavailable.
