# Docker benchmark aggregation — known gap

## Current state

Running the full benchmark suite (Endemos mode + pi harness mode) in Docker
requires two separate `docker compose run` invocations because each mode needs
a different server configuration:

```bash
# Endemos mode — grammar on (default)
docker compose run --rm endemos \
    python3 /app/benchmark/scenario_tests.py --mode endemos

# Pi harness mode — grammar off
GRAMMAR_ENABLED=false docker compose run --rm endemos \
    python3 /app/benchmark/scenario_tests.py --mode harness
```

Each container starts its own `llama-server` instance, runs its tests, prints
results to stdout, and exits. There is currently no automated step that
combines the two result sets into a single comparison table.

## The gap

`scenario_tests.py` produces a per-run results table on stdout. `compare.py`
runs its own scenarios internally and writes per-call records to
`benchmark_results.jsonl`. Neither tool is designed to read output produced
by a prior separate run and combine it with a new run.

To produce a combined comparison today you read the stdout of both runs
manually.

## Planned solution

A benchmark orchestrator script that:

1. Calls `docker compose run` for the Endemos mode, captures stdout and any
   JSONL written to a mounted results volume.
2. Calls `docker compose run` (with `GRAMMAR_ENABLED=false`) for the pi
   harness mode, same capture.
3. Reads both result sets and produces a unified comparison table — token
   counts, pass/fail rates, and per-scenario diffs between modes.

The results volume mount would look like:

```yaml
# docker-compose.yml (future)
volumes:
  - ./workspace:/workspace
  - ./results:/app/results
```

Each mode would write a mode-tagged JSONL to `/app/results/` so the
orchestrator can find both files after both containers have exited.

The native path (running `scenario_tests.py` directly against a local
`llama-server`) is unaffected and remains the workflow for Claude Code sandbox
testing where Docker is not available.
