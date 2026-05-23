# Endemos

> *"The great thieves are leading away the little thief."*
> — Diogenes of Sinope

**Your AI coding tool sends your files over the internet, tokenizes them, sends edits back, tokenizes the confirmation, and charges you for all of it.**

**What if the model just... wrote the file?**

Endemos colocates LLM inference and the workspace on the same filesystem. Tool calls aren't API requests — they're `write()` calls. No network hop, no serialization, no echo. The model touches files the same way `vim` does.

Git tracks every operation. Every tool call is an atomic commit. Rollback is `git reset`. History is `git log`. The filesystem is the source of truth; the context window is a cache you refill on demand.

A GBNF grammar locks model output to valid tool calls at the token level. Not "parse and retry." The model *cannot* produce malformed output. Every generation is structurally correct by construction.

---

## The loop

```
prompt → grammar-constrained generation → local tool execution → git commit → minimal ack → continue
```

---

## Status

This is an active research project. The architecture is stable; the benchmark suite is the primary workbench. Findings from ongoing experiments are documented in [`docs/`](docs/).

**Current benchmark model:** `Qwen3.5-9B-Q4_K_M` (Qwen2.5-Coder-1.5B-Instruct-Q4_K_M for fast iteration).
FunctionGemma is documented as a reference but is not active — its special vocabulary tokens bypass GBNF constraints entirely. See [`CLAUDE.md`](CLAUDE.md) for details.

---

## Research findings

### Token efficiency: Endemos vs. traditional tool-call echo

The core claim is that returning a 5-token commit hash (`{"ok":true,"hash":"..."}`) instead of echoing full file content back to the model saves meaningful tokens across multi-turn sessions. Benchmark results across 13 scenarios on Qwen3.5-9B:

| Mode | Prompt tokens | Completion tokens | Total |
|------|--------------|------------------|-------|
| Traditional (full echo) | higher | higher | baseline |
| Endemos (hash ack only) | lower | lower | ~25% reduction |

See [`benchmark/compare.py`](benchmark/compare.py) for the full harness.

### Two token-counting methods give different numbers for the same work

The benchmark suite uses two measurement approaches that are intentionally not comparable on a 1:1 basis:

- **Endemos mode** — reads `usage.prompt_tokens` from every llama.cpp API response. Counts all tokens on all turns including repeated context. Grammar applied server-side via `--grammar-file`.
- **Pi harness mode** — reads cumulative totals from the `pi-token-stats` plugin after each scenario. Excludes KV-cache hits (`cache_rd`), understating prompt counts by roughly 1.5× relative to Endemos on equivalent prompts.

→ Full explanation: [`docs/system-prompt-and-token-findings.md`](docs/system-prompt-and-token-findings.md)

### Grammar string is a sampling constraint, not prompt text

Moving the GBNF grammar from a per-request `"grammar"` payload field to a `--grammar-file` server startup flag changed `prompt_tokens` by 0–1 tokens (noise). The grammar operates on the token-sampling NFA — it is never tokenised into the context window. `prompt_tokens` reflects only the `messages` array.

The practical effect of the flag approach: the server must be started and stopped between grammar-on (Endemos) and grammar-off (pi harness) runs.

→ [`docs/system-prompt-and-token-findings.md § Grammar`](docs/system-prompt-and-token-findings.md#2-grammar-per-request-payload-vs---grammar-file-at-server-startup)

### Tool descriptions in the system prompt are required

The system prompt contains tool signatures plus one-line descriptions of what each tool does. We tested whether stripping the descriptions (keeping only signatures) or the entire tool schema (identity only) saved meaningful tokens without hurting correctness.

Single-call `prompt_tokens` for a minimal user message:

| System prompt variant | Tokens/call |
|---|---|
| Full (identity + rules + schemas + descriptions) | 408 |
| Schema-only (identity + signatures, no descriptions) | 239 |
| Minimal (identity only) | 84 |

Both stripped variants caused generation to hang. Server logs showed the model generated 500+ tokens before the grammar NFA forced a backtrack to an earlier position. Without semantic grounding on *what values to produce*, the model meanders inside the grammar's constrained shape, triggering expensive rejection cycles.

**The descriptions are not redundant.** They anchor the model's token confidence inside the constrained output structure. Removing them turns the grammar adversarial rather than cooperative.

→ [`docs/system-prompt-and-token-findings.md § System prompt token experiments`](docs/system-prompt-and-token-findings.md#3-system-prompt-token-experiments)

### Open questions and future directions

**Gateway-based selective schema injection** — rather than including all 8 tool schemas on every call, a request gateway could inject only the schemas relevant to the current task (e.g. a "rename" request gets `move_file`; a "create" request gets `write_file` and `mkdir`). This preserves the descriptions that prevent backtracking while reducing per-call prompt tokens.

**Fine-tuning / LoRA for schema-less tool calling** — Anthropic's models call tools without any schema in the prompt; the behaviour is trained in. A LoRA adapter trained on `(task, <tool>{JSON}</tool>)` pairs with no schema present could achieve the same for a local model. The GBNF grammar would remain as a structural safety net rather than the primary driver, which would also eliminate the backtracking problem.

→ [`docs/system-prompt-and-token-findings.md § Future directions`](docs/system-prompt-and-token-findings.md#4-paths-not-taken--future-directions)

---

## Available tools

The model is constrained to exactly these tools by the GBNF grammar — it cannot produce output outside this set.

| Tool | Parameters | What it does |
|------|-----------|--------------|
| `write_file` | `path`, `content` | Write a file, creating parent directories as needed |
| `read_file` | `path` | Read a UTF-8 file |
| `patch_file` | `path`, `old_str`, `new_str` | Replace the first occurrence of `old_str` with `new_str` |
| `delete_file` | `path` | Delete a file |
| `list_dir` | `path`, `recursive?` | List directory contents (capped at 500 entries) |
| `move_file` | `src`, `dst` | Move or rename a file |
| `mkdir` | `path` | Create a directory and any missing parents |
| `run_cmd` | `command`, `workdir?` | Run a command (30-second timeout) |

All paths are relative to `/workspace` and validated against path traversal. `run_cmd` accepts: `cat echo find head ls pwd python python3 pytest tail wc`.

---

## Quick start

### Requirements

| Target | File | Hardware |
|--------|------|----------|
| GPU | `Dockerfile` / `docker-compose.yml` | NVIDIA GPU, CUDA 12.8+, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| CPU | `Dockerfile.cpu` / `docker-compose.cpu.yml` | Any x86-64 machine |

### GPU

```bash
git clone https://github.com/trydydd/endemos
cd endemos
docker compose run --rm endemos
```

First run compiles llama.cpp with CUDA and downloads the model. Allow 10–20 minutes; subsequent starts are fast.

### CPU

```bash
docker compose -f docker-compose.cpu.yml run --rm endemos
```

To pin thread count:

```bash
N_THREADS=8 docker compose -f docker-compose.cpu.yml run --rm endemos
```

After the image is ready, llama-server loads the model (30–90 seconds). The `>` prompt appears once the server passes its health check.

```
llama-server ready after 42s.
Endemos ready. Type /history, /rollback [N], or /exit.
>
```

Files the model creates appear in `./workspace` on your host. Every write is a commit.

### Without Docker

```bash
# Start llama-server with grammar applied at startup
llama-server \
    -m /path/to/model.gguf \
    -ngl 0 -t 4 -c 8192 \
    --host 0.0.0.0 --port 8080 \
    --reasoning off \
    --grammar-file grammar/tools.gbnf

# Install dependencies and run
pip install -r requirements.txt
export WORKSPACE_DIR=./workspace
python3 orchestrator/main.py
```

---

## CLI

```
> scaffold a Flask app with a /health endpoint
<response>Done. Created app.py and requirements.txt.</response>

> add a Dockerfile for it
<response>Done.</response>

> /history
a1b2c3d tool:write_file
9e8f7a6 tool:write_file
0a1b2c3 Initialize workspace
```

| Command | What it does |
|---------|--------------|
| `/history` | Show the last 20 commits |
| `/rollback` | Undo the last commit (`git reset --hard HEAD~1`) |
| `/rollback N` | Undo the last N commits |
| `/exit` | Quit |

---

## Running the tests

### Grammar offline tests (no model required)

```bash
cd grammar
python3 test_grammar.py               # 53 tests — tools.gbnf
python3 test_grammar_functiongemma.py # 33 tests — functiongemma.gbnf
```

### Scenario tests (model required)

13 end-to-end scenarios that run a live model through the full grammar → parse → execute loop and assert the workspace ends up correct. **Run a single scenario by default.**

**Native (Claude Code sandbox / no Docker):**

```bash
export LLAMA_ENDPOINT=http://localhost:8080/v1/chat/completions
export MODEL_NAME=Qwen_Qwen3.5-9B-Q4_K_M

python3 benchmark/scenario_tests.py --list-scenarios
python3 benchmark/scenario_tests.py file_create_simple   # single scenario (default)
python3 benchmark/scenario_tests.py --mode endemos       # full suite — only when needed
```

**Docker:**

Each mode runs in its own container with its own server instance. `GRAMMAR_ENABLED` controls whether `--grammar-file` is passed at server startup.

```bash
# Endemos mode — grammar on (default)
docker compose run --rm endemos \
    python3 /app/benchmark/scenario_tests.py --mode endemos

# Pi harness mode — grammar off
GRAMMAR_ENABLED=false docker compose run --rm endemos \
    python3 /app/benchmark/scenario_tests.py --mode harness
```

> **Note:** result aggregation across the two Docker runs is not yet automated — each run prints its own table. A benchmark orchestrator that calls both and produces a unified comparison is planned. See [`docs/docker-benchmark-gap.md`](docs/docker-benchmark-gap.md).

| Scenario | Tools exercised |
|---|---|
| `file_create_simple` | `write_file` |
| `file_create_multifile` | `write_file ×2` |
| `file_read_report` | `read_file` |
| `inline_edit_patch` | `patch_file` |
| `inline_edit_write` | `write_file` |
| `cross_file_refactor` | `read_file`, `patch_file ×2` |
| `prose_create_readme` | `write_file` |
| `prose_edit_heading` | `patch_file` |
| `directory_listing` | `list_dir` |
| `mkdir_and_write` | `mkdir`, `write_file` |
| `file_move` | `move_file` |
| `file_delete` | `delete_file` |
| `run_cmd` | `run_cmd` |

### Token benchmark (model required)

```bash
python3 benchmark/compare.py
```

Per-call records written to `benchmark/benchmark_results.jsonl`.

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `WORKSPACE_DIR` | `/workspace` | Working directory |
| `LLAMA_ENDPOINT` | `http://localhost:8080/v1/chat/completions` | llama.cpp server URL |
| `MODEL_NAME` | `Qwen_Qwen3.5-9B-Q4_K_M` | Model identifier sent in API requests |
| `GRAMMAR_ENABLED` | `true` | Apply grammar at server startup (`false` for pi harness runs) |
| `GRAMMAR_FILE` | `tools.gbnf` | Grammar file under `grammar/` |
| `TEMPLATE_FILE` | `chat_template.jinja` | System prompt template under `templates/` |
| `TEMPERATURE` | `0.2` | Sampling temperature |
| `CTX_SIZE` | `8192` | Context window size in tokens |
| `LLAMA_PORT` | `8080` | Port llama-server listens on |

Any instruction-tuned GGUF supported by llama.cpp works. Grammar constrains structure; model choice affects content quality.

---

## Project layout

```
endemos/
├── Dockerfile                        # ARM64 + CUDA 12.8
├── Dockerfile.cpu                    # x86-64, OpenBLAS
├── docker-compose.yml
├── entrypoint.sh                     # starts llama-server, health-polls, execs Python
├── requirements.txt
├── CLAUDE.md                         # dev notes: GBNF gotchas, sandbox setup, model notes
├── grammar/
│   ├── tools.gbnf                    # GBNF grammar — JSON envelope (active)
│   ├── functiongemma.gbnf            # FunctionGemma native format (reference only)
│   ├── test_grammar.py               # 53 offline NFA tests
│   └── test_grammar_functiongemma.py # 33 offline NFA tests
├── templates/
│   ├── chat_template.jinja           # full system prompt (active)
│   ├── chat_template_schema_only.jinja  # signatures only, no descriptions (reference)
│   └── chat_template_minimal.jinja   # identity only (reference)
├── orchestrator/
│   ├── main.py                       # CLI loop: input → model → parse → tool → commit → ack
│   ├── tools.py                      # filesystem tool implementations
│   ├── git_manager.py                # git init, commit, history, rollback
│   ├── token_logger.py               # JSONL token usage log
│   └── test_tools.py                 # 23 unit tests
├── benchmark/
│   ├── compare.py                    # traditional vs endemos token comparison
│   ├── scenario_tests.py             # 13 end-to-end correctness scenarios
│   ├── prompts.json                  # multi-turn scenario fixtures
│   └── benchmark_results.jsonl       # per-call token records
└── docs/
    ├── system-prompt-and-token-findings.md  # token counting, grammar, prompt experiments
    └── docker-benchmark-gap.md              # known gap: cross-mode result aggregation
```

---

*ἔνδημος — native to its own place.*
