# endemos

**Your AI coding tool sends your files over the internet, tokenizes them, sends edits back, tokenizes the confirmation, and charges you for all of it.**

**What if the model just... wrote the file?**

Endemos colocates LLM inference and your workspace on the same filesystem. Tool calls aren't API requests — they're `write()` calls. No network hop, no serialization, no echo. The model touches your files the same way `vim` does.

Git tracks every operation. Every tool call is an atomic commit. Rollback is `git reset`. History is `git log`. The filesystem is the source of truth. The context window is a cache you refill on demand.

A GBNF grammar locks the model's output to valid tool calls at the token level. Not "parse and retry." The model *cannot* produce malformed output. Every generation is structurally correct by construction.

## The loop

```
prompt → grammar-constrained generation → local tool execution → git commit → minimal ack → continue
```

## Requirements

Two targets are provided — pick the one that matches your hardware:

| Target | File | Hardware |
|--------|------|----------|
| GPU (default) | `Dockerfile` / `docker-compose.yml` | NVIDIA GPU, CUDA 12.8+, [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| CPU | `Dockerfile.cpu` / `docker-compose.cpu.yml` | Any x86-64 machine — no GPU required |

## Quick start

### GPU (NVIDIA DGX Spark / any CUDA 12.8+ host)

```bash
git clone https://github.com/zelos-ai/endemos
cd endemos
docker compose run --rm endemos
```

The first run builds the image: it compiles llama.cpp from source with CUDA enabled and downloads FunctionGemma 270M IT Q4\_K\_M (~250 MB). Allow 10–20 minutes on the first build; subsequent starts are fast.

### CPU-only (x86-64, no GPU required)

```bash
git clone https://github.com/zelos-ai/endemos
cd endemos
docker compose -f docker-compose.cpu.yml run --rm endemos
```

The CPU image builds llama.cpp with OpenBLAS (no CUDA toolchain required) and uses the same Q4\_K\_M model (~250 MB). First build takes 5–10 minutes. Inference is slower than GPU but fully functional — FunctionGemma at 270M parameters runs comfortably on a laptop.

To pin the thread count (defaults to all available cores):

```bash
N_THREADS=8 docker compose -f docker-compose.cpu.yml run --rm endemos
```

After the image is ready, llama-server loads the model (30–90 seconds). The `>` prompt appears once the server passes its health check.

```
Starting llama-server on port 8080...
Waiting for llama-server to load model (PID 7)...
  still loading... 3s elapsed
  still loading... 6s elapsed
llama-server ready after 42s.
Endemos ready. Type /history, /rollback [N], or /exit.

>
```

Files the model creates appear in `./workspace` on your host. Every write is a commit.

## Using the CLI

Type anything at the `>` prompt to send it to the model. The model will call tools as needed and respond when it is done.

```
> scaffold a Flask app with a /health endpoint
<response>Done. Created app.py and requirements.txt.</response>

> add a Dockerfile for it
<response>Done.</response>

> /history
a1b2c3d tool:write_file
9e8f7a6 tool:write_file
5d4c3b2 tool:write_file
0a1b2c3 Initialize workspace
```

### Slash commands

| Command | What it does |
|---------|--------------|
| `/history` | Show the last 20 commits in the workspace repo |
| `/rollback` | Undo the last commit (`git reset --hard HEAD~1`) |
| `/rollback N` | Undo the last N commits |
| `/exit` | Quit |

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

All paths are relative to `/workspace` and are validated against path traversal. `run_cmd` accepts: `cat echo find head ls pwd python python3 pytest tail wc`.

## Integration / scenario tests

Thirteen end-to-end scenarios that run a live model through the full
grammar → parse → tool-execute loop and assert the workspace ends up correct.
Unlike the token benchmark, these tests fail if the model produces wrong output.

```bash
docker compose run --rm endemos python3 /app/benchmark/scenario_tests.py
```

To run a single scenario by name fragment:

```bash
docker compose run --rm endemos python3 /app/benchmark/scenario_tests.py refactor
```

Output:

```
Running 13 scenario(s) against http://localhost:8080/v1/chat/completions
Model: qwen2.5-coder-1.5b-instruct-q4_k_m   Grammar: tools.gbnf

  file_create_simple            PASS
  file_create_multifile         PASS
  file_read_report              PASS
  inline_edit_patch             PASS
  inline_edit_write             PASS
  cross_file_refactor           PASS
  prose_create_readme           PASS
  prose_edit_heading            PASS
  directory_listing             PASS
  mkdir_and_write               PASS
  file_move                     PASS
  file_delete                   PASS
  run_cmd                       PASS

── scenario test results ──────────────────────────────────────────
scenario                    result  tools called
────────────────────────────────────────────────────────────────────────
file_create_simple          PASS    write_file
file_create_multifile       PASS    write_file, write_file
...

passed 13/13   failed 0/13
```

| Scenario | Tools exercised | Description |
|---|---|---|
| `file_create_simple` | `write_file` | Create a Python file from scratch |
| `file_create_multifile` | `write_file ×2` | Create two files in one task |
| `file_read_report` | `read_file` | Read and summarise an existing file |
| `inline_edit_patch` | `patch_file` | Change one value without touching the rest |
| `inline_edit_write` | `write_file` | Overwrite a file with new content |
| `cross_file_refactor` | `read_file`, `patch_file ×2` | Rename a function across two files |
| `prose_create_readme` | `write_file` | Generate a markdown README |
| `prose_edit_heading` | `patch_file` | Update a heading in existing markdown |
| `directory_listing` | `list_dir` | List workspace and report contents |
| `mkdir_and_write` | `mkdir`, `write_file` | Create a package directory + init file |
| `file_move` | `move_file` | Rename a file; source must disappear |
| `file_delete` | `delete_file` | Delete a specified file |
| `run_cmd` | `run_cmd` | Run a Python script and report its output |

## Token benchmark

Runs 5 multi-turn scenarios through two modes against the same live model instance:

- **Traditional** — after every write, the full file content is echoed back in the tool result (simulating Aider / Claude Code behaviour)
- **Endemos** — after every write, returns a 5-token ack (`{"ok":true,"hash":"..."}`) and the model re-reads only when it needs the content

```bash
docker compose run --rm endemos python3 /app/benchmark/compare.py
```

Output shows per-scenario token counts and an overall summary:

```
── per-scenario token totals ───────────────────────────────────────────
scenario                            mode          prompt    compl    total
────────────────────────────────────────────────────────────────────────
Single file creation                traditional     2341      187     2528
Single file creation                endemos         1876      162     2038
...

── overall totals ──────────────────────────────────────────────────────
mode          prompt    completion       total
traditional     9823          743       10566
endemos         7201          698        7899
saved              —            —    2667 (25.2%)
```

Per-call records are written to `benchmark/benchmark_results.jsonl`.

## Token log

Every model call is logged to `token_usage.jsonl` in the project root (inside the container at `/app/token_usage.jsonl`). Each line is one JSON record:

```json
{"timestamp": "2025-01-01T00:00:00+00:00", "mode": "chat", "turn": 1, "prompt_tokens": 412, "completion_tokens": 38, "total_tokens": 450}
```

To inspect during a session:

```bash
tail -f workspace/../token_usage.jsonl   # from host, or:
docker compose exec endemos tail -f /app/token_usage.jsonl
```

## Running without Docker

Requires a running llama.cpp server built with CUDA support.

```bash
# Start the server
llama-server -m /path/to/google_functiongemma-270m-it-Q4_K_M.gguf \
    -ngl 99 -c 8192 --flash-attn auto --host 0.0.0.0 --port 8080

# Install dependencies and run
pip install -r requirements.txt
export WORKSPACE_DIR=./workspace
python3 orchestrator/main.py
```

## Running tests

```bash
cd orchestrator
python3 -m unittest test_tools -v
```

23 unit tests covering tool operations, path traversal, allowlist enforcement, `list_dir` truncation, and conversation history pruning.

The grammar validators run offline (no model required):

```bash
cd grammar
python3 test_grammar.py               # 53 tests for tools.gbnf (JSON envelope)
python3 test_grammar_functiongemma.py # 33 tests for functiongemma.gbnf (native format)
```

Both confirm valid patterns are accepted and malformed output is rejected, using a pure-Python NFA-based matcher that replicates the backtracking llama.cpp uses at inference time.

The integration / scenario tests require a running model (see [Integration / scenario tests](#integration--scenario-tests) above):

```bash
docker compose run --rm endemos python3 /app/benchmark/scenario_tests.py
```

## Configuration

All settings are environment variables. The defaults work out of the box with Docker.

| Variable | Default | Description |
|----------|---------|-------------|
| `WORKSPACE_DIR` | `/workspace` | Working directory (mounted from `./workspace` in Docker) |
| `LLAMA_ENDPOINT` | `http://localhost:8080/v1/chat/completions` | llama.cpp server URL |
| `MODEL_NAME` | `functiongemma-270m-it` | Model identifier sent in API requests |
| `SYSTEM_ROLE` | `developer` | Role used for the system prompt message (`developer` for FunctionGemma; `system` for most other models) |
| `GRAMMAR_FILE` | `tools.gbnf` | Grammar file under `grammar/` to load (`functiongemma.gbnf` for native FunctionGemma format) |
| `TEMPERATURE` | `0.2` | Sampling temperature (grammar enforces structure; temperature controls content quality) |
| `CTX_SIZE` | `8192` | Context window size in tokens |
| `LLAMA_PORT` | `8080` | Port llama-server listens on |

To use a different model, override `MODEL_URL` and `MODEL_FILENAME` at build time and update the env vars to match:

```bash
# Example: Gemma 3 4B IT (~2.5 GB, general instruction tuning)
docker compose build \
  --build-arg MODEL_URL=https://huggingface.co/bartowski/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf \
  --build-arg MODEL_FILENAME=gemma-3-4b-it-Q4_K_M.gguf
# Then in docker-compose.yml set MODEL_PATH, MODEL_NAME, and SYSTEM_ROLE=system
```

Any instruction-tuned GGUF supported by llama.cpp works. The GBNF grammar (`tools.gbnf`) constrains model output to a JSON envelope at the token level, so the choice of model affects response quality but not structural correctness.

### Grammar modes

| `GRAMMAR_FILE` | Output format | Use with |
|----------------|---------------|----------|
| `tools.gbnf` (default) | `<tool>{"tool":"...","param":"..."}</tool>` — JSON, handles arbitrary content | Any instruction model |
| `functiongemma.gbnf` | `<start_function_call>call:FUNC{key:<escape>val<escape>}<end_function_call>` — FunctionGemma native | FunctionGemma only; values cannot contain `<` |

FunctionGemma's native `<escape>`-delimited format cannot carry `<` characters in values, which rules it out for `write_file` content in practice. The default `tools.gbnf` uses JSON string escaping and works with any content.

## Project layout

```
endemos/
├── Dockerfile                # ARM64 + CUDA 12.8, builds llama.cpp, downloads model
├── docker-compose.yml        # GPU passthrough, workspace mount, interactive TTY
├── entrypoint.sh             # starts llama-server, health-polls it, then execs Python
├── requirements.txt
├── grammar/
│   ├── tools.gbnf                   # GBNF grammar — JSON envelope format (default)
│   ├── functiongemma.gbnf           # FunctionGemma native format grammar (reference)
│   ├── test_grammar.py              # 30 tests for tools.gbnf (NFA-based, offline)
│   └── test_grammar_functiongemma.py # 20 tests for functiongemma.gbnf
├── templates/
│   └── chat_template.jinja   # system prompt: tool schemas + live git context
├── orchestrator/
│   ├── main.py               # CLI loop: input → model → parse → tool → commit → ack
│   ├── tools.py              # filesystem tool implementations (pathlib + subprocess)
│   ├── git_manager.py        # git init, commit, history, rollback via subprocess
│   ├── token_logger.py       # JSONL token usage log, O(1) append per call
│   └── test_tools.py         # 23 unit tests
├── benchmark/
│   ├── compare.py            # traditional vs endemos token comparison harness
│   ├── prompts.json          # 5 multi-turn scenarios with pre-populated fixtures
│   └── scenario_tests.py     # 12 end-to-end correctness scenarios (model in the loop)
└── workspace/                # model's working directory — every change is a commit
```

---

*ἔνδημος — native to its own place.*

*A [Zelos AI](https://github.com/zelos-ai) project.*
