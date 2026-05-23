# Endemos — developer notes for Claude

This file documents hard-won gotchas, architectural decisions, and things
that broke during testing so they don't get re-broken.

---

## GBNF grammar gotchas

### 1. Underscores in rule names break llama.cpp silently

llama.cpp's GBNF parser silently drops rules whose names contain underscores.
The grammar appears to load, no error is logged, but the constraint is simply
not applied — the model can output anything.

**Bad (silently unconstrained):**
```gbnf
root ::= tool_block | response_block
tool_block ::= "<tool>" tool_json "</tool>"
write_file_json ::= "{" ... "}"
```

**Good (hyphens or single words):**
```gbnf
root ::= tool-block | response-block
tool-block ::= "<tool>" tool-json "</tool>"
writefile ::= "{" ... "}"
```

> JSON string *values* inside the grammar (`"write_file"`, `"read_file"`, …)
> are unaffected — they live inside quoted string literals, not as rule names.

Confirmed against llama.cpp build `1acee6b` (May 2026).  The fix is in
`grammar/tools.gbnf`; all rule names use hyphens or are single words.

---

### 2. Open-ended character classes break live generation even when offline tests pass

A grammar rule like `think_char ::= [^\u0000]` (match any non-null character)
passes offline post-hoc validation but **fails to constrain live generation**.

Why: during token-by-token generation llama.cpp runs an NFA that tracks all
valid parse states simultaneously.  When a character class matches *any*
character, the NFA keeps the "still inside this rule" state alive for every
token — including tokens that should be invalid once the block has closed.
The offline validator tests a complete string after the fact, so it sees the
correct final state; the live NFA never leaves the permissive intermediate
state.

The concrete failure: `<think>` blocks used `think_char ::= [^\u0000]`.
After the `<think>` tag opened, every subsequent token was valid (because
any char matches), so the model never felt the grammar force it to produce
`<tool>` or `<response>` at the end.

**Fix applied:** `<think>` blocks were removed from the grammar entirely.
The model still reasons internally; the output is constrained to
`<tool>...</tool>` or `<response>...</response>` with no ambiguous prefix.

**General rule:** avoid character classes that match `<` or other characters
that also appear in closing delimiters, unless you are sure the closing
delimiter is the only valid continuation at that point in the grammar.

---

### 3. `--flash-attn` changed from a boolean flag to a valued argument

Older llama.cpp accepted `-fa` (bare flag).  Current builds require an
explicit value:

```bash
# Old (broken in current builds — consumes the next flag as its value)
llama-server -m model.gguf -fa --host 0.0.0.0

# Correct
llama-server -m model.gguf --flash-attn auto --host 0.0.0.0
```

`entrypoint.sh` uses `--flash-attn auto`.  If you see llama-server failing
immediately with `error: unknown value for --flash-attn: '--host'`, this is
the cause.

---

## FunctionGemma is incompatible with GBNF grammar constraints

`google/functiongemma-270m-it` uses special vocabulary tokens
(`<start_function_call>`, `<end_function_call>`) for its output format.
GBNF grammar constraints only apply to regular tokens — special tokens bypass
them entirely.

Symptoms:
- Grammar appears to load (YES/NO tests pass).
- Model ignores the grammar and outputs its native `<start_function_call>`
  format regardless of what the grammar requires.
- Loops if no tool response is provided (expected — it's not a dialogue model).

The native `<escape>` value format also can't carry `<` in values
(`key:<escape>value<escape>`), which rules it out for `write_file` with
arbitrary file content.

**Use Qwen2.5-Coder or Gemma 3 IT instead.**  Any standard instruction-tuned
model using regular tokens works with GBNF constraints.  FunctionGemma is
documented in `grammar/functiongemma.gbnf` as a reference but is not the
active model.

---

## Qwen2.5 models fail scenario tests

`Qwen2.5-Coder` and other Qwen2.5-generation models do not reliably support
tool calling in the Endemos format.  Scenario tests fail with this model
family — the model produces malformed or incomplete tool JSON even with the
GBNF grammar applied.

**Use Qwen3.5-9B** (or any Qwen3-generation model).  Qwen3.5-9B passes all
13 scenario tests and is the current benchmark and Docker default.

The Qwen2.5-Coder-1.5B model is retained in the sandbox model notes as a
fast download for grammar iteration only (offline grammar tests, single-call
token measurement).  Do not use it for end-to-end scenario or benchmark runs.

---

## Model configuration

| Target | Dockerfile | Model | Size |
|--------|------------|-------|------|
| GPU (DGX Spark, ARM64) | `Dockerfile` | `bartowski/Qwen_Qwen3.5-9B-GGUF` Q4\_K\_M | 6.17 GB |
| CPU (x86-64) | `Dockerfile.cpu` | same | 6.17 GB |

---

## Grammar offline vs live testing

The offline validator (`grammar/test_grammar.py`) tests complete strings
post-hoc using a backtracking Python NFA.  It is useful for:
- Verifying the grammar accepts every tool type with valid inputs.
- Verifying it rejects malformed JSON and unknown tools.

It does **not** catch gotcha #2 above (permissive character classes that
allow the live NFA to stay in an unconstrained state during generation).

To test live generation, run the server and send a request with the grammar
attached — `grammar/tools.gbnf` sent as the `"grammar"` field in the
`/v1/chat/completions` payload.  Check that the output passes the offline
validator too:

```python
from grammar.test_grammar import parse_gbnf, GBNFMatcher
m = GBNFMatcher(parse_gbnf(open("grammar/tools.gbnf").read()))
assert m.matches(model_output)
```

---

## Running tests

```bash
# Grammar offline tests (no model required)
cd grammar
python3 test_grammar.py               # 53 tests — tools.gbnf
python3 test_grammar_functiongemma.py # 33 tests — functiongemma.gbnf
```

---

## Running llama.cpp + tests inside the Claude Code sandbox

This section documents the exact process confirmed working in the remote
execution sandbox (Linux x86-64, 4-core Xeon, 14 GB RAM, no GPU).  Future
agents can follow these steps directly without re-discovering them.

### What's pre-installed in the sandbox

Nothing is pre-installed in a fresh session — the sandbox is ephemeral.
Build llama-server from source and download models as described below.

| Path (after setup) | What it is |
|------|-----------|
| `/tmp/llama.cpp/build/bin/llama-server` | llama-server built from source (current session) |
| `/tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf` | 5.8 GB — current benchmark model |
| `/tmp/models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf` | 941 MB — fast, reliable with GBNF |
| `/tmp/models/google_functiongemma-270m-it-Q4_K_M.gguf` | 242 MB — **do not use** (special tokens bypass GBNF) |

### Building llama-server from source

```bash
cd /tmp
git clone --depth=1 https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build --target llama-server -j4
# Binary at: /tmp/llama.cpp/build/bin/llama-server
```

Takes ~5–10 minutes on 4 cores.

### Model notes

**Qwen3.5-9B** (current benchmark model, May 2026):
- Path: `/tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf`
- Size: 6.17 GB Q4\_K\_M
- RAM needed: ~7.5 GB (model + 8k ctx KV cache)
- Inference speed: ~2–3 tok/s on 4-core Xeon CPU
- Uses `<tool_call>` tags natively — llama.cpp's peg-native parser converts these to `tool_calls` objects correctly
- IS the instruct/chat model despite lacking `-Instruct` in the name (released Feb 2026)
- Requires `--reasoning off` to disable the internal thinking/scratchpad mode (b9294+ only)

**Qwen2.5-Coder-1.5B** (fast baseline):
- Path: `/tmp/models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf`
- Inference speed: ~15–20 tok/s on 4 CPU cores
- Good for rapid GBNF grammar iteration

### Downloading a new model

HuggingFace is reachable from the sandbox.  Example for Qwen3.5-9B Q4\_K\_M (6.17 GB):

```bash
curl -L -o /tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf \
  "https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF/resolve/main/Qwen_Qwen3.5-9B-Q4_K_M.gguf"
```

Expect ~15–25 minutes.

### Starting llama-server

Grammar is applied at server startup via `--grammar-file`.  Start a separate
instance for each mode (endemos uses grammar; pi harness does not).

**Endemos mode (grammar-constrained):**

```bash
/tmp/llama.cpp/build/bin/llama-server \
    -m /tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf \
    -ngl 0 \
    -t 4 \
    -c 8192 \
    --host 0.0.0.0 \
    --port 8080 \
    --reasoning off \
    --grammar-file /home/user/Endemos/grammar/tools.gbnf \
    > /tmp/llama-server.log 2>&1 &
```

**Pi harness / no-grammar mode:**

```bash
/tmp/llama.cpp/build/bin/llama-server \
    -m /tmp/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf \
    -ngl 0 \
    -t 4 \
    -c 8192 \
    --host 0.0.0.0 \
    --port 8080 \
    --reasoning off \
    > /tmp/llama-server.log 2>&1 &
```

Key flags:
- `-ngl 0` — no GPU layers (CPU-only sandbox)
- `-t 4` — use all 4 CPU threads
- `--reasoning off` — disable Qwen3.5's thinking/scratchpad mode; **required** or the model emits long `<think>` blocks before every response, inflating token counts and sometimes confusing the grammar
- `--grammar-file` — applies GBNF constraint globally to all requests on this instance; omit for pi harness runs
- `--flash-attn auto` can be added but is a no-op without GPU; omit to keep logs clean

Model load time: ~10–15 seconds for the 9B (built from source, no shared lib overhead).

### Waiting for the server to be ready

```bash
until curl -sf http://localhost:8080/health | grep -q '"status":"ok"'; do
    sleep 2
done
echo "Ready"
```

Or with a timeout and progress:

```bash
for i in $(seq 1 60); do
    curl -sf http://localhost:8080/health | grep -q '"status":"ok"' && echo "Ready after ${i}s" && break
    sleep 2
done
```

### Running the offline grammar tests (no server needed)

```bash
cd /home/user/Endemos/grammar
python3 test_grammar.py               # 53 tests
python3 test_grammar_functiongemma.py # 33 tests
```

### Running the end-to-end scenario tests (server required)

> **Default: always run a single scenario unless a full suite run is explicitly requested.**
> Use a name fragment to pick one scenario; only run the full suite when specifically asked to.

```bash
cd /home/user/Endemos
export LLAMA_ENDPOINT=http://localhost:8080/v1/chat/completions
export MODEL_NAME=Qwen_Qwen3.5-9B-Q4_K_M

# Default: run a single scenario by name fragment
python3 benchmark/scenario_tests.py --list-scenarios    # show all available scenarios
python3 benchmark/scenario_tests.py file_delete         # run one scenario by name fragment

# Full suite — only when explicitly requested
python3 benchmark/scenario_tests.py --mode endemos      # grammar-constrained (13/13 expected)
python3 benchmark/scenario_tests.py --mode harness      # pi subprocess, no grammar (11/13 expected)
```

For harness mode, set `PI_MODEL` if it differs from the default:

```bash
export PI_MODEL=local/Qwen_Qwen3.5-9B-Q4_K_M
python3 benchmark/scenario_tests.py --mode harness
```

### Running the token benchmark (server required)

```bash
cd /home/user/Endemos
export LLAMA_ENDPOINT=http://localhost:8080/v1/chat/completions
export MODEL_NAME=Qwen_Qwen3.5-9B-Q4_K_M

python3 benchmark/compare.py
```

### Checking server logs

```bash
tail -f /tmp/llama-server.log
```

### Pi harness setup

Pi (v0.75.4) is installed at `/opt/node22/bin/pi`.

**Model configuration** — `~/.pi/agent/models.json`:
```json
{
  "providers": {
    "local": {
      "baseUrl": "http://localhost:8080/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
      "models": [{ "id": "Qwen_Qwen3.5-9B-Q4_K_M" }]
    }
  }
}
```

Update the `"id"` field whenever you switch models.

**Pi-token-stats extension** — provides the `/tokens` slash command:
```bash
# Install once
pi install git:github.com/dheerapat/pi-token-stats
```

**Running pi non-interactively:**
```bash
pi -p "your prompt here" --model local/Qwen_Qwen3.5-9B-Q4_K_M
```

Note: use `--model` (not `-m`); `-m` is an unknown flag and will error.

**Token output format** — `/tokens` produces a table on **stderr** (not stdout)
in non-interactive mode.  The parser in `run_pi_tokens()` reads `stdout + stderr`:

```
TOTAL    1578    37    1615
```

Columns: `input` (excluding KV-cached tokens), `output`, `total`.
The `input` column **excludes cache-read tokens** — so harness token counts are
understated by ~1.5× relative to Endemos's full `prompt_tokens` for the same prompts.

**Session management** — pi maintains session files per working directory.
The harness mode in `scenario_tests.py` does NOT clear sessions between scenarios;
each scenario runs in its own temp directory, so isolation is automatic.

### Gotchas confirmed in the sandbox

**1. `LD_LIBRARY_PATH` is not needed when building from source.**  The
source build (`-DBUILD_SHARED_LIBS=OFF`) produces a statically-linked binary
with no external shared-library dependencies.  No `LD_LIBRARY_PATH` export
is required.

**2. Global git config has commit signing enabled.**  The sandbox git config
configures a signing server.  Any fresh `git init` repo (including the temp
dirs used by the scenario tests) fails on first commit with:

```
Error: signing failed: signing server returned status 400: missing source
```

`orchestrator/git_manager.py` already handles this by running
`git config commit.gpgsign false` on every newly initialised repo.  If you
create git repos outside of `GitManager`, add the same config line.

**3. Docker is not available.**  `docker compose` fails with
`dial unix /var/run/docker.sock: no such file or directory`.
Use the native workflow above instead of the Docker commands in README.md.

**4. No swap.**  The sandbox has 0 B swap.  Loading a model larger than
available RAM will OOM-kill the server silently.  Check `free -h` before
downloading a new model.  Rough RAM requirements:

| Model | Q4_K_M size | RAM needed (model + 8k ctx KV cache) |
|-------|------------|--------------------------------------|
| 270M  | 242 MB     | ~400 MB |
| 1.5B  | 941 MB     | ~1.3 GB |
| 7B    | 4.4 GB     | ~5.5 GB |
| 9B    | 6.17 GB    | ~7.5 GB |
| 14B   | 8.5 GB     | ~10 GB  |

With 14 GB available, anything up to 14B fits.  32B (~18 GB) would OOM.

**5. Server stability with 9B on CPU.**  The llama-server can crash after sustained
full-suite runs (13 scenarios × multi-turn) due to memory pressure.  Restart before
re-running:

```bash
ps aux | grep llama-server | grep -v grep | awk '{print $2}' | xargs kill -9 2>/dev/null; sleep 2
```

Then re-launch with the command above and wait for `{"status":"ok"}`.

**6. Qwen3.5-9B requires `--reasoning off`.**  Without this flag, the 9B model
emits a `<think>...</think>` reasoning block before every response.  In harness
mode pi handles this transparently, but in Endemos mode the GBNF grammar rejects
`<think>` at the root and generation fails.  Always pass `--reasoning off` to the
server when using Qwen3.5.
