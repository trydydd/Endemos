# System Prompt & Token Calculation Findings

Experiments run 2026-05-23 on Qwen3.5-9B-Q4_K_M (CPU, 4-core Xeon, no GPU).

---

## 1. Two token-counting approaches

### Endemos mode (direct llama.cpp API)

Token counts come from `usage.prompt_tokens` / `usage.completion_tokens` in each
`/v1/chat/completions` response, accumulated across every API call in a scenario.

- `prompt_tokens` reflects the **full tokenised context** at each call: system prompt
  + entire conversation history so far.
- Because the system prompt and prior turns are re-sent on every call, repeated context
  is charged on every turn.
- Granularity: per API call (each stored as a `TurnRecord` in `benchmark_results.jsonl`).

### Pi harness mode (pi-token-stats plugin)

Token counts are collected after a scenario completes by running `/tokens` (the
`pi-token-stats` slash command). The `TOTAL` line reports:

```
TOTAL   <date>  <msgs>  input   output  cache_rd  total   cost
```

The harness deliberately excludes `cache_rd` (tokens served from the KV cache without
reprocessing):

```python
inp, out = nums[0], nums[1]   # cache_rd excluded
return inp, out, inp + out
```

- Granularity: one cumulative total per scenario (not per call).
- **Counts are understated** relative to Endemos by roughly 1.5× on equivalent prompts,
  because KV-cached tokens are free to pi but charged in full by llama.cpp's
  `prompt_tokens`.

---

## 2. Grammar: per-request payload vs. `--grammar-file` at server startup

### Original approach

`scenario_tests.py` and `compare.py` loaded `grammar/tools.gbnf` at startup and sent
the ~1.7 KB string as a `"grammar"` field in every HTTP request body.

### Current approach

The grammar is applied once at server startup:

```bash
llama-server ... --grammar-file /path/to/grammar/tools.gbnf
```

Request payloads no longer include the `"grammar"` field.

### Key finding: grammar string was never in `prompt_tokens`

Removing the grammar from request payloads changed `prompt_tokens` by **0–1 tokens
(noise)**. The grammar field is a sampling constraint processed by llama.cpp's NFA at
generation time — it is never tokenised into the context window. The `prompt_tokens`
figure always reflected only the `messages` array.

The only real benefit of the server-side flag is ~1.7 KB less HTTP payload per request,
which is negligible on a loopback connection.

### Workflow when using `--grammar-file`

Because the flag is global (all requests on that server instance are constrained), modes
that need grammar and modes that don't require separate server instances:

```
start server --grammar-file tools.gbnf
→ run endemos tests
→ stop server

start server (no grammar flag)
→ run pi harness tests
→ stop server

→ compile results
```

---

## 3. System prompt token experiments

The `chat_template.jinja` system prompt contains four sections:

| Section | Content |
|---|---|
| Identity | "You are Endemos…" |
| Rules | 3 format rules (redundant with grammar) |
| Tool schemas | Signatures + one-line descriptions for all 8 tools |
| Git context | `git status --short` + `git diff --stat` of the workspace |

Single-call `prompt_tokens` with a minimal user message, measured directly:

| Template | Prompt tokens / call | Chars |
|---|---|---|
| Full (identity + rules + schemas + descriptions) | **408** | 1,435 |
| Schema-only (identity + signatures, no rules/descriptions) | **239** | 721 |
| Minimal (identity only) | **84** | 174 |

Schema-only saves **169 tokens per call** (41%) vs. full.
For a typical 2-call scenario that is ~338 tokens saved per scenario run.

### The descriptions are load-bearing

Testing schema-only and minimal templates against `file_create_simple` both caused
generation to hang. Server logs revealed the cause:

```
n_past = 803 → restored context checkpoint (pos_min = 290)
```

The model generated **513 tokens** before the grammar NFA rejected the state and forced
a backtrack to position 290. Without semantic descriptions the model produces
low-confidence token sequences inside the grammar's constrained structure — valid
character-by-character but ultimately incoherent — causing expensive backtracking.

**Conclusion:** the rules block is redundant (the grammar already enforces format), but
the tool descriptions are not. They anchor the model's confidence about *what values to
produce* inside the constrained output shape. Removing them turns the grammar adversarial:
the model generates freely, the NFA rejects, and the cycle repeats.

The full template stays in use. The `TEMPLATE_FILE` environment variable was added to
`scenario_tests.py` to allow alternate templates in future experiments without code
changes.

---

## 4. Paths not taken — future directions

### 4a. Gateway-based selective schema injection

Rather than including all 8 tool schemas in every system prompt, a request gateway could
inspect the user's message and inject only the schemas likely to be relevant. For example,
a request mentioning "rename" would receive only `move_file`; one mentioning "create"
would receive `write_file` and `mkdir`.

This would reduce per-call `prompt_tokens` while preserving the descriptions that
prevent grammar backtracking. It introduces a routing/classification step before each
request but avoids any model changes.

### 4b. Fine-tuning / LoRA for schema-less tool calling

Anthropic's Claude models call tools without any schema injected at inference time — the
tool-calling behaviour is trained in. A similar outcome could be achieved for a local
model by fine-tuning or applying a LoRA adapter on tool-use examples that pair task
descriptions directly with `<tool>{JSON}</tool>` outputs, with no schema in the prompt.

After training, the model would recognise tool-use intent and produce correctly-formatted
calls from task context alone, in the same way that the grammar currently *enforces*
correct structure but does so by constraint rather than by capability.

The grammar could be retained as a safety net even after fine-tuning — it would act as
a lightweight validator rather than a primary structural driver, which would also
eliminate the backtracking problem observed with under-prompted models.
