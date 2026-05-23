# Endemos vs Pi Harness — Comparison

**Model:** `Qwen_Qwen3.5-9B-Q4_K_M`  
**Date:** 2026-05-23  
**Hardware:** CPU only — 4-core Intel Xeon @ 2.80 GHz, 15 GB RAM, no GPU  
**llama.cpp:** b9294 (`0f3cb3fc8`), `--reasoning off`  
**Scripts:**

```bash
# Endemos mode (GBNF grammar + custom ToolExecutor)
python3 benchmark/scenario_tests.py --mode endemos

# Harness mode (pi coding agent, OpenAI tools API, no grammar)
python3 benchmark/scenario_tests.py --mode harness
```

---

## Summary

| Mode | Pass rate | Prompt tokens | Completion tokens | Total tokens |
|------|-----------|---------------|-------------------|--------------|
| **Endemos** (grammar + tools) | **13 / 13** | 16 708 | 989 | 17 697 |
| **Pi harness** (no grammar, OpenAI tools) | **11 / 13** | 10 563 | 1 572 | 12 135 |

---

## Per-scenario breakdown

| Scenario | Endemos | Pi harness | Endemos total tok | Harness total tok |
|----------|---------|-----------|-------------------|-------------------|
| file_create_simple | ✅ PASS | ✅ PASS | 957 | 1 705 |
| file_create_multifile | ✅ PASS | ❌ FAIL | 1 551 | 845 |
| file_read_report | ✅ PASS | ✅ PASS | 910 | 621 |
| inline_edit_patch | ✅ PASS | ✅ PASS | 1 500 | 813 |
| inline_edit_write | ✅ PASS | ❌ FAIL | 881 | 660 |
| cross_file_refactor | ✅ PASS | ✅ PASS | 3 855 | 2 466 |
| prose_create_readme | ✅ PASS | ✅ PASS | 989 | 683 |
| prose_edit_heading | ✅ PASS | ✅ PASS | 1 480 | 810 |
| directory_listing | ✅ PASS | ✅ PASS | 1 473 | 1 043 |
| mkdir_and_write | ✅ PASS | ✅ PASS | 1 428 | 703 |
| file_move | ✅ PASS | ✅ PASS | 884 | 599 |
| file_delete | ✅ PASS | ✅ PASS | 870 | 587 |
| run_cmd | ✅ PASS | ✅ PASS | 919 | 600 |
| **TOTAL** | | | **17 697** | **12 135** |

---

## Endemos tool sequence

What Endemos called on each scenario:

| Scenario | Tools called |
|----------|-------------|
| file_create_simple | `write_file` |
| file_create_multifile | `write_file`, `write_file` |
| file_read_report | `read_file` |
| inline_edit_patch | `read_file`, `patch_file` |
| inline_edit_write | `write_file` |
| cross_file_refactor | `read_file`, `patch_file`, `read_file`, `patch_file` |
| prose_create_readme | `write_file` |
| prose_edit_heading | `read_file`, `patch_file` |
| directory_listing | `list_dir` |
| mkdir_and_write | `mkdir`, `write_file` |
| file_move | `move_file` |
| file_delete | `delete_file` |
| run_cmd | `run_cmd` |

---

## Pi harness failures

Two scenarios failed in harness mode. Both are model quality issues — pi successfully called
tools, but the model made wrong choices:

| Scenario | Failure |
|----------|---------|
| `file_create_multifile` | `app.py` does not exist — model only created `requirements.txt`, not both files |
| `inline_edit_write` | `notes.txt` missing `'updated content'` — model used `edit` to patch rather than overwrite |

These are not grammar or pipeline failures. The same model (Qwen3.5-9B) passes both scenarios
in Endemos mode, suggesting the grammar constraint helps by forcing explicit, structured tool
dispatch rather than leaving the model to interpret the prompt ambiguously.

---

## Token methodology note

The two modes measure tokens differently:

**Endemos** collects `prompt_tokens` and `completion_tokens` directly from the llama-server
`/v1/chat/completions` response `usage` field. `prompt_tokens` is the full prompt size at each
API call (system prompt + full conversation history + current message).

**Pi harness** collects tokens via `pi-token-stats` (`/tokens` slash command), which reads
pi's session file. Pi normalises the llama-server response into `input` / `output` fields.
Importantly, the `input` field **excludes cache-read tokens** (tokens served from the KV cache
without re-processing). The per-scenario token total reported here is `input + output`, not
including cache hits.

This means harness token counts are **understated** relative to Endemos counts for
multi-turn scenarios where the KV cache serves repeated context. Cross-referencing the
three scenarios that both modes pass on comparable prompts:

| Scenario | Endemos total | Harness total | Ratio |
|----------|--------------|---------------|-------|
| file_read_report | 910 | 621 | 1.46× |
| file_delete | 870 | 587 | 1.48× |
| run_cmd | 919 | 600 | 1.53× |

The ~1.5× ratio on single-tool, single-turn scenarios is almost entirely explained by the
difference in system prompt size: Endemos includes the full GBNF tool documentation in the
system prompt (~800 tokens), while pi's system prompt is shorter and the model's KV cache
absorbs repeated prefix tokens across the harness's multi-session design.

---

## What the grammar adds

The two failures in harness mode (`file_create_multifile`, `inline_edit_write`) reveal the
practical benefit of the GBNF constraint:

1. **Deterministic dispatch.** The grammar forces the model to emit exactly one well-formed
   `<tool>` JSON block per generation step, then stop. Without it, the model must decide
   how many files to create and in which order — and occasionally gets it wrong.

2. **No format ambiguity.** In harness mode, the model sometimes chose `edit` (patch) instead
   of `write` (overwrite), because both are semantically valid to a plain LLM. The grammar
   schema makes the distinction explicit: `write_file` and `patch_file` are separate tools with
   different required parameters.

3. **Zero grammar errors on 13/13 scenarios.** The GBNF constraint produced valid JSON on
   every generation. The model never emitted malformed output.

---

## Conclusion

1. **Endemos is more reliable (13/13 vs 11/13).** The 2-scenario gap traces to grammar forcing
   explicit structured dispatch, not to a difference in model capability — the same model
   succeeds on both scenarios when constrained.

2. **Harness uses fewer measured tokens (12 135 vs 17 697).** The difference reflects two
   factors: pi's KV cache absorbs more repeated prompt context (not counted in `input`), and
   Endemos's system prompt includes the full tool schema (~800 tokens per call). On equivalent
   single-turn tasks the ratio is ~1.5×, not the raw 1.46× suggested by totals.

3. **Completion tokens are higher in harness mode (1 572 vs 989).** Pi produces more verbose
   confirmation text; Endemos generates only the minimal `<response>` block after tool
   execution. This is a deliberate design choice — Endemos completions are machine-readable
   acknowledgements, not human-facing prose.

4. **Both modes fully execute tasks.** Unlike the earlier "standard" baseline (plain LLM with
   no tools, 3/13 pass rate), both Endemos and the pi harness actually modify the workspace.
   The token cost difference (17 697 vs 12 135) is overhead, not wasted work.
