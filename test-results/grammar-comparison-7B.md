# Endemos vs Plain LLM — Comparison

**Model:** `Qwen2.5-Coder-7B-Instruct-Q4_K_M`  
**Date:** 2026-05-23  
**Hardware:** CPU only — 4-core Intel Xeon @ 2.80 GHz, 14 GB RAM, no GPU  
**Script:** `benchmark/scenario_tests.py`

```
# Endemos mode (grammar + tools)
python3 benchmark/scenario_tests.py

# Plain LLM mode (no grammar, no tools, no tool execution)
python3 benchmark/scenario_tests.py --mode standard
```

---

## Summary

| Mode | Pass rate | Prompt tokens | Completion tokens | Total tokens |
|------|-----------|---------------|-------------------|--------------|
| **Endemos** (grammar + tools) | **13 / 13** | 11 880 | 936 | 12 816 |
| **Plain LLM** (no grammar, no tools) | **3 / 13** | 963 | 1 979 | 2 942 |

---

## Per-scenario breakdown

| Scenario | Endemos | Plain LLM | Endemos total tok | Plain LLM total tok |
|----------|---------|-----------|-------------------|---------------------|
| file_create_simple | ✅ PASS | ❌ FAIL | 900 | 268 |
| file_create_multifile | ✅ PASS | ❌ FAIL | 1 480 | 142 |
| file_read_report | ✅ PASS | ✅ PASS | 470 | 92 |
| inline_edit_patch | ✅ PASS | ❌ FAIL | 873 | 243 |
| inline_edit_write | ✅ PASS | ❌ FAIL | 831 | 102 |
| cross_file_refactor | ✅ PASS | ❌ FAIL | 2 713 | 788 |
| prose_create_readme | ✅ PASS | ❌ FAIL | 868 | 126 |
| prose_edit_heading | ✅ PASS | ❌ FAIL | 885 | 297 |
| directory_listing | ✅ PASS | ✅ PASS | 438 | 162 |
| mkdir_and_write | ✅ PASS | ❌ FAIL | 1 322 | 226 |
| file_move | ✅ PASS | ❌ FAIL | 815 | 206 |
| file_delete | ✅ PASS | ❌ FAIL | 799 | 191 |
| run_cmd | ✅ PASS | ✅ PASS | 422 | 99 |
| **TOTAL** | | | **12 816** | **2 942** |

---

## What plain LLM mode does

In `--mode standard` the model receives a minimal system prompt and the user
prompt with no grammar constraint and no tool definitions.  It responds with
prose or markdown code blocks describing what it would do.  The workspace is
never modified — no tool execution happens.

The three scenarios that pass are the ones whose assertions only check that
existing files have not changed:

| Scenario | Why it passes |
|----------|--------------|
| `file_read_report` | Assertion only checks info.txt is unchanged |
| `directory_listing` | Assertion only checks existing files still exist |
| `run_cmd` | Assertion only checks hello.py is unchanged |

All ten scenarios that require file creation or modification fail because the
model only describes the change — it doesn't make it.

---

## Why Endemos tokens are higher

Endemos completes each scenario: tool calls accumulate context across multiple
API round-trips (tool JSON → ack → next call).  Plain LLM mode sends one
request per turn and gets one text response, so prompt tokens are ~14× smaller.

The token cost difference (12 816 vs 2 942) reflects work done, not overhead.
Endemos uses more tokens because it **actually executes** the tasks.

On the three scenarios where both modes succeed with comparable outcomes:

| Scenario | Endemos total | Plain LLM total |
|----------|--------------|-----------------|
| file_read_report | 470 | 92 |
| directory_listing | 438 | 162 |
| run_cmd | 422 | 99 |

Even on these read-only scenarios, Endemos uses more tokens because its system
prompt includes the full tool documentation (~800 tokens) while the plain LLM
prompt is minimal (~50 tokens).  This is the real overhead: the tool schema
in the system prompt, not the execution of the tools themselves.

---

## What plain LLM output looks like

For `file_create_simple` (prompt: "Create a file called greet.py..."), the
plain LLM responds with something like:

```python
def greet(name):
    return f"Hello, {name}!"
```

Semantically correct — but the file is never written.  The developer would
need to copy-paste this into the editor manually.  Endemos calls `write_file`
and the file exists in the workspace after the turn.

---

## Conclusion

1. **Endemos completes tasks; plain LLM describes them.**  The 10-scenario
   gap (13/13 vs 3/13) is not a grammar or format issue — it is a
   fundamental capability difference between tool-augmented and plain chat.

2. **Grammar overhead is the system prompt, not generation.**  The tool schema
   adds ~800 prompt tokens per request.  The GBNF constraint adds negligible
   completion tokens once the model is constrained.

3. **Token cost is proportional to work done.**  Plain LLM mode is cheaper
   per request but delivers nothing for file-operation tasks.  Endemos costs
   more because it executes multi-step workflows end-to-end.
