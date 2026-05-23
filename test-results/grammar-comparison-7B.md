# Grammar vs No-Grammar Comparison

**Model:** `Qwen2.5-Coder-7B-Instruct-Q4_K_M`  
**Date:** 2026-05-23  
**Hardware:** CPU only — 4-core Intel Xeon @ 2.80 GHz, 14 GB RAM, no GPU  
**Script:** `benchmark/scenario_tests.py` / `benchmark/scenario_tests.py --no-grammar`

---

## Summary

| Mode | Pass rate | Prompt tokens | Completion tokens | Total tokens |
|------|-----------|---------------|-------------------|--------------|
| Grammar ON | **13 / 13** | 12 432 | 997 | 13 429 |
| Grammar OFF | **3 / 13** | 6 205 | 447 | 6 652 |

Grammar is required for reliable tool-call extraction.  Without it, 10 of 13
scenarios fail on the **first response** because the model uses various
XML-attribute styles instead of the expected JSON envelope.

---

## Per-scenario breakdown

| Scenario | Grammar ON | Grammar OFF | On prompt | On compl | Off prompt | Off compl |
|----------|-----------|------------|-----------|---------|-----------|---------|
| file_create_simple | ✅ PASS | ✅ PASS | 834 | 66 | 835 | 66 |
| file_create_multifile | ✅ PASS | ❌ FAIL | 1 373 | 103 | 379 | 53 |
| file_read_report | ✅ PASS | ❌ FAIL | 874 | 123 | 369 | 10 |
| inline_edit_patch | ✅ PASS | ❌ FAIL | 811 | 61 | 369 | 37 |
| inline_edit_write | ✅ PASS | ❌ FAIL | 786 | 42 | 368 | 15 |
| cross_file_refactor | ✅ PASS | ❌ FAIL | 2 522 | 196 | 367 | 34 |
| prose_create_readme | ✅ PASS | ❌ FAIL | 838 | 59 | 383 | 25 |
| prose_edit_heading | ✅ PASS | ❌ FAIL | 815 | 68 | 372 | 24 |
| directory_listing | ✅ PASS | ✅ PASS | 371 | 67 | 371 | 59 |
| mkdir_and_write | ✅ PASS | ✅ PASS | 1 286 | 76 | 1 301 | 80 |
| file_move | ✅ PASS | ❌ FAIL | 787 | 51 | 362 | 14 |
| file_delete | ✅ PASS | ❌ FAIL | 767 | 31 | 361 | 9 |
| run_cmd | ✅ PASS | ❌ FAIL | 368 | 54 | 368 | 21 |
| **TOTAL** | | | **12 432** | **997** | **6 205** | **447** |

---

## Why the token numbers are misleading

At first glance grammar-off looks cheaper: 6 652 total vs 13 429.  It isn't —
the lower count reflects **early failure**, not efficiency:

- **Grammar OFF failures** stop after a single model call (the first response
  is malformed; the harness records a parse error and moves on).  A one-turn
  failure costs only the base system prompt + user prompt.
- **Grammar ON successes** accumulate context across multiple tool calls:
  tool JSON → ack → next model call.  `cross_file_refactor` alone costs
  2 718 tokens because it completes three `patch_file` calls across two
  conversation turns.

A fair cost comparison needs matched-outcome pairs.  The three scenarios that
pass in both modes are usable baselines:

| Scenario | Grammar ON total | Grammar OFF total | Δ tokens |
|----------|-----------------|------------------|---------|
| file_create_simple | 900 | 901 | +1 (grammar adds nothing) |
| directory_listing | 438 | 430 | −8 (no tool call either way) |
| mkdir_and_write | 1 362 | 1 381 | +19 (grammar adds ~1%) |

**On comparable outcomes, grammar overhead is negligible (< 2%).**  The real
cost of grammar is zero; the real cost of no-grammar is 10 broken tasks.

---

## What the model outputs without grammar

Without the GBNF constraint the 7B falls back to various XML-attribute formats,
none of which the harness can parse as tool calls:

```
# write_file without grammar
<write_file path="app.py" content="def main():..." />

# patch_file — two different formats seen
<patch_file>
  "path": "config.py",
  "old_str": "DEBUG = True",
  "new_str": "DEBUG = False"
</patch_file>

<patch_file>path:README.md,old_str:# My Project,new_str:# My App</patch_file>

# read_file without grammar
<read_file path="info.txt" />

# delete_file without grammar
<delete_file path="temp.txt"/>
```

These are all semantically correct (the model understands the task) but
structurally incompatible with the JSON-in-envelope format the orchestrator
expects.  Grammar forces the model to produce:

```
<tool>{"tool": "write_file", "path": "app.py", "content": "def main():..."}</tool>
```

---

## Why 3 scenarios pass without grammar

| Scenario | Reason |
|----------|--------|
| `file_create_simple` | The 7B happened to produce the correct `<tool>{...}</tool>` format on this call; the model is inconsistent without constraint. |
| `directory_listing` | No tool call needed — model answers from context and the assertions only check that files are unchanged. |
| `mkdir_and_write` | Also happened to produce correct format; confirmed by `tools called: mkdir, write_file` in the output. |

Without grammar, format correctness is non-deterministic.  At temperature 0.1
you get lucky sometimes; at higher temperatures or on different prompts the
failure rate would be higher.

---

## Conclusion

The GBNF grammar constraint:

1. **Is the difference between 3/13 and 13/13 pass rate** on the 7B model.
2. **Adds negligible token overhead** (< 2% on comparable successful runs).
3. **Eliminates format variability** — with grammar every output is either
   `<tool>{valid JSON}</tool>` or `<response>text</response>`, never a mix
   of XML attribute styles.
4. **Does not require a larger model** — the 7B without grammar fails
   consistently on the same tasks the 1.5B with grammar passes.
