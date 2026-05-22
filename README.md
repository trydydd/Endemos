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

## Quick start

```bash
git clone https://github.com/zelos-ai/endemos
cd endemos
docker compose up
```

Talk to the model. Watch files appear in `./workspace`. Every change is a commit.

## Includes

A benchmark harness that runs identical prompts through traditional (full-echo) and endemos (direct filesystem) modes and reports exact token counts from both. No estimates — run it and see.

## Requirements

An NVIDIA GPU and Docker. Tested on DGX Spark.

---

*ἔνδημος — native to its own place.*

*A [Zelos AI](https://github.com/zelos-ai) project.*
