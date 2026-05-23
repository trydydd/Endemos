#!/usr/bin/env bash
# Entrypoint for the Endemos container.
# Starts llama-server in the background, waits for it to be ready,
# then launches the Python orchestrator as the main process.
#
# Key env vars (all have sensible defaults):
#   N_GPU_LAYERS    Number of model layers to offload to GPU.
#                   99 = offload everything (GPU target).
#                   0  = CPU-only (Dockerfile.cpu target).
#   N_THREADS       CPU threads used for inference.
#                   Defaults to nproc at container start time.
#                   Ignored when N_GPU_LAYERS > 0 (GPU does the work).
#   GRAMMAR_ENABLED Whether to apply the GBNF grammar at server startup.
#                   true  (default) — constrained generation for Endemos mode.
#                   false           — unconstrained, for pi harness tests.
set -euo pipefail

LLAMA_PORT="${LLAMA_PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-8192}"
MODEL_PATH="${MODEL_PATH:-/models/Qwen_Qwen3.5-9B-Q4_K_M.gguf}"
GRAMMAR_FILE="${GRAMMAR_FILE:-/app/grammar/tools.gbnf}"
GRAMMAR_ENABLED="${GRAMMAR_ENABLED:-true}"
N_GPU_LAYERS="${N_GPU_LAYERS:-99}"
N_THREADS="${N_THREADS:-$(nproc)}"

if [ "${GRAMMAR_ENABLED}" = "true" ]; then
    GRAMMAR_ARG="--grammar-file ${GRAMMAR_FILE}"
    echo "Starting llama-server on port ${LLAMA_PORT} (ngl=${N_GPU_LAYERS}, threads=${N_THREADS}, grammar=on)..."
else
    GRAMMAR_ARG=""
    echo "Starting llama-server on port ${LLAMA_PORT} (ngl=${N_GPU_LAYERS}, threads=${N_THREADS}, grammar=off)..."
fi

# shellcheck disable=SC2086
/opt/llama.cpp/build/bin/llama-server \
    -m "${MODEL_PATH}" \
    -ngl "${N_GPU_LAYERS}" \
    -t  "${N_THREADS}" \
    -c  "${CTX_SIZE}" \
    --reasoning off \
    ${GRAMMAR_ARG} \
    --flash-attn auto \
    --host 0.0.0.0 \
    --port "${LLAMA_PORT}" &

LLAMA_PID=$!

echo "Waiting for llama-server to load model (PID ${LLAMA_PID})..."
WAIT_SECS=0
until curl -sf "http://localhost:${LLAMA_PORT}/health" > /dev/null 2>&1; do
    if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
        echo "ERROR: llama-server exited unexpectedly" >&2
        exit 1
    fi
    sleep 3
    WAIT_SECS=$(( WAIT_SECS + 3 ))
    echo "  still loading... ${WAIT_SECS}s elapsed"
done

echo "llama-server ready after ${WAIT_SECS}s."

# Replace this shell with the orchestrator so it receives signals directly.
# When the orchestrator exits, Docker cleans up the llama-server child process.
exec python3 /app/orchestrator/main.py
