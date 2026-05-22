#!/usr/bin/env bash
# Entrypoint for the Endemos container.
# Starts llama-server in the background, waits for it to be ready,
# then launches the Python orchestrator as the main process.
set -euo pipefail

LLAMA_PORT="${LLAMA_PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-8192}"
MODEL_PATH="${MODEL_PATH:-/models/google_functiongemma-270m-it-Q4_K_M.gguf}"

echo "Starting llama-server on port ${LLAMA_PORT}..."
/opt/llama.cpp/build/bin/llama-server \
    -m "${MODEL_PATH}" \
    -ngl 99 \
    -c "${CTX_SIZE}" \
    -fa \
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
