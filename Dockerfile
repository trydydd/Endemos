# Target: NVIDIA DGX Spark — ARM64 (Grace CPU) + Blackwell GB10B GPU
# Requires CUDA 12.8+ for Blackwell (sm_100) support.
FROM --platform=linux/arm64 nvidia/cuda:12.8.1-devel-ubuntu22.04

# Override at build time to swap models:
#   docker compose build --build-arg MODEL_URL=https://... --build-arg MODEL_FILENAME=my-model.gguf
ARG MODEL_URL=https://huggingface.co/bartowski/google_functiongemma-270m-it-GGUF/resolve/main/google_functiongemma-270m-it-Q4_K_M.gguf
ARG MODEL_FILENAME=google_functiongemma-270m-it-Q4_K_M.gguf

ENV DEBIAN_FRONTEND=noninteractive
ENV MODEL_PATH=/models/${MODEL_FILENAME}
ENV MODEL_NAME=functiongemma-270m-it
ENV SYSTEM_ROLE=developer
ENV CTX_SIZE=8192
ENV LLAMA_PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    python3 \
    python3-pip \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Build llama.cpp from source with CUDA enabled.
# -DCMAKE_CUDA_ARCHITECTURES=100 targets Blackwell (sm_100).
# -j$(nproc) uses all available cores on the build host.
RUN git clone https://github.com/ggerganov/llama.cpp /opt/llama.cpp \
    && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=100 \
    && cmake --build /opt/llama.cpp/build --config Release -j$(nproc)

RUN pip3 install --no-cache-dir requests

RUN mkdir -p /models && \
    wget --progress=dot:giga -O "/models/${MODEL_FILENAME}" "${MODEL_URL}"

WORKDIR /app
COPY . /app
RUN mkdir -p /workspace

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
