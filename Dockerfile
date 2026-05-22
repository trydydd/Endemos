# Target: NVIDIA DGX Spark — ARM64 (Grace CPU) + Blackwell GB10B GPU
# Requires CUDA 12.8+ for Blackwell (sm_100) support.
FROM --platform=linux/arm64 nvidia/cuda:12.8.1-devel-ubuntu22.04

ARG MODEL_URL=https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf

ENV DEBIAN_FRONTEND=noninteractive
ENV MODEL_PATH=/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf
ENV MODEL_NAME=qwen2.5-coder-7b-instruct-q4_k_m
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
    wget --progress=dot:giga -O "${MODEL_PATH}" "${MODEL_URL}"

WORKDIR /app
COPY . /app
RUN mkdir -p /workspace

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["/entrypoint.sh"]
