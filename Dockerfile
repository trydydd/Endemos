FROM nvidia/cuda:12.6.1-devel-ubuntu22.04

ARG MODEL_URL=https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf

ENV DEBIAN_FRONTEND=noninteractive
ENV MODEL_PATH=/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf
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

RUN git clone https://github.com/ggerganov/llama.cpp /opt/llama.cpp \
    && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=ON \
    && cmake --build /opt/llama.cpp/build --config Release -j

RUN pip3 install --no-cache-dir requests

RUN mkdir -p /models && \
    wget -O ${MODEL_PATH} ${MODEL_URL}

WORKDIR /app
COPY . /app
RUN mkdir -p /workspace

EXPOSE 8080

CMD ["bash", "-lc", "/opt/llama.cpp/build/bin/llama-server -m ${MODEL_PATH} -ngl 99 -c ${CTX_SIZE} -fa --host 0.0.0.0 --port ${LLAMA_PORT} & python3 /app/orchestrator/main.py"]
