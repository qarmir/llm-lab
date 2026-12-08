#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

MODEL_DIR="$HOME/models/qwen3-coder-next-q4km"
SHARD_DIR="$MODEL_DIR/Qwen3-Coder-Next-Q4_K_M"
GGUF_FILE="$MODEL_DIR/Qwen3-Coder-Next-Q4_K_M.gguf"
MODEL_NAME="qwen3-coder-next-q4km"

mkdir -p "$MODEL_DIR"

# 1) Скачать все shard-файлы Q4_K_M
hf download Qwen/Qwen3-Coder-Next-GGUF \
  --include "Qwen3-Coder-Next-Q4_K_M/*" \
  --local-dir "$MODEL_DIR"

# 2) Склеить shard-файлы в один GGUF
# Нужен инструмент из llama.cpp: llama-gguf-split
llama-gguf-split --merge \
  "$SHARD_DIR/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf" \
  "$GGUF_FILE"

# 3) Создать Modelfile
cat > "$MODEL_DIR/Modelfile" <<EOF
FROM $GGUF_FILE

PARAMETER num_ctx 16384
PARAMETER temperature 0.2
EOF

# 4) Импортировать модель в Ollama
ollama create "$MODEL_NAME" -f "$MODEL_DIR/Modelfile"

# 5) Запустить сервер
OLLAMA_HOST=0.0.0.0:11434 ollama serve
