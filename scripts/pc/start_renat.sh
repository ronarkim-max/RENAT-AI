#!/usr/bin/env bash
# RENAT AI on Linux + GTX 1660 SUPER. Usage: LLAMA=./llama-server GGUF=model.gguf ./start_renat.sh
set -euo pipefail
LLAMA=${LLAMA:-llama.cpp/build/bin/llama-server}; GGUF=${GGUF:?set GGUF=/path/model.gguf}
"$LLAMA" -m "$GGUF" -c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080 --jinja > llama-server.log 2>&1 &
sleep 8
python3 -m genesis studio --workspace ~/.renat/studio --open
