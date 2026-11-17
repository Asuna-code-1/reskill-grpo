#!/usr/bin/env bash
set -euo pipefail
[[ -n "${TMUX:-}" ]] || { echo 'Run the retriever inside tmux.' >&2; exit 2; }
ROOT=/workspace/fudan/donghaosen/Self-Distillation-AgentRL
cd "${ROOT}"
source launchers/benchmark_envs/activate.sh searchqa
python - <<'PY'
from pathlib import Path
import json
p=Path('local_assets/authorizations/searchqa-local-retriever.json')
auth=json.loads(p.read_text())
assert auth['allowed'] and auth['bind_host']=='127.0.0.1' and auth['port']==19080
PY
export CUDA_VISIBLE_DEVICES="${RETRIEVER_GPU_ID:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
# Wheel BLAS is single threaded; use the installed LP64 MKL for exact FP32 GEMM.
export LD_PRELOAD=/usr/local/lib/libmkl_rt.so.1
export MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=LP64
exec python -u examples/search/retriever/retrieval_server.py \
    --index_path /data/fd/donghaosen/Self-Distillation-AgentRL/data/searchR1/e5_Flat.index \
    --corpus_path /data/fd/donghaosen/Self-Distillation-AgentRL/data/searchR1/wiki-18.jsonl \
    --retriever_model /data/fd/donghaosen/Self-Distillation-AgentRL/models/e5-base-v2 \
    --retriever_name e5 --topk 3 --host 127.0.0.1 --port 19080 \
    --batch_requests --retrieval_threads 16
