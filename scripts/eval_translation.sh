#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python -m tasks.seq2seq.eval \
  --ckpt "${CHECKPOINT:-hf://jyliuAI/Seq-Drifting/WMT.pt}" --dataset wmt14_de_en \
  --embedding-dir "${EMBEDDING_DIR:-hf://jyliuAI/Seq-Drifting/embeddings/wmt14_de_en}" \
  --data-dir "${DATA_DIR:-data/wmt14_de_en}" --split test \
  --which "${WHICH:-ema}" --n "${N:-0}" --seed "${SEED:-0}" \
  --decode-mask "${DECODE_MASK:-legacy}" "$@"

