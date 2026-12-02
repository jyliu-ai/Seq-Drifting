#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python -m tasks.seq2seq.eval \
  --ckpt "${CHECKPOINT:-hf://jyliuAI/Seq-Drifting/XSum.pt}" --dataset xsum \
  --embedding-dir "${EMBEDDING_DIR:-hf://jyliuAI/Seq-Drifting/embeddings/xsum}" \
  --data-dir "${DATA_DIR:-data/xsum}" --split test \
  --which "${WHICH:-ema}" --n "${N:-0}" --seed "${SEED:-0}" \
  --decode-mask "${DECODE_MASK:-legacy}" "$@"

