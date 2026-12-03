#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TEST_JSON="${TEST_JSON:-$ROOT/data/proofwriter_all_test.jsonl}"
[[ -f "$TEST_JSON" ]] || { printf 'Data file not found: %s\n' "$TEST_JSON" >&2; exit 1; }
EXTRA=()
[[ -n "${MODEL:-}" ]] && EXTRA+=(--teacher "$MODEL")
[[ -n "${BACKBONE:-}" ]] && EXTRA+=(--backbone "$BACKBONE")
printf '[eval] Default limit: N=%s (0=all groups; --n overrides). Subset scores are not full-test accuracy.\n' "${N:-1000}"
python -m tasks.reasoning.eval --ckpt "${CHECKPOINT:-proofwriter.pt}" \
  --test-json "$TEST_JSON" "${EXTRA[@]}" \
  --which "${WHICH:-ema}" --max-candidates "${MAX_CANDIDATES:-8}" \
  --n "${N:-1000}" --repeats "${REPEATS:-5}" --seed "${SEED:-0}" "$@"

