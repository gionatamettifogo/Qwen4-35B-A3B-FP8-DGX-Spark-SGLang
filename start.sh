#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
set -a
source ./.env
set +a
if [[ "${MODEL_ID:-}" != "Qwen/Qwen4-35B-A3B-FP8" ]]; then
  echo "Set MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 in .env." >&2
  exit 1
fi
export HF_HOME="${HF_CACHE_DIRECTORY:-$HOME/.cache/huggingface}"
docker compose config --quiet
hf download "$MODEL_ID" --cache-dir "$HF_HOME/hub" --revision 7e689cc8aa1658cac9c3186dacd502852f312385
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --cache-dir "$HF_HOME/hub" --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
exec docker compose up -d
