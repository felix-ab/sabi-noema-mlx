#!/bin/bash
# Use a single active sequence on the 36 GiB Mac. Bind to loopback only.
set -euo pipefail
cd "$(dirname "$0")"
tier=${TIER:-5bit}
model="$PWD/out/$tier"
if [[ ! -f "$model/config.json" ]] || ! cmp -s "$model/noema.py" noema.py; then
  echo 'Local model missing or loader mismatch.' >&2
  exit 1
fi
args=()
case "${KV_BITS:-16}" in
  16) ;;
  8) args+=(--kv-bits 8 --kv-group-size 64 --quantized-kv-start 256) ;;
  *) echo 'Set KV_BITS to 16 or 8.' >&2; exit 1 ;;
esac
server=(.venv/bin/mlx_lm.server)
if [[ "${AGENT_CACHE:-1}" == 1 && "${KV_BITS:-16}" == 16 ]]; then
  server=(.venv/bin/python agent_server.py)
fi
exec "${server[@]}" --model "$model" --trust-remote-code \
  --host 127.0.0.1 --port "${PORT:-8087}" --prefill-step-size 256 \
  --decode-concurrency 1 --prompt-concurrency 1 --prompt-cache-size 1 \
  --temp 1 --top-p 0.95 --top-k 20 --max-tokens 4096 \
  --chat-template-args '{"reasoning_effort":"low"}' \
  ${args[@]+"${args[@]}"}
