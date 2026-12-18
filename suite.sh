#!/bin/bash
# Run one model process at a time. Keep diagnostics if a later task fails.
set -eu
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1
mkdir -p results
failed=0
run_task() {
  name=$1
  shift
  echo "$(date) START $name"
  if python "$@" >"results/$name.log" 2>&1; then
    echo "$(date) DONE $name"
  else
    failed=1
    echo "$(date) FAILED $name"
    tail -8 "results/$name.log"
    return 1
  fi
}
for tier in "$@"; do
  run_task "build-$tier" build.py "$tier" || continue
  run_task "audit-$tier" audit.py "$tier" || continue
  run_task "compare-$tier" compare.py "$tier" || true
  if [[ "$tier" = Control ]]; then continue; fi
  run_task "smoke-$tier" smoke.py "$tier" || true
  run_task "choices-$tier" choices.py "$tier" || true
  run_task "patch-$tier" patch_task.py "$tier" || true
  run_task "vision-$tier" visual_check.py "$tier" || true
  if [[ "$tier" = Agent || "$tier" = 4bit || "$tier" = 5bit ]]; then
    run_task "game-$tier" long_game.py "$tier" 6 90 16 || true
  fi
  if [[ "$tier" = Agent ]]; then
    run_task "game-$tier-8" long_game.py "$tier" 6 90 8 || true
    TIER=Agent run_task endpoint server_test.py || true
  fi
done
exit "$failed"
