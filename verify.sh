#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1
python audit.py
python -m pytest -qs test_port.py test_vision.py > results/parity.txt
tail -1 results/parity.txt
python chat.py --effort off --greedy --max-tokens 64 'What is 17 times 19? Reply with just the integer.' >results/cli.txt
cat results/cli.txt
TIER=5bit python server_test.py >results/endpoint-5bit.log
cp results/cache-test.json results/cache-test-5bit.json
for tier in 5bit Agent 4bit; do
    python local_trial.py "$tier"
done
python summarize.py
