# Evaluation records

Start with the [report](../REPORT.md) for scope, methodology and limitations or [summary.json](summary.json) for per-tier scores.

- `audit-*.json` records the decoder file hashes, bit widths and source revision. [Agent](Agent-plan.json) and [Control](Control-plan.json) record the mixed precision assignments.
- `compare-*.json` measures next-token agreement and divergence against the BF16 reference. The [release](https://github.com/felix-ab/sabi-noema-mlx/releases/tag/v1.0.0) holds the two reference archives. Each contains token IDs (`ids`), sampled positions (`pos`) and log probabilities (`logp`) for the following tokens. See the [download instructions](../README.md#reuse-the-bf16-measurements) and [checksums](BF16-SHA256SUMS).
- `choices-*.json`, `patch-*.json`, `game-*.json`, `trial-*.json` and `vision-*.json` cover fixed questions, edits, multi-turn tool use, local file trials and vision checks. Coverage varies by tier.
- [Initial tests](tests.txt) retain the failed Metal tolerance checks. [Follow-up tests](tests2.txt), [vision parity](vision-parity.txt) and the [final suite](parity.txt) document the subsequent runs. The report explains the tolerance changes.
- [Hub releases](hub/releases.json) lists public model URLs, revisions and sizes. The tier directories under `hub/` hold the model cards and checksums.
