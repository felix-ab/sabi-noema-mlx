# Sabi-Noema 1.5 on a 36 GiB M5 Max

18 December 2026 · [Run locally](README.md) · [Source revision](https://huggingface.co/sabicap/sabi-noema-1.5/tree/5124b31c9d04218c82623a0bd963a4db5e16ef99) · [Measurements](results/summary.json)

**Start with 5-bit.** It kept every correct BF16 answer on 24 fixed questions, followed the expected output format, completed the six-turn agent exercise and left room for other processes. **Use Agent for speed.** It decoded about 30% faster in the long exercise and used 3.95 GiB less peak MLX memory. The 6-bit and 8-bit variants reproduced every sampled top token on two fixed traces, but each missed one logic question that BF16 got right.

These are diagnostics of this port. They do not establish parity on Sabi's public benchmarks, hours-long autonomous work, the full context window or complex visual reasoning. The [public MLX collection](https://huggingface.co/collections/VisualInference/sabi-noema-15-apple-silicon-mlx-6b25607b18ace0fdfd39400c) contains the six decoder builds, supporting code and optional vision weights. The [results](results/) include the shuffled control plan and scores. The control weights and machine logs are omitted. All conversion, calibration and inference ran locally on Apple Silicon.

## Fidelity and speed

Each build name links to its tensor audit and file hashes. Sizes count tensor bytes for the text decoder including router, quantization scales and biases. Add 0.86 GiB on disk for the shared visual weights. The measured decode rate comes from the two-edit exercise. It excludes prefill, HTTP, tool time and loading.

| Build | GiB | Bits/weight | Short KL ↓ | Tool KL ↓ | Short top token /136 | Tool top token /384 | Decode tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [3-bit mixed](results/audit-3bit.json) | 11.83 | 3.78 | 0.020368 | 0.002128 | 131 | 384 | 16.5 |
| [Agent mixed](results/audit-Agent.json) | 13.21 | 4.22 | 0.011682 | 0.001254 | 136 | 383 | 16.4 |
| [4-bit](results/audit-4bit.json) | 14.17 | 4.52 | 0.007019 | 0.001008 | 136 | 383 | 15.7 |
| [5-bit](results/audit-5bit.json) | 17.30 | 5.52 | 0.001830 | 0.000226 | 134 | 383 | 12.4 |
| [6-bit](results/audit-6bit.json) | 20.43 | 6.52 | 0.000525 | 0.000090 | 136 | 384 | 9.8 |
| [8-bit](results/audit-8bit.json) | 26.68 | 8.52 | 0.000212 | 0.000027 | 136 | 384 | 9.1 |

[BF16](results/compare-BF16.json) used original weights streamed through the MLX implementation one layer at a time, with peak MLX allocation of 4.42 GiB. This reference can score known sequences without keeping all 55 GB resident. The quantized measurements use actual packed MLX kernels. Both sides used the same prompts and 512-token prefill chunks. A shared implementation can hide common errors, so the separate cross-framework tests below matter.

[The comparison](compare.py) measures full-vocabulary KL divergence from the BF16 next-token distribution in nats per sampled position. The short set uses code, Git, structured JSON and algebra. The 16,522-token synthetic repository session samples 384 assistant positions across tool calls and the final answer. Both are teacher-forced. Top-token agreement counts identical most likely next tokens. It is sensitive to small margins and does not measure task success. The individual files in [results](results/) also record tail KL and target negative log likelihood.

## Behavioral checks

[The questions](choices.py) are 24 small original probes with four balanced answer letters across Python, software, logic, math, language and tool workflows. Each prompt was evaluated independently with thinking off by ranking the four answer letters. The [BF16 reference](results/choices-BF16.json) got 20 correct. Results below preserve both gains and regressions. A one-question swing is 4.2 percentage points. No reliable ranking can be inferred from such a small sample.

| Build | Correct /24 | Same answer as BF16 /24 | Correct BF16 answers lost | Incorrect BF16 answers fixed | Direct interval format |
|---|---:|---:|---:|---:|---|
| [3-bit mixed](results/choices-3bit.json) | 19 | 19 | 2 | 1 | Objects |
| [Agent](results/choices-Agent.json) | 20 | 22 | 1 | 1 | Objects |
| [4-bit](results/choices-4bit.json) | 20 | 21 | 1 | 1 | Pairs |
| [5-bit](results/choices-5bit.json) | 21 | 23 | 0 | 1 | Pairs |
| [6-bit](results/choices-6bit.json) | 19 | 23 | 1 | 0 | Pairs |
| [8-bit](results/choices-8bit.json) | 19 | 23 | 1 | 0 | Pairs |

All six passed greedy arithmetic, Spanish and Chinese translation, low-effort interval reasoning, stop-token checks and three parsed XML tool calls with moved-path recovery. With thinking off, [3-bit](results/3bit.json) and [Agent](results/Agent.json) gave correct ranges as JSON objects. The original prompt requested a sorted JSON array without specifying the inner representation. The strict Quokka checker expected pairs. The other tiers produced pairs. All six also passed [two exact Python edits](patch_task.py), including the test targets and cross-turn ticket recall. This fixture compares syntax trees and never executes generated Python.

All six passed three visual smoke tests using a solid color, two ordered images and four sampled video frames with one color change. See [the 5-bit outputs](results/vision-5bit.json) and [test prompts](visual_check.py). Only the CLI handles visual inputs. OCR, natural video, large images and image reasoning remain unevaluated.

## Long tool sessions

One greedy run per row used a fixed [six-turn fixture](long_game.py) with 14 model-generated tool calls, a relocated file, a corrected test target and recall of an early identifier. Each successful session reached 19,347 tokens. The fixture supplies synthetic files and test responses. Decode speed is the number of output tokens divided by cumulative decode time.

| Build | Attention cache | Peak MLX GiB | Decode tokens/s | Result |
|---|---|---:|---:|---|
| Agent | BF16 | 16.56 | 15.6 | [Pass](results/game-Agent-16-6-90.json) |
| Agent | 8-bit | 15.83 | 14.9 | [Pass](results/game-Agent-8-6-90.json) |
| 4-bit | BF16 | 17.52 | 14.9 | [Pass](results/game-4bit-16-6-90.json) |
| 5-bit | BF16 | 20.51 | 11.9 | [Pass](results/game-5bit-16-6-90.json) |

Peak MLX allocation excludes the OS and other apps. System swap use rose from roughly 2.5 GiB early in testing to about 10 GiB during 8-bit testing. Other processes were running, so the change cannot be attributed entirely to the model. The 8-bit decoder is a high-fidelity comparison option on this machine. The separate 8-bit KV test quantized attention cache from the start. The launcher switches after 256 tokens.

## Implementation and calibration

[The loader](noema.py) uses 64 stored layers and 96 visits. It runs layers 0–15, then 16–47 twice, then 48–63. The router consults the prelude and completed four-layer blocks before each second-pass block and at exit. Its 23 adapter tensors are stored as BF16 in the pinned source file despite the model card describing FP32. The converter upcasts them to FP32, adds the two RMSNorm offsets in FP32 and verifies every transformed router tensor after serialization. The 24 attention visits and 72 recurrent visits have distinct cache objects. The small decay and update projections remain unquantized. The model preserves both EOS IDs and the original template.

[Seven tests](results/parity.txt) cover a tiny random Transformers decoder with the upstream PyTorch router, full versus chunked decoding, the real router at all nine sites, quantized reloads, a full-size vision encoder comparison and multimodal rotary positions. Tiny maximum absolute logit differences were 1.13e-6 on CPU and 0.00436 on Metal. Full versus chunked differences were 1.43e-6 and 0.00152. Initial stricter absolute bounds failed on Metal. After inspecting CPU parity and scale, the final Metal test uses a 0.005 absolute logit bound, checks top-token agreement above 95%, and bounds relative router L2 error at 0.0005. Worst measured relative router L2 error was 0.000127. Minimum visual feature cosine similarity was 0.99997 on one random patch grid. This is component and small-model validation against independent implementations, not a full PyTorch inference comparison.

[Calibration](reference.py) measured normalized MLP output error at 255 assistant positions in a separate 1,950-token session. It sums error across both visits to repeated layers. A fixed 672-bit sum over the 192 equal-sized MLP matrices assigned [96 to 3 bits and 96 to 4 bits](results/Agent-plan.json). Attention K/V use 6 bits and other packed matrices 4 bits. The 3-bit mixed build protects embeddings, output head, attention and DeltaNet QKV at 4 bits. Regular tiers pack 402 matrices each at the named width.

The [equal-byte control](results/compare-Control.json) shuffles assignments within each MLP projection family using seed 17. Agent reduced average KL from 0.015825 to 0.011682 on short answers and from 0.001541 to 0.001254 on the tool trace. The control matched one additional tool top token and had slightly better tool NLL. Calibration and evaluation share a task structure. One shuffle cannot establish general superiority.

## Local API and real file edits

The OpenAI-compatible text server parsed a structured tool request, consumed its result and recalled the codename on a follow-up. Both [5-bit](results/cache-test-5bit.json) and [Agent](results/cache-test-Agent.json) reused 5,094 of 5,139 prompt tokens on the last request. The CLI also returned 323 for 17 × 19 with greedy decoding.

In a separate [local trial](local_trial.py), the model read policy and deployment files, converted a 0.75-second delay to 750 ms, translated three retries into four total attempts, and changed only the eastern deployment. The client allowed reads of two temporary files, a unique literal replacement in one and a fixed validation function. [5-bit](results/trial-5bit.json), [Agent](results/trial-Agent.json) and [4-bit](results/trial-4bit.json) each made one correct edit, ran the validator and reported the revision. Temporary servers were stopped. No generated code or unrestricted shell commands were executed.
