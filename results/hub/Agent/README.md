---
license: apache-2.0
library_name: mlx
pipeline_tag: text-generation
base_model: sabicap/sabi-noema-1.5
base_model_relation: quantized
tags:
- mlx
- mlx-lm
- apple-silicon
- quantized
- loopres
- tool-calling
- custom_code
- conversational
---

# Sabi-Noema 1.5 · MLX Agent Mixed

**13.21 GiB of decoder weights** · [Apple silicon collection](https://huggingface.co/collections/VisualInference/sabi-noema-15-apple-silicon-mlx-6b25607b18ace0fdfd39400c) · [Upstream model](https://huggingface.co/sabicap/sabi-noema-1.5/tree/5124b31c9d04218c82623a0bd963a4db5e16ef99)

For longer coding sessions on a shared Mac. In a 19,347-token tool simulation this build used 16.56 GiB of peak MLX memory and decoded at 15.6 tokens/s.

This independent VisualInference port runs both LoopRes passes. **Review [noema.py](https://huggingface.co/VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed/blob/main/noema.py) before enabling custom code.** Loading the decoder as plain Qwen would skip the learned second pass through layers 16–47. The loader executes 96 visits to 64 physical layers, with separate attention and recurrent states for each visit.

## Run on Apple silicon

Tested with Python 3.12. Start with a single sequence. Leave room for the prompt cache, temporary buffers, macOS and other apps.

```sh
python -m pip install 'mlx==0.32.5' 'mlx-lm==0.32.2' 'transformers==5.27.1'
mlx_lm.generate --model VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed --trust-remote-code \
  --prompt "Explain a trie in two sentences." --prefill-step-size 256 \
  --chat-template-config '{"reasoning_effort":"low"}' \
  --max-tokens 2048 --temp 1 --top-p 0.95 --top-k 20
```

<details>
<summary>Python example with thinking disabled</summary>

```python
from mlx_lm import load, generate

model, tokenizer = load("VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed", trust_remote_code=True)
messages = [{"role": "user", "content": "Write a Python function to merge sorted lists."}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
)
print(generate(model, tokenizer, prompt=prompt, max_tokens=512, prefill_step_size=256))
```

The original chat template defaults to `xhigh` reasoning and also supports `low` and `medium`. For tools, preserve structured assistant calls with dictionary arguments and send the corresponding results as `tool` messages. Your client decides which calls to execute. Both upstream stop tokens are enabled.

</details>

## Optional images and video frames

The separate [vision encoder](https://huggingface.co/VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed/tree/main/vision) adds 0.86 GiB of weights. Download the whole repository and review [run_vision.py](https://huggingface.co/VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed/blob/main/run_vision.py) and the decoder loader before running them. Use the supplied runner for image input. Standard MLX-LM text generation uses the decoder alone.

```sh
python -m pip install 'torch==2.16.0' 'torchvision==0.29.2' 'pillow==13.0.0'
hf download VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed --local-dir ./noema-Agent
python ./noema-Agent/run_vision.py --prompt "What is shown?" photo.jpg
python ./noema-Agent/run_vision.py --frames --fps 2 --prompt "What changes?" frames/*.jpg
```

Frame inputs should have equal dimensions and be in chronological order. Set the frame rate to the sampling rate. Transformers handles preprocessing and position indexing. MLX runs the encoder, merger, multimodal rotary embedding and decoder. This path uses greedy decoding with thinking disabled.

## Local checks on an M5 Max with 36 GiB

| Build | GiB | Bits/weight | Short KL ↓ | Tool KL ↓ | Tool top-1 matches | Questions | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3-bit Mixed | 11.83 | 3.78 | 0.020368 | 0.002128 | 384/384 | 19/24 | 16.5 |
| **Agent Mixed** | 13.21 | 4.22 | 0.011682 | 0.001254 | 383/384 | 20/24 | 16.4 |
| 4-bit | 14.17 | 4.52 | 0.007019 | 0.001008 | 383/384 | 20/24 | 15.7 |
| 5-bit | 17.30 | 5.52 | 0.001830 | 0.000226 | 383/384 | 21/24 | 12.4 |
| 6-bit | 20.43 | 6.52 | 0.000525 | 0.000090 | 384/384 | 19/24 | 9.8 |
| 8-bit | 26.68 | 8.52 | 0.000212 | 0.000027 | 384/384 | 19/24 | 9.1 |

The reference used the original BF16 decoder weights in the same MLX implementation, streamed one layer at a time. KL measures mean full-vocabulary divergence in nats per sampled position. We scored 136 short-answer positions and 384 assistant positions in a scripted 16,522-token tool conversation using fixed continuations. Top-1 matches count how often the most likely next token agreed with BF16.

The questions are 24 small four-choice probes with thinking disabled. BF16 scored 20/24. Decode speed comes from a separate two-edit Python exercise and excludes prompt processing and model loading. These limited checks do not establish performance on the upstream benchmarks or the full configured context length.

- All six builds passed arithmetic, low-effort interval reasoning, Spanish and Chinese translation, moved-file tool recovery, two simulated Python edits and simple image and frame color checks. With thinking off, 3-bit Mixed and Agent Mixed returned correct ranges as objects where our strict checker expected pairs.
- Agent Mixed, 4-bit and 5-bit also completed a six-turn simulation with 14 tool calls, a corrected test target and recall of an earlier ID. Each passed a separate local API trial that edited and validated a temporary JSON file.
- The 6-bit and 8-bit versions matched all sampled top tokens on both fixed traces. Both missed one ordering question answered correctly by the reference.

## Conversion

The calibrated allocation keeps 96 feed-forward matrices at 3 bits and 96 at 4 bits. Full-attention K/V projections use 6 bits. Other packed matrices use 4 bits. Quantization uses affine groups of 64. Small DeltaNet decay and update projections stay unquantized. We converted convolution layouts, applied RMSNorm offsets in FP32, and promoted the 23 router tensors from the pinned adapter to FP32.

The Agent allocation used 255 assistant positions in another tool session with similar structure. Against a same-size shuffled allocation, Agent lowered short KL from 0.015825 to 0.011682 and tool KL from 0.001541 to 0.001254. One shuffle and one trace provide limited evidence.

[File checksums](https://huggingface.co/VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed/blob/main/SHA256SUMS) · [License](https://huggingface.co/VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed/blob/main/LICENSE) · [Attribution](https://huggingface.co/VisualInference/Sabi-Noema-1.5-MLX-Agent-Mixed/blob/main/NOTICE)

Sabi-Noema 1.5 by Aryan Seth, Siddhant Kharbanda and Atmadeep Banerjee is based on Qwen3.8-27B. This MLX conversion is distributed under Apache 2.0.
