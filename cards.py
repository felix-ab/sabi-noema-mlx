"""Generate the public model card and a self-contained image/frames runner per tier."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import ModelCard

from release import NAMES, REV, ROOT, TIERS, assets

SUMMARY = json.loads(Path("results/summary.json").read_text())
DATA = {v["tier"]: v for v in SUMMARY["tiers"]}
LABEL = {
    "Agent": "Agent Mixed",
    "3bit": "3-bit Mixed",
    **{f"{b}bit": f"{b}-bit" for b in (4, 5, 6, 8)},
}
INTRO = {
    "Agent": "For longer coding sessions on a shared Mac. In a 19,347-token tool simulation this build used 16.56 GiB of peak MLX memory and decoded at 15.6 tokens/s.",
    "3bit": "The smallest build in the series. It saves 1.39 GiB over Agent Mixed. It also changed five of 136 top tokens on the short-answer comparison.",
    "4bit": "A compact choice for structured responses and tool use. It completed the 19,347-token tool simulation at 14.9 tokens/s with 17.52 GiB of peak MLX memory.",
    "5bit": "Our starting point for a 36 GiB Mac. It retained all 20 correct BF16 answers on a small set of 24 questions and completed the 19,347-token tool simulation at 11.9 tokens/s with 20.51 GiB of peak MLX memory.",
    "6bit": "A high-fidelity option when memory permits. It matched BF16’s most likely next token at all 520 sampled positions and used 6.26 GiB less weight memory than 8-bit.",
    "8bit": "The closest of the six builds to the BF16 reference on both fixed traces. Allow substantial memory headroom. System swap use reached about 10 GiB on a 36 GiB Mac during testing, with other applications open.",
}


def vision_runner():
    src = Path("vision.py").read_text()
    src = src[: src.index("def pack()")] + src[src.index("def rotate(") :]
    src = src.replace("import shutil\n", "").replace(
        'ROOT = Path("out/vision")',
        'MODEL = Path(__file__).absolute().parent\nROOT = MODEL / "vision"',
    )
    src = src.replace("def answer(tier, prompt,", "def answer(prompt,").replace(
        'load("out/" + tier,', "load(str(MODEL),"
    )
    src = (
        src[: src.index("if __name__ ==")]
        + """if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Describe what you see.")
    parser.add_argument("--frames", action="store_true", help="Treat the images as sampled frames in the order given")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("paths", nargs="+")
    a = parser.parse_args()
    images = [Image.open(f).convert("RGB") for f in a.paths]
    inputs = {"frames": images, "fps": a.fps} if a.frames else {"images": images}
    print(answer(a.prompt, limit=a.limit, **inputs))
"""
    )
    assert "tier" not in src and "out/" not in src
    compile(src, "run_vision.py", "exec")
    return src


def card(t):
    r = DATA[t]
    name = NAMES[t]
    base = f"https://huggingface.co/{name}"
    col = json.loads((ROOT / "collection.json").read_text())["url"]
    table = []
    for key in ("3bit", "Agent", "4bit", "5bit", "6bit", "8bit"):
        v = DATA[key]
        label = LABEL[key]
        if t == key:
            label = "**" + label + "**"
        table.append(
            f"| {label} | {v['GiB']:.2f} | {v['bpw']:.2f} | {v['short']:.6f} | {v['tool']:.6f} | {v['tool_match']}/384 | {v['correct']}/24 | {v['tps']:.1f} |"
        )
    rows = "\n".join(table)
    recipe = {
        "Agent": "The calibrated allocation keeps 96 feed-forward matrices at 3 bits and 96 at 4 bits. Full-attention K/V projections use 6 bits. Other packed matrices use 4 bits.",
        "3bit": "The embedding, output head, full-attention matrices and DeltaNet QKV use 4 bits. The remaining packed matrices use 3 bits.",
    }.get(t, f"All 402 packed matrices use {t[0]} bits.")
    return f"""---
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

# Sabi-Noema 1.5 · MLX {LABEL[t]}

**{r["GiB"]:.2f} GiB of decoder weights** · [Apple silicon collection]({col}) · [Upstream model](https://huggingface.co/sabicap/sabi-noema-1.5/tree/{REV})

{INTRO[t]}

This independent VisualInference port runs both LoopRes passes. **Review [noema.py]({base}/blob/main/noema.py) before enabling custom code.** Loading the decoder as plain Qwen would skip the learned second pass through layers 16–47. The loader executes 96 visits to 64 physical layers, with separate attention and recurrent states for each visit.

## Run on Apple silicon

Tested with Python 3.12. Start with a single sequence. Leave room for the prompt cache, temporary buffers, macOS and other apps.

```sh
python -m pip install 'mlx==0.32.5' 'mlx-lm==0.32.2' 'transformers==5.27.1'
mlx_lm.generate --model {name} --trust-remote-code \\
  --prompt "Explain a trie in two sentences." --prefill-step-size 256 \\
  --chat-template-config '{{"reasoning_effort":"low"}}' \\
  --max-tokens 2048 --temp 1 --top-p 0.95 --top-k 20
```

<details>
<summary>Python example with thinking disabled</summary>

```python
from mlx_lm import load, generate

model, tokenizer = load("{name}", trust_remote_code=True)
messages = [{{"role": "user", "content": "Write a Python function to merge sorted lists."}}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
)
print(generate(model, tokenizer, prompt=prompt, max_tokens=512, prefill_step_size=256))
```

The original chat template defaults to `xhigh` reasoning and also supports `low` and `medium`. For tools, preserve structured assistant calls with dictionary arguments and send the corresponding results as `tool` messages. Your client decides which calls to execute. Both upstream stop tokens are enabled.

</details>

## Optional images and video frames

The separate [vision encoder]({base}/tree/main/vision) adds 0.86 GiB of weights. Download the whole repository and review [run_vision.py]({base}/blob/main/run_vision.py) and the decoder loader before running them. Use the supplied runner for image input. Standard MLX-LM text generation uses the decoder alone.

```sh
python -m pip install 'torch==2.16.0' 'torchvision==0.29.2' 'pillow==13.0.0'
hf download {name} --local-dir ./noema-{t}
python ./noema-{t}/run_vision.py --prompt "What is shown?" photo.jpg
python ./noema-{t}/run_vision.py --frames --fps 2 --prompt "What changes?" frames/*.jpg
```

Frame inputs should have equal dimensions and be in chronological order. Set the frame rate to the sampling rate. Transformers handles preprocessing and position indexing. MLX runs the encoder, merger, multimodal rotary embedding and decoder. This path uses greedy decoding with thinking disabled.

## Local checks on an M5 Max with 36 GiB

| Build | GiB | Bits/weight | Short KL ↓ | Tool KL ↓ | Tool top-1 matches | Questions | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
{rows}

The reference used the original BF16 decoder weights in the same MLX implementation, streamed one layer at a time. KL measures mean full-vocabulary divergence in nats per sampled position. We scored 136 short-answer positions and 384 assistant positions in a scripted 16,522-token tool conversation using fixed continuations. Top-1 matches count how often the most likely next token agreed with BF16.

The questions are 24 small four-choice probes with thinking disabled. BF16 scored 20/24. Decode speed comes from a separate two-edit Python exercise and excludes prompt processing and model loading. These limited checks do not establish performance on the upstream benchmarks or the full configured context length.

- All six builds passed arithmetic, low-effort interval reasoning, Spanish and Chinese translation, moved-file tool recovery, two simulated Python edits and simple image and frame color checks. With thinking off, 3-bit Mixed and Agent Mixed returned correct ranges as objects where our strict checker expected pairs.
- Agent Mixed, 4-bit and 5-bit also completed a six-turn simulation with 14 tool calls, a corrected test target and recall of an earlier ID. Each passed a separate local API trial that edited and validated a temporary JSON file.
- The 6-bit and 8-bit versions matched all sampled top tokens on both fixed traces. Both missed one ordering question answered correctly by the reference.

## Conversion

{recipe} Quantization uses affine groups of 64. Small DeltaNet decay and update projections stay unquantized. We converted convolution layouts, applied RMSNorm offsets in FP32, and promoted the 23 router tensors from the pinned adapter to FP32.

The Agent allocation used 255 assistant positions in another tool session with similar structure. Against a same-size shuffled allocation, Agent lowered short KL from 0.015825 to 0.011682 and tool KL from 0.001541 to 0.001254. One shuffle and one trace provide limited evidence.

[File checksums]({base}/blob/main/SHA256SUMS) · [License]({base}/blob/main/LICENSE) · [Attribution]({base}/blob/main/NOTICE)

Sabi-Noema 1.5 by Aryan Seth, Siddhant Kharbanda and Atmadeep Banerjee is based on Qwen3.8-27B. This MLX conversion is distributed under Apache 2.0.
"""


def extras(t):
    directory = ROOT / t
    directory.mkdir(exist_ok=True)
    docs = {"README.md": card(t), "run_vision.py": vision_runner()}
    if t == "Agent":
        plan = json.loads(Path("results/Agent-plan.json").read_text())
        assert len(plan) == 402 and all(x in (3, 4, 6) for x in plan.values())
        docs["agent-plan.json"] = json.dumps(plan, indent=2)
    checks = {k: v for k, (_, v) in assets(t).items()}
    checks.update({k: hashlib.sha256(v.encode()).hexdigest() for k, v in docs.items()})
    docs["SHA256SUMS"] = "".join(f"{checks[k]}  {k}\n" for k in sorted(checks))
    result = {}
    for name, s in docs.items():
        path = directory / name
        path.write_text(s)
        result[name] = (path, hashlib.sha256(s.encode()).hexdigest())
    ModelCard.load(directory / "README.md").validate()
    return result


if __name__ == "__main__":
    for t in TIERS:
        print(t, list(extras(t)))
