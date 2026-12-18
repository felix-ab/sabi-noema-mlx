# Sabi-Noema 1.5 on Apple Silicon

This directory contains an MLX-LM port of [Sabi-Noema 1.5](https://huggingface.co/sabicap/sabi-noema-1.5/tree/5124b31c9d04218c82623a0bd963a4db5e16ef99) by Aryan Seth, Siddhant Kharbanda and Atmadeep Banerjee, based on Qwen3.8-27B. The original weights and router are licensed under Apache 2.0. See [the measurements](REPORT.md) before choosing a tier.

[Hugging Face collection](https://huggingface.co/collections/VisualInference/sabi-noema-15-apple-silicon-mlx-6b25607b18ace0fdfd39400c) · [Verified release revisions](results/hub/releases.json)

## Run the 5-bit model

Clone this repository and run the following from its root on Apple Silicon. Review [the custom MLX loader](noema.py) before running the model. This downloads about 19.5 GB including the optional vision encoder. The symlink lets the vision CLI reuse that encoder.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
hf download VisualInference/Sabi-Noema-1.5-MLX-5bit --revision f7cf15ad687c4c8ef26221fc0aeb8f3f4e597dac --local-dir out/5bit
(cd out/5bit && shasum -a 256 -c SHA256SUMS)
ln -s 5bit/vision out/vision
```

Run one model at a time on 36 GiB unified memory. The default is 5bit. Use Agent for faster decoding and more memory headroom. For a concise deterministic answer use the first command. For reasoning, choose low, medium or xhigh. The upstream sampling defaults are temperature 1, top-p 0.95, top-k 20.

```sh
.venv/bin/python chat.py --tier 5bit --effort off --greedy 'What is 17 times 19? Reply with just the integer.'
.venv/bin/python chat.py --tier 5bit --effort low 'Explain why this loop is quadratic in n. for i in range(n): print(sum(range(i)))'
./serve.sh
```

The OpenAI-compatible text server listens on [127.0.0.1 port 8087](http://127.0.0.1:8087/v1). Use model ID `default_model` and a placeholder key if a local client needs one. Stop with Control-C before switching tiers. Use `TIER=Agent ./serve.sh` to switch, or `KV_BITS=8 ./serve.sh` for 8-bit attention cache. The normal BF16 cache uses Quokka's single-conversation prefix checkpoint for repeated tools. Set `AGENT_CACHE=0` to disable it. Cache quantization leaves recurrent states in FP32. The server never runs tools itself.

```sh
curl -s http://127.0.0.1:8087/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default_model","messages":[{"role":"user","content":"Write a stable merge in Python."}],"max_tokens":1024,"chat_template_kwargs":{"enable_thinking":false}}'
```

Start with an 8K–16K total conversation budget and monitor memory pressure. Weights, apps, prompt checkpoints, temporary buffers and KV cache all compete for memory. BF16 KV alone adds 96 KiB per token for one sequence. The 262,144 configured positions exceed the tested length. The server's 4,096 output limit does not bound the input history.

## Images and sampled video

Use the local vision CLI with one or more images or a sampled frame sequence of equal dimensions. The frame rate describes the supplied frames. Keep the number and resolution modest. The shared `out/vision` encoder uses the original weights, independent of decoder quantization. Transformers prepares the patches and positions on CPU. The vision transformer, merger, multimodal rotary embedding and LoopRes decoder run in MLX. This path uses greedy decoding with thinking disabled. The HTTP launcher is text only.

```sh
.venv/bin/python vision.py --tier 5bit --prompt 'Read the heading.' screenshot.png
.venv/bin/python vision.py --frames --fps 2 --prompt 'What changes first?' frames/*.jpg
```

## Files and reproduction

- `out/{3bit,Agent,4bit,5bit,6bit,8bit}` are independent local MLX-LM text checkpoints. `Control` is a seeded shuffle for measurement only. The shared visual component lives separately in `out/vision`.
- [noema.py](noema.py) is the custom loader. Inspect it before using `trust_remote_code=True`. The launchers load local files. A generic Qwen loader would omit the extra 32 visits. The two core passes share weights and allocate independent KV, convolution and Gated DeltaNet states.
- [fetch.py](fetch.py) pins the revision and validates Git blob IDs and LFS SHA-256 hashes against [source.json](source.json). [build.py](build.py) converts convolution layouts, applies offsets to the appropriate RMSNorm scales in FP32, promotes the adapter to FP32 and packs selected matrices in affine groups of 64. [audit.py](audit.py) checks tensor identities, packing widths, the router, template and loader, and records local SHA-256 hashes.
- [reference.py](reference.py) streams the BF16 reference layer by layer. [compare.py](compare.py) evaluates the saved quantized checkpoints on the same token positions. [choices.py](choices.py) scores separate fixed multiple-choice probes. The test suite uses fixture data and never executes generated code.

To reproduce all measurements, use a fresh checkout. The scripts write into `results/` and replace earlier measurements. On an Apple Silicon Mac, allow roughly 200 GB of free space including source, all builds, the comparison control, environment and intermediates. The first command creates an isolated Python environment. The test imports the reviewed PyTorch router from the hash-checked Sabi snapshot. The conversion and model inference need no vLLM or CUDA installation.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
mkdir -p results
python fetch.py
python vision.py --pack
USE_HUB_KERNELS=0 python -m pytest -qs test_port.py test_vision.py
python reference.py
python choices.py BF16
caffeinate -i ./suite.sh Agent 4bit 3bit 5bit 6bit 8bit Control
caffeinate -i ./verify.sh
```

To rebuild one tier without rerunning the measurements, use `python build.py 5bit` followed by `python audit.py 5bit` after fetching the source. The mixed Agent tier also needs [its measured bit assignments](results/Agent-plan.json). Build into a fresh destination if changing the sharding layout.

[verify.sh](verify.sh) checks the local CLI, starts and stops temporary servers, and runs [the file-edit trial](local_trial.py) on 5-bit, Agent and 4-bit. The trial grants access to two temporary files and validates JSON locally. [summarize.py](summarize.py) rebuilds the score summary from per-test results.

## Reuse the BF16 measurements

The [results directory](results/) contains the per-tier measurements, test records and checksums. The [v1.0.0 release](https://github.com/felix-ab/sabi-noema-mlx/releases/tag/v1.0.0) includes two NumPy archives of full-vocabulary BF16 reference log probabilities. After the 5-bit setup above, run this to repeat the comparison without downloading the original BF16 weights.

```sh
gh release download v1.0.0 -R felix-ab/sabi-noema-mlx -D results -p '*.npz'
(cd results && shasum -a 256 -c BF16-SHA256SUMS)
python compare.py 5bit
```

## Other tiers and publication

The [release manifest](results/hub/releases.json) pins each Hugging Face revision. Use the matching repository and revision in the download command, and set the destination to `out/Agent`, `out/3bit`, `out/4bit`, `out/6bit` or `out/8bit`. Each model includes the custom loader, template, optional vision directory, standalone vision runner and checksums.

[verify_hub.py](verify_hub.py) checks the public collection against the release receipts and all six local builds with a shared vision directory. Publication scripts such as `release.py`, `preupload.py`, `publish.py` and `fix_runner.py` are maintainer tools targeting the VisualInference account. They can change remote repositories. Skip them for inference and evaluation.
