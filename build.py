"""Convert the pinned source into local MLX-LM checkpoints, one shard at a time."""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

SRC = Path("source")
REV = "5124b31c9d04218c82623a0bd963a4db5e16ef99"
BASE = "sabicap/sabi-noema-1.5"
TIERS = ("3bit", "4bit", "5bit", "6bit", "8bit", "Agent")
NORM = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    "loopres.norm_key.weight",
    "loopres.norm_query.weight",
)


def recipe(path, tier, plan):
    if path.endswith(("in_proj_a", "in_proj_b")):
        return None
    if tier in ("Agent", "Control"):
        return plan[path]
    b = int(tier[0])
    if b == 3 and (
        path in ("model.embed_tokens", "lm_head")
        or ".self_attn." in path
        or path.endswith("in_proj_qkv")
    ):
        b = 4
    return b


def transform(k, x):
    if k.endswith("conv1d.weight"):
        assert x.shape[1] == 1
        return x.moveaxis(2, 1)
    if k.endswith(NORM):
        return x.astype(mx.float32) + 1.0
    if k.startswith("loopres.") or k.endswith(("A_log", "dt_bias")):
        return x.astype(mx.float32)
    return x


def adapter(src=SRC):
    return {
        k: transform(k, v)
        for k, v in mx.load(str(src / "loopres_adapter/adapter.safetensors")).items()
    }


def config(src=SRC):
    cfg = json.loads((src / "config.json").read_text())["text_config"]
    loop = json.loads((src / "loopres_adapter/adapter_config.json").read_text())
    assert (
        loop["state_policy"] == "A_FULL"
        and loop["num_loops"] == 2
        and loop["max_loops"] == 3
    )
    assert (
        loop["loopres_exit_attn"]
        and loop["loopres_include_prelude"]
        and loop["loopres_granularity"] == "superblock"
    )
    assert not any(loop[k] for k in ("lora_rank", "gate_lora_rank", "coda_lora_rank"))
    assert cfg["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * (
        cfg["num_hidden_layers"] // 4
    )
    cfg.update(
        {
            k: loop[k]
            for k in (
                "loop_start",
                "loop_end",
                "loopres_num_heads",
                "loopres_query_rank",
            )
        }
    )
    cfg.update(
        model_file="noema.py",
        model_type="sabi_noema_loopres",
        source_revision=REV,
        source_model=BASE,
        eos_token_id=[248046, 248044],
        pad_token_id=248044,
        use_cache=True,
    )
    return cfg


def convert(tier, src=SRC, out=None):
    assert tier in TIERS + ("Control",)
    out = out or Path("out") / tier
    out.mkdir(exist_ok=True, parents=True)
    cfg = config(src)
    plan = (
        json.loads(Path(f"results/{tier}-plan.json").read_text())
        if tier in ("Agent", "Control")
        else {}
    )
    default = 4 if plan else int(tier[0])
    quant = {"bits": default, "group_size": 64, "mode": "affine"}
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted({v for k, v in index.items() if not k.startswith("model.visual.")})
    weight_map = {}
    total = params = 0
    mx.set_cache_limit(512 * 2**20)
    for i, name in enumerate(files):
        data = mx.load(str(src / name))
        assert set(data) == {k for k, v in index.items() if v == name}
        packed = {}
        if i == 0:
            packed.update(adapter(src))
            params += sum(x.size for x in packed.values())
        for orig, x in data.items():
            if orig.startswith("model.visual."):
                continue
            k = orig.replace("model.language_model.", "model.")
            params += x.size
            path = k.removesuffix(".weight")
            b = (
                recipe(path, tier, plan)
                if x.ndim == 2 and k.endswith(".weight")
                else None
            )
            if b:
                if b != default:
                    quant[path] = {"bits": b, "group_size": 64, "mode": "affine"}
                w, s, z = mx.quantize(x, group_size=64, bits=b)
                packed[k], packed[path + ".scales"], packed[path + ".biases"] = w, s, z
            else:
                packed[k] = transform(k, x)
        mx.eval(packed)
        dest = f"model-{i + 1:05d}-of-{len(files):05d}.safetensors"
        mx.save_safetensors(str(out / dest), packed, metadata={"format": "mlx"})
        weight_map.update(dict.fromkeys(packed, dest))
        total += sum(t.nbytes for t in packed.values())
        print(tier, dest, round(total / 2**30, 3), "GiB", flush=True)
        del data, packed
    if src == SRC:
        assert sum(k.endswith(".scales") for k in weight_map) == 402
        assert sum(k.startswith("loopres.") for k in weight_map) == 23
    cfg["quantization"] = cfg["quantization_config"] = quant
    for name in (
        "LICENSE",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        shutil.copyfile(src / name, out / name)
    shutil.copyfile("noema.py", out / "noema.py")
    (out / "NOTICE").write_text(
        f"Sabi-Noema-1.5 by Aryan Seth, Siddhant Kharbanda and Atmadeep Banerjee. Based on Qwen3.8-27B.\nhttps://huggingface.co/{BASE}/tree/{REV}\nMLX adaptation by VisualInference, 2026. Converted the text decoder, norms, convolution layout and LoopRes router, quantized selected matrices ({tier}). Vision weights handled separately.\n"
    )
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total, "parameters": params},
                "weight_map": weight_map,
            },
            indent=2,
        )
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print("DONE", tier, total, params, 8 * total / params, flush=True)


if __name__ == "__main__":
    for tier in sys.argv[1:]:
        convert(tier)
