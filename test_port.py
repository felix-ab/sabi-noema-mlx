"""Compare against Sabi's actual non-Triton router and the Transformers Qwen decoder."""

import json
import shutil
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mlx_lm import load
from safetensors.torch import save_file
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
)

from build import adapter, config, convert, transform
from noema import Model, ModelArgs, Router


def reference_router(d, weights):
    # Only the reviewed CPU class from the pinned snapshot. No vLLM, custom ops or Triton.
    path = Path("source/vllm-loopres/vllm_loopres/loopres_router.py")
    import hashlib

    raw = path.read_bytes()
    blob = next(
        f["blobId"]
        for f in json.loads(Path("source.json").read_text())["siblings"]
        if f["rfilename"].endswith("/loopres_router.py")
    )
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != blob:
        raise ValueError("Reference router digest does not match pinned snapshot")
    source = raw.decode()
    ns = {"torch": torch, "nn": nn, "F": F, "Any": Any}
    exec(source[source.index("class ServingLoopResRouter") :], ns)  # noqa: S102 - reviewed and digest-checked upstream class
    router = ns["ServingLoopResRouter"](
        hidden_size=d["hidden_size"],
        num_superblocks=(d["loop_end"] - d["loop_start"]) // 4,
        query_rank=d["loopres_query_rank"],
    )
    router.load_adapter_weights(weights)
    return router


def tiny():
    d = config()
    d.update(
        num_hidden_layers=16,
        loop_start=4,
        loop_end=12,
        loopres_query_rank=16,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        vocab_size=256,
        layer_types=d["layer_types"][:16],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        dtype="float32",
        model_type="qwen3_5_text",
    )
    d["rope_parameters"]["mrope_section"] = [1, 1, 2]
    return d


def fake_weights(d):
    h, r, n = (
        d["hidden_size"],
        d["loopres_query_rank"],
        (d["loop_end"] - d["loop_start"]) // 4,
    )
    shapes = {
        "norm_key.weight": (h,),
        "norm_query.weight": (h,),
        "k_loop": (1 + 3 * n, h),
        "w_pseudo": (2, n + 1, h),
        "rel_bias": (n + 1, 8, 1 + 3 * n),
    }
    for i in range(n + 1):
        shapes[f"A_q.{i}"] = (r, h)
        shapes[f"B_q.{i}"] = (h, r)
    return {"loopres." + k: torch.randn(*s) * 0.15 for k, s in shapes.items()}


def reference(m, router, ids):
    x = m.model.embed_tokens(ids)
    length = x.shape[1]
    pos = torch.arange(length).view(1, -1)
    rope = m.model.rotary_emb(x, pos.unsqueeze(0).expand(3, -1, -1))
    causal = torch.full((1, 1, length, length), float("-inf")).triu(1)

    def run(x, start, end):
        for i in range(start, end):
            x = m.model.layers[i](
                x,
                position_embeddings=rope,
                position_ids=pos,
                attention_mask=causal if i % 4 == 3 else None,
            )
        return x

    x = run(x, 0, 4)
    bank = {"pre": x[0]}
    for p in (1, 2):
        for s in range(2):
            if p == 2:
                x = router.route(
                    bank, {k: router.compute_key_norm(v) for k, v in bank.items()}, 2, s
                )[None]
            x = run(x, 4 + 4 * s, 8 + 4 * s)
            bank[(p, s)] = x[0]
    x = router.route(
        bank, {k: router.compute_key_norm(v) for k, v in bank.items()}, 2, 2
    )[None]
    return m.lm_head(m.model.norm(run(x, 12, 16)))


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
@torch.inference_mode()
def test_parity(device):
    mx.set_default_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(123)
    d = tiny()
    ref = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**d)).eval()
    weights = fake_weights(d)
    router = reference_router(d, weights)
    ids = torch.randint(0, 256, (1, 37))
    expected = reference(ref, router, ids).numpy()
    model = Model(ModelArgs.from_dict(d))
    model.load_weights(
        [
            (k, transform(k, mx.array(v.numpy())))
            for k, v in {**ref.state_dict(), **weights}.items()
        ]
    )
    model.eval()
    x = mx.array(ids.numpy())
    full = np.array(model(x))
    cache = model.make_cache()
    assert len(cache) == len(set(map(id, cache))) == 24
    chunk = np.array(
        mx.concatenate(
            [model(x[:, i:j], cache=cache) for i, j in [(0, 19), (19, 36), (36, 37)]],
            axis=1,
        )
    )
    print(
        "logit max error, split max error",
        device,
        np.max(abs(full - expected)),
        np.max(abs(full - chunk)),
    )
    print(
        "relative logit L2", np.linalg.norm(full - expected) / np.linalg.norm(expected)
    )
    assert (full.argmax(-1) == expected.argmax(-1)).mean() > 0.95
    tol = 2e-5 if device == mx.cpu else 0.005
    np.testing.assert_allclose(full, expected, atol=tol, rtol=1e-4)
    np.testing.assert_allclose(full, chunk, atol=tol, rtol=1e-4)
    assert all(c.offset == 37 for c in cache[3::4])
    with pytest.raises(ValueError):
        model(x, cache=cache[:16])


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
@torch.inference_mode()
def test_real_router(device):
    from safetensors.torch import load_file

    mx.set_default_device(device)
    torch.manual_seed(19)
    d = config()
    router = reference_router(
        d, load_file("source/loopres_adapter/adapter.safetensors")
    )
    mlx = Router(ModelArgs.from_dict(d))
    mlx.load_weights([(k[8:], v) for k, v in adapter().items()])
    keys = ["pre"] + [(p, s) for p in (1, 2) for s in range(8)]
    bank = {k: torch.randn(7, 5120) * float(j + 1) for j, k in enumerate(keys)}
    norms = {k: router.compute_key_norm(v) for k, v in bank.items()}
    errors = []
    relative = []
    for site in range(9):
        actual = mlx.route(
            [mx.array(bank[k].numpy())[None] for k in keys[: 9 + site]], site
        )
        expected = router.route(bank, norms, 2, site).numpy()
        relative.append(
            float(
                np.linalg.norm(expected - np.array(actual[0]))
                / np.linalg.norm(expected)
            )
        )
        errors.append(float(np.max(abs(expected - np.array(actual[0])))))
    print("real adapter max abs by site", errors)
    print("relative L2", relative)
    assert max(relative) < (2e-6 if device == mx.cpu else 5e-4)


def test_pack(tmp_path):
    mx.set_default_device(mx.gpu)
    src = tmp_path / "source"
    src.mkdir()
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "LICENSE",
    ):
        shutil.copy("source/" + name, src / name)
    d = tiny()
    (src / "config.json").write_text(json.dumps({"text_config": d}))
    (src / "loopres_adapter").mkdir()
    loop = json.loads(Path("source/loopres_adapter/adapter_config.json").read_text())
    loop.update({k: d[k] for k in ("loop_start", "loop_end", "loopres_query_rank")})
    (src / "loopres_adapter/adapter_config.json").write_text(json.dumps(loop))
    save_file(fake_weights(d), str(src / "loopres_adapter/adapter.safetensors"))
    ref = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**d)).eval()
    sd = {
        k.replace("model.", "model.language_model."): v.bfloat16().contiguous()
        for k, v in ref.state_dict().items()
    }
    name = "test.safetensors"
    save_file(sd, str(src / name))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(sd, name)})
    )
    for tier in ("3bit", "4bit", "5bit", "6bit", "8bit"):
        out = tmp_path / tier
        convert(tier, src, out)
        model, t = load(str(out), trust_remote_code=True)
        assert t.has_tool_calling and {248044, 248046} <= set(t.eos_token_ids)
        c = model.make_cache()
        y = model(mx.array([[1, 2, 3, 4, 5]]), cache=c)
        assert (
            y.dtype == mx.bfloat16
            and c[0][1].dtype == mx.float32
            and mx.all(mx.isfinite(y)).item()
        )
        assert c[3].offset == 5 and c[3].keys.dtype == mx.bfloat16
        assert model.layers[0].mlp.gate_proj.bits == int(tier[0])
        assert model.layers[3].self_attn.q_proj.bits == max(4, int(tier[0]))
