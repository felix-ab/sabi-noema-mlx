"""Shared native MLX Qwen3.5 vision encoder, multimodal positions and single-request CLI."""

import argparse
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm import load
from PIL import Image

ROOT = Path("out/vision")


def pack():
    from reference import Source

    src = Source()
    ROOT.mkdir(exist_ok=True, parents=True)
    data = {
        k.removeprefix("model.visual."): src.tensor(k)
        for k in src.index
        if k.startswith("model.visual.")
    }
    assert len(data) == 333
    mx.save_safetensors(
        str(ROOT / "visual.safetensors"), data, metadata={"format": "mlx"}
    )
    for f in (
        "config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "LICENSE",
    ):
        shutil.copyfile(Path("source") / f, ROOT / f)
    print("Vision weights", sum(w.nbytes for w in data.values()), flush=True)


def rotate(x, angle):
    a, b = mx.split(x, 2, axis=-1)
    c, s = mx.cos(angle), mx.sin(angle)
    return mx.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(x.dtype)


def encode_grid(w, patches, grid):
    # Adjacent groups of four 16x16 patches are merged. Temporal slices attend independently.
    t, h, width = map(int, grid)
    coords = (
        np.indices((h, width))
        .reshape(2, h // 2, 2, width // 2, 2)
        .transpose(0, 1, 3, 2, 4)
        .reshape(2, -1)
        .T
    )
    loc = coords * 47 / np.array([max(h - 1, 1), max(width - 1, 1)])
    lo = np.floor(loc).astype(np.int32)
    hi = np.minimum(lo + 1, 47)
    frac = loc - lo
    pos = 0
    for i in (0, 1):
        for j in (0, 1):
            idx = (lo, hi)[i][:, 0] * 48 + (lo, hi)[j][:, 1]
            weight = (1 - frac, frac)[i][:, 0] * (1 - frac, frac)[j][:, 1]
            pos = (
                pos
                + w["pos_embed.weight"][mx.array(idx)].astype(mx.float32)
                * mx.array(weight.astype(np.float32))[:, None]
            )
    freq = mx.array(coords.astype(np.float32))[..., None] * mx.power(
        10000.0, -mx.arange(18) / 18
    )
    angle = freq.reshape(1, 1, h * width, 36)

    def linear(x, name):
        mat = w[name + ".weight"].reshape(-1, x.shape[-1]).astype(mx.float32)
        return mx.addmm(w[name + ".bias"].astype(mx.float32), x, mat.T)

    def norm(x, name):
        return mx.fast.layer_norm(
            x,
            w[name + ".weight"].astype(mx.float32),
            w[name + ".bias"].astype(mx.float32),
            1e-6,
        )

    x = linear(patches.reshape(t, h * width, -1), "patch_embed.proj") + pos
    for i in range(27):
        base = f"blocks.{i}."
        qkv = linear(norm(x, base + "norm1"), base + "attn.qkv").reshape(
            t, h * width, 3, 16, 72
        )
        q, k, v = [qkv[:, :, j].transpose(0, 2, 1, 3) for j in range(3)]
        attn = mx.fast.scaled_dot_product_attention(
            rotate(q, angle), rotate(k, angle), v, scale=72**-0.5
        )
        x = x + linear(
            attn.transpose(0, 2, 1, 3).reshape(t, h * width, 1152), base + "attn.proj"
        )
        y = linear(norm(x, base + "norm2"), base + "mlp.linear_fc1")
        x = x + linear(nn.gelu_approx(y), base + "mlp.linear_fc2")
        mx.eval(x)
    x = norm(x, "merger.norm").reshape(-1, 4608)
    return linear(nn.gelu(linear(x, "merger.linear_fc1")), "merger.linear_fc2")


class SpatialRoPE(nn.Module):
    def __init__(self, positions, delta, args):
        super().__init__()
        width = int(args.head_dim * args.partial_rotary_factor)
        self.width = width
        sections = args.rope_parameters["mrope_section"]
        axes = [i % 3 if i < sections[i % 3] * 3 else 0 for i in range(width // 2)]
        self.positions = mx.array(positions[axes].T)
        self.freq = mx.power(
            float(args.rope_theta), -mx.arange(width // 2) / (width // 2)
        )
        self.delta = delta

    def __call__(self, x, offset=0):
        n = x.shape[2]
        if offset >= self.positions.shape[0]:
            return mx.fast.rope(
                x,
                self.width,
                traditional=False,
                base=None,
                scale=1.0,
                offset=offset + self.delta,
                freqs=1 / self.freq,
            )
        angle = self.positions[offset : offset + n] * self.freq
        return mx.concatenate(
            [rotate(x[..., : self.width], angle), x[..., self.width :]], axis=-1
        )


def prepare(prompt, images=None, frames=None, fps=2):
    from types import SimpleNamespace

    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    p = AutoProcessor.from_pretrained(ROOT, local_files_only=True)
    cfg = AutoConfig.from_pretrained(ROOT, local_files_only=True)
    if frames:
        # Already sampled frames. Supply their time base for Qwen's timestamp tokens.
        inputs = {
            "videos": [np.stack([np.asarray(f.convert("RGB")) for f in frames])],
            "do_sample_frames": False,
            "video_metadata": [
                {
                    "fps": fps,
                    "total_num_frames": len(frames),
                    "frames_indices": list(range(len(frames))),
                }
            ],
        }
        items = [{"type": "video"}]
    else:
        inputs = {"images": images}
        items = [{"type": "image"} for _ in images]
    items.append({"type": "text", "text": prompt})
    text = p.apply_chat_template(
        [{"role": "user", "content": items}],
        enable_thinking=False,
        tokenize=False,
        add_generation_prompt=True,
    )
    inp = p(text=[text], return_tensors="pt", **inputs)
    helper = SimpleNamespace(config=cfg)
    helper.get_vision_position_ids = Qwen3_5Model.get_vision_position_ids.__get__(
        helper
    )
    positions, delta = Qwen3_5Model.get_rope_index(
        helper,
        inp.input_ids,
        inp.mm_token_type_ids,
        inp.get("image_grid_thw"),
        inp.get("video_grid_thw"),
    )
    grids = inp["video_grid_thw" if frames else "image_grid_thw"].tolist()
    pixels = inp["pixel_values_videos" if frames else "pixel_values"].float().numpy()
    weights = mx.load(str(ROOT / "visual.safetensors"))
    features = []
    start = 0
    for grid in grids:
        size = int(np.prod(grid))
        y = encode_grid(weights, mx.array(pixels[start : start + size]), grid)
        mx.eval(y)
        features.append(y)
        start += size
    indices = np.where(inp.mm_token_type_ids[0].numpy() != 0)[0]
    assert start == len(pixels) and len(indices) == sum(len(f) for f in features)
    return (
        inp.input_ids.tolist()[0],
        positions[:, 0].numpy(),
        int(delta.item()),
        indices,
        mx.concatenate(features),
    )


def answer(tier, prompt, images=None, frames=None, fps=2, limit=256):
    mx.set_cache_limit(384 * 2**20)
    ids, pos, delta, indices, features = prepare(prompt, images, frames, fps)
    model, t = load("out/" + tier, trust_remote_code=True, lazy=True)
    rope = SpatialRoPE(pos, delta, model.args)
    for layer in model.model.layers:
        if not layer.is_linear:
            layer.self_attn.rope = rope
    c = model.make_cache()
    tokens = mx.array([ids])
    x = model.model.embed_tokens(tokens)
    x[0, mx.array(indices)] = features.astype(x.dtype)
    for i in range(0, len(ids), 256):
        logits = model(
            tokens[:, i : i + 256], cache=c, input_embeddings=x[:, i : i + 256]
        )
        mx.eval(logits)
    result = []
    for _ in range(limit):
        k = logits[0, -1].argmax().item()
        if k in t.eos_token_ids:
            break
        result.append(k)
        logits = model(mx.array([[k]]), cache=c)
    return t.decode(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--tier", default="5bit")
    parser.add_argument("--prompt", default="Describe what you see.")
    parser.add_argument(
        "--frames",
        action="store_true",
        help="Treat input as a sampled video frame sequence",
    )
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("paths", nargs="*")
    a = parser.parse_args()
    if a.pack:
        pack()
    if a.paths:
        images = [Image.open(f).convert("RGB") for f in a.paths]
        print(
            answer(
                a.tier,
                a.prompt,
                **(
                    {"frames": images, "fps": a.fps} if a.frames else {"images": images}
                ),
            )
        )
