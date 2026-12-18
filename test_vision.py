import mlx.core as mx
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionModel,
)

from build import config
from noema import ModelArgs
from vision import ROOT, SpatialRoPE, encode_grid, prepare


@torch.inference_mode()
def test_encoder():
    torch.set_num_threads(6)
    cfg = AutoConfig.from_pretrained(ROOT, local_files_only=True)
    ref = Qwen3_5VisionModel(cfg.vision_config).eval()
    ref.load_state_dict(load_file(str(ROOT / "visual.safetensors")))
    torch.manual_seed(31)
    patches = torch.randn(320, 1536)
    grid = [1, 16, 20]
    expected = ref(patches, torch.tensor([grid])).pooler_output.numpy()
    actual = np.array(
        encode_grid(
            mx.load(str(ROOT / "visual.safetensors")), mx.array(patches.numpy()), grid
        )
    )
    cos = np.sum(expected * actual, axis=1) / (
        np.linalg.norm(expected, axis=1) * np.linalg.norm(actual, axis=1)
    )
    print("vision cosine min & mean", cos.min(), cos.mean())
    assert cos.min() > 0.999


@torch.inference_mode()
def test_positions():
    torch.manual_seed(32)
    ref = Qwen3_5TextRotaryEmbedding(
        AutoConfig.from_pretrained(ROOT, local_files_only=True).text_config
    )
    im = Image.new("RGB", (320, 256), "red")
    for kw in ({"images": [im, im]}, {"frames": [im] * 4}):
        ids, pos, delta, _indices, features = prepare("What color?", **kw)
        assert features.shape == (160, 5120) and mx.all(mx.isfinite(features)).item()
        rope = SpatialRoPE(pos, delta, ModelArgs.from_dict(config()))
        length = len(ids)
        x = torch.randn(1, 3, length + 3, 256)
        pos = np.concatenate(
            [pos, np.tile(np.arange(length + delta, length + delta + 3), (3, 1))],
            axis=1,
        )
        c, s = ref(x, torch.tensor(pos[:, None]))
        a, b = x[..., :64].chunk(2, -1)
        expected = x[..., :64] * c[:, None] + torch.cat([-b, a], -1) * s[:, None]
        q = mx.array(x.numpy())
        y = mx.concatenate(
            [rope(q[:, :, :length]), rope(q[:, :, length:], offset=length)], axis=2
        )
        print("mrope max abs", np.max(abs(np.array(y[..., :64]) - expected.numpy())))
        np.testing.assert_allclose(np.array(y[..., :64]), expected.numpy(), atol=1e-4)
        np.testing.assert_array_equal(np.array(y[..., 64:]), x[..., 64:].numpy())
