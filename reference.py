"""One physical layer in memory at a time. Stage the hidden states, not all the weights."""

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import DecoderLayer
from mlx_lm.utils import load_tokenizer

from build import SRC, adapter, config, transform
from compare import ROOT, STEP, evaluation_set, score
from noema import ModelArgs, ResidualNorm, Router, schedule, set_norms
from traces import teacher_tokens


class Source:
    """Read only the requested tensors from the already verified safetensors files."""

    def __init__(self):
        self.index = json.loads((SRC / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.headers = {}
        self.expected = {
            f["rfilename"]: f["lfs"]["sha256"]
            for f in json.loads(Path("source.json").read_text())["siblings"]
            if "lfs" in f
        }

    def tensor(self, key):
        name = self.index[key]
        if not (SRC / name).exists():
            print("Waiting for", name, flush=True)
            for _ in range(360):
                if (SRC / name).exists():
                    break
                time.sleep(10)
        with (SRC / name).open("rb") as file:
            if name not in self.headers:
                assert (
                    hashlib.file_digest(file, "sha256").hexdigest()
                    == self.expected[name]
                ), name
                file.seek(0)
                length = int.from_bytes(file.read(8), "little")
                assert 0 < length < 100_000_000
                self.headers[name] = (length + 8, json.loads(file.read(length)))
            offset, header = self.headers[name]
            rec = header[key]
            start, end = rec["data_offsets"]
            assert rec["dtype"] in ("BF16", "F32")
            file.seek(offset + start)
            raw = np.fromfile(file, dtype=np.uint16, count=(end - start) // 2)
            dtype = mx.bfloat16 if rec["dtype"] == "BF16" else mx.float32
            return transform(
                key.replace("model.language_model.", "model."),
                mx.array(raw).view(dtype).reshape(rec["shape"]),
            )

    def layer(self, args, i):
        prefix = f"model.language_model.layers.{i}."
        layer = set_norms(DecoderLayer(args, i), args)
        layer.load_weights(
            [
                (k[len(prefix) :], self.tensor(k))
                for k in self.index
                if k.startswith(prefix)
            ]
        )
        layer.eval()
        return layer


def measure(costs, layer, i, x):
    m = layer.mlp
    gold = m(x).astype(mx.float32)
    denom = mx.maximum(mx.square(gold).mean(-1), 1e-12)
    mx.eval(gold, denom)
    for name in ("gate_proj", "up_proj", "down_proj"):
        path = f"model.layers.{i}.mlp.{name}"
        mod = getattr(m, name)
        w = mod.weight
        try:
            for b in (3, 4, 5):
                mod.weight = mx.dequantize(
                    *mx.quantize(w, bits=b, group_size=64), bits=b, group_size=64
                )
                delta = m(x).astype(mx.float32) - gold
                costs[path][b] += (mx.square(delta).mean(-1) / denom).mean().item()
        finally:
            mod.weight = w


def allocate(costs, index):
    # Fixed budget: average 3.5 data bits over the 192 same-size MLP matrices.
    assert len(costs) == 192
    frontier = {0: (0.0, {})}
    budget = 672
    for path, options in costs.items():
        nxt = {}
        for used, (loss, plan) in frontier.items():
            for b, err in options.items():
                v = used + b
                if v <= budget and (v not in nxt or loss + err < nxt[v][0]):
                    nxt[v] = (loss + err, {**plan, path: b})
        frontier = nxt
    plan = frontier[budget][1]
    print("MLP allocation", Counter(plan.values()))
    for k in index:
        if k.startswith("model.visual.") or not k.endswith(".weight"):
            continue
        p = k.replace("model.language_model.", "model.")[:-7]
        if p.endswith(("k_proj", "v_proj")):
            plan[p] = 6
        elif p.endswith(
            (
                "embed_tokens",
                "lm_head",
                "q_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "out_proj",
            )
        ):
            plan[p] = 4
    assert len(plan) == 402
    (ROOT / "Agent-plan.json").write_text(json.dumps(plan, indent=2))
    rng = random.Random(17)
    for family in ("gate_proj", "up_proj", "down_proj"):
        names = sorted(k for k in plan if k.endswith(".mlp." + family))
        bits = [plan[k] for k in names]
        rng.shuffle(bits)
        plan.update(zip(names, bits))
    (ROOT / "Control-plan.json").write_text(json.dumps(plan, indent=2))


def forward(layer, x, calib=None):
    state = ArraysCache(size=2) if layer.is_linear else KVCache()
    pieces = []
    selected = []
    for j in range(0, x.shape[1], STEP):
        h = x[:, j : j + STEP]
        mask = None if layer.is_linear else create_attention_mask(h, state)
        if calib is not None:
            y = (
                h + layer.linear_attn(layer.input_layernorm(h), mask, cache=state)
                if layer.is_linear
                else h + layer.self_attn(layer.input_layernorm(h), mask, cache=state)
            )
            z = layer.post_attention_layernorm(y)
            chosen = [s - j for s in calib if j <= s < j + STEP]
            if chosen:
                selected.append(z[0, mx.array(chosen)])
            out = y + layer.mlp(z)
        else:
            out = layer(h, mask=mask, cache=state)
        mx.eval(out, state.state, selected)
        pieces.append(out)
    result = mx.concatenate(pieces, axis=1)
    mx.eval(result)
    return result, mx.concatenate(selected) if selected else None


def route(router, bank, site):
    parts = []
    for j in range(0, bank[-1].shape[1], STEP):
        y = router.route([x[:, j : j + STEP] for x in bank], site)
        mx.eval(y)
        parts.append(y)
    out = mx.concatenate(parts, axis=1)
    mx.eval(out)
    return out


def main():
    mx.set_cache_limit(512 * 2**20)
    t = load_tokenizer(SRC)
    ids, p = teacher_tokens(t, 6, 5, 29)
    probes = [("calib", ids, p[::2]), *evaluation_set(t)]
    print([(k, len(ids), len(p)) for k, ids, p in probes], flush=True)
    src = Source()
    args = ModelArgs.from_dict(config())
    router = Router(args)
    router.load_weights([(k[8:], v) for k, v in adapter().items()])
    embedding = src.tensor("model.language_model.embed_tokens.weight")
    xs = [embedding[mx.array([seq])] for _, seq, _ in probes]
    mx.eval(xs)
    del embedding
    banks = [[] for _ in probes]
    costs = defaultdict(lambda: defaultdict(float))
    for visit, (i, site, save) in enumerate(schedule(args)):
        layer = src.layer(args, i)
        for a, (key, seq, pos) in enumerate(probes):
            if site is not None:
                xs[a] = route(router, banks[a], site)
                if site == args.blocks:
                    banks[a].clear()
            xs[a], sample = forward(layer, xs[a], pos if key == "calib" else None)
            if sample is not None:
                measure(costs, layer, i, sample)
            if save:
                banks[a].append(xs[a])
        del layer
        print("BF16", visit + 1, i, round(mx.get_peak_memory() / 2**30, 2), flush=True)
    (ROOT / "costs.json").write_text(json.dumps(costs, indent=2, allow_nan=False))
    allocate(costs, src.index)
    norm = ResidualNorm(args.hidden_size, eps=args.rms_norm_eps)
    norm.weight = src.tensor("model.language_model.norm.weight")
    head = src.tensor("lm_head.weight")
    report = {}
    for (key, ids, pos), x in zip(probes[1:], xs[1:]):
        report[key] = score(key, ids, pos, norm(x[0, mx.array(pos)]) @ head.T, True)
    print("reference", report, "peak GiB", mx.get_peak_memory() / 2**30)
    (ROOT / "compare-BF16.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
