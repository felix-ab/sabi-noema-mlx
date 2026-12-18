"""Evaluate the actual MLX quantized kernels against a layer-streamed MLX BF16 baseline."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load

from smoke import render
from traces import teacher_tokens

ROOT = Path("results")
STEP = 512


def evaluation_set(t):
    ids, p = teacher_tokens(t, 18, 34, 83)
    yield "tool", ids, [p[i] for i in np.linspace(0, len(p) - 1, 384, dtype=int)]
    tasks = [
        (
            "Implement a stable two-way merge for sorted lists. Return Python only.",
            "def merge(a, b):\n    i = j = 0\n    result = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            result.append(a[i])\n            i += 1\n        else:\n            result.append(b[j])\n            j += 1\n    return result + a[i:] + b[j:]",
        ),
        (
            "Give a git command to find all commits that changed a line containing parse_header in src/io.py.",
            "git log -G parse_header -- src/io.py",
        ),
        (
            "Return a minimal JSON object with a boolean ok set to true and a list of retry delays 1, 2, 4 under delays.",
            '{"ok":true,"delays":[1,2,4]}',
        ),
        (
            "Solve for the smaller root of x^2 - 14x + 45 = 0 and show the factorization.",
            "The polynomial factors as (x - 5)(x - 9), so the smaller root is 5.",
        ),
    ]
    ids, p = [], []
    for q, a in tasks:
        ids += render(t, [{"role": "user", "content": q}])
        resp = t.encode(a, add_special_tokens=False) + [248046]
        p.extend(range(len(ids) - 1, len(ids) + len(resp) - 1))
        ids += resp
    yield "short", ids, p


def score(key, ids, pos, logits, reference=False):
    path = ROOT / f"gold-{key}.npz"
    x = logits.astype(mx.float32)
    logp = x - mx.logsumexp(x, axis=-1, keepdims=True)
    mx.eval(logp)
    if reference:
        np.savez(path, logp=np.asarray(logp), ids=ids, pos=pos)
        g = logp
    else:
        with np.load(path) as f:
            assert np.array_equal(ids, f["ids"]) and np.array_equal(pos, f["pos"])
            g = mx.array(f["logp"])
    labels = mx.array(ids)[mx.array(pos) + 1]
    kl = (mx.exp(g) * (g - logp)).sum(-1)
    hit = g.argmax(-1) == logp.argmax(-1)
    nll = -logp[mx.arange(len(pos)), labels]
    return {
        "length": len(ids),
        "n": len(pos),
        "kl": kl.mean().item(),
        "tail_kl": kl[3 * len(pos) // 4 :].mean().item(),
        "top1": hit.astype(mx.float32).mean().item(),
        "nll": nll.mean().item(),
    }


def main(tier):
    mx.set_cache_limit(384 * 2**20)
    model, t = load("out/" + tier, trust_remote_code=True, lazy=True)
    report = {}
    for key, ids, pos in evaluation_set(t):
        print(tier, key, len(ids), flush=True)
        c = model.make_cache()
        xs = []
        for i in range(0, len(ids), STEP):
            out = model.hidden(mx.array([ids[i : i + STEP]]), cache=c)
            mx.eval(out, [v.state for v in c])
            chosen = [j - i for j in pos if i <= j < i + STEP]
            if chosen:
                xs.append(out[0, mx.array(chosen)])
                mx.eval(xs[-1])
        assert all(v.offset == len(ids) for v in c[3::4])
        del c, out
        report[key] = score(key, ids, pos, model.lm_head(mx.concatenate(xs)))
        print(key, report[key], flush=True)
    (ROOT / f"compare-{tier}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main(sys.argv[1])
