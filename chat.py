"""One-shot local text generation, with Sabi's template and both EOS tokens."""

import argparse
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from build import TIERS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--tier", choices=TIERS, default="5bit")
    p.add_argument("--effort", choices=("off", "low", "medium", "xhigh"), default="low")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--greedy", action="store_true")
    a = p.parse_args()
    path = Path(__file__).resolve().parent
    directory = path / "out" / a.tier
    if (directory / "noema.py").read_bytes() != (path / "noema.py").read_bytes():
        raise ValueError("Unexpected loader. Check the model directory.")
    mx.set_cache_limit(384 * 2**20)
    model, t = load(str(directory), trust_remote_code=True, lazy=True)
    ids = t.apply_chat_template(
        [{"role": "user", "content": a.prompt}],
        tokenize=True,
        enable_thinking=a.effort != "off",
        reasoning_effort=a.effort,
        add_generation_prompt=True,
    )
    sampler = make_sampler(temp=0 if a.greedy else 1.0, top_p=0.95, top_k=20)
    for r in stream_generate(
        model, t, ids, sampler=sampler, max_tokens=a.max_tokens, prefill_step_size=256
    ):
        print(r.text, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
