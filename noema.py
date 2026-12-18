# SPDX-License-Identifier: Apache-2.0
"""Sabi-Noema 1.5 R=2 for MLX-LM. See Sabi's vllm-loopres for the reference."""

from dataclasses import dataclass

import mlx.core as mx
from mlx import nn
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs


@dataclass
class ModelArgs(TextModelArgs):
    loop_start: int = 16
    loop_end: int = 48
    loopres_num_heads: int = 8
    loopres_query_rank: int = 128

    @property
    def blocks(self):
        return (self.loop_end - self.loop_start) // 4


class ResidualNorm(nn.RMSNorm):
    def __call__(self, x):
        return super().__call__(x).astype(x.dtype)


def set_norms(layer, args):
    layer.input_layernorm = ResidualNorm(args.hidden_size, eps=args.rms_norm_eps)
    layer.post_attention_layernorm = ResidualNorm(
        args.hidden_size, eps=args.rms_norm_eps
    )
    if not layer.is_linear:
        layer.self_attn.q_norm = ResidualNorm(args.head_dim, eps=args.rms_norm_eps)
        layer.self_attn.k_norm = ResidualNorm(args.head_dim, eps=args.rms_norm_eps)
    return layer


class Router(nn.Module):
    def __init__(self, args):
        super().__init__()
        d, r, n = args.hidden_size, args.loopres_query_rank, args.blocks
        self.heads = args.loopres_num_heads
        self.width = d // self.heads
        self.blocks = n
        self.norm_query = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.norm_key = nn.RMSNorm(d, eps=args.rms_norm_eps)
        self.k_loop = mx.zeros((1 + 3 * n, d))
        self.w_pseudo = mx.zeros((2, n + 1, d))
        self.rel_bias = mx.zeros((n + 1, self.heads, 1 + 3 * n))
        self.A_q = [mx.zeros((r, d)) for _ in range(n + 1)]
        self.B_q = [mx.zeros((d, r)) for _ in range(n + 1)]

    def route(self, bank, site):
        # Physical keys are consecutive. Relative bias is indexed by pass lag.
        n = self.blocks
        assert len(bank) == 1 + n + site
        bias = self.rel_bias[site]
        bias = mx.concatenate(
            [bias[:, :1], bias[:, 1 + n : 1 + 2 * n], bias[:, 1 : 1 + site]], axis=1
        )
        x = bank[-1]
        q = self.norm_query(x.astype(mx.float32))
        q = self.w_pseudo[0, site] + nn.silu(q @ self.A_q[site].T) @ self.B_q[site].T
        q = q.reshape(-1, self.heads, self.width)
        values = (
            mx.stack(bank, axis=0)
            .reshape(len(bank), -1, x.shape[-1])
            .astype(mx.float32)
        )
        keys = self.norm_key(values) + self.k_loop[: len(bank), None, :]
        keys = keys.reshape(len(bank), -1, self.heads, self.width)
        scores = (q[None] * keys).sum(-1) * (self.width**-0.5)
        alpha = mx.softmax(scores + bias.T[:, None, :], axis=0, precise=True)
        return (
            (alpha[..., None] * values.reshape(keys.shape))
            .sum(0)
            .reshape(x.shape)
            .astype(x.dtype)
        )


def schedule(args):
    """Yield (physical layer, site to route beforehand, append output to bank)."""
    start, end = args.loop_start, args.loop_end
    if not (0 < start < end < args.num_hidden_layers and start % 4 == end % 4 == 0):
        raise ValueError(
            "Expected aligned four-layer superblocks and a nonempty prelude/coda"
        )
    for i in range(end):
        yield i, None, i + 1 >= start and (i + 1 - start) % 4 == 0
    for i in range(start, end):
        yield i, (i - start) // 4 if i % 4 == 0 else None, i % 4 == 3
    for i in range(end, args.num_hidden_layers):
        yield i, args.blocks if i == end else None, False


class Model(TextModel):
    def __init__(self, args):
        super().__init__(args)
        self.loopres = Router(args)
        self.model.norm = ResidualNorm(args.hidden_size, eps=args.rms_norm_eps)
        for layer in self.model.layers:
            set_norms(layer, args)
        self._visits = tuple(schedule(args))

    @property
    def layers(self):
        # The inherited make_cache constructs an independent object per visit.
        return [self.model.layers[i] for i, _, _ in self._visits]

    def hidden(self, inputs, cache=None, input_embeddings=None):
        x = (
            self.model.embed_tokens(inputs)
            if input_embeddings is None
            else input_embeddings
        )
        if cache is None:
            cache = [None] * len(self._visits)
        if len(cache) != len(self._visits):
            raise ValueError(
                "LoopRes requires one state per visit, including the second pass"
            )
        attn = create_attention_mask(x, cache[self.model.fa_idx])
        ssm = create_ssm_mask(x, cache[self.model.ssm_idx])
        bank = []
        for (idx, site, save), state in zip(self._visits, cache):
            if site is not None:
                x = self.loopres.route(bank, site)
                if site == self.args.blocks:
                    bank.clear()
            layer = self.model.layers[idx]
            x = layer(x, mask=ssm if layer.is_linear else attn, cache=state)
            if save:
                bank.append(x)
        return self.model.norm(x)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        x = self.hidden(inputs, cache, input_embeddings)
        return (
            self.lm_head(x)
            if not self.args.tie_word_embeddings
            else self.model.embed_tokens.as_linear(x)
        )

    @property
    def cast_predicate(self):
        return lambda path: (
            not (
                path.startswith("loopres.")
                or path.endswith(("A_log", "dt_bias", "norm.weight"))
            )
        )
