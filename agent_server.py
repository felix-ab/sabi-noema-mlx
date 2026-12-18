"""Local MLX-LM server with a single reusable prefix for sequential tool calls.

MLX-LM 0.32.2 usually checkpoints the system message but does not segment
prompts ending in tool results. Recurrent states cannot be trimmed to match
an edited XML tool call. Save the prompt just before generation instead.
"""

import logging
import time
from importlib.metadata import version

import mlx.core as mx
from mlx_lm import server

logger = logging.getLogger(__name__)


class SingleConversationCache(server.LRUPromptCache):
    def fetch_nearest_cache(self, model, tokens):
        cache, rest = super().fetch_nearest_cache(model, tokens)
        # The launcher serializes requests. Release the previous checkpoint
        # once MLX-LM has handed its copy to the new request.
        self.trim_to(n_sequences=0)
        return cache, rest


class AgentGenerator(server.ResponseGenerator):
    def generate(self, *args, **kwargs):
        started = time.perf_counter()
        ctx, response = super().generate(*args, **kwargs)
        logger.info(
            "Prompt reuse: %d of %d tokens", ctx.prompt_cache_count, len(ctx.prompt)
        )

        def measured():
            first = last = None
            count = 0
            try:
                for token in response:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    count += 1
                    yield token
            finally:
                if first is not None:
                    logger.info(
                        "Token timing: count=%d first=%.5f span=%.5f",
                        count,
                        first - started,
                        last - first,
                    )
                logger.info(
                    "MLX peak %.3f GiB, allocator cache %.3f GiB",
                    mx.get_peak_memory() / 2**30,
                    mx.get_cache_memory() / 2**30,
                )

        return ctx, measured()

    def _tokenize(self, tokenizer, request, args):
        result = super()._tokenize(tokenizer, request, args)
        prompt, _, _, state, vision = result
        if (
            vision is None
            and request.messages
            and len(prompt) > 32
            and request.messages[-1]["role"] in ("tool", "user")
            and self._is_batchable(args)
        ):
            # The template may reserialize the assistant header or tool XML.
            # Leave the last few tokens to be replayed. Never change any IDs.
            return (
                prompt,
                [prompt[:-12], prompt[-12:]],
                ["user", "assistant"],
                state,
                vision,
            )
        return result


if __name__ == "__main__":
    if version("mlx-lm") != "0.32.2":
        raise RuntimeError("Use the pinned environment or set AGENT_CACHE=0")
    mx.set_cache_limit(384 * 2**20)
    server.LRUPromptCache = SingleConversationCache
    server.ResponseGenerator = AgentGenerator
    server.main()
