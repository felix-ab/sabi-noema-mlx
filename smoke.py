"""Greedy generation and tool round trips. No generated code is executed."""

import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": n,
            "description": d,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"}},
                "required": [p],
            },
        },
    }
    for n, d, p in [
        ("read_file", "Read one repository file at path.", "path"),
        ("run_test", "Run one exact test target.", "target"),
    ]
]


def render(t, history, tools=None, thinking=False):
    return t.apply_chat_template(
        history,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=thinking,
        reasoning_effort="low",
    )


def infer(m, t, ids, limit=96, cache=None, step=128):
    if cache is None:
        cache = m.make_cache()
    start = time.monotonic()
    for i in range(0, len(ids), step):
        logits = m(mx.array([ids[i : i + step]]), cache=cache)
        mx.eval(logits)
    nxt = int(mx.argmax(logits[0, -1]).item())
    pre = time.monotonic()
    output = []
    while len(output) < limit and nxt not in t.eos_token_ids:
        output.append(nxt)
        logits = m(mx.array([[nxt]]), cache=cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
    dt = time.monotonic() - pre
    return {
        "output": t.decode(output),
        "input_tokens": len(ids),
        "tokens": len(output),
        "prefill_s": round(pre - start, 3),
        "decode_tps": round(len(output) / max(dt, 0.0001), 3),
        "stop": nxt if nxt in t.eos_token_ids else None,
        "peak_gib": round(mx.get_peak_memory() / 2**30, 3),
    }


def parse(t, text, tools=TOOLS):
    spans = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    assert len(spans) == 1 and text.strip().endswith("</tool_call>"), text
    return t.tool_parser(spans[0].strip(), tools)


def smoke(tier):
    mx.set_cache_limit(512 * 2**20)
    m, t = load("out/" + tier, trust_remote_code=True)
    assert m.loopres.k_loop.dtype == mx.float32 and len(m.make_cache()) == 96
    assert t.has_tool_calling and {248044, 248046} <= set(t.eos_token_ids)
    results = {}

    def ask(key, msg, tools=None, cache=None):
        ids = render(t, msg, tools)
        r = infer(m, t, ids, cache=cache)
        print(key, r, flush=True)
        results[key] = r
        assert r["stop"] is not None
        return r["output"].strip()

    def single(key, q):
        return ask(key, [{"role": "user", "content": q}])

    a = single(
        "math",
        "There are 7 boxes of 12 bolts. You use 19 bolts. How many remain? Reply with the integer only.",
    )
    results["math_correct"] = a == "65"
    a = single(
        "code",
        "Merge overlapping closed intervals on the continuous real line. Merge only when next_start <= current_end. Input [[6,9],[1,4],[2,5],[12,13],[8,10]]. Return only the sorted JSON array.",
    )

    def merged(text):
        return re.sub(r"\s+", "", text).endswith(
            ("[[1,5],[6,10],[12,13]]", "[[1,5],[6,10],[12,13]]```")
        )

    # Keep the no-thinking result even when it fails. Also test low-effort reasoning.
    r = infer(
        m,
        t,
        render(
            t,
            [
                {
                    "role": "user",
                    "content": "Merge the overlapping closed intervals [[6,9],[1,4],[2,5],[12,13],[8,10]]. Return only the sorted JSON array.",
                }
            ],
            thinking=True,
        ),
        limit=1024,
    )
    r["output"] = (
        r["output"].split("</think>")[-1].strip() if "</think>" in r["output"] else ""
    )
    print("reasoning", r, flush=True)
    results["reasoning"] = r
    results["reasoning_correct"] = r["stop"] is not None and merged(r["output"])
    results["direct_merge_correct"] = merged(a)
    a = single(
        "translate",
        'Translate "Good morning" to Spanish and Simplified Chinese. Put each on a separate line, no labels.',
    )
    results["translation_correct"] = "buenos días" in a.lower() and (
        "早上好" in a or "早安" in a or "早晨好" in a
    )
    history = [
        {
            "role": "user",
            "content": "Read src/policy.py with read_file. If the path has moved, read the new path. Then run the exact test target specified in the file using run_test. Use one tool call at a time. Report the final result in a word.",
        }
    ]
    cache = m.make_cache()
    seen = []
    for j, (expected, answer) in enumerate(
        [
            (
                {"name": "read_file", "arguments": {"path": "src/policy.py"}},
                "File moved to lib/limits.py",
            ),
            (
                {"name": "read_file", "arguments": {"path": "lib/limits.py"}},
                "# test target: tests/check.py::test_limit",
            ),
            (
                {
                    "name": "run_test",
                    "arguments": {"target": "tests/check.py::test_limit"},
                },
                "1 passed in 0.5 seconds",
            ),
        ]
    ):
        full = render(t, history, TOOLS)
        if full[: len(seen)] != seen:
            cache = m.make_cache()
            seen = []
        delta = full[len(seen) :]
        r = infer(m, t, delta, cache=cache)
        print("tool", j, r, flush=True)
        results[f"tool{j}"] = r
        assert r["stop"] is not None
        call = parse(t, r["output"])
        assert call == expected, call
        seen = full + t.encode(r["output"], add_special_tokens=False)
        history.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": call}],
                },
                {"role": "tool", "content": answer},
            ]
        )
    full = render(t, history, TOOLS)
    assert full[: len(seen)] == seen
    r = infer(m, t, full[len(seen) :], cache=cache)
    print("final", r)
    assert "pass" in r["output"].lower() and r["stop"] is not None
    results["final"] = r
    assert all(c[1].dtype == mx.float32 for i, c in enumerate(cache) if i % 4 != 3)
    assert len({id(c) for c in cache}) == 96 and all(
        c.offset == cache[3].offset for c in cache[3::4]
    )
    results["machine"] = mx.device_info().get("device_name")
    results["context_tokens"] = cache[3].offset
    Path("results/" + tier + ".json").write_text(json.dumps(results, indent=2))
    print("DONE", tier)


if __name__ == "__main__":
    smoke(sys.argv[1])
