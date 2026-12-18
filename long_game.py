"""Closed-loop coding simulation. Only a deterministic Python fixture answers the calls."""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from smoke import TOOLS, infer, parse, render


def play(tier, rounds=6, lines=90, kv=16):
    mx.set_cache_limit(384 * 2**20)
    model, t = load("out/" + tier, trust_remote_code=True)
    cache = model.make_cache()
    if kv != 16:
        cache = [
            QuantizedKVCache(64, kv) if isinstance(c, KVCache) else c for c in cache
        ]
    hist = [
        {
            "role": "system",
            "content": "Work as a coding agent. Use exactly one tool at a time. Follow the user instructions and wait for each tool result. Never invent a result.",
        }
    ]
    seen = []
    records = []

    def ask(want=None, final=False):
        nonlocal seen
        full = render(t, hist, TOOLS)
        if full[: len(seen)] != seen:
            raise ValueError("Message prefix changed during cached decoding")
        pending = full[len(seen) :]
        r = infer(model, t, pending, limit=120, cache=cache, step=256)
        r["total"] = cache[3].offset
        records.append(r)
        print(r, flush=True)
        seen = full + t.encode(r["output"], add_special_tokens=False)
        assert r["stop"] is not None
        if want:
            call = parse(t, r["output"])
            assert call == want, (call, want)
            hist.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": call}],
                }
            )
        else:
            assert "<tool_call>" not in r["output"]
            hist.append({"role": "assistant", "content": r["output"].strip()})
            if final:
                assert "CORAL-7139" in r["output"] and "pass" in r["output"].lower()
            else:
                assert "pass" in r["output"].lower()

    def tool(name, param, value, result):
        ask({"name": name, "arguments": {param: value}})
        hist.append({"role": "tool", "content": result})

    names = [
        "ledger",
        "users",
        "pricing",
        "receipts",
        "vat",
        "settlement",
        "aliases",
        "events",
        "audit",
        "sessions",
        "balances",
        "billing",
    ]
    try:
        for i, slug in enumerate(names[:rounds]):
            path = f"lib/{slug}.py"
            test = f"tests/test_{slug}.py::test_boundary_{58 - i * 3}"
            final = i == rounds - 1
            suffix = (
                "Report PASS or FAIL only."
                if not final
                else "Report PASS or FAIL and the release ID from the very first file you read. No other commentary."
            )
            hist.append(
                {
                    "role": "user",
                    "content": f"Read {path} with read_file, follow any file move, then use run_test with the exact CI_TARGET from the file. If the test runner returns a corrected target retry it. {suffix}",
                }
            )
            if i == 2:
                tool(
                    "read_file", "path", path, "ENOENT. Renamed to src/charge_policy.py"
                )
                path = "src/charge_policy.py"
            text = (
                "# release ID = CORAL-7139\n" if i == 0 else ""
            ) + "from decimal import Decimal\n"
            for j in range(lines):
                text += f'def {slug}_rate_{j}(units):\n    return max(Decimal("0"), units - {j + 3}) * Decimal("0.{j * 3 + 101}")\n'
            tool("read_file", "path", path, text + f"\n# CI_TARGET = {test}")
            if i == 3:
                tool(
                    "run_test",
                    "target",
                    test,
                    "No such test. Corrected target: tests/integration.py::test_retry_442",
                )
                test = "tests/integration.py::test_retry_442"
            tool("run_test", "target", test, "1 passed, 0 failed, 0 skipped")
            ask(final=final)
        passed = True
    except (
        AssertionError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as e:
        passed = False
        print(type(e).__name__, str(e)[:250])
    result = {
        "tier": tier,
        "device": mx.device_info().get("device_name"),
        "kv": kv,
        "rounds": rounds,
        "lines": lines,
        "passed": passed,
        "steps": records,
    }
    Path(f"results/game-{tier}-{kv}-{rounds}-{lines}.json").write_text(
        json.dumps(result, indent=2)
    )
    print(
        "GAME",
        tier,
        kv,
        passed,
        len(records),
        cache[3].offset,
        mx.get_peak_memory() / 2**30,
        flush=True,
    )
    return passed


if __name__ == "__main__":
    if not play(sys.argv[1], *map(int, sys.argv[2:])):
        sys.exit(1)
