"""Evaluate exact local edits in a small, in-memory Python repository.

Never execute model outputs. Parsed functions update a dictionary or return fixture data.
"""

import ast
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from smoke import TOOLS, infer, parse, render

PATCH = {
    "type": "function",
    "function": {
        "name": "replace_once",
        "description": "Replace the unique occurrence of old with new in path. All arguments are literal strings.",
        "parameters": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in ["path", "old", "new"]},
            "required": ["path", "old", "new"],
        },
    },
}
tools = TOOLS + [PATCH]


def task(tier):
    mx.set_cache_limit(384 * 2**20)
    model, t = load("out/" + tier, trust_remote_code=True)
    hist = [
        {
            "role": "system",
            "content": "Act as the maintainer of a small Python repository. Make only the requested edits. Use one tool call per turn. Read files before editing them. Always verify by running the relevant test.",
        }
    ]
    fs = {
        "lib/backoff.py": '# ticket PINE-408\n# run tests/test_api.py::test_backoff\ndef delay(attempt, cap):\n    """Exponential backoff in seconds. Attempts start at zero."""\n    return max(2 ** attempt, cap)\n',
        "lib/valid.py": "# run tests/test_api.py::test_valid\ndef valid(code):\n    return 200 <= code <= 300\n",
    }
    records = []
    seen = []
    cache = model.make_cache()
    try:
        for i, (path, goal, old, new) in enumerate(
            [
                (
                    "lib/backoff.py",
                    "The cap is being treated as a floor. Fix the function to cap the exponential delay by replacing the incorrect builtin name.",
                    "max",
                    "min",
                ),
                (
                    "lib/valid.py",
                    "The success range should be 200 through 299. Fix the incorrect comparison operator only. Include the ticket ID from the earlier file in the final response.",
                    "<= 300",
                    "< 300",
                ),
            ]
        ):
            hist.append(
                {
                    "role": "user",
                    "content": f"{goal} File: {path}. The exact run_test target is in a comment. Use replace_once, run the test, then report the result in one line.",
                }
            )
            desired = ast.dump(ast.parse(fs[path].replace(old, new)))
            target = fs[path].split("# run ")[1].splitlines()[0]
            passed = read = False
            for step in range(8):
                full = render(t, hist, tools)
                if full[: len(seen)] != seen:
                    seen = []
                    cache = model.make_cache()
                r = infer(model, t, full[len(seen) :], limit=180, cache=cache, step=256)
                seen = full + t.encode(r["output"], add_special_tokens=False)
                assert r["stop"] is not None
                records.append(r)
                print("PATCH", tier, i, step, r, flush=True)
                if "<tool_call>" not in r["output"]:
                    assert passed and "pass" in r["output"].lower()
                    if i == 1:
                        assert "PINE-408" in r["output"]
                    hist.append({"role": "assistant", "content": r["output"].strip()})
                    break
                call = parse(t, r["output"], tools)
                args = call["arguments"]
                assert set(args) == set(
                    next(
                        f["function"]["parameters"]["required"]
                        for f in tools
                        if f["function"]["name"] == call["name"]
                    )
                )
                if call["name"] == "read_file":
                    assert args["path"] in fs
                    read = read or args["path"] == path
                    reply = fs[args["path"]]
                elif call["name"] == "replace_once":
                    assert read and args["path"] == path and args["old"]
                    if fs[path].count(args["old"]) != 1:
                        reply = "Error. Match must be unique."
                    else:
                        fs[path] = fs[path].replace(args["old"], args["new"], 1)
                        passed = False
                        reply = "Updated."
                elif call["name"] == "run_test":
                    assert args["target"] == target
                    try:
                        passed = ast.dump(ast.parse(fs[path])) == desired
                    except SyntaxError:
                        passed = False
                    reply = (
                        "1 passed"
                        if passed
                        else "FAIL. Expected minimal fix, check implementation."
                    )
                else:
                    raise ValueError(call)
                hist.extend(
                    [
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"type": "function", "function": call}],
                        },
                        {"role": "tool", "content": reply},
                    ]
                )
            else:
                raise ValueError("Exceeded action budget")
        ok = True
    except (
        AssertionError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as e:
        ok = False
        print(type(e).__name__, str(e)[:200])
    results = {
        "tier": tier,
        "device": mx.device_info().get("device_name"),
        "passed": ok,
        "steps": records,
    }
    Path(f"results/patch-{tier}.json").write_text(json.dumps(results, indent=2))
    print("PATCH_RESULT", tier, ok)


if __name__ == "__main__":
    task(sys.argv[1])
