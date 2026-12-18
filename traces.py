"""Synthetic coding trajectories. No personal sessions, network or real tool execution."""

from smoke import TOOLS


def history(count=5, lines=6, seed=7):
    h = [
        {
            "role": "user",
            "content": f"Investigate build B{seed}. For each module read its manifest, then run the specified test. If a path moved follow the redirect. Remember the initial release marker. When all modules pass, report that marker and the count.",
        }
    ]
    for j in range(count):
        slug = f"pkg{seed}_{j}"
        path = f"src/{slug}/manifest.py"
        target = f"tests/test_{slug}.py::test_range_{j + 11}"

        def tool(name, arg, value, response):
            h.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": name, "arguments": {arg: value}},
                            }
                        ],
                    },
                    {"role": "tool", "content": response},
                ]
            )

        if j % 3 == 1:
            tool("read_file", "path", path, f"ENOENT. Moved to lib/{slug}/settings.py")
            path = f"lib/{slug}/settings.py"
        body = "".join(
            f"def limit_{k}(v): return min(max(v, {j + k}), {k * 7 + seed + 100})\n"
            for k in range(lines)
        )
        marker = f"# RELEASE MARKER: KITE-{913 + seed}\n" if not j else ""
        tool("read_file", "path", path, marker + body + f"# Required test: {target}")
        tool("run_test", "target", target, f"PASS {slug} (1 test, 0 failures)")
    return h


def teacher_tokens(tok, length=6, lines=5, seed=29):
    h = history(length, lines, seed)
    h.append(
        {"role": "assistant", "content": f"KITE-{913 + seed}, {length} modules passed."}
    )
    ids = tok.apply_chat_template(
        h,
        tools=TOOLS,
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    start = tok.encode(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
    )
    end = tok.encode("<|im_end|>", add_special_tokens=False)[0]
    positions = []
    for i in range(len(ids) - len(start)):
        if ids[i : i + len(start)] == start:
            j = i + len(start)
            positions.extend(range(j - 1, ids.index(end, j)))
    assert len(positions) > 20
    return ids, positions
