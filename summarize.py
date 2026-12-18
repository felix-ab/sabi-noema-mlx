"""Rebuild the score tables from the saved evidence."""

import json
from pathlib import Path

from build import TIERS

ROOT = Path("results")


def read(name):
    path = ROOT / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())


def rate(rows):
    return sum(r["tokens"] for r in rows) / sum(
        r["tokens"] / r["decode_tps"] for r in rows
    )


def summary():
    gold = read("choices-BF16")
    rows = []
    for tier in ("3bit", "Agent", "4bit", "5bit", "6bit", "8bit", "Control"):
        a = read("audit-" + tier)
        c = read("compare-" + tier)
        if not a or not c:
            continue
        row = {
            "tier": tier,
            "GiB": a["bytes"] / 2**30,
            "bpw": 8 * a["bytes"] / a["parameters"],
            "short": c["short"]["kl"],
            "tool": c["tool"]["kl"],
            "short_match": round(c["short"]["top1"] * 136),
            "tool_match": round(c["tool"]["top1"] * 384),
        }
        rows.append(row)
        questions = read("choices-" + tier)
        if questions:
            pairs = list(zip(gold, questions, strict=True))
            row.update(
                correct=sum(r["correct"] for r in questions),
                lost=[
                    i + 1
                    for i, (x, y) in enumerate(pairs)
                    if x["correct"] and not y["correct"]
                ],
                gained=[
                    i + 1
                    for i, (x, y) in enumerate(pairs)
                    if not x["correct"] and y["correct"]
                ],
                same=sum(x["prediction"] == y["prediction"] for x, y in pairs),
            )
        s = read(tier)
        if s:
            row.update(
                math=s["math_correct"],
                language=s["translation_correct"],
                direct=s["direct_merge_correct"],
                reasoning=s["reasoning_correct"],
                tools="final" in s,
            )
        v = read("vision-" + tier)
        if v:
            row.update(vision=sum(r["passed"] for r in v))
        p = read("patch-" + tier)
        if p:
            row.update(
                patch=p["passed"],
                tps=rate(p["steps"]),
                peak=max(r["peak_gib"] for r in p["steps"]),
            )
        print(row)
    games = []
    for f in sorted(ROOT.glob("game-*.json")):
        r = read(f.stem)
        steps = r["steps"]
        g = {
            "tier": r["tier"],
            "kv": r["kv"],
            "tokens": steps[-1]["total"],
            "calls": sum("<tool_call>" in s["output"] for s in steps),
            "tps": rate(steps),
            "peak": max(s["peak_gib"] for s in steps),
            "passed": r["passed"],
        }
        games.append(g)
        print(g)
    if len(rows) == len(TIERS) + 1:
        (ROOT / "summary.json").write_text(
            json.dumps({"tiers": rows, "games": games}, indent=2)
        )


if __name__ == "__main__":
    summary()
