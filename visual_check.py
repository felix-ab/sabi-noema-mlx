"""Greedy end-to-end grounding on controlled color and temporal order probes."""

import json
import sys
from pathlib import Path

from PIL import Image

from vision import answer


def check(tier):
    red = Image.new("RGB", (320, 256), "red")
    blue = Image.new("RGB", (320, 256), "blue")
    tests = [
        (
            "image",
            "What color fills the image? Reply with one English color word.",
            {"images": [blue]},
            "blue",
        ),
        (
            "pair",
            "Which color is in the first image and which is in the second? Reply only with the two English color words in order.",
            {"images": [red, blue]},
            "red blue",
        ),
        (
            "video",
            "The screen changes color once. Give the initial and final colors in order, two English words only.",
            {"frames": [blue, blue, red, red]},
            "blue red",
        ),
    ]
    rows = []
    for key, prompt, kw, expected in tests:
        import re

        response = answer(tier, prompt, limit=32, **kw)
        words = re.findall("[a-z]+", response.lower())
        rows.append(
            {
                "task": key,
                "expected": expected,
                "answer": response,
                "passed": words == expected.split(),
            }
        )
        print(rows[-1], flush=True)
    Path(f"results/vision-{tier}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    check(sys.argv[1])
