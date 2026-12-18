"""Smoke-test the published folder layout on Apple silicon without duplicating the shards."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from release import ROOT, assets


def check(t):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    with TemporaryDirectory() as work:
        d = Path(work)
        for k, (src, _) in assets(t).items():
            p = d / k
            p.parent.mkdir(exist_ok=True, parents=True)
            if p.suffix == ".safetensors":
                p.symlink_to(src.resolve())
            else:
                shutil.copyfile(src, p)
        (d / "run_vision.py").symlink_to((ROOT / t / "run_vision.py").resolve())
        Image.new("RGB", (320, 256), "blue").save(d / "check.png")
        result = subprocess.check_output(
            [
                "mlx_lm.generate",
                "--model",
                str(d),
                "--trust-remote-code",
                "--prompt",
                "What is 17 times 19? Reply with just the integer.",
                "--chat-template-config",
                '{"enable_thinking":false}',
                "--prefill-step-size",
                "256",
                "--max-tokens",
                "24",
                "--temp",
                "0",
            ],
            text=True,
            env=env,
        )
        print(t, result, flush=True)
        assert "323" in result
        vision = subprocess.check_output(
            [
                sys.executable,
                str(d / "run_vision.py"),
                "--prompt",
                "What color fills the image? Reply with one English color word.",
                str(d / "check.png"),
            ],
            text=True,
            env=env,
        )
        print(t, vision, flush=True)
        assert vision.strip().lower().strip(".") == "blue"


if __name__ == "__main__":
    check(sys.argv[1])
