"""Try the public 5-bit model anonymously with a fresh temporary Hugging Face cache."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reuse-weights",
        action="store_true",
        help="Link previously verified local weights into a new anonymous snapshot and check each digest",
    )
    opts = parser.parse_args()
    meta = json.loads(Path("results/hub/5bit-public.json").read_text())
    with TemporaryDirectory() as tmp:
        for key in (
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HF_HUB_CACHE",
            "HF_TOKEN_PATH",
            "HF_XET_CACHE",
            "HUGGINGFACE_HUB_CACHE",
        ):
            os.environ.pop(key, None)
        os.environ.update(
            HF_HOME=tmp,
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_PROGRESS_BARS="1",
        )
        from huggingface_hub import snapshot_download

        d = Path(
            snapshot_download(
                meta["repo"],
                revision=meta["sha"],
                token=False,
                max_workers=2,
                ignore_patterns=[
                    "*.safetensors",
                    "tokenizer.json",
                    "vision/tokenizer.json",
                ]
                if opts.reuse_weights
                else None,
            )
        )
        print("Downloaded", meta["repo"], d.name, flush=True)
        assert d.name == meta["sha"] and Path(tmp).resolve() in d.resolve().parents
        for name, digest in meta["sha256"].items():
            if (
                opts.reuse_weights
                and (name.endswith((".safetensors", "tokenizer.json")))
                and not (d / name).exists()
            ):
                local = (
                    Path("out") / name
                    if name.startswith("vision/")
                    else Path("out/5bit") / name
                )
                (d / name).symlink_to(local.resolve())
            with (d / name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
        print(len(meta["sha256"]), "SHA-256 checks passed", flush=True)
        if opts.reuse_weights:
            os.environ["HF_HUB_OFFLINE"] = "1"
        result = subprocess.check_output(
            [
                "mlx_lm.generate",
                "--model",
                str(d) if opts.reuse_weights else meta["repo"],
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
        )
        print(result, flush=True)
        assert "323" in result
        test = Path(tmp) / "test.png"
        Image.new("RGB", (320, 256), "blue").save(test)
        result = subprocess.check_output(
            [
                sys.executable,
                str(d / "run_vision.py"),
                "--prompt",
                "What color fills the image? Reply with one English color word.",
                str(test),
            ],
            text=True,
        )
        print(result, flush=True)
        assert result.lower().strip().strip(".") == "blue"
        print("PASS", flush=True)


if __name__ == "__main__":
    main()
