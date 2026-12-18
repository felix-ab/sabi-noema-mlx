"""Stage only audited model files. Leave repositories private until the public release check."""

import hashlib
import json
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

OWNER = "VisualInference"
TIERS = ("5bit", "Agent", "4bit", "3bit", "6bit", "8bit")
NAMES = {
    t: f"{OWNER}/Sabi-Noema-1.5-MLX-"
    + ({"Agent": "Agent-Mixed", "3bit": "3bit-Mixed"}.get(t, t))
    for t in TIERS
}
ROOT = Path("results/hub")
ROOT.mkdir(parents=True, exist_ok=True)
api = HfApi()
REV = "5124b31c9d04218c82623a0bd963a4db5e16ef99"


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def assets(t):
    audit = json.loads(Path(f"results/audit-{t}.json").read_text())
    assert audit["revision"] == REV
    files = audit["sha256"]
    assert set(files) == {
        "config.json",
        "LICENSE",
        "NOTICE",
        "tokenizer.json",
        "tokenizer_config.json",
        "noema.py",
        "generation_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    } | {f"model-{i:05d}-of-00012.safetensors" for i in range(1, 13)}
    vis = json.loads(Path("results/vision-sha256.json").read_text())
    assert set(vis) == {
        "config.json",
        "LICENSE",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "visual.safetensors",
    }
    return {
        **{k: (Path("out") / t / k, v) for k, v in files.items()},
        **{"vision/" + k: (Path("out/vision") / k, v) for k, v in vis.items()},
    }


def verify(info, expected):
    remote = {r.rfilename: r for r in info.siblings}
    assert set(remote) == set(expected) | {".gitattributes"}, set(remote) ^ set(
        expected
    )
    for k, (path, digest) in expected.items():
        r = remote[k]
        assert r.size == path.stat().st_size, k
        if r.lfs is not None:
            assert r.lfs.sha256 == digest, k
        else:
            assert r.size < 25_000_000
            data = path.read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest, k
            assert (
                hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                == r.blob_id
            ), k
    print("Verified", info.id, info.sha, len(expected), "files", flush=True)


def stage(t):
    rid = NAMES[t]
    marker = ROOT / f"{t}-stage.json"
    if not marker.exists():
        api.create_repo(rid, private=True, exist_ok=False)
        write(marker, {"repo": rid})
    assert json.loads(marker.read_text())["repo"] == rid
    info = api.model_info(rid, files_metadata=True)
    assert info.private
    files = assets(t)
    if not any(s.rfilename != ".gitattributes" for s in info.siblings):
        ops = []
        for name, (path, digest) in files.items():
            assert path.is_file() and not path.is_symlink()
            op = CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
            if op.upload_info.sha256.hex() != digest:
                raise ValueError(name)
            ops.append(op)
        print(
            time.ctime(),
            "Uploading",
            rid,
            sum(o.upload_info.size for o in ops),
            flush=True,
        )
        api.create_commit(
            repo_id=rid,
            operations=ops,
            commit_message="Add quantized Sabi-Noema 1.5, MLX LoopRes loader and optional vision encoder",
            num_threads=4,
            parent_commit=info.sha,
        )
        info = api.model_info(rid, files_metadata=True)
    verify(info, files)
    write(marker, {"repo": rid, "sha": info.sha})


if __name__ == "__main__":
    assert api.whoami()["name"] == OWNER
    for tier in sys.argv[1:] or TIERS:
        for attempt in range(4):
            try:
                stage(tier)
                break
            except (AssertionError, ValueError):
                raise
            except Exception as exc:
                print(
                    time.ctime(),
                    tier,
                    type(exc).__name__,
                    str(exc).splitlines()[0][:200],
                    flush=True,
                )
                if attempt == 3:
                    raise
                time.sleep(15 * (attempt + 1))
