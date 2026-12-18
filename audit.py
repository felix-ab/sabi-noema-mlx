"""Validate the saved artifacts independent of loading and record file hashes."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import mlx.core as mx

from build import REV, SRC, TIERS, adapter, recipe


def audit(tier):
    directory = Path("out") / tier
    cfg = json.loads((directory / "config.json").read_text())
    assert cfg["source_revision"] == REV
    assert (directory / "noema.py").read_bytes() == Path("noema.py").read_bytes()
    for name in (
        "LICENSE",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        assert (directory / name).read_bytes() == (SRC / name).read_bytes()
    idx = json.loads((directory / "model.safetensors.index.json").read_text())
    plan = (
        json.loads(Path(f"results/{tier}-plan.json").read_text())
        if tier in ("Agent", "Control")
        else {}
    )
    base = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    expected = {
        k.replace("model.language_model.", "model.")
        for k in base
        if not k.startswith("model.visual.")
    }
    router = adapter()
    expected.update(router)
    layers = Counter()
    bytecount = 0
    seen = set()
    digests = {}
    for file in sorted(directory.iterdir()):
        if not file.is_file():
            continue
        with file.open("rb") as f:
            digests[file.name] = hashlib.file_digest(f, "sha256").hexdigest()
            if file.suffix != ".safetensors":
                continue
            f.seek(0)
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        header.pop("__metadata__", None)
        if any(k in router for k in header):
            actual_shard = mx.load(str(file))
        for k, rec in header.items():
            assert k not in seen and idx["weight_map"][k] == file.name
            seen.add(k)
            lo, hi = rec["data_offsets"]
            bytecount += hi - lo
            if k in router:
                assert rec["dtype"] == "F32"
                actual = actual_shard[k]
                assert mx.array_equal(actual, router[k]).item(), k
            if k.endswith(".scales"):
                p = k[:-7]
                expected.update((k, p + ".biases"))
                quant = cfg["quantization"]
                b = quant.get(p, quant)["bits"]
                assert b == recipe(p, tier, plan)
                layers[b] += 1
                assert header[p + ".weight"]["dtype"] == "U32"
                assert (
                    header[p + ".weight"]["shape"][1] * 32 == rec["shape"][1] * 64 * b
                )
        if any(k in router for k in header):
            del actual_shard
    assert seen == set(idx["weight_map"]) == expected
    assert bytecount == idx["metadata"]["total_size"] and sum(layers.values()) == 402
    report = {
        "revision": REV,
        "bytes": bytecount,
        "parameters": idx["metadata"]["parameters"],
        "bits": dict(layers),
        "sha256": digests,
    }
    Path(f"results/audit-{tier}.json").write_text(json.dumps(report, indent=2))
    print("verified", tier, bytecount, layers, flush=True)


if __name__ == "__main__":
    for tier in sys.argv[1:] or TIERS:
        audit(tier)
