import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

manifest = json.loads(Path("source.json").read_text())
for heavy in [False, True]:
    files = [f for f in manifest["siblings"] if (f["size"] > 1e9) == heavy]
    snapshot_download(
        "sabicap/sabi-noema-1.5",
        revision=manifest["sha"],
        local_dir="source",
        allow_patterns=[f["rfilename"] for f in files],
        max_workers=2,
    )
    for f in files:
        path = Path("source") / f["rfilename"]
        assert path.stat().st_size == f["size"], path
        with path.open("rb") as stream:
            if "lfs" in f:
                assert (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == f["lfs"]["sha256"]
                ), path
            else:
                assert (
                    hashlib.sha1(
                        f"blob {f['size']}\0".encode() + stream.read()
                    ).hexdigest()
                    == f["blobId"]
                ), path
        print("verified", path, flush=True)
