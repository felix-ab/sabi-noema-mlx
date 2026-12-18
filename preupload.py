"""Pre-stage large objects for a later commit by release.py."""

import json
import sys
import time

from huggingface_hub import CommitOperationAdd

from release import NAMES, OWNER, ROOT, api, assets, write

t = sys.argv[1]
rid = NAMES[t]
assert api.whoami()["name"] == OWNER
marker = ROOT / f"{t}-stage.json"
if not marker.exists():
    api.create_repo(rid, private=True, exist_ok=False)
    write(marker, {"repo": rid})
assert json.loads(marker.read_text()) == {"repo": rid}
assert api.model_info(rid).private
ops = []
for k, (path, h) in assets(t).items():
    if not k.startswith("model-") or not k.endswith(".safetensors"):
        continue
    op = CommitOperationAdd(path_in_repo=k, path_or_fileobj=path)
    assert op.upload_info.sha256.hex() == h
    ops.append(op)
print(time.ctime(), "Preupload", rid, len(ops), flush=True)
api.preupload_lfs_files(rid, ops, num_threads=4)
print(time.ctime(), "Ready", rid, flush=True)
