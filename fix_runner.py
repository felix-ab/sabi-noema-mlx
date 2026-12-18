"""Apply the cache symlink correction to already published tiers with a head check."""

import json

from huggingface_hub import CommitOperationAdd

from cards import extras
from publish import NAMES, OWNER, ROOT, api, publish

assert api.whoami()["name"] == OWNER
for t in ("5bit", "Agent", "4bit"):
    old = json.loads((ROOT / f"{t}-public.json").read_text())
    new = extras(t)
    delta = {k for k, (_, digest) in new.items() if digest != old["sha256"][k]}
    if delta:
        assert delta == {"run_vision.py", "SHA256SUMS"}
        api.create_commit(
            repo_id=NAMES[t],
            parent_commit=old["sha"],
            operations=[
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=new[k][0])
                for k in sorted(delta)
            ],
            commit_message="Keep the vision runner in the snapshot directory when using the Hub cache",
        )
    publish(t)
