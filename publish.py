"""Check private uploads, add cards, publish and verify through anonymous Hub access."""

import json
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from cards import DATA, LABEL, extras
from release import NAMES, OWNER, ROOT, TIERS, api, assets, verify, write

COLLECTION = json.loads((ROOT / "collection.json").read_text())
anon = HfApi(token=False)


def check_remote(t, info, files):
    assert info.id == NAMES[t]
    verify(info, files)
    assert info.library_name == "mlx" and info.pipeline_tag == "text-generation"
    assert (
        info.card_data["license"] == "apache-2.0"
        and info.card_data["base_model"] == "sabicap/sabi-noema-1.5"
    )


def public_check(t, files, sha):
    info = anon.model_info(NAMES[t], files_metadata=True)
    if info.private or info.sha != sha:
        raise RuntimeError("Waiting for public revision")
    check_remote(t, info, files)
    for name in (
        "noema.py",
        "config.json",
        "model.safetensors.index.json",
        "run_vision.py",
        "README.md",
        "SHA256SUMS",
    ):
        local = hf_hub_download(
            NAMES[t], name, revision=sha, token=False, force_download=True
        )
        assert Path(local).read_bytes() == files[name][0].read_bytes(), name
    return info


def publish(t):
    rid = NAMES[t]
    stage = json.loads((ROOT / f"{t}-stage.json").read_text())
    assert stage["repo"] == rid and stage["sha"]
    package = assets(t)
    docs = extras(t)
    combined = {**package, **docs}
    info = api.model_info(rid, files_metadata=True)
    if info.sha == stage["sha"]:
        assert info.private
        verify(info, package)
        api.create_commit(
            repo_id=rid,
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=p)
                for k, (p, _) in docs.items()
            ],
            commit_message="Document MLX usage and measured fidelity, add vision runner and checksums",
        )
        info = api.model_info(rid, files_metadata=True)
    check_remote(t, info, combined)
    assert api.get_collection(COLLECTION["slug"]).owner["name"] == OWNER
    if info.private:
        api.update_repo_settings(rid, private=False)
        print(time.ctime(), rid, "set public", flush=True)
    result = public_check(t, combined, info.sha)
    note = f"{LABEL[t]} · {DATA[t]['GiB']:.2f} GiB decoder · {DATA[t]['tps']:.1f} tokens/s in a two-edit coding test on M5 Max."
    c = api.add_collection_item(
        COLLECTION["slug"], rid, "model", note=note, exists_ok=True
    )
    if c.private:
        api.update_collection_metadata(COLLECTION["slug"], private=False)
    c = anon.get_collection(COLLECTION["slug"])
    if c.private or rid not in {item.item_id for item in c.items}:
        raise RuntimeError("Waiting for public collection")
    receipt = {
        "repo": rid,
        "url": f"https://huggingface.co/{rid}",
        "sha": result.sha,
        "collection": c.url,
        "files": len(combined),
        "sha256": {k: v for k, (_, v) in combined.items()},
    }
    write(ROOT / f"{t}-public.json", receipt)
    print(time.ctime(), "PUBLIC VERIFIED", rid, result.sha, c.url, flush=True)


def main(tiers):
    if api.whoami()["name"] != OWNER:
        raise RuntimeError("Unexpected Hub account")
    for t in tiers:
        marker = ROOT / f"{t}-stage.json"
        while not marker.exists() or not json.loads(marker.read_text()).get("sha"):
            time.sleep(10)
        for i in range(6):
            try:
                publish(t)
                break
            except Exception as e:
                print(
                    time.ctime(),
                    t,
                    type(e).__name__,
                    str(e).splitlines()[:1],
                    flush=True,
                )
                if i == 5:
                    raise
                time.sleep(10 * (i + 1))


if __name__ == "__main__":
    main(sys.argv[1:] or TIERS)
