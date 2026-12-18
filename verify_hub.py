"""Confirm public Hub visibility, exact release contents and collection membership."""

import json

from publish import COLLECTION, anon
from release import NAMES, ROOT, TIERS, assets, verify, write


def verify_all():
    c = anon.get_collection(COLLECTION["slug"])
    assert not c.private and {x.item_id for x in c.items} == set(NAMES.values())
    rows = []
    for t in TIERS:
        receipt = json.loads((ROOT / f"{t}-public.json").read_text())
        info = anon.model_info(NAMES[t], files_metadata=True)
        assert receipt["sha"] == info.sha and not info.private and not info.gated
        assert info.library_name == "mlx" and info.pipeline_tag == "text-generation"
        assert info.card_data["base_model"] == "sabicap/sabi-noema-1.5"
        expected = assets(t)
        for name, digest in receipt["sha256"].items():
            if name not in expected:
                expected[name] = (ROOT / t / name, digest)
        verify(info, expected)
        rows.append(
            {
                "repo": info.id,
                "sha": info.sha,
                "url": receipt["url"],
                "files": len(expected),
                "bytes": sum(f.size for f in info.siblings),
                "public": True,
            }
        )
    write(ROOT / "releases.json", {"collection": c.url, "releases": rows})
    print(c.url, len(rows), "verified")


if __name__ == "__main__":
    verify_all()
