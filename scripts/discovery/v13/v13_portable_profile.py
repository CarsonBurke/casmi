"""Stage one v13-selected private comparison, with alternative deltas on the visible pass only."""

from __future__ import annotations

import json

from scripts.discovery import v13_portable as stage

DUPLEX = "6adf33b242966dfa07578df7ac7bdd58e63372766bcc3f94bd7629b60bf967c9"
MODEL = "marvintmb/casmi-discovery-inverse/pytorch/duplex/1"


def recipe():
    provider = stage.ROOT.parent / "discovery_retrieval_v13_20261212/discovery_provider.py"
    return dict(
        models=[MODEL],
        selected="original",
        plans={
            "original": {},
            "small": {"duplex": 0.125},
            "primary": {"duplex": 0.25},
            "large": {"duplex": 0.5},
        },
        modules={"duplex": stage.parent._verified(provider, DUPLEX)},
    )


if __name__ == "__main__":
    dest = stage.ROOT / "profile"
    proof = stage.build(dest / "kernel", "casmi-v13-discovery", **recipe())
    expected = json.loads(
        stage.parent._verified(
            stage.ROOT / "baseline/duplex.json",
            "a39f82acebf3e2a59fb1560193560a7a05cac7d17d9f64d3436b19458e00428a",
        )
    )
    if proof["stage"] != expected["stage"] or proof["modules"] != expected["provider"]:
        raise ValueError("different provider or comparison")
    path = dest / "release.json"
    with path.open("x") as f:
        json.dump(proof, f, indent=2, sort_keys=True)
    print(stage.checksum(path.read_bytes()), proof)
