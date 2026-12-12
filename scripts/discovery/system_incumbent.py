"""Blind Direct scores for the fixed development shortlist.

Each query starts at start[i] and ends just before start[i+1], or len(mk)
for the final query. Both scores are higher-is-better. Channel 0 is search,
1 shared and 2 writer only. Generated describes the retained drawing.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from scripts.discovery import choice_observations as observations
from scripts.v34 import slate_prior as prior

PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
FIELDS = ("start", "direct", "direct_library", "generated", "channel")


def _keys(meta, owner):
    """Recover the string axes bound by both prediction archives."""
    prior.require(
        prior.sha(Path(observations.__file__).read_bytes()) == meta["sources"][observations.__name__],
        "changed observation producer",
    )
    raw = observations.TARGET.read_bytes()
    prior.require(prior.sha(raw) == meta["observations"] == prior.OBSERVATIONS, "changed observations")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        prior.require(archive["slots"].item() == meta["slots"], "different observation slots")

    # The observations archive keeps a hash of the retained keys. Its original
    # input builder resolves search and writer IDs without opening any grades.
    ids, census, keys, table, _ = observations.inputs()
    prior.require(
        len(ids) == prior.OWNERS
        and len(table) == prior.SLOTS
        and prior.sha("\n".join(ids).encode()) == meta["owners"]
        and np.array_equal(census.owner[census.retain], owner)
        and ids.gather(owner).equals(table["uid"]),
        "different query axis",
    )
    prior.require(
        np.array_equal(keys[census.retain], table["mk"].to_numpy())
        and observations.slot_hash(table["uid"], table["mk"]) == meta["slots"],
        "different Direct keys",
    )
    return ids.to_numpy().astype(str), table["mk"].to_numpy().astype(str)


def load() -> dict[str, np.ndarray]:
    """Return seven read-only arrays in the original Direct order, including fallback scores."""
    meta, data = prior.load_with_receipt(PRIOR)
    uid, mk = _keys(meta, data["owner"])
    uid.setflags(write=False)
    mk.setflags(write=False)
    return {"uid": uid, "mk": mk, **{name: data[name] for name in FIELDS}}


if __name__ == "__main__":
    import json

    from casmi.usage import Scope, process

    with Scope() as scope:
        result = load()
        counts = np.bincount(result["channel"])
        generated = np.bincount(result["channel"][result["generated"]])
        axes = {k: dict(sha=prior.array_sha(a), dtype=str(a.dtype), shape=a.shape) for k, a in result.items()}
    print(
        json.dumps(
            dict(
                axes=axes,
                channels=counts.tolist(),
                generated=generated.tolist(),
                scope=scope.report(),
                usage=process(),
            )
        )
    )
