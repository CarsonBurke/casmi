"""Compile all authenticated molecular graphs with bounded separators."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import cluster_build as build


def projection(x):
    skip = x.width > 3
    if not skip.any():
        return x
    counts = np.diff(x.bond_off)
    keep = np.repeat(~skip, counts)
    offsets = np.r_[np.int32(0), np.cumsum(counts * (~skip), dtype=np.int32)]
    # The placeholder has only isolated vertices. At scoring, suppress the
    # entire question containing this slot, even if the slot is low-ranked.
    return x._replace(bond_off=offsets, src=x.src[keep], dst=x.dst[keep])


def binding():
    return dict(builder=build.binding(), release=build.digest(__file__))


def main():
    proof = binding()
    records = {}
    with usage.Scope() as scope:
        for role in build.order.ROLES:
            x = build.order.load(role)
            skip = x.position[x.width > 3].tolist()
            projected = projection(x)
            blocks = [
                build.batch(role, projected, i, proof["builder"])
                for i in range(0, len(x.position), build.BLOCK)
            ]
            maxima = np.max([b["quantiles"][-1] for b in blocks], axis=0)
            print(role, skip, maxima, flush=True)
            records[role] = dict(blocks=blocks, skip=skip)
    if proof != binding():
        raise ValueError("source drift")
    path = build.ROOT / "release.json"
    with path.open("x") as f:
        json.dump(
            dict(binding=proof, records=records, scope=scope.report(), process=usage.process()), f, indent=2
        )
    print(path, build.digest(path), scope.report(), usage.process())


if __name__ == "__main__":
    main()
