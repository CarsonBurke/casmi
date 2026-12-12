"""Seal role-specific Duplex W menus and compare literal pre-spelling leaders."""

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import duplex_donors as live
from scripts.discovery import observed_writer_w_acquire as old
from scripts.discovery.observed_bundle import require

io = live.io


def changes(prior, menu):
    """Compare physical graph words literally, even when the dictionaries reorder."""
    require(prior["index"].shape == menu.index.shape, "different private width")
    before, after = prior["index"][:, 0], menu.index[:, 0]
    shared = (before > 0) & (after > 0)
    moved = int(np.count_nonzero((before > 0) != (after > 0)))
    left, right = memoryview(prior["raw"]), memoryview(menu.raw)
    for a, b in zip(before[shared], after[shared], strict=True):
        original = left[prior["off"][a - 1] : prior["off"][a]]
        current = right[menu.off[b - 1] : menu.off[b]]
        moved += int(original != current)
    return moved


@torch.inference_mode()
def acquire(root, roles, pin):
    source = io.prior(root / "geometry.json", pin)
    first = io.prior(root / "price.json", source["upstream"])
    require(
        all(
            tuple(doc["roles"]) == roles
            and doc["fit"] == live.FIT
            and doc["code"] == io.audit.sha(live.__file__)
            for doc in (first, source)
        ),
        "changed producer",
    )
    data = io.load(root / "data.npz", source["data"])
    path = root / "bits.u8"
    require(io.audit.sha(path) == source["bits"], "different private graphs")
    bits = np.memmap(path, dtype=np.uint8, mode="r", shape=(len(data["digest"]), 1152))
    owner = np.repeat(np.arange(sum(source["counts"]), dtype=np.int32), np.diff(data["ptr"]))
    reader, proof = live.scorer(roles, first["upstream"])
    require(
        all(first[k] == v for k, v in proof.items()) and source["owners"] == proof["owners"],
        "different query state",
    )
    start = perf_counter()
    values = reader(bits, owner, data["slots"])
    elapsed = perf_counter() - start
    reports = {}
    control = io.ROOT / root.name
    balanced = io.prior(control / "acquire.json", live.BALANCED[root.name])
    require(balanced["owners"] == source["owners"], "different control roster")
    for role, x in zip(roles, old.project(data, values, source["counts"]), strict=True):
        fields = vars(x).copy()
        fields.pop("receipt")
        name = role + ".npz"
        moved = (
            None
            if role == "test"
            else changes(io.load(control / name, balanced["reports"][role]["sha256"]), x)
        )
        sha = io.save(root / name, **fields)
        reports[role] = dict(
            physical=len(x.digest),
            active=int((x.index > 0).sum()),
            supported=int((x.gain > 0).sum()),
            queries=len(x.index),
            sha256=sha,
            changed=moved,
        )
    return dict(
        **proof,
        reports=reports,
        price_s=elapsed,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        issue=first["upstream"],
        fit=live.FIT,
        baseline=live.BALANCED[root.name],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authority", choices=io.ROLES)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    roles = io.ROLES[args.authority]
    root = live.ROOT / args.authority
    with usage.Scope() as scope:
        doc = acquire(root, roles, args.pin)
    doc.update(
        roles=roles,
        upstream=args.pin,
        code=io.audit.sha(__file__),
        wrapper=io.audit.sha(old.observed_writer_w.__file__),
        usage=usage.process(),
        scope=scope.report(),
    )
    print(doc, flush=True)
    io.audit.stamp(root / "acquire.json", doc)
