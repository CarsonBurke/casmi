"""Check joined device storage, including all sixteen used auxiliary addresses and compact views."""

import argparse

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_sibling_verify as proof
from scripts.discovery import guided_fit_store as store
from scripts.discovery.refit_model_data import digest, require


def check(scope, pin):
    start = proof.base()
    combined = store.append(start, pin)
    tail, first, second = store.local(pin, "cuda")
    n = len(start.table.atom_off) - 2
    joint = combined.table.index.reshape(-1, 144)
    require(
        torch.equal(joint[:, :128].flatten(), start.table.index)
        and torch.equal(joint[:, 128:].flatten(), torch.where(tail.index > 0, tail.index + n, 0)),
        "index join",
    )
    for base, full, extra, names in (
        (start.table, combined.table, tail, ("atom", "bond", "atom_off", "bond_off")),
        (start.physical[0], combined.physical[0], first, first._fields),
        (start.physical[1], combined.physical[1], second, second._fields),
    ):
        for key in names:
            a, b, c = (getattr(source, key) for source in (base, full, extra))
            require(torch.equal(a, b[: len(a)]), "base " + key)
            if key in ("atom_off", "bond_off", "offsets"):
                c = c[2:] + a[-1]
            elif key == "layout":
                c = c[1:].clone()
                c[:, 0] += len(start.physical[1].pairs)
            elif key == "total":
                c = c[1:]
            require(torch.equal(c, b[len(a) :]), "tail " + key)
    active = tail.index.nonzero().flatten()
    ids = active[:: max(1, len(active) // 512)]
    v = tail.gather(ids, 94)
    u, pos, _ = combined.gather(ids // 16 * 144 + 128 + ids % 16, 94)
    require(
        torch.equal(pos, tail._ids(ids) + n)
        and all(
            torch.equal(getattr(v, name), getattr(u, name))
            for name in ("atom", "bond", "valid", "src", "dst")
        ),
        "gather mismatch",
    )
    x = store.load(pin)
    mask = joint.cpu().numpy().ravel() > 0
    count = 0
    for k in range(16):
        v = x.view(k)
        p = v.position[v.valid]
        require(
            mask[p].all() and np.array_equal(p // 144, np.repeat(np.arange(len(x.owners)), v.valid.sum(1))),
            "owner drift",
        )
        count += len(p)
    store.io.publish(
        store.ROOT / "verified.json",
        scope,
        program=digest(__file__),
        release=pin,
        checked=len(ids),
        positions=count,
        peak=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        check(scope, parser.parse_args().pin)
