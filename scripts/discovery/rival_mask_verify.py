"""Check appended graph/bridge/ring tables and all compact view addresses on device."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_sibling_verify as verifier
from scripts.discovery import rival_mask_store as store
from scripts.discovery.refit_model_data import digest, require

PIN = "1bcfbb2c4ac78d7f06f42e108ebffe65ddd1c2dab07e6cba24334c5c09fc046d"


def check(scope):
    t = perf_counter()
    initial = verifier.base()
    joint = store.append(initial, PIN)
    g, a, b = store.local(PIN, "cuda")
    first, second, _ = initial.physical
    combined, paired, _ = joint.physical
    for original, after, extra, columns in (
        (initial.table, joint.table, g, ("atom", "bond", "atom_off", "bond_off")),
        (first, combined, a, first._fields),
        (second, paired, b, second._fields),
    ):
        for k in columns:
            x, y, z = (getattr(obj, k) for obj in (original, after, extra))
            require(torch.equal(x, y[: len(x)]), "changed base " + k)
            if k in ("atom_off", "bond_off", "offsets"):
                z = z[2:] + x[-1]
            elif k == "layout":
                z = z[1:].clone()
                z[:, 0] += len(second.pairs)
            elif k == "total":
                z = z[1:]
            require(torch.equal(z, y[len(x) :]), "changed local " + k)
    ids = joint.table.index.reshape(-1, 144)
    base = len(initial.table.atom_off) - 2
    require(
        torch.equal(ids[:, :128].flatten(), initial.table.index)
        and torch.equal(ids[:, 128:].flatten(), torch.where(g.index > 0, g.index + base, 0))
        and not ids[:, 140:].any(),
        "incorrect position join",
    )
    active = g.index.nonzero().flatten()
    sample = active[:: max(1, len(active) // 512)]
    local = g.gather(sample, 94)
    pos = sample // 16 * 144 + 128 + sample % 16
    drawn, address, _ = joint.gather(pos, 94)
    require(
        torch.equal(address, g._ids(sample) + base)
        and all(
            torch.equal(getattr(local, k), getattr(drawn, k)) for k in ("atom", "valid", "src", "dst", "bond")
        ),
        "different gathers",
    )
    mask = ids.cpu().numpy() > 0
    bank = store.load(PIN)
    rows = np.arange(store.N)
    count = 0
    for k in range(16):
        view = bank.view(k)
        physical = view.position[view.valid]
        require(
            mask.ravel()[physical].all()
            and np.array_equal(physical // 144, np.repeat(rows, view.valid.sum(1))),
            "invalid active drawing",
        )
        count += len(physical)
    store.blind.io.publish(
        store.ROOT / "verified.json",
        scope,
        release=PIN,
        program=digest(__file__),
        positions=count,
        checked=len(sample),
        seconds=perf_counter() - t,
        peak=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        check(scope)
