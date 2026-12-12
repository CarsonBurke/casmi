"""Compare a small, reordered view of real device rows to independent oracles."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from casmi.inverse import (
    cleavage_features,
    cleavage_two_features,
    fragment_lineage_features,
    fragment_lineage_pack,
)
from scripts.discovery.refit_model_data import require


@torch.no_grad()
def check(table):
    s = table.lineage
    host_ids = torch.tensor([2, 0, 1, 2], dtype=torch.int32)
    end = 3 * s.width + 1
    one, two = s.primary[:end].cpu(), s.secondary[:end].cpu()
    off = s.prefix[: 3 * s.groups + 1].cpu()
    pairs = s.pairs[: int(off[-1])].cpu()
    cap = len(pairs) + int(off[-1] - off[2 * s.groups]) + 17
    cpu = fragment_lineage_pack.Store(one, two, s.width, off, pairs, s.step, cap)
    gpu = fragment_lineage_pack.Store(s.primary, s.secondary, s.width, s.prefix, s.pairs, s.step, cap)
    c, h = (int(x) + 7 for x in table.store.cost[host_ids.numpy()].sum(0))
    r, e = (int(x) + 7 for x in table.extra.cost[host_ids.numpy()].sum(0))
    expected = cpu(host_ids, h, e)
    ids = host_ids.to(s.pairs.device)
    links = gpu(ids, h, e)
    require(
        not expected.overflow
        and expected.active.any()
        and all(torch.equal(a.cpu(), b) for a, b in zip(links, expected, strict=True)),
        "device reordering failed the physical address oracle",
    )
    b, k = table.store.batch(ids, c, h), table.extra.batch(ids, c, r, e)
    require(not bool(b.overflow | k.overflow), "overflow in physical device validation")
    peaks = table.peaks[ids]
    primary = (b, cleavage_features.sides(b), cleavage_features.marks(b, peaks, s.width), None, s.width, 96)
    second = SimpleNamespace(
        batch=k,
        marks=cleavage_two_features.marks(k, peaks, s.width),
        inventory=cleavage_two_features.sides(b, k),
    )
    observed = fragment_lineage_features.describe(primary, peaks, second, links)
    reference = fragment_lineage_features.reference(primary, peaks, second, links)
    require(torch.equal(observed.bond, reference.bond), "new bond identity disagrees")
    torch.testing.assert_close(observed.marks, reference.marks.bfloat16(), rtol=0.008, atol=1e-6)
    print("Lineage ABI verified on", int(expected.active.sum()), "real measured transitions", flush=True)
