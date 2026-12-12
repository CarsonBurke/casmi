"""Single-model cross-scoring of generated structures between equal-inventory queries."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_writer as source
from scripts.discovery.frontier_real import require

PIN = "6d37ec0be4f577a998c8ce716cd684c116aa0212862c746df9107771e126cff1"
ROOT = Path("data/tmp/discovery_unified_swap_20261212")


def axes(groups, off):
    """Compress the physical bank to shared groups only. Query blocks keep owner order."""
    counts = np.bincount(groups, minlength=len(off) - 1)
    kept = counts > 1
    sizes = np.diff(off)
    require((sizes[kept] > 0).all() and kept.any(), "empty shared formula pool")
    start = np.r_[0, np.cumsum(sizes * kept)]
    idx = np.flatnonzero(kept[groups])
    bank = np.flatnonzero(np.repeat(kept, sizes))
    g = groups[idx]
    ptr = np.r_[0, np.cumsum(sizes[g])]
    pos = np.arange(ptr[-1]) + np.repeat(start[g] - ptr[:-1], sizes[g])
    return idx, bank, ptr, pos


def project(query, packed, ptr, slots, embed, bits, tile=8192):
    """Evaluate both terms using the same candidate projection, one graph encoding per row."""
    require(
        len(ptr) == len(query) + 1 and ptr[-1] == len(slots) and ptr[0] == 0 and (np.diff(ptr) > 0).all(),
        "bad axis",
    )
    order = np.argsort(slots, kind="stable")
    col = slots[order]
    require(
        col[0] == 0 and col[-1] == len(packed) - 1 and np.max(np.diff(col), initial=0) <= 1,
        "uncovered physical slot",
    )
    owner = np.repeat(np.arange(len(query)), np.diff(ptr))[order]
    boundaries = np.searchsorted(col, np.arange(0, len(packed) + tile, tile))
    rows = np.empty_like(owner)
    groups = []
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        keys, rows[a:b] = np.unique(owner[a:b], return_inverse=True)
        groups.append(keys)
    device = query.device
    lookup, column, row, destination = [
        torch.as_tensor(x, device=device) for x in (np.concatenate(groups), col % tile, rows, order)
    ]
    out = query.new_full((2, len(slots)), torch.nan)
    cursor = 0
    for k, x in enumerate(packed.split(tile)):
        stop = cursor + len(groups[k])
        q = query[lookup[cursor:stop]]
        c = embed(x)
        sl = slice(boundaries[k], boundaries[k + 1])
        out[0, destination[sl]] = (q @ c.T)[row[sl], column[sl]]
        out[1, destination[sl]] = (q[:, :bits] @ c[:, :bits].T)[row[sl], column[sl]]
        cursor = stop
    return out


def original_slots(menu, recipients, ptr):
    sizes = np.diff(menu["ptr"])[recipients]
    owners = np.repeat(np.arange(len(recipients)), sizes)
    index = np.arange(sizes.sum()) + np.repeat(menu["ptr"][recipients] - np.r_[0, sizes.cumsum()[:-1]], sizes)
    local = menu["slots"][index] - menu["off"][menu["group"][recipients[owners]]]
    require(((local >= 0) & (local < np.diff(ptr)[owners])).all(), "foreign menu")
    return ptr[owners] + local, index


def binding():
    return dict(
        source=PIN,
        code=grammar.digest(__file__),
        source_code=grammar.digest(source.__file__),
        model=source.p.binding(),
        allow_promotion=False,
    )


@torch.inference_mode()
def issue():
    begin = perf_counter()
    menu, meta = source.support()
    root = source.ROOT
    prior = source.p.rotation_grade_issue.read_receipt(root / "prices.json", PIN)
    require(prior["binding"] == source.binding(), "changed measurement release")
    original = np.fromfile(root / "prices.f32", dtype="<f4")
    require(grammar.sha(original) == prior["costs"], "stale original predictions")
    idx, bank, ptr, slots = axes(menu["group"], menu["off"])
    require((len(idx), len(bank), len(slots)) == (411, 391628, 987757), "wrong shared formula population")
    model = source.p.network(source.panel_nested.Plan())
    require(
        grammar.digest(root / "encoded.f32") == source.menus.source()["query"]
        and grammar.digest(root / "bits.u8") == meta["bits"],
        "corrupt packed inputs",
    )
    q = np.memmap(
        root / "encoded.f32", mode="r", dtype="<f4", shape=(len(menu["owners"]), refit.BITS + refit.HIDDEN)
    )
    query = torch.from_numpy(q[idx]).cuda()
    packed = np.memmap(root / "bits.u8", mode="r", dtype="u1", shape=(meta["unique"], 1152))
    batch = torch.from_numpy(packed[bank]).cuda()
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    torch.cuda.synchronize()
    ready = perf_counter()
    values = (
        project(query, batch, ptr, slots, lambda x: source.p.embed(model, x, shifts), refit.BITS)
        .cpu()
        .numpy()
    )
    end = perf_counter()
    target, prior_ids = original_slots(menu, idx, ptr)
    diff = np.abs(values[0, target] - original[prior_ids])
    require(np.isfinite(values).all() and len(target) == 396400 and diff.max() < 5e-5, "price drift")
    values[0, target] = original[prior_ids]
    ROOT.mkdir()
    file = ROOT / "cross.f32"
    with file.open("xb") as f:
        f.write(values)
    return dict(
        binding=binding(),
        sha=grammar.sha(values),
        owners=grammar.sha(idx),
        ptr=grammar.sha(ptr),
        slots=len(slots),
        physical=len(bank),
        same=len(target),
        max_abs=float(diff.max()),
        mean_abs=float(diff.mean()),
        load_s=ready - begin,
        score_s=end - ready,
        seal_s=perf_counter() - end,
    )


def issued(pin):
    raw = (ROOT / "cross.json").read_bytes()
    require(grammar.sha(raw) == pin, "unknown crossing")
    proof = json.loads(raw)
    require(proof["binding"] == binding(), "invalid dependencies")
    menu, original = source.issued(PIN)
    idx, bank, ptr, slots = axes(menu["group"], menu["off"])
    prices = np.fromfile(ROOT / "cross.f32", dtype="<f4").reshape(2, -1)
    dest, old = original_slots(menu, idx, ptr)
    require(
        proof["sha"] == grammar.sha(prices)
        and proof["owners"] == grammar.sha(idx)
        and proof["ptr"] == grammar.sha(ptr)
        and proof["physical"] == len(bank)
        and prices.shape[1] == len(slots) == proof["slots"]
        and np.isfinite(prices).all()
        and np.array_equal(prices[0, dest], original[old]),
        "changed crossed scores",
    )
    return menu, idx, ptr, prices


if __name__ == "__main__":
    source.refit_model.configure()
    with usage.Scope() as scope:
        doc = issue()
    doc.update(
        process=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    grammar.stamp(ROOT / "cross.json", doc)
    print(doc)
