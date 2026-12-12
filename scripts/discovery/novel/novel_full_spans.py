"""One exposure per measured owner and compact catalogue address, independently masked by role."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import fit_routes_tiles as tiles
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_route as origin
from scripts.discovery import observed_bank_release as resource
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_full_price_20261212")
INPUTS = dict(
    profile="5807e5bea91cd72a3d68a3beda827ca2cb33e70c179fa9b829b9e8318d9ea766",
    fit="58b772137c2278941b32a9a4ce79727745f6b99c5b992b8c4e37514f0defaebc",
    history="5dd04781e8be8900dd3cb736ce7ea5cf7c24e21330810c2473dda56f69bae1a5",
    prospective="d65b8cf027621d4f18472a15c10d405d0efc28fda728481bab5b3c89052edf2b",
)
TILE = tiles.TILE
ROLES = origin.ROLES


def binding():
    return dict(
        projections=INPUTS,
        columns=resource.SHA,
        tile=TILE,
        policies={role: origin.binding(role) for role in ROLES},
        op=io.digest(__file__),
        spans=io.digest(tiles.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


@njit(cache=True, nogil=True)
def reduce_routes(offsets, parent, branch, evidence, start, width):
    """Group contiguous shifts by query and source composition, preserving maximal evidence."""
    count = 0
    for i in range(len(offsets) - 1):
        for j in range(offsets[i], offsets[i + 1]):
            count += j == offsets[i] or parent[j] != parent[j - 1]
    owner = np.empty(count, np.int32)
    groups = np.empty(count, np.int32)
    margin = np.empty(count, np.float32)
    raw = distinct = used = 0
    for i in range(len(offsets) - 1):
        for j in range(offsets[i], offsets[i + 1]):
            g = parent[j]
            raw += width[g]
            if j > offsets[i]:
                if g < parent[j - 1]:
                    raise ValueError("misordered branch")
                if g == parent[j - 1]:
                    margin[used - 1] = max(margin[used - 1], evidence[branch[j]])
                    continue
            owner[used] = i + start
            groups[used] = g
            margin[used] = evidence[branch[j]]
            distinct += width[g]
            used += 1
    return owner, groups, margin, raw, distinct


@njit(cache=True, nogil=True)
def compact(raw, off, flags):
    exposed = np.full(off[-1], 7, np.uint8)
    for g in range(len(off) - 1):
        for j in range(off[g], off[g + 1]):
            if flags[raw[g] + j - off[g]] & origin.kernel.isomers.RADICAL:
                exposed[j] = 0
    return exposed


@njit(cache=True, nogil=True)
def verify(off, exposure, bit, width):
    for g in range(len(width)):
        n = 0
        for j in range(off[g], off[g + 1]):
            n += (exposure[j] & bit) != 0
        if n != width[g]:
            raise ValueError("changed masked coverage")


def project():
    start = perf_counter()
    grid = origin.prior.observed_search.catalogue()
    off = np.r_[np.int64(0), grid.reps.cumsum(dtype=np.int64)]
    flags = np.load(
        checked(origin.prior.prior.ISO / "flags.npy", origin.binding("fit")["flags"]),
        allow_pickle=False,
        mmap_mode="r",
    )
    require(off[-1] == tiles.N, "changed catalogue projection")
    exposure = compact(grid.off, off, flags)
    first = 0
    origin_rows = []
    groups = []
    reports = {}
    roles = []
    for stage, pin in INPUTS.items():
        role = "fit" if stage == "profile" else stage
        d, h = origin.load(pin, role, stage)
        bit = 1 << ROLES.index(role)
        x = h["banned"]
        g = np.searchsorted(grid.off, x, side="right") - 1
        live = x - grid.off[g] < grid.reps[g]
        exposure[off[g[live]] + x[live] - grid.off[g[live]]] &= np.uint8(255 - bit)
        verify(off, exposure, bit, h["width"])
        out = reduce_routes(h["eq_off"], h["parent"], h["branch"], h["evidence"], first, h["width"])
        require(out[3] == d["placements"] and d["owners"] == io.sha(h["owners"]), "different graph budget")
        groups.append(out[:3])
        origin_rows.append(h["source"])
        roles.append(np.full(d["n"], bit, np.uint8))
        reports[stage] = dict(
            start=first, n=d["n"], owners=d["owners"], raw=out[3], distinct=out[4], addresses=len(out[0])
        )
        first += d["n"]
        del h
    entered = perf_counter()
    owner, group, margin = (np.concatenate(v) for v in zip(*groups, strict=True))
    del groups
    ptr, span, counts = tiles.spans(owner, group, off, TILE)
    del owner, group
    active = np.flatnonzero(counts[:, 0])
    profile = active[np.linspace(0, len(active) - 1, 64, dtype=int)]
    forbidden = np.flatnonzero(exposure != 7).astype(np.int32)
    payload = dict(
        source=np.concatenate(origin_rows),
        role=np.concatenate(roles),
        off=off,
        ptr=ptr,
        span=span,
        counts=counts,
        margin=margin,
        profile=profile,
        veto=forbidden,
        exception=exposure[forbidden],
    )
    tiled = perf_counter()
    lengths = np.diff(np.minimum(tiles.N, np.arange(len(ptr), dtype=np.int64) * TILE))
    estimates = dict(
        tiles=len(active),
        touched=int(lengths[active].sum()),
        windows=len(span),
        entries=len(margin),
        distinct=int(sum(r["distinct"] for r in reports.values())),
        padded=int(counts[:, 0] @ lengths),
        profile=int(counts[profile, 0] @ lengths[profile]),
        load=np.percentile(counts[active, 0], [0, 10, 50, 90, 99, 100]).tolist(),
        profile_load=np.percentile(counts[profile, 0], [0, 10, 50, 90, 99, 100]).tolist(),
        excluded=len(forbidden),
    )
    path = ROOT / "layout.npz"
    with TemporaryDirectory(dir=ROOT) as scratch:
        tmp = Path(scratch) / "layout.npz"
        np.savez(tmp, **payload)
        require(not path.exists(), "already issued")
        tmp.rename(path)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        reports=reports,
        estimates=estimates,
        setup_s=entered - start,
        index_s=tiled - entered,
        write_s=perf_counter() - tiled,
    )


def load(pin):
    doc = read_receipt(ROOT / "layout.json", pin)
    require(doc["binding"] == binding(), "foreign projected exposures")
    with np.load(checked(ROOT / "layout.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = project()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "layout.json", result)
