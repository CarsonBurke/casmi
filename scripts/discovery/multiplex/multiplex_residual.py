"""Verify the isolated GNPS control against unpartitioned physical and raw assays."""

from __future__ import annotations

import json
from time import process_time

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from scripts.discovery import deployment_recordings as native
from scripts.discovery import multiplex_issue as issue
from scripts.discovery import prospective_b4_original as originals
from scripts.discovery.prospective_frame import require, sha

obs = originals.obs
stream = originals.stream
OUT = issue.masks.ROOT.parent / "residual.json"


@njit(cache=True)
def check(q, r, same, flags):
    """The mass window and size constraints are necessary conditions only."""
    seen = exact = 0
    for i in range(len(q.pmz)):
        a, b = q.off[i], q.off[i + 1]
        if a == b:
            continue
        low = np.searchsorted(r.pmz, q.pmz[i] - native.PREC - 1e-9)
        high = np.searchsorted(r.pmz, q.pmz[i] + native.PREC + 1e-9, side="right")
        seen += high - low
        for j in range(low, high):
            if len(same) and same[i] == j:
                continue
            c, d = r.off[j], r.off[j + 1]
            delta = abs(q.pmz[i] - r.pmz[j])
            if b - a != d - c and (
                min(d - c, b - a) < native.PROCESSED_MIN_PEAKS or delta > native.SUBSET_PREC_TOL
            ):
                continue
            x, y = q.mz[a:b], q.power[a:b]
            u, v = r.mz[c:d], r.power[c:d]
            exact += 1
            if native.directed(x, u, y, v, delta) or native.directed(u, x, v, y, delta):
                flags[j] |= 1 if q.mode[i] == r.mode[j] else 2
    return seen, exact


def roster(peaks, owners):
    approved = issue.census()
    source = issue.masks.source
    path = source.ROOT
    proof = json.loads(source.file(path / "receipt.json", issue.masks.PIN).read_text())
    require(proof["scope"] == source.manifest(), "wrong physical release")
    reviewed = pl.read_parquet(source.file(path / "positions.parquet", proof["rows"]))
    siblings = reviewed.filter(pl.col("group").is_in(approved["group"].unique().implode()))
    active = siblings["scan"].to_numpy()
    aliases = siblings["event"].to_numpy()
    unique, first = np.unique(aliases, return_index=True)
    require(
        int(active.min()) >= stream.PREFIX
        and np.array_equal(owners[active], siblings["mol_id"].to_numpy())
        and np.array_equal(np.flatnonzero(np.isin(owners, owners[active])), active)
        and np.array_equal(
            np.sort(siblings.filter("verified")["scan"].to_numpy()), np.sort(approved["scan"].to_numpy())
        )
        and np.isin(unique, active).all()
        and len(active) == len(np.unique(active)),
        "incomplete assignment family",
    )
    order = np.argsort(peaks.pmz[unique], kind="stable")
    codes = np.argsort(order)[np.searchsorted(unique, aliases)]
    chosen = unique[order]
    groups = siblings["group"].to_numpy()[first[order]]
    off = peaks.off
    require(
        np.array_equal(peaks.pmz[chosen[codes]], peaks.pmz[active])
        and np.array_equal(peaks.mode[chosen[codes]], peaks.mode[active])
        and (peaks.mode[active] == 1).all()
        and source._exact(active, chosen[codes], off, peaks.mz, peaks.power).all(),
        "incorrect acquisition collapse",
    )
    ineligible = np.full(len(owners), -1, np.int32)
    ineligible[active] = codes
    width = off[chosen + 1] - off[chosen]
    dest = np.r_[0, width.cumsum(dtype=np.int64)]
    source_key = np.arange(dest[-1]) + np.repeat(off[chosen] - dest[:-1], width)
    candidates = obs.verify(
        obs.Peaks(peaks.pmz[chosen], peaks.mode[chosen], dest, peaks.mz[source_key], peaks.power[source_key])
    )
    return candidates, ineligible, groups


def run(scope):
    require(not OUT.exists(), "already audited")
    verified = json.loads(originals.prior.custody.bound(stream.ROOT / "bounded.json", originals.BOUNDED))
    require(verified["producer"] == sha(stream.__file__), "changed source reader")
    index, known = stream.locations()
    pmz, mode = obs.raw_axis()
    stored, owner = obs.physical()
    seen = index >= 0
    require(
        np.array_equal(np.diff(stored.off)[: stream.PREFIX], known)
        and np.array_equal(mode[seen], stored.mode[index[seen]])
        and np.array_equal(pmz[seen], stored.pmz[index[seen]]),
        "unmatched public rows",
    )
    candidate, same, groups = roster(stored, owner)
    flags = np.zeros((3, len(groups)), np.uint8)
    t = process_time()
    native_work = check(stored, candidate, same, flags[0])
    print("Native", native_work, int((flags[0] > 0).sum()), process_time() - t, flush=True)
    counts = np.zeros((2, 3), np.int64)
    empty = np.empty(0, np.int32)
    stat = stream.raw.RAW.stat()
    for first, batch in stream.batches():
        s = slice(first, first + len(batch))
        for changed, _, projected in originals.projections(batch, index[s], known, pmz[s], mode[s]):
            counts[int(changed)] += (
                len(projected.pmz),
                *check(projected, candidate, empty, flags[1 + int(changed)]),
            )
    require(
        stream.raw.RAW.stat() == stat
        and counts[1, 0] == verified["counts"]["changed"]
        and counts[0, 0] >= stream.TOTAL - stream.PREFIX,
        "truncated raw views",
    )
    result = dict(
        siblings=int((same >= 0).sum()),
        events=len(groups),
        groups=len(np.unique(groups)),
        native=native_work,
        omitted=counts[0].tolist(),
        changed=counts[1].tolist(),
        contacts=(flags > 0).sum(1).tolist(),
        opposite=((flags & 2) > 0).sum(1).tolist(),
        touched=len(np.unique(groups[flags.any(0)])),
    )
    doc = dict(
        role="isolated_multiplex_custody",
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
        approval=issue.view.APPROVAL,
        inputs=issue.masks.PIN,
        stream=originals.BOUNDED,
        producer=sha(__file__),
        modules={x.__name__: sha(x.__file__) for x in (native, obs, issue, originals)},
        result=result,
        usage=usage.process(),
        cost=scope.report(),
    )
    with OUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUT), result, usage.process())


if __name__ == "__main__":
    with usage.Scope() as budget:
        run(budget)
    print(budget.report())
