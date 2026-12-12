"""Index signed FIT bridge witnesses by donor peak. Reuse exact physical menu occurrences."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    analog_memory_issue,
    counterjoin_pairs,
    fit_projection,
    ion_bridge_graph,
    ion_bridge_match,
    ion_bridge_release,
    panel_targets_issue,
    rel_ions,
    rel_site_inputs,
    rel_sites,
    rel_sites_release,
)
from scripts.discovery import (
    ion_bridge as bridge,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_issue.ROOT / "donors"


def contract():
    return dict(
        schema="casmi.discovery.analog-donor.v1",
        fit=fit_projection.RECEIPT_SHA,
        drawing=counterjoin_pairs.PIN,
        ions=rel_ions.FIT,
        menu=ion_bridge_release.FIT,
        sites=rel_sites_release.FIT,
        producer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                counterjoin_pairs,
                bridge,
                ion_bridge_graph,
                ion_bridge_match,
                rel_site_inputs,
                rel_sites,
                panel_targets_issue,
            )
        },
        allow_evaluation=False,
        allow_promotion=False,
    )


def join(n, parts):
    """Join disjoint gathers of an identical ragged column family in physical ordinal order."""
    sizes = np.full(n, -1, np.int32)
    for rows, source, off, _ in parts:
        require(np.all(sizes[rows] == -1) and len(rows) == len(source), "crossed partitions")
        sizes[rows] = off[source + 1] - off[source]
    require((sizes >= 0).all() and sizes.sum() < 2**31, "missing rows or overflow")
    starts = np.zeros(n + 1, np.int32)
    sizes.cumsum(out=starts[1:])
    out = [np.empty((starts[-1], *z.shape[1:]), z.dtype) for z in parts[0][-1]]
    for rows, source, off, columns in parts:
        count = sizes[rows]
        idx = np.repeat(np.arange(len(rows)), count)
        relative = np.arange(len(idx)) - (count.cumsum() - count)[idx]
        src = off[source[idx]] + relative
        dest = starts[rows[idx]] + relative
        for z, x in zip(out, columns, strict=True):
            z[dest] = x[src]
    return starts, out


def by_peak(n, off, hits):
    owner = np.repeat(np.arange(n, dtype=np.int32), np.diff(off))
    pos = rel_ions.PEAKS * owner + hits[:, 0]
    require(len(pos) == len(hits) and (hits[:, 0] < rel_ions.PEAKS).all(), "bad donor peak")
    counts = np.bincount(pos, minlength=rel_ions.PEAKS * n)
    starts = np.zeros(len(counts) + 1, np.int32)
    counts.cumsum(out=starts[1:])
    return starts, hits[np.argsort(pos, kind="stable")]


def gather():
    source = counterjoin_pairs.load()
    owners = source["owners"]
    rows = source["rows"].astype(np.int32)
    n = len(owners)
    require(
        n == 70902
        and data.sha(owners) == fit_projection.OWNERS_SHA
        and (rows >= 0).all()
        and np.array_equal(rows, source["rows"])
        and len(np.unique(rows)) == n,
        "wrong donor inventory",
    )
    del source
    released = bridge.load("fit")
    sites = rel_site_inputs.load("fit")
    require(np.array_equal(released.index, sites.index), "bridge and topology axes differ")
    address = np.minimum(np.searchsorted(released.sid, rows), len(released.sid) - 1)
    seen = released.sid[address] == rows
    covered = np.flatnonzero(seen)
    own, slot = np.nonzero(seen[:, None] & (released.index == address[:, None]))
    missing = np.flatnonzero(~seen)
    elsewhere = np.setdiff1d(covered, own, assume_unique=True)
    stats = dict(covered=len(covered), own=len(own), missing=len(missing), rematch=len(elsewhere))
    print("Drawing incidence", stats, flush=True)
    whole = np.empty((n, 24), np.uint8)
    graph = np.empty((n, *sites.unique.shape[1:]), np.uint8)
    unique = address[covered]
    whole[covered] = released.whole[unique]
    graph[covered] = sites.unique[unique]
    groups = [(covered, unique, released.cut_off, (released.cuts, released.mask))]
    evidence = [(own, own * released.index.shape[1] + slot, released.hit_off, (released.hits,))]
    if len(elsewhere):
        limits, spans = ion_bridge_match.block(
            address[elsewhere, None].astype(np.int32), released.values[elsewhere], released
        )
        evidence.append((elsewhere, np.arange(len(elsewhere)), limits, (spans,)))
    if len(missing):
        # This raw drawing is absent from the fitting menu. It may be a
        # different tautomer from a visible key. Never borrow the other graph.
        record = SimpleNamespace(owners=owners, pairs=fit_projection.fit_rows())
        spellings, keys = panel_targets_issue._source(record)
        require(data.sha(keys.to_numpy().astype("S14")) == fit_projection._binding()["keys"], "changed keys")
        missing = missing[np.argsort(rows[missing])]
        absent = rows[missing]
        extra = bridge.build(
            absent[:, None],
            released.values[missing],
            names=spellings[missing],
            stats=stats,
        )
        require(np.array_equal(extra.sid[1:], absent), "misordered extra drawings")
        graph[missing] = rel_sites.read(absent)
        whole[missing] = extra.whole[1:]
        groups.append((missing, extra.index[:, 0], extra.cut_off, (extra.cuts, extra.mask)))
        evidence.append((missing, np.arange(len(missing)), extra.hit_off, (extra.hits,)))
    cut_off, (cuts, masks) = join(n, groups)
    hit_off, (hits,) = join(n, evidence)
    peak_off, packed = by_peak(n, hit_off, hits)
    require(
        (whole[:, 5] > 0).all()
        and np.array_equal((graph[:, :, 0] > 0).sum(1), np.minimum(graph.shape[1], whole[:, 5]))
        and (np.repeat(np.diff(cut_off), np.diff(hit_off)) > hits[:, 1]).all(),
        "misaligned donor graph, cuts or peaks",
    )
    stats.update(cuts=len(cuts), hits=len(hits), over48=int((whole[:, 5] > 48).sum()))
    return dict(
        owners=owners,
        rows=rows,
        whole=whole,
        sites=graph,
        cut_off=cut_off,
        cuts=cuts,
        mask=masks,
        peak_off=peak_off,
        hits=packed,
    ), stats


def build(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "refusing to replace donor projection")
    arrays, stats = gather()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez(stage / "anchors.npz", **arrays)
        doc = dict(
            header=contract(),
            arrays=data.digest(stage / "anchors.npz"),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Donors", data.digest(ROOT / "receipt.json"), stats)


def load(pin):
    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"anchors.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "unsafe donor projection",
    )
    raw = (ROOT / "receipt.json").read_bytes()
    require(data.sha(np.frombuffer(raw, np.uint8)) == pin, "changed donor projection")
    doc = json.loads(raw)
    require(doc["header"] == contract(), "different donor protocol")
    archive = (ROOT / "anchors.npz").read_bytes()
    require(data.sha(np.frombuffer(archive, np.uint8)) == doc["arrays"], "different donor archive")
    with np.load(io.BytesIO(archive), allow_pickle=False) as arrays:
        return SimpleNamespace(**dict(arrays))


if __name__ == "__main__":
    with usage.Scope() as scope:
        build(scope)
    print(usage.process(), scope.report())
