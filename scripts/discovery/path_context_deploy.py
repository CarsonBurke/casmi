"""One mixed physical reader. Attach only to a verified deployment plan.

Rows.ids addresses both the physical scans (through a virtual owner map)
and the K1 occurrence column. A shared drawing never shares observations.
The source proof remains unchanged.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi.compile_cache import grant
from scripts.discovery import (
    deployment_mix,
    path_archive,
    path_ladder_virtual,
    path_scan_virtual,
)
from scripts.discovery import path_context_deploy_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "f2538bda4c5468840e9065528e346d2582f9efd5e55af0adef5545ea2de00fee"
ACTIVE = 63190
# 40291 on the deployment-only physical plan. Bind just the ordered evidence
# and selected placement hashes, independent of schedule and targets.
ORDER = dict(
    picks=[
        "8e1d2e8ba1f54c56dbae71620d0f4aae13e3e05496b7288ee7fc642679413929",
        "54f710b7bf167132fec63a6984e574fc1b1199840eed3ed1325c5fb677223479",
    ],
    ordered=[
        "a42d1bfb88059e764c994273a578b4f276af2681d4ff982ee9a31abcf418f1a6",
        "e4ceef03f7650ba1fc585e4f078d5950362c04c1ff7517db69cadd2e16f3fd7d",
    ],
    index="d6071e1613d18041684d2e2c4f9675816c15cd94953bbceea59ff4e30efb6a62",
)
DEPENDENCIES = tuple(
    dict.fromkeys(
        (
            issue,
            *issue.SOURCES,
            path_archive,
            path_ladder_virtual,
            *path_ladder_virtual.DEPENDENCIES,
            path_scan_virtual,
            *path_scan_virtual.DEPENDENCIES,
            deployment_mix,
            deployment_mix.drawings,
        )
    )
)


def _columns():
    """Authenticate recipes before any staging. Read only consumed fields."""
    path = issue.ROOT / "issue"
    doc = path_archive._receipt(path, PIN, issue.binding())
    current = path_archive._columns("deploy", path, issue.layout(doc), doc["files"])
    primary = path_ladder_virtual.primary
    all_counts = path_archive._receipt(primary.ROOT, path_ladder_virtual.PRIMARY, primary.binding())
    counts = path_archive._columns(
        "primary",
        primary.ROOT,
        {k: ("u1", (v["cuts"],)) for k, v in all_counts["roles"].items()},
        all_counts["files"],
    )
    raw = issue.fit()
    aliases = path_archive._columns(
        "ladder",
        path_ladder_virtual.issue.ROOT / "issue",
        dict(alias=("<i4", (raw["occurrences"],)), moments=("u1", (raw["new"], 2, 32))),
        raw["files"],
    )
    ladder = path_ladder_virtual.ladder
    _, initial = ladder._fit(ladder.physical.binding("fit"))
    scan, fields = path_scan_virtual.scan.columns("fit")
    base, _ = path_scan_virtual.fit_routes_bridge._manifest(raw["binding"]["bridge"])
    require(
        initial.shape[0] == raw["levels"]
        and raw["levels"] + raw["new"] == doc["prefix"]
        and scan["binding"]["ions"] == base["binding"]["ions"] == raw["binding"]["ions"]
        and all_counts["binding"]["source"]["cross"] == raw["binding"]["bridge"]
        and doc["owners"] == issue.N
        and raw["virtual"] == base["size"]["v"],
        "different physical context releases",
    )
    columns = {
        "fit_count": next(c for c in counts if c.path.name == "cross"),
        "fit_scan": fields["features"],
        "fit_alias": aliases[0],
        "fit_new": aliases[1],
        "fit_old": initial,
    }
    columns.update({c.path.name: c for c in current if c.path.name != "retained"})
    return doc, base, raw, columns


def _same(tensor, array, step):
    """Include resident validation in the mount, bounded even for 154k scans."""
    if tensor.shape != array.shape or torch.from_numpy(np.empty(0, array.dtype)).dtype != tensor.dtype:
        return False
    return all(
        np.array_equal(tensor[t : t + step].detach().cpu().numpy(), array[t : t + step])
        for t in range(0, len(array), step)
    )


def _intervals(b):
    lengths = np.diff(b.cut_off)[b.index]
    n = lengths.sum(axis=1, dtype=np.int64)
    require(n.sum() < 2**31, "too many occurrence addresses")
    return np.r_[np.int32(0), n.cumsum(dtype=np.int32)]


def _verify(table, plan, doc, base, raw, physical):
    x, y = (part.bridge for part in plan.inputs)
    slots = plan.slots
    fit, picks = slots.picks
    n = physical + ACTIVE
    end = raw["virtual"] + ACTIVE
    expected = dict(
        **issue.POLICY,
        affected_by_contact=True,
        menu=raw["binding"]["menu"],
        paths=raw["binding"]["paths"],
        receipt=doc["binding"]["path"],
        n=n,
        virtual=end,
    )
    require(
        all(table.proof.get(k) == v for k, v in expected.items())
        and [data.sha(item) for item in slots.picks] == ORDER["picks"]
        and [data.sha(item) for item in slots.draws] == ORDER["ordered"]
        and data.sha(slots.index) == ORDER["index"]
        and x.sha256 == raw["binding"]["bridge"]
        and y.sha256 == doc["binding"]["coordinates"]
        and np.array_equal(fit, np.arange(raw["virtual"]))
        and picks.shape == (ACTIVE,)
        and picks.dtype.kind in "iu"
        and picks[0] >= 0
        and picks[-1] < doc["owners"]
        and np.all(picks[1:] > picks[:-1])
        and data.sha(x.owner) == base["files"]["owner"],
        "wrong mixed deployment support",
    )
    axes = doc["axes"]
    for b, off, sid, index, values in (
        (x, base["files"]["cut_off"], base["sid"], base["index"], base["values"]),
        (y, axes["off"], axes["sid"], axes["index"], axes["peaks"]),
    ):
        require(
            b.index.dtype == b.sid.dtype == b.cut_off.dtype == np.int32
            and b.index.shape == (len(b.values), issue.POLICY_WIDTH)
            and b.values.shape == (len(b.values), 96, 16)
            and b.values.dtype == np.float32
            and data.sha(b.cut_off) == off
            and data.sha(b.sid) == sid
            and data.sha(b.index) == index
            and data.sha(b.values) == values,
            "different physical context axis",
        )
    owner = np.r_[x.owner, np.arange(physical, n + 1, dtype=np.int32)]
    start = np.flatnonzero(owner[1:] != owner[:-1]).astype(np.int32) + 1
    start = np.r_[np.int32(0), start]
    router = table.router
    store = table.store
    width = store.width
    require(
        width == issue.POLICY_WIDTH
        and len(start) == n + 1
        and router.pad == end
        and _same(router.start, start[:-1], n)
        and _same(router.length, np.diff(start), n)
        and _same(store.index[:-1], slots.index, 8192)
        and _same(store.raw_off, slots.cut_off, 1 << 21)
        and _same(store.c_off[:-width], slots.c_off, 1 << 21)
        and _same(store.c_off[-width:], np.full(width, slots.c_off[-1], np.int32), width)
        and not store.index[-1].any().item()
        and not table.peaks[-1].any().item()
        and _same(table.peaks[: len(fit)], x.values, 2048)
        and len(table.peaks) == end + 1,
        "different mounted reader or missing terminal",
    )
    for t in range(0, len(picks), 2048):
        part = picks[t : t + 2048]
        require(
            _same(table.peaks[len(fit) + t : len(fit) + t + len(part)], y.values[part], 2048),
            "wrong active context",
        )
    _check_interning((x, y), slots)
    return owner


def _check_interning(sources, slots):
    """Authenticate ordered cuts on both sides of shared chemistry."""
    raw = np.concatenate([b.sid[draw] for b, draw in zip(sources, slots.draws, strict=True)])
    require(len(raw) + 1 == len(slots.cut_off), "wrong merged dictionary")
    start = 0
    width = slots.index.shape[1]
    for b, take in zip(sources, slots.picks, strict=True):
        for i in range(0, len(take), 4096):
            part = take[i : i + 4096]
            low, high = start + i, start + i + len(part)
            old = b.index[part]
            merged = slots.index[low:high]
            lengths = b.cut_off[old + 1] - b.cut_off[old]
            require(
                np.array_equal(raw[merged], b.sid[old])
                and np.array_equal(slots.cut_off[merged + 1] - slots.cut_off[merged], lengths)
                and np.array_equal(np.diff(slots.c_off[low * width : high * width + 1]), lengths.ravel()),
                "changed primary ordering",
            )
        start += len(take)
    require(start == len(slots.index), "incomplete signed order")


def _mount(table, plan, owner, fields, offsets):
    store = table.store
    transfer = deployment_mix.Transfer(store.device)
    picks = plan.slots.picks[1]
    ordered = np.arange(len(fields["fit_scan"]), dtype=np.int32)
    values = transfer.join(
        [
            (fields["fit_scan"], None, ordered),
            (fields["features"], None, picks),
            (np.zeros((1, 96, 48), "<u2"), None, np.array([0])),
        ],
        [len(ordered), len(picks), 1],
    ).view(torch.bfloat16)
    lookup = path_scan_virtual.Lookup(values, torch.from_numpy(owner).to(store.device))
    alias = transfer.gather(
        ((fields["fit_alias"], offsets[0]), (fields["alias"], offsets[1])),
        plan.slots.picks,
        lambda v: v[0],
        lambda v: v[1],
    )
    counts = transfer.gather(
        tuple(
            (v, x.bridge.cut_off)
            for v, x in zip((fields["fit_count"], fields["count"]), plan.inputs, strict=True)
        ),
        plan.slots.draws,
        lambda v: v[0],
        lambda v: v[1],
    )
    pieces = [fields[key] for key in ("fit_old", "fit_new", "moments")]
    moments = transfer.join(
        [(v, None, np.arange(len(v), dtype=np.int32)) for v in pieces], [len(v) for v in pieces]
    )
    ladder = path_ladder_virtual.ladder.Ladder(store, alias, moments)
    primary = path_ladder_virtual.Primary(store, counts)
    return lookup, ladder, primary


def attach(table, planned, *, stats=None):
    """Attach once after the production table is staged. Address all three by rows.ids."""
    started = perf_counter()
    require(not any(hasattr(table, k) for k in ("ladder", "primary", "scan_context")), "already mounted")
    doc, base, raw, columns = _columns()
    with ThreadPoolExecutor(min(grant(), 4)) as pool:
        pending = {k: pool.submit(c.read) for k, c in columns.items()}
        owner = _verify(table, planned, doc, base, raw, columns["fit_scan"].shape[0])
        offsets = tuple(_intervals(part.bridge) for part in planned.inputs)
        fields = {k: f.result()[0] for k, f in pending.items()}
    checked = perf_counter()
    look, ladder, primary = _mount(table, planned, owner, fields, offsets)
    require(
        all(path_archive._identity(col.path.lstat()) == pending[k].result()[2] for k, col in columns.items()),
        "mutated evidence during mount",
    )
    table.scan_context, table.ladder, table.primary = look, ladder, primary
    if stats is not None:
        tensors = (look.values, look.index, ladder.alias, ladder.moments, primary.codes, primary.log)
        stats.update(
            context_verify_s=checked - started,
            context_load_s=perf_counter() - checked,
            context_bytes=sum(t.numel() * t.element_size() for t in tensors),
        )
    return table
