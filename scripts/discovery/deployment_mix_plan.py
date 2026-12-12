"""Address two isolated observations on a single, authenticated physical graph axis."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import (
    cleavage_base,
    cleavage_fit,
    deployment_inputs,
    deployment_release,
    ion_bridge,
    ion_bridge_issue,
    ion_bridge_release,
    ion_two_cut,
    rel_ions,
    rel_issue,
    rel_reader_data,
    rel_site_inputs,
)
from scripts.discovery import deployment_menu_labels as supplemental_labels
from scripts.discovery import deployment_mix_schedule as mixing
from scripts.discovery import deployment_path as path
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def fit():
    """Exact 39151 inputs, reusing each verified owner, coordinate and event axis once."""
    menu = rel_issue.load_fit()
    ions = rel_ions.load_fit()
    sites = rel_site_inputs.load("fit")
    rel_reader_data.check("fit", menu, ions, sites)
    sid = np.unique(menu.sid)
    require(
        sid[0] == -1 and len(sid) == len(sites.unique) and np.array_equal(sid[sites.index], menu.sid),
        "wrong fit drawing axis",
    )
    root = ion_bridge.ROOT / "fit"
    require(root.resolve() == root.absolute(), "bad fit geometry path")
    first = ion_bridge_issue._open(
        root, ion_bridge_release.FIT, ion_bridge_issue._header("fit"), sid, sites.index, ions.values
    )
    two = ion_two_cut.load("fit", first)
    offsets = cleavage_base._open(cleavage_base.ROOT, cleavage_base.pin("fit"), menu)
    target = np.frombuffer(
        rel_issue._read(cleavage_fit.TARGET, cleavage_fit.TARGET_SHA, len(sites.index)), np.uint8
    )
    return path.Inputs(menu, ions, sites.unique, first, two, offsets, offsets.sha256), target.astype(np.int64)


def supplement(path_pin, label_pin):
    x = path.load(path_pin)
    labels = supplemental_labels.load(label_pin, x.menu.sha256, proposals=x.menu)
    return x, labels.target


def lengths(off, rows):
    return off[rows + 1] - off[rows]


def offsets(sizes):
    flat = sizes.ravel()
    require((flat >= 0).all() and flat.sum(dtype=np.int64) < 2**31, "unrepresentable mixed span")
    out = np.empty(1 + len(flat), np.int32)
    out[0] = 0
    np.cumsum(flat, dtype=np.int32, out=out[1:])
    return out


def shared(left, right, picks):
    """Resolve drawing IDs only. Never join event or measurement axes across populations."""
    mapping = []
    used = []
    for x, rows in zip((left, right), picks, strict=True):
        count = len(x.bridge.sid)
        require(x.bridge.sid[0] == -1 and (np.diff(x.bridge.sid) > 0).all(), "unordered physical menu")
        mask = np.zeros(count, bool)
        mask[0] = True
        mask[x.bridge.index[rows]] = True
        used.append(np.flatnonzero(mask))
        mapping.append(np.full(count, -1, np.int32))
    a, b = used
    ids = left.bridge.sid[a]
    found = np.searchsorted(ids, right.bridge.sid[b]).clip(max=len(a) - 1)
    same = ids[found] == right.bridge.sid[b]
    extra = b[~same]
    mapping[0][a] = np.arange(len(a), dtype=np.int32)
    mapping[1][b[same]] = found[same]
    mapping[1][extra] = len(a) + np.arange(len(extra), dtype=np.int32)
    # The supplement reuses the FIT geometry by construction. Its authenticated
    # local ordinals must still agree, including disconnected/zero-fragment rows.
    for src in np.array_split(np.flatnonzero(same), max(1, int(same.sum()) // 65536)):
        i, j = a[found[src]], b[src]
        require(
            np.array_equal(left.bridge.whole[i], right.bridge.whole[j])
            and np.array_equal(lengths(left.bridge.cut_off, i), lengths(right.bridge.cut_off, j))
            and np.array_equal(lengths(left.two.ring_off, i), lengths(right.two.ring_off, j))
            and np.array_equal(left.two.exposure[i], right.two.exposure[j]),
            "ambiguous shared physical drawing",
        )
    index = np.concatenate(
        [m[x.bridge.index[rows]] for x, m, rows in zip((left, right), mapping, picks, strict=True)]
    )
    require((index >= 0).all() and index.max() < len(a) + len(extra), "unaddressed physical slots")
    return index, (a, extra), int(same.sum()) - 1


@dataclass(frozen=True, slots=True, eq=False)
class Layout:
    # Every placement keeps its original role-local event ordinal. Only
    # sites, boundary coordinates and per-drawing roots can be shared.
    index: np.ndarray
    picks: tuple
    draws: tuple
    repeated: int
    cut_off: np.ndarray
    ring_off: np.ndarray
    c_off: np.ndarray
    r_off: np.ndarray
    h_off: np.ndarray
    e_off: np.ndarray
    costs: np.ndarray

    def bytes(self):
        n, k = self.index.shape
        # The store accounting includes both priors and all packer
        # prefixes. Trainer-only data add target and population tag.
        return (
            path.capacity(
                n,
                k,
                len(self.cut_off) - 1,
                int(self.cut_off[-1]),
                int(self.ring_off[-1]),
                int(self.h_off[-1]),
                int(self.e_off[-1]),
            )
            + 12 * n
        )


def layout(inputs, picks):
    require(len(picks) == len(inputs) == 2 and sum(map(len, picks)) > 0, "missing active training rows")
    index, draws, repeated = shared(*inputs, picks)
    width = index.shape[1]

    def inventory(select):
        size = np.concatenate([lengths(select(x), take) for x, take in zip(inputs, draws, strict=True)])
        return offsets(size), offsets(size[index])

    def incidence(select):
        return offsets(
            np.concatenate(
                [np.diff(select(x)).reshape(-1, width)[rows] for x, rows in zip(inputs, picks, strict=True)]
            )
        )

    raw, c = inventory(lambda x: x.bridge.cut_off)
    ring, r = inventory(lambda x: x.two.ring_off)
    h = incidence(lambda x: x.bridge.hit_off)
    e = incidence(lambda x: x.two.off)
    costs = np.stack([np.diff(ptr[::width]) for ptr in (c, h, r, e)], axis=-1).astype(np.int64)
    require(
        3 * int(ring[-1]) < 2**31 and 3 * int(raw[-1]) < 2**31 and np.all((index > 0).sum(1) <= width),
        "invalid static mixed geometry",
    )
    return Layout(index, picks, draws, repeated, raw, ring, c, r, h, e, costs)


def composition(left, right, picks):
    """Read registered formulas without custody labels, including wholly unavailable menus."""
    bank = left.menu.bits.bank
    meta = json.loads(deployment_inputs.read(deployment_inputs.ROOT / "receipt.json", deployment_release.SHA))
    n = meta["geometry"][0]
    require(
        meta["policy"] == path.source.POLICY
        and np.array_equal(right.owners, deployment_inputs.OFFSET + np.arange(n, dtype=np.uint32)),
        "missing approved formula provenance",
    )
    raw = deployment_inputs.read(deployment_inputs.ROOT / "formula", meta["files"]["formula"], n * 16 * 2)
    formula = np.frombuffer(raw, "<i2").reshape(n, 16)
    require((formula >= 0).all() and (bank.formula >= 0).all(), "negative formula count")
    merged = np.vstack((bank.formula[bank.group[picks[0]]], formula[picks[1]])).astype(np.uint16)
    merged.flags.writeable = False
    return merged


@dataclass(frozen=True, slots=True, eq=False)
class Prepared:
    inputs: tuple
    targets: np.ndarray
    composition: np.ndarray
    slots: Layout
    plan: mixing.Plan
    proof: dict


def prepare(
    path_pin,
    label_pin,
    *,
    epochs=4,
    batch=128,
    fit_weight=1.0,
    supplement_weight=1.0,
    fit_weights=None,
    supplement_weights=None,
    include_inactive=False,
):
    require(type(include_inactive) is bool, "invalid conditional policy")
    if grant() >= 2:
        # Inputs are independent immutable releases. Hash both complete
        # inventories concurrently before sharing any drawing address.
        with ThreadPoolExecutor(max_workers=1) as background:
            pending = background.submit(supplement, path_pin, label_pin)
            left, y = fit()
            right, z = pending.result()
    else:
        left, y = fit()
        right, z = supplement(path_pin, label_pin)
    require(
        left.menu.role == "fit"
        and right.menu.role == path.source.ROLE
        and not np.intersect1d(left.owners, right.owners).size,
        "overlapping training tokens",
    )
    a, wa = mixing.select(left.bridge.index, y, fit_weight, fit_weights, include_inactive)
    b, wb = mixing.select(right.bridge.index, z, supplement_weight, supplement_weights, include_inactive)
    targets = np.r_[y[a], z[b]]
    formula = composition(left, right, (a, b))
    slots = layout((left, right), (a, b))
    rates = np.r_[wa, wb]
    plan = mixing.schedule(slots.costs, len(a), rates, epochs, batch)
    proof = dict(
        **path.source.POLICY,
        schema="casmi.deployment.mix.v1",
        receipt=path_pin,
        labels=label_pin,
        fit_labels=cleavage_fit.TARGET_SHA,
        fit_offset=left.offsets.sha256,
        fit_sites=rel_reader_data.binding("fit")["sites"],
        fit_single=left.bridge.sha256,
        fit_two=left.two.sha256,
        include_inactive=include_inactive,
        orders=[data.sha(a), data.sha(b)],
        all=[len(left), len(right)],
        selected=[len(a), len(b)],
        unreached=[int((t == slots.index.shape[1]).sum()) for t in (y, z)],
        rows=data.sha(targets),
        formula=data.sha(formula),
        rates=data.sha(rates),
        index=data.sha(slots.index),
        unique=len(slots.cut_off) - 2,
        shared=slots.repeated,
        bytes=slots.bytes(),
        epochs=epochs,
        batch=batch,
        counts=list(plan.counts),
        steps=int(plan.valid.shape[1]),
        order=data.sha(plan.order),
        valid=data.sha(plan.valid),
        useful=list(plan.useful),
        cap=list(plan.cap),
        schedule=data.digest(mixing.__file__),
        adapter=data.digest(path.__file__),
        planner=data.digest(__file__),
    )
    return Prepared((left, right), targets, formula, slots, plan, proof)
