"""Apply the production-only 40554 fit to a union of original and new offers.

The first 128 restore columns carry all old products controls. The second
128 hold exactly those additional old full addresses nominated by either
new products policy. Matching a raw slot moves its entire measured K1/K2
incidence and neutral signature. No peak matching runs in this issuer.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import deployment_innovation as train
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_two_channel as k2
from scripts.discovery import path_ladder_issue, path_ladder_release, trajectory_site_fit
from scripts.discovery import regate_innovation as base
from scripts.discovery import selection_depth_inputs as depth
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_regate_supplement_20261212")
ISSUE = ROOT / "issue"
FIT = "4cd1b8a27a039d3f28736182facca14c28c32aa58eefb2b81b1bfccb84c01de7"
MODELS = ("scalar", "dual")
ROLES = base.ROLES
context = base.context
reader = base.reader
WIDTH = reader.support.WIDTH


def binding():
    require(
        train.ARMS == MODELS and train.BATCH == WIDTH == 128 and train.base is base.training,
        "changed architecture or objective",
    )
    return dict(
        **base.reference.BOUNDS,
        schema="casmi.discovery.supplement-response.v1",
        fit=FIT,
        trainer=train.binding(),
        previous=base.binding(),
        roles=list(ROLES),
        models=list(MODELS),
        origin=resolve.PIN,
        issuer=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (
                base,
                reader,
                train,
                k2,
                resolve,
                path_ladder_issue,
                path_ladder_release,
                trajectory_site_fit,
                depth,
                depth.parity,
            )
        },
    )


def constants():
    doc = train.deployment_repeat.read(train.ROOT / "fit", FIT)
    require(doc["binding"] == train.binding() and doc["profile"] is False, "wrong production fit")
    values = {k: doc["reports"][k]["calibration"] for k in MODELS}
    require(
        all(0 <= a <= 1 and 0 <= b <= 1 and sigma == 0 for a, b, sigma in values.values()),
        "wrong fitted calibration",
    )
    return values


def additional(lookups):
    """Only nominations in either refit's products menu can request old full scores."""
    shape = lookups[reader.ARMS[1]]["products"].shape
    requested = np.zeros(shape, bool)
    width = shape[-1]
    for arm in reader.ARMS[1:]:
        codes = lookups[arm]["products"]
        i, j = np.nonzero(codes <= -2 - width)
        columns = -2 - width - codes[i, j]
        require((columns < width).all(), "bad alternate physical address")
        requested[i, columns] = True
    return requested


def join_positions(products, full, requested):
    width = products.source.index.shape[1]
    require(
        requested.shape == full.source.index.shape == products.source.index.shape
        and requested.dtype == bool
        and not np.any(requested & (full.source.index == 0)),
        "unavailable alternate measurement",
    )
    active = (full.position >= 0) & requested.ravel()[full.position]
    rows = active.any(1)
    selected = active[rows]
    source = np.flatnonzero(active)
    require(len(source) == int(requested.sum()), "different alternate offer count")
    layout = np.column_stack([products.source.index, np.where(requested, full.source.index, 0)])
    # The same owner's original and supplemental columns must be disjoint.
    i, j = np.nonzero(layout)
    packed = (i.astype(np.int64) << 32) + layout[i, j]
    require(len(np.unique(packed)) == len(packed), "duplicate projected physical measurement")
    p = products.position
    q = full.position[rows]
    pos = np.vstack(
        (np.where(p >= 0, p + (p // width) * width, -1), np.where(selected, q + (q // width + 1) * width, -1))
    )
    idx = np.vstack((products.index, np.where(selected, full.index[rows], 0)))
    require(
        np.array_equal(pos >= 0, idx > 0)
        and np.array_equal(layout.ravel()[pos[idx > 0]], idx[idx > 0])
        and np.array_equal(np.sort(pos[pos >= 0]), np.flatnonzero(layout)),
        "incomplete old source mapping",
    )
    return layout, rows, selected, source, pos, idx


def offsets(length):
    return np.r_[np.int32(0), length.cumsum(dtype=np.int32)]


def append_hits(old, new, selected, source):
    lo, h0, z0 = old
    hi, h1, z1 = new
    width, take = depth.parity.gather(hi, source)
    ext = np.zeros(selected.shape, np.int32)
    ext[selected] = width
    result = np.r_[lo, lo[-1] + ext.ravel().cumsum(dtype=np.int32)]
    hits = np.concatenate((h0, h1[take]))
    iso = np.concatenate((z0, z1[take]))
    require(
        result[-1] == len(hits) == len(iso) and np.all(np.diff(result) >= 0), "misaligned measured incidence"
    )
    return result, hits, iso


def archived(role, requested):
    """Mount each measured owner once and gather the omitted old offers by local address."""
    views = resolve.load(role)
    p, f = views["products"], views["full"]
    require(
        np.array_equal(p.source.owners, f.source.owners)
        and np.array_equal(p.source.values, f.source.values)
        and np.array_equal(p.sid, f.sid)
        and np.array_equal(p.cut_off, f.cut_off)
        and np.array_equal(p.cuts, f.cuts)
        and np.array_equal(p.sites, f.sites)
        and np.array_equal(p.whole, f.whole)
        and np.array_equal(p.mask, f.mask),
        "unmatched physical archive",
    )
    one, two = (k2.load(role, policy, bridge=views[policy]) for policy in reader.POLICIES)
    require(
        all(
            np.array_equal(getattr(one, k), getattr(two, k))
            for k in ("ring_off", "ring", "group", "exposure")
        ),
        "unaligned second boundary inventory",
    )
    layout, rows, sel, source, pos, idx = join_positions(p, f, requested)
    raw = replace(
        p.source, index=layout, scores=None, native=None, groups=None, policy="products+alternate", menu=""
    )
    hit_off, hits, iso = append_hits(
        (p.hit_off, p.hits, p.isotope), (f.hit_off, f.hits, f.isotope), sel, source
    )

    def join(name):
        return np.concatenate([getattr(p, name), getattr(f, name)[rows]])

    v = replace(
        p,
        source=raw,
        owner=join("owner"),
        index=idx,
        position=pos,
        values=join("values"),
        channel=join("channel"),
        heavy=join("heavy"),
        hit_off=hit_off,
        hits=hits,
        isotope=iso,
    )
    data = append_hits((one.off, one.hits, one.isotope), (two.off, two.hits, two.isotope), sel, source)
    k = k2._wrap(v, one, *data)
    i, j = np.nonzero(requested)
    witness = depth.signature(f, two, i, j)
    require(
        depth.signature(v, k, i, j + WIDTH) == witness and np.array_equal(v.restore(idx), layout),
        "misaligned secondary evidence",
    )
    del two
    keys = getattr(path_ladder_release, role.upper())
    a, m = path_ladder_issue.columns(role, "products", keys, p)
    b, z = path_ladder_issue.columns(role, "full", keys, f)
    require(m == z, "independent neutral dictionaries")
    ao, bo = a.read()[0], b.read()[0]
    off = offsets(np.diff(f.cut_off)[f.index.ravel()])
    _, take = depth.parity.gather(off, source)
    alias = np.concatenate([ao, bo[take]])
    require(
        len(alias) == np.diff(v.cut_off)[idx].sum() and alias.min() >= 0 and alias.max() < m.shape[0],
        "incomplete transition addresses",
    )
    stats = dict(
        owners=sha(p.source.owners),
        p_sid=sha(p.sid[p.source.index]),
        f_sid=sha(f.sid[f.source.index]),
        index=sha(layout),
        ordered=sha(v.sid[layout]),
        selected=sha(requested),
        products=int(np.count_nonzero(p.source.index)),
        extra=len(source),
        profiles=len(v.index),
        k1=len(v.hits),
        k2=len(k.hits),
        alias=sha(alias),
        witness=witness,
    )
    return v, k, alias, m, p, stats


def measure(role, requested, nets):
    start = perf_counter()
    v, k, alias, column, p, report = archived(role, requested)
    t = reader.path_reader_fit.Physical(v, k, v.sites)
    trajectory_site_fit.activate(t, role, sid=sha(v.sid))
    doc, fields = reader.path_scan_table.columns(role)
    reader.path_scan_table._virtual(doc, p, role, "products")
    require(
        np.array_equal(v.values[:, :, :6], v.source.values[v.owner, :, :6])
        and np.array_equal(v.values[:, :, 7:], v.source.values[v.owner, :, 7:]),
        "wrong retained carrier",
    )
    t.scan_context = reader.path_scan_table._mount(fields["features"], t.peaks.device, v.owner)
    library = reader.path_ladder_virtual
    t.ladder = library.ladder.Ladder(
        t.store, torch.from_numpy(alias).cuda(), library._mount([column], t.peaks.device).view(-1, 2, 32)
    )
    library.attach(t, role, p)
    t.exposure = reader.internal_loss.cache(t.peaks)
    del k, p
    torch.cuda.synchronize()
    staged = perf_counter()
    all_values = base.project(v, t, nets)
    report.update(
        stage_s=staged - start, forward_s=perf_counter() - staged, shape=list(t.cap), prices=sha(all_values)
    )
    print(
        role,
        report["products"],
        report["extra"],
        report["profiles"],
        report["stage_s"],
        report["forward_s"],
        usage.process(),
        flush=True,
    )
    return all_values, report


def split(values):
    require(
        values.shape[0] == len(MODELS)
        and values.shape[2] == 2 * WIDTH
        and values.dtype == np.float32
        and np.isfinite(values).all(),
        "malformed old offer prices",
    )
    return {"products": values[:, :, :WIDTH], "full": values[:, :, WIDTH:]}


def projection(nets):
    """Reuse the exact signed layout and first original sentinel used by 40469."""
    start = perf_counter()
    v, k, owner, slot, address, audit, fields = context.load(reader.CONTEXT)
    t = reader.assemble(v, k, owner, audit, fields)
    rows, cols = np.nonzero(slot >= 0)
    require(np.array_equal(slot[rows, cols], np.arange(len(rows))), "unordered extension")
    request = dict(owner=owner[rows], sid=v.sid[v.source.index[rows, cols]], sentinel=audit["sentinel"])
    del k, fields, audit
    torch.cuda.synchronize()
    staged = perf_counter()
    request["effect"] = np.ascontiguousarray(base.project(v, t, nets)[:, rows, cols])
    report = dict(
        requests=len(rows),
        stage_s=staged - start,
        forward_s=perf_counter() - staged,
        shape=list(t.cap),
        prices=sha(request["effect"]),
    )
    print("extension", report, usage.process(), flush=True)
    return request, report, address


@torch.no_grad()
def issue(scope):
    proof = binding()
    require(
        not ISSUE.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == proof["previous"]["workspace"],
        "occupied release or wrong compute mode",
    )
    train.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    calibration = constants()
    nets = train.models(FIT)
    require(tuple(nets) == MODELS, "changed deployed models")
    new, stats, address = projection(nets)
    original, records, tables = {}, {}, {}
    for role in ROLES:
        values, records[role] = measure(role, additional(address[role]), nets)
        tables[role] = values
        original[role] = split(values)
    checks = base.check(new, original, len(MODELS))
    require(proof == binding() and torch.are_deterministic_algorithms_enabled(), "changed production issuer")
    print("checks", checks, flush=True)
    context.publish(
        ISSUE,
        proof,
        new | tables,
        calibration=calibration,
        checks=checks,
        extension=stats,
        old=records,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )


def load(pin, orders):
    doc = context.receipt(ISSUE, pin)
    require(doc["binding"] == binding() and constants() == doc["calibration"], "changed production prices")
    arrays = context.packet(ISSUE, doc)
    previous = {role: split(arrays.pop(role)) for role in ROLES}
    require(base.check(arrays, previous, len(MODELS)) == doc["checks"], "different physical controls")
    shift = 0
    for role in ROLES:
        n = reader.support.SIZES[role]
        owner, _, _, lookup = reader.support.index_role(orders[role], n, shift)
        shift += len(owner)
        valid = additional(lookup)
        slots = orders[role]["structure"][0]
        p, f = slots["products"], slots["full"]
        proof = doc["old"][role]
        require(
            sha(valid) == proof["selected"]
            and sha(p.sid) == proof["p_sid"]
            and sha(f.sid) == proof["f_sid"]
            and sha(np.column_stack((p.sid, np.where(valid, f.sid, -1)))) == proof["ordered"]
            and not previous[role]["full"][:, ~valid].any()
            and not previous[role]["products"][:, ~p.valid].any(),
            "missing alternate physical prices",
        )
    return base.restore(orders, arrays, previous, MODELS), doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
    print(scope.report(), flush=True)
