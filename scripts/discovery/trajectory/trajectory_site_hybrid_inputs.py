"""Read only columns that survive the signed event and edge substitution.

The original independent plan and audit were built on unabridged inputs.
Reconstruct their exact plan and compare every hash before returning.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import (
    deployment_coordinates,
    deployment_menu,
    deployment_offsets,
    fit_routes_bridge,
    fit_routes_menu,
    fit_routes_target,
    fit_routes_two,
    path_archive,
    rel_ions,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_deploy_inputs as source
from scripts.discovery import trajectory_site_hybrid_plan as planning
from scripts.discovery.refit_model_data import require

DEPENDENCIES = (
    source,
    deployment_coordinates,
    deployment_menu,
    deployment_offsets,
    fit_routes_menu,
    fit_routes_target,
    fit_routes_two,
    fit_routes_bridge,
    rel_ions,
    rel_site_inputs,
    planning.mix.supplemental_labels,
)
PAIR = ("off", "ring_off", "exposure", "group")
ONE = ("whole", "cut_off", "hit_off", "hits")


def _columns(cols, requested, workers):
    fields = [x for x in cols if x.path.name in requested]
    require(len(fields) == len(requested), "missing compact support")
    fields.sort(key=lambda c: -c.size)
    return fit_routes_two._read(fields, None, workers)[0]


def _check(one, two, cuts, events):
    """Validate native address extents before activating the compressed fields."""
    require(
        one.hit_off[0] == two.off[0] == one.cut_off[0] == one.cut_off[1] == 0
        and two.ring_off[0] == two.ring_off[1] == 0
        and len(one.hit_off) == len(two.off) == one.index.size + 1
        and len(one.cut_off) == len(two.ring_off) == len(one.sid) + 1
        and one.hit_off[-1] == len(one.hits)
        and one.cut_off[-1] == cuts
        and two.off[-1] == events
        and two.ring_off[-1] == len(two.group)
        and not one.whole[0].any()
        and np.all(np.diff(one.cut_off).astype(np.uint32) <= 256)
        and np.all(np.diff(two.ring_off).astype(np.uint32) <= 256)
        and np.all(two.exposure >= 0)
        and np.array_equal(two.exposure[:, 0], fit_routes_two._central(one.cut_off))
        and np.all(two.off[1:] >= two.off[:-1])
        and np.all(one.hit_off[1:] >= one.hit_off[:-1])
        and np.all((one.index >= 0) & (one.index < len(one.sid))),
        "invalid native address extent",
    )


def fit(workers):
    doc, cols = fit_routes_two.manifest(planning.cross.PATHS)
    pin = doc["binding"]["bridge"]
    raw, spec = fit_routes_bridge._manifest(pin)
    require(raw["binding"]["menu"] == doc["binding"]["menu"] == planning.cross.MENU, "different raw menu")
    menu = fit_routes_menu.load(planning.cross.MENU)
    ions = rel_ions.load_fit()
    primary = [
        path_archive.Column(section, fit_routes_bridge.ISSUE / key, raw["files"][key], dt, shape)
        for key, (section, dt, shape) in spec.items()
    ]
    a = _columns(primary, (*ONE, "sid", "unique", "physical", "code", "owner", "position", "index"), workers)
    two = SimpleNamespace(**_columns(cols, PAIR, workers))
    require(
        menu.role == "fit"
        and menu.sha256 == menu.offsets.menu == menu.offsets.sha256
        and ions.sha256 == raw["binding"]["ions"]
        and np.array_equal(ions.owners, menu.owners)
        and data.sha(a["sid"]) == raw["sid"] == doc["sid"]
        and data.sha(a["index"]) == raw["index"] == doc["index"]
        and len(a["sid"]) == doc["size"]["n"]
        and a["index"].size == doc["size"]["positions"]
        and np.array_equal(a["sid"][a["physical"]], menu.sid)
        and np.array_equal(a["physical"] > 0, menu.valid),
        "unmatched physical FIT coordinates",
    )
    values = ions.values[a["owner"]]
    values[:, :, 6] = a["code"]
    require(data.sha(values) == raw["values"], "different carrier hypotheses")
    values.flags.writeable = False
    real = SimpleNamespace(
        index=a["physical"], groups=menu.groups, owners=menu.owners, native=menu.native, scores=menu.scores
    )
    bridge = SimpleNamespace(
        source=real,
        sha256=pin,
        values=values,
        **{k: a[k] for k in (*ONE, "sid", "owner", "position", "index")},
    )
    _check(bridge, two, spec["cuts"][2][0], doc["size"]["marks"])
    left = SimpleNamespace(
        bridge=bridge, sites=a["unique"], two=two, offsets=menu.offsets, owners=real.owners
    )
    labels = fit_routes_target.load(planning.cross.TARGET)
    require(labels.menu == menu.sha256, "unmatched FIT activation")
    return left, labels.target.astype(np.int64)


def supplement(workers):
    pin = planning.repeat.PATH
    coord = deployment_offsets.receipt(pin)["binding"]["coordinates"]
    root = deployment_coordinates.ROOT
    doc = source._doc(root, coord)
    code = doc["binding"]["menu"]
    require(doc["binding"] == deployment_coordinates.binding(code), "changed deployment geometry")
    menu, ions = deployment_menu.load(code)
    sid, index = rel_site_inputs._partition(menu.sid)
    require(
        data.sha(sid) == doc["sid"]
        and data.sha(index) == doc["index"]
        and np.array_equal(menu.owners, ions.owners)
        and menu.role == planning.mix.path.source.ROLE,
        "wrong deployment measurement support",
    )
    spec = deployment_coordinates.layout(len(sid), index.size, doc["stats"])
    cols = path_archive._columns("chemistry", root, spec, doc["files"])
    a = _columns(cols, (*ONE, *PAIR, "sites"), workers)
    bridge = SimpleNamespace(sha256=coord, index=index, sid=sid, values=ions.values, **{k: a[k] for k in ONE})
    two = SimpleNamespace(**{k: a[k] for k in PAIR})
    _check(bridge, two, spec["cuts"][1][0], spec["events"][1][0])
    offsets = deployment_offsets.load(pin, SimpleNamespace(menu=menu, sha256=coord))
    right = SimpleNamespace(
        bridge=bridge, sites=a["sites"], two=two, offsets=offsets, owners=menu.owners, menu=menu, sha256=pin
    )
    approved = planning.mix.supplemental_labels.load(planning.repeat.LABELS, menu.sha256, proposals=menu)
    return right, approved.target


def native(planned):
    left, right = planned.inputs
    scores = np.vstack((left.bridge.source.native, right.menu.scores[planned.slots.picks[1]]))
    require(
        scores.shape == planned.groups.shape
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and not scores[planned.groups < 0].any(),
        "wrong physical native scores",
    )
    return scores


def prepare(proof):
    doc = planning.manifest()
    n = grant()
    if n > 1:
        with ThreadPoolExecutor(1) as pool:
            other = pool.submit(supplement, n // 2)
            left, y = fit(n - n // 2)
            right, z = other.result()
    else:
        left, y = fit(1)
        right, z = supplement(1)
    inputs = (left, right)
    require(
        doc["geometry"]["sid"] == [data.sha(x.bridge.sid) for x in inputs]
        and not np.intersect1d(left.owners, right.owners).size,
        "crossed physical origins",
    )
    ix = np.arange(len(left.bridge.index))
    extra, _ = planning.mix.mixing.select(right.bridge.index, z, 1.0, None, False)
    slots = planning.mix.layout(inputs, (ix, extra))
    identity = right.bridge.index[extra]
    starts, length, back = planning.routes(left.bridge, identity)
    groups = np.vstack((left.bridge.source.groups, np.where(identity > 0, np.int32(0), np.int32(-1))))
    targets = np.r_[y, z[extra]]
    costs = np.add.reduceat(slots.costs, starts, axis=0, dtype=np.int64)
    epochs, batch = proof["epochs"], proof["batch"]
    plan = planning.mix.mixing.schedule(costs, len(y), np.ones(len(targets)), epochs, batch)
    actual = dict(
        **planning.policy(),
        n=len(targets),
        virtual=len(slots.index),
        max_virtual=int(length[plan.order].sum(2).max()),
        selected=[len(y), len(extra)],
        picks=[data.sha(x) for x in slots.picks],
        ordered=[data.sha(x) for x in slots.draws],
        unique=len(slots.cut_off) - 2,
        shared=slots.repeated,
        index=data.sha(slots.index),
        groups=data.sha(groups),
        targets=data.sha(targets),
        reached=int((targets < 128).sum()),
        order=data.sha(plan.order),
        valid=data.sha(plan.valid),
        cap=list(plan.cap),
        useful=list(plan.useful),
        events=[int(x[-1]) for x in (slots.cut_off, slots.ring_off, slots.h_off, slots.e_off)],
        epochs=epochs,
        batch=batch,
    )
    require(
        actual == proof and np.array_equal(back >= 0, groups >= 0) and int(length.sum()) == len(slots.index),
        "physical plan differs from uncompressed reference",
    )
    return planning.Prepared(inputs, slots, plan, targets, groups, (starts, length, back), actual)
