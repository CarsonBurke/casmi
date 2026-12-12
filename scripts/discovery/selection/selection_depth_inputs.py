"""Build physical inputs only for the exposed adaptive union not priced by 40002."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import path_scan_table as scan
from scripts.discovery import selection_depth as plan
from scripts.discovery import selection_physical as sparse
from scripts.discovery import selection_physical_parity as parity
from scripts.discovery import trajectory_null_issue as archive
from scripts.discovery.refit_model_data import digest, require, sha

old = sparse.inputs
witness = old.witness
resolve = witness.resolve
portable = old.portable
WIDTH = plan.budget.BASE
ORDER = "7117a45f644e43b0a62301aa350ba866a73105d1adcd3b908ce6f02b317bfbc3"
MOLECULES = "95203ce8764c45aa9f2a30e183b970776b2900dca7a61d4623fe685eefe0e55e"
ROOT = plan.ROOT / "inputs"
ROLES = plan.ROLES
COSTS = ("cuts", "hits", "rings", "assignments")


def binding():
    return dict(
        schema="casmi.depth.physical1",
        issuer=digest(__file__),
        plan=ORDER,
        definition=plan.binding(),
        width=WIDTH,
        costs=list(COSTS),
        k2=old.existing.PIN,
        authority=witness.binding(),
        drawings=[sparse.PIN, MOLECULES],
        scan={role: getattr(scan.release, role.upper()) for role in ROLES},
        helpers={
            m.__name__: digest(m.__file__)
            for m in (
                scan,
                parity,
                old,
                archive,
                resolve,
                portable,
                portable.codec,
                portable.modal,
                portable.secondary,
            )
        },
        allow_promotion=False,
    )


def reference():
    """Read both issued supports on an exposed acquisition, never other rosters."""
    trial = plan.cross.event.trial(plan.EVENT)
    effects, doc = plan.cross.direct.load(trial, plan.FIT, plan.PIN)
    arm = plan.cross.event.arms(trial).index(plan.MODEL)
    result = {}
    for role in ROLES:
        proof = doc["reports"][role]
        products = plan.exposed.product(role, proof)
        root = plan.gate.ROOT
        order = json.loads((root / "receipt.json").read_bytes())
        file = root / (role + ".npz")
        require(
            digest(root / "receipt.json") == plan.cross.event.products.PRODUCTS
            and digest(file) == order["roles"][role]["checksum"],
            "different full menu",
        )
        with np.load(file, allow_pickle=False) as f:
            full = SimpleNamespace(**{k: f[k][plan.gate.ARMS.index("full")].copy() for k in plan.FIELDS})
        result[role] = {}
        for name, menu in (("products", products), ("full", full)):
            require(sha(menu.sid) == proof["rows"][name], "different reference positions")
            values = effects[role][name]
            plan.cross.event.physical.validate(values, menu.sid >= 0)
            result[role][name] = menu, values[arm]
    return result


def reuse(m, old):
    """Map the ragged union into 40002 products [0,128), then full [128,256)."""
    owner = np.repeat(np.arange(len(m.offset) - 1), np.diff(m.offset))
    rank = np.arange(len(owner)) - m.offset[owner]
    source = np.full(len(owner), -1, np.int16)
    for i, name in enumerate(("products", "full")):
        menu, _ = old[name]
        row, col = np.nonzero(menu.sid >= 0)
        pos = menu.positions[row, col]
        ix = np.argsort(pos)
        require(np.all(np.diff(pos[ix]) > 0), "repeated raw observation")
        j = ix[np.minimum(np.searchsorted(pos[ix], m.positions), len(ix) - 1)]
        active = pos[j] == m.positions
        a, b = row[j[active]], col[j[active]]
        require(
            np.array_equal(a, owner[active])
            and all(
                np.array_equal(getattr(m, k)[active], getattr(menu, k)[a, b])
                for k in ("groups", "sid", "native")
            ),
            "changed graph identity",
        )
        if i == 0:
            require(
                np.array_equal(active, rank < WIDTH)
                and np.array_equal(rank[active], b)
                and np.array_equal(m.scores[active], menu.scores[a, b]),
                "changed reference prefix",
            )
        take = active & (source < 0)
        source[take] = i * WIDTH + col[j[take]]
    return source


def request(offset, source, width=WIDTH):
    """One sentinel per extended owner, then only physical offers missing from 40002."""
    require(
        offset.ndim == source.ndim == 1
        and offset[0] == 0
        and offset[-1] == len(source)
        and (np.diff(offset) >= 0).all()
        and width > 0
        and (source >= -1).all()
        and (source < 2 * WIDTH).all(),
        "wrong request geometry",
    )
    owner = np.repeat(np.arange(len(offset) - 1, dtype=np.int32), np.diff(offset))
    fresh = source < 0
    live = np.unique(owner[fresh])
    require((source[offset[live]] == 0).all(), "missing prior sentinel")
    asked = fresh.copy()
    asked[offset[live]] = True
    ids = owner[asked]
    sizes = np.bincount(ids, minlength=len(offset) - 1)
    blocks = (sizes + width - 1) // width
    q = np.repeat(np.arange(len(sizes), dtype=np.int32), blocks)
    slots = np.full((len(q), width), -1, np.int32)
    seq = np.arange(len(ids)) - (sizes.cumsum() - sizes)[ids]
    slots[(blocks.cumsum() - blocks)[ids] + seq // width, seq % width] = np.flatnonzero(asked)
    row, col = np.nonzero(slots >= 0)
    require(
        np.array_equal(slots[row, col], np.flatnonzero(asked)) and np.array_equal(q[row], ids),
        "misrouted extension",
    )
    return q, slots


def mapping(layout, menus):
    owners = []
    slots = []
    sources = []
    prior = 0
    start = 0
    for role in ROLES:
        m = layout[role]
        source = reuse(m, menus[role])
        q, pos = request(m.offset, source)
        owners.append(q + prior)
        slots.append(np.where(pos < 0, -1, pos + start))
        sources.append(source)
        prior += len(m.offset) - 1
        start += len(source)
    return np.concatenate(owners), np.vstack(slots), np.concatenate(sources)


def archived(role, menu, owners, ext_layer, extra_layer):
    """The same physical resolver, with the two verified exposed menus passed explicitly."""
    early = resolve.initial.load(role)
    base = early.source
    require(sha(base.owners) == owners, "changed physical order")
    layers = (early, ext_layer[1], extra_layer[1])
    address = resolve.addresses(layers, (ext_layer[0], extra_layer[0]))
    sid = np.unique(np.r_[-1, menu["products"][0].sid.ravel(), menu["full"][0].sid.ravel()]).astype(np.int32)
    inv = resolve.ext.inventory(sid, [v.source for v in layers])
    for name in ("products", "full"):
        m = menu[name][0]
        raw = resolve.bridge.Inputs(
            **vars(inv),
            index=np.searchsorted(sid, m.sid).astype(np.int32),
            values=base.values,
            hit_off=None,
            hits=None,
            role=role,
            owners=base.owners,
            policy=name,
            sha256=resolve.PIN,
            menu=witness.MENUS[name],
            scores=m.scores,
            native=m.native,
            groups=m.groups,
        )
        v = resolve.resolve(m, raw, address[name], layers)
        k = witness.load(role, name, bridge=v)
        yield name, v, k
        del v, k


def record(v, k, row, col):
    """Actual incidence counts before scheduling, and the 96 resolved channel bytes."""
    addresses = parity.flat(v, row, col)
    draw = v.index.ravel()[addresses]
    profile = v.channel[addresses // v.index.shape[1]]
    require(profile.shape == (len(row), 96) and (draw > 0).all(), "missing physical measurement")
    cost = np.column_stack(
        (
            np.diff(v.cut_off)[draw],
            np.diff(v.hit_off)[addresses],
            np.diff(k.ring_off)[draw],
            np.diff(k.off)[addresses],
        )
    )
    require(cost.dtype == np.int32 and (cost >= 0).all(), "negative work")
    return cost, profile


def signature(v, k, row, col):
    """Byte and shape identity of all controls without holding the full archive twice."""
    addresses = parity.flat(v, row, col)
    draw = v.index.ravel()[addresses]
    out = {}

    def mark(name, x):
        out[name] = [x.dtype.str, list(x.shape), sha(x)]

    for obj, idx, names in (
        (v, draw, ("sid", "sites", "whole")),
        (k, draw, ("exposure",)),
        (v, addresses // v.index.shape[1], ("values", "channel", "heavy")),
    ):
        for name in names:
            mark(name, getattr(obj, name)[idx])
    for name, obj, offset, idx, fields in (
        ("cut", v, v.cut_off, draw, ("cuts", "mask")),
        ("ring", k, k.ring_off, draw, ("ring", "group")),
        ("k1", v, v.hit_off, addresses, ("hits", "isotope")),
        ("k2", k, k.off, addresses, ("hits", "isotope")),
    ):
        widths, take = parity.gather(offset, idx)
        mark(name + "_length", widths)
        for field in fields:
            mark(name + "_" + field, getattr(obj, field)[take])
    return out


def cached_geometry():
    """Only abstract molecular coordinates, no acquisitions, menus or prior scores."""
    root = old.ROOT / "inputs"
    receipt = root / "receipt.json"
    require(
        receipt.absolute() == receipt.resolve() and digest(receipt) == sparse.PIN, "wrong geometry archive"
    )
    proof = json.loads(receipt.read_bytes())
    file = root / "subset.npz"
    require(
        proof["binding"] == old.binding() and not file.is_symlink() and digest(file) == proof["sha"],
        "wrong sparse geometry",
    )

    def subset(f, first, second):
        return (
            SimpleNamespace(**{key: f[first + key] for key in old.DRAWING}),
            witness.k2.Inventory(*(f[second + key] for key in witness.GEOMETRY)),
        )

    with np.load(file, allow_pickle=False) as f:
        yield "sparse", *subset(f, "", "p_")
    _, f = archive.read(archive.INPUT, MOLECULES)
    with f:
        yield "reference", *subset(f, "raw_", "two_")


def drawings(sid, sources):
    left = np.arange(1, len(sid), dtype=np.int32)
    primary = []
    covered = []
    report = {}

    def caches():
        for role, source in sources.items():
            yield role, source, old.ring_coordinates(role, source)
        yield from cached_geometry()

    for name, source, k in caches():
        row = np.minimum(np.searchsorted(source.sid, sid[left]), len(source.sid) - 1)
        hit = source.sid[row] == sid[left]
        report[name] = int(hit.sum())
        if hit.any():
            # Retain just the referenced subdictionary rather than entire carrier inventories.
            narrowed = np.r_[np.int32(-1), sid[left[hit]]]
            primary.append(resolve.ext.inventory(narrowed, [source]))
            covered.append((left[hit], witness.reuse._take(k, row[hit])))
        left = left[~hit]
        del source, k
    report["new"] = len(left)
    if len(left):
        rows = np.r_[np.int32(-1), sid[left]]
        raw = portable.secondary.raw
        sites, one, two = portable.drawings(raw.ROOT, rows, raw.PIN)
        primary.append(
            SimpleNamespace(
                sid=rows, sites=sites, whole=one.whole, cut_off=one.cut_off, cuts=one.cuts, mask=one.mask
            )
        )
        covered.append((left, (two.ring_off[1:], two.ring, two.group, two.exposure[1:])))
    inv = resolve.ext.inventory(sid, primary)
    dual = portable.codec.assemble(len(sid), covered)
    n = np.diff(inv.cut_off)
    require(np.array_equal(dual.exposure[:, 0], n * (n - 1) // 2), "inconsistent physical dictionary")
    return inv, dual, report


def baseline(layout, menus, source, cost, profile):
    start = 0
    sources = {}
    audits = {}
    early = resolve.ext.load(resolve.products.EXTENDED)[0]
    extra = resolve.products.load(resolve.PIN)[0]
    for role in ROLES:
        m = layout[role]
        owner = np.repeat(np.arange(len(m.offset) - 1), np.diff(m.offset))
        subset = source[start : start + len(owner)]
        live = np.unique(owner[subset < 0])
        for name, v, k in archived(role, menus[role], m.owners, early.pop(role), extra.pop(role)):
            if name == "products":
                sources[role] = v.source
                doc, _ = scan.columns(role)
                require(
                    doc["values"] == sha(v.source.values) and doc["roster"] == m.owners,
                    "scan context changed",
                )
                scan._virtual(doc, v, role, name)
                audits[role] = dict(
                    inputs=signature(v, k, live, np.zeros_like(live)),
                    n=len(live),
                    scan=[doc["values"], doc["roster"]],
                    full=int((subset >= WIDTH).sum()),
                    new=int((subset < 0).sum()),
                )
                idx = np.flatnonzero((subset >= 0) & (subset < WIDTH))
            else:
                idx = np.flatnonzero(subset >= WIDTH)
            cost[start + idx], profile[start + idx] = record(v, k, owner[idx], subset[idx] % WIDTH)
            del v, k
        start += len(owner)
        print(role, {k: v for k, v in audits[role].items() if k not in ("inputs", "scan")}, flush=True)
    return sources, audits


def verify(layout, virtual, dual, owner, slot, source, cost, profile, audits):
    row, col = np.nonzero(slot >= 0)
    destination = slot[row, col]
    upload = source[destination] < 0
    require(np.array_equal(destination[upload], np.flatnonzero(source < 0)), "missing exposure")
    a, b = record(virtual, dual, row, col)
    fresh = destination[upload]
    cost[fresh] = a[upload]
    profile[fresh] = b[upload]
    require(
        np.array_equal(a, cost[destination]) and np.array_equal(b, profile[destination]),
        "changed exposure counts or profile",
    )
    start = 0
    for role in ROLES:
        end = start + len(layout[role].offset) - 1
        check = (owner[row] >= start) & (owner[row] < end) & ~upload
        require(
            int(check.sum()) == audits[role]["n"]
            and signature(virtual, dual, row[check], col[check]) == audits[role]["inputs"],
            "changed physical witness",
        )
        start = end


def project():
    start = perf_counter()
    layout = plan.load(ORDER)
    menus = reference()
    owner, slot, source = mapping(layout, menus)
    addresses = np.concatenate([layout[role].sid for role in ROLES])
    needed = np.where(slot >= 0, addresses[slot], -1)
    cost = np.full((len(source), 4), -1, np.int32)
    profile = np.empty((len(source), 96), np.uint8)
    sources, audits = baseline(layout, menus, source, cost, profile)
    del menus
    ions = np.concatenate([v.values for v in sources.values()])[owner]
    sid = np.unique(np.r_[np.int32(-1), needed.ravel()])
    index = np.searchsorted(sid, needed).astype(np.int32)
    prepared = perf_counter()
    primary, secondary, stats = drawings(sid, sources)
    del sources
    built = perf_counter()
    print("drawings", stats, built - prepared, flush=True)
    raw = portable.bridge.Inputs(**vars(primary), index=index, values=ions, hit_off=None, hits=None)
    v = portable.modal.condition(raw)
    require(np.array_equal(v.restore(v.index), index), "changed virtual placements")
    modal = perf_counter()
    k = portable.secondary.assign(v, secondary)
    assigned = perf_counter()
    verify(layout, v, k, owner, slot, source, cost, profile, audits)
    require((cost >= 0).all(), "missing costs")
    _, channel = np.unique(profile.view("V96").ravel(), return_inverse=True)
    arrays = dict(
        owner=owner,
        slot=slot,
        source=source,
        cost=cost,
        profile=channel.astype(np.int32),
        index=index,
        **vars(primary),
    )
    arrays.update({"v_" + name: getattr(v, name) for name in old.CHANNEL})
    arrays.update({"p_" + name: getattr(k, name) for name in (*witness.GEOMETRY, "off", "hits", "isotope")})
    audit = dict(
        requests=sha(needed),
        drawings=stats,
        roles=audits,
        channels=len(v.index),
        live=int((slot >= 0).sum()),
        k1=len(v.hits),
        k2=len(k.hits),
        carrier=sha(v.values),
        times=dict(
            load=prepared - start,
            geometry=built - prepared,
            primary=modal - built,
            secondary=assigned - modal,
            verify=perf_counter() - assigned,
        ),
    )
    return arrays, audit


def load(pin, *, scheduling=False):
    receipt = ROOT / "receipt.json"
    require(receipt.absolute() == receipt.resolve() and digest(receipt) == pin, "changed projection")
    doc = json.loads(receipt.read_bytes())
    payload = ROOT / "inputs.npz"
    require(
        doc["binding"] == binding() and not payload.is_symlink() and digest(payload) == doc["sha"],
        "different measured projection",
    )
    with np.load(payload, allow_pickle=False) as f:
        if scheduling:
            return f["cost"], f["profile"], f["source"]
        base = SimpleNamespace(**{k: f[k] for k in old.DRAWING}, index=f["index"])
        v = portable.modal.Conditional(base, **{k: f["v_" + k] for k in old.CHANNEL})
        inv = witness.k2.Inventory(*(f["p_" + k] for k in witness.GEOMETRY))
        dual = portable.secondary._wrap(v, inv, f["p_off"], f["p_hits"], f["p_isotope"])
        require(
            np.array_equal(v.restore(v.index), base.index)
            and sha(base.sid[base.index]) == doc["audit"]["requests"]
            and sha(v.values) == doc["audit"]["carrier"],
            "mismatched reader input",
        )
        return v, dual, f["owner"], f["slot"], doc["audit"]


def issue(scope):
    proof = binding()
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing extension")
    arrays, audit = project()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        path = stage / "inputs.npz"
        np.savez(path, **arrays)
        doc = dict(
            binding=proof,
            audit=audit,
            sha=digest(path),
            size=path.stat().st_size,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
        print(
            digest(ROOT / "receipt.json"),
            {k: v for k, v in audit.items() if k != "roles"},
            doc["usage"],
            doc["scope"],
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
