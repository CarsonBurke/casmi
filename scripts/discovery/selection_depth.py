"""Seal adaptive physical support before reading extra responses or outcomes."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.inverse import selection_budget as budget
from scripts.discovery import selection_cross as exposed
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_selection_depth_20261212")
PLAN = ROOT / "plan"
ROLES = exposed.ROLES
FIT = "8aa0c6c3f1aa64b60fca1c1fc078a51170fae2f8e3ede08b0ce482d03fe0d882"
PIN = "f39eea02b8ca309854bc8c8be6bb2941d38b9a980f0936e68266a16e441a55f9"
gate = exposed.order
cross = exposed.cross
sweep = gate.sweep
EVENT = "scan_marks_issue"
MODEL = "complete"
FIELDS = {k: v for k, v in gate.early.FIELDS.items() if k != "gate"}
VALUES = ("mass", "static", "lower", "upper")


def controls():
    trial = cross.event.trial(EVENT)
    effects, doc = cross.direct.load(trial, FIT, PIN)
    require(tuple(effects) == ROLES and budget.BASE == gate.rank.DEPTH, "wrong exposed control")
    arm = cross.event.arms(trial).index(MODEL)
    out = {}
    for role in ROLES:
        rep = doc["reports"][role]
        menu = exposed.product(role, rep)
        inc = effects[role]["products"]
        cross.event.physical.validate(inc, menu.valid)
        out[role] = menu, inc[arm], rep["owners"]
    return out


def binding():
    return dict(
        schema="casmi.selection.depth1",
        issuer=digest(__file__),
        roles=list(ROLES),
        fit=FIT,
        reader=MODEL,
        control=PIN,
        gates=cross.event.products.PRODUCTS,
        sweep=gate.previous.SWEEP,
        modes=list(budget.MODES),
        sources={
            m.__name__: digest(m.__file__)
            for m in (gate.rank, gate.rank.rel_issue, gate.bundle, gate.model, exposed, budget, chem)
        },
        allow_promotion=False,
    )


def tape(name):
    """Authenticate just the requested exposed sweep or the public axis."""
    root = sweep.ROOT
    receipt = root / "receipt.json"
    require(
        name in (*ROLES, "public")
        and root.absolute() == root.resolve()
        and digest(receipt) == gate.previous.SWEEP,
        "wrong raw sweep",
    )
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == sweep.binding(), "changed sweep")
    info = doc["files"][name]
    path = root / f"{name}.npy"
    require(not path.is_symlink() and digest(path) == info["sha256"], "different raw tape")
    z = np.load(path, mmap_mode="r", allow_pickle=False)
    require(z.dtype == np.float32 and z.shape == (info["length"],), "bad raw score layout")
    return z


@njit(cache=True)
def price_row(left, right, slot, start, native, coeff, mass, public, graph, product):
    # Mirror observed_early_rank.prices, including operation order and widths.
    a = slot[left]
    row = np.empty(slot[right] - a, np.float64)
    for g in range(left, right):
        offset = start[g] - slot[g]
        for j in range(slot[g], slot[g + 1]):
            row[j - a] = np.float64(native[j]) * coeff + mass[g] + public[offset + j] + graph[j] + product[g]
    return row


def resolve(sid, certs, cache):
    """Amortize the signed compressed-name scan and persistent-key lookup across owners."""
    missing = np.array(sorted(set(map(int, sid)) - cache.keys()), np.int32)
    if len(missing):
        start = perf_counter()
        if certs.known is None:
            certs.resolve(np.empty(0, np.int32))
        rows, keys = certs.known
        loc = np.minimum(np.searchsorted(rows, missing), len(rows) - 1)
        words = keys[loc]
        cold = rows[loc] != missing
        stats = {}
        if cold.any():
            names = gate.bundle.read_smiles(certs.root, missing[cold], certs.pin)
            words[cold] = chem.MetricKeys().keys(names.tolist(), workers=grant(), counts=stats)
            certs.resolved += len(names)
        require(np.all(words != b""), "unresolved structure")
        cache.update(zip(missing.tolist(), words.tolist(), strict=True))
        print("aliases", len(missing), certs.resolved, stats, perf_counter() - start, flush=True)
    return np.asarray([cache[int(q)] for q in sid], "S14")


def certify(rows, ids, certs, cache):
    """Keys are needed only where a skeleton collides in the owner's prefix."""
    size = np.array([rows[i].n for i in ids])
    sid = np.concatenate([rows[i].data["sid"] for i in ids])
    own = np.repeat(np.arange(len(ids)), size)
    key = certs[sid].astype(np.int64) + own * len(certs)
    _, ix, count = np.unique(key, return_inverse=True, return_counts=True)
    clash = np.flatnonzero(count[ix.ravel()] > 1)
    if not len(clash):
        return
    words = resolve(sid[clash], certs, cache)
    order = np.lexsort((clash, words, own[clash]))
    a, b = order[:-1], order[1:]
    later = clash[b[(own[clash[a]] == own[clash[b]]) & (words[a] == words[b])]]
    keep = np.ones(len(sid), bool)
    keep[later] = False
    end = size.cumsum()
    for q in np.unique(own[later]):
        row = rows[ids[q]]
        live = keep[end[q] - size[q] : end[q]]
        row.removed = int((~live).sum())
        row.remaining -= row.removed
        row.n -= row.removed
        row.data = {k: v[live] for k, v in row.data.items()}


def prefix(i, depth, bank, layout, native, coeff, mass, local, graph, adjust, old):
    a, b = layout.offsets[i : i + 2]
    left, right = layout.route_off[i : i + 2]
    require(a == layout.slot[left] and b == layout.slot[right], "different acquisition geometry")
    s = price_row(left, right, layout.slot, layout.starts, native, coeff, mass, local, graph, adjust)
    require(np.isfinite(s).all(), "nonfinite raw price")
    p = gate.rank.prefix(s, depth)
    pos = a + p
    g = left + np.searchsorted(layout.slot[left + 1 : right + 1], pos, side="right")
    sid = bank.sid[layout.starts[g] + pos - layout.slot[g]]
    fields = dict(
        positions=pos,
        sid=sid,
        groups=bank.search.routes.group[layout.routes[g]],
        scores=s[p],
        native=native[pos],
    )
    data = {k: np.asarray(fields[k], dt) for k, dt in FIELDS.items()}
    peak = 0.0
    tail = -np.inf
    if len(p):
        maximum = s[p[0]]
        w = np.exp(s - maximum)
        peak = -np.log(w.sum())
        # The old physical pilot is reverified byte-for-byte after alias removal.
        observed = old.positions[i, : budget.PAID]
        selected = observed[observed >= 0] - a
        require(np.all((selected >= 0) & (selected < len(w))), "wrong pilot owner")
        w[selected] = 0
        other = w.sum()
        if other:
            tail = maximum + np.log(other)
        elif len(w) > len(selected):
            s[selected] = -np.inf
            tail = np.logaddexp.reduce(s)
    return SimpleNamespace(data=data, n=len(p), remaining=len(s), removed=0, peak=peak, tail=tail)


def value(row, pilot):
    gains = np.empty((max(row.n - budget.PAID, 0), 4), np.float64)
    if len(gains):
        prior = row.data["scores"]
        gains[:, 0] = (prior[budget.PAID :] - prior[0]) + row.peak
        gains[:, 1:] = budget.values(prior, pilot, row.tail)
    row.gains = gains


def allocate(rows):
    n = np.array([r.n for r in rows])
    width = np.array([r.remaining for r in rows])
    fixed = np.minimum(n, budget.BASE)
    pilot = np.minimum(n, budget.PAID)
    count = (fixed - pilot).sum()
    roots = budget.confidence(width, np.array([r.peak for r in rows]))
    off = np.r_[0, np.cumsum(n - pilot)]
    mass, static, lo, hi = np.concatenate([r.gains for r in rows]).T
    scores = {"coverage": mass, "static": static, "value": (lo + hi) * 0.5}
    lengths = {"fixed": fixed, "confidence": roots}
    for policy, merit in scores.items():
        lengths[policy] = pilot + budget.allocate(off, merit, mass, count)
    require(tuple(lengths) == budget.MODES, "wrong acquisition options")
    sizes = np.stack(list(lengths.values()))
    require(
        np.all(sizes.sum(1) == fixed.sum()) and np.all((sizes >= pilot) & (sizes <= width)), "unequal budget"
    )
    # A larger prefix cannot alter an earlier marginal, except by reducing a
    # bound on rounding noise. If selected at an open boundary, expand.
    need = np.where(sizes[2:].max(0) >= n, n * 2, n)
    need = np.minimum(np.maximum(need, roots + 1), width)
    return sizes, np.flatnonzero(need > n), need


def emit(stage, role, rows, lengths):
    extent = lengths.max(0)
    offset = np.r_[0, extent.cumsum()]
    pack = dict(offset=offset, lengths=lengths)
    for key in FIELDS:
        pack[key] = np.concatenate([r.data[key][:m] for r, m in zip(rows, extent, strict=True)])
    i = np.repeat(np.arange(len(extent)), extent)
    j = np.arange(len(i)) - offset[i]
    gains = np.concatenate([r.gains[: max(m - budget.PAID, 0)] for r, m in zip(rows, extent, strict=True)])
    for name, value in zip(VALUES, gains.T, strict=True):
        pack[name] = np.zeros(len(i))
        pack[name][j >= budget.PAID] = value
    result = {}
    for name, count in zip(budget.MODES, lengths, strict=True):
        used = (j < count[i]) & (j >= budget.PAID)
        result[name] = dict(
            depth=np.quantile(count, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
            changed=int(np.count_nonzero(count != lengths[0])),
            live=int(count.sum()),
            new=int(np.maximum(count - lengths[0], 0).sum()),
            zero=int((used & (pack["upper"] == 0)).sum()),
            forecast=[pack[k][used].sum() / len(extent) for k in VALUES[1:]],
        )
    path = stage / (role + ".npz")
    np.savez(path, **pack)
    return dict(
        checksum=digest(path),
        bytes=path.stat().st_size,
        stats=result,
        slots=len(i),
        extras=int(len(i) - lengths[0].sum()),
        profiles=int((extent > lengths[0]).sum()),
    )


def issue(stage, role, control, certs, public):
    begin = perf_counter()
    old, responses, owners = control
    bank, layout, z, _ = gate.rank.open_all(role, *gate.source.PINS[role])
    routes = bank.search.routes
    graph = tape(role)
    require(
        sha(bank.ids) == owners
        and len(public) == len(certs)
        and graph.shape == z.shape[1:] == (layout.offsets[-1],),
        "wrong panel or physical geometry",
    )
    active = layout.routes
    mass = np.log(routes.probability[active]) - np.log(routes.visible[active])
    local = public[bank.sid]
    adjust = gate.model.adjustments(role, routes)["products"][active]
    coeff = float(gate.basis.load_weights()[0])
    prepared = perf_counter()
    rows = [None] * len(bank.ids)
    rounds = []
    cache = {}
    demand = np.full(len(rows), 160, np.int64)
    ids = np.arange(len(rows))
    while len(ids):
        start = perf_counter()
        pending = ids
        while len(pending):
            for i in pending:
                rows[i] = prefix(i, demand[i], bank, layout, z[0], coeff, mass, local, graph, adjust, old)
            certify(rows, pending, certs, cache)
            pending = np.array(
                [i for i in pending if rows[i].n < min(rows[i].remaining, budget.BASE)], np.int64
            )
            demand[pending] *= 2
        for i in ids:
            row = rows[i]
            fixed = int(old.valid[i].sum())
            require(
                min(row.n, budget.BASE) == fixed
                and all(np.array_equal(row.data[k][:fixed], getattr(old, k)[i, :fixed]) for k in FIELDS),
                "changed 128 control",
            )
            value(row, responses[i, : budget.PAID])
        done = perf_counter()
        lengths, pending, demand = allocate(rows)
        demand += np.asarray([r.removed for r in rows])
        rounds.append(dict(owners=len(ids), read=done - start, allocation=perf_counter() - done))
        print(role, rounds[-1], "pending", len(pending), flush=True)
        ids = pending
    report = emit(stage, role, rows, lengths)
    report.update(
        owners=owners,
        previous=sha(old.sid),
        pilot=sha(responses[:, : budget.PAID]),
        raw=int(layout.offsets[-1]),
        staged=sum(r.n for r in rows),
        removed=sum(r.removed for r in rows),
        rounds=rounds,
        prep=prepared - begin,
        elapsed=perf_counter() - begin,
    )
    return report


def load(pin):
    receipt = PLAN / "receipt.json"
    require(receipt.absolute() == receipt.resolve() and digest(receipt) == pin, "unverified adaptive plan")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == binding() and tuple(doc["reports"]) == ROLES, "changed plan")
    result = {}
    for role in ROLES:
        path = PLAN / (role + ".npz")
        require(not path.is_symlink() and digest(path) == doc["reports"][role]["checksum"], "changed union")
        with np.load(path, allow_pickle=False) as f:
            rows = {k: f[k] for k in f.files}
        for x in rows.values():
            x.flags.writeable = False
        result[role] = SimpleNamespace(**rows, owners=doc["reports"][role]["owners"])
    return result


def main(scope):
    ROOT.mkdir(parents=True, exist_ok=True)
    require(not PLAN.exists() and not PLAN.is_symlink(), "existing plan")
    proof = binding()
    old = controls()
    certs = gate.bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
    public = tape("public")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        reports = {}
        for role in ROLES:
            reports[role] = issue(stage, role, old[role], certs, public)
            print(role, reports[role], flush=True)
        require(proof == binding(), "plan changed in flight")
        doc = dict(
            binding=proof, reports=reports, cold=certs.resolved, usage=usage.process(), scope=scope.report()
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(PLAN)
    print(digest(PLAN / "receipt.json"), doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        main(scope)
