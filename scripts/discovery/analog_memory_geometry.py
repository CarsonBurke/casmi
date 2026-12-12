"""One native transition geometry per exact drawing across all three generated menus."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import trajectory_site_inputs as op
from scripts.discovery import analog_memory_closure as closure
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_geometry, observed_geometry_probe
from scripts.discovery import trajectory_site_archive as archive
from scripts.discovery import trajectory_site_fit as prior
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_analog_geometry_20261212")
ROLES = closure.ROLES
AUTHORITY = "e70aceae98e406e60e2d4ed5c0d0ab429c6363b9564890d58291244dce977332"
SOURCES = dict(
    c=(closure.k2, "17153f23d6f98aee006e48ded4671502fbe94bd4d64befb17f9d18a21e194e46"),
    h=(closure.old.projection, "560f6f5dc4f0b4d1d1c04cc410f5f026c9b8ea7299302dce5cd3389a57d89439"),
    w=(closure.wide.order.projection, "43b88cffdf0f34468576be5e36af7c751d91c49ab04fbc3dc3258d62738151ab"),
)
ORDER = tuple((role, tag) for role in ROLES for tag in SOURCES)
graph = closure.k1.graph
primary = observed_geometry.primary


def binding():
    return dict(
        closure=AUTHORITY,
        menus={k: pin for k, (_, pin) in SOURCES.items()},
        ordered=[list(p) for p in ORDER],
        prior={k: prior.PINS[k] for k in ROLES},
        primary=observed_geometry_probe.path_ladder_virtual.PRIMARY,
        producer=io.digest(__file__),
        dependencies={
            m.__name__: io.digest(m.__file__)
            for m in (op, archive, observed_geometry, primary, graph, observed_geometry_probe)
        },
        generation=graph.rel_sites.DATABASE,
        promotion=False,
    )


def reader(module, pin, role):
    doc = read_receipt(module.ROOT / "inputs.json", pin)
    require(doc["binding"] == module.binding(), "changed generated acquisition")
    d = doc["reports"][role]
    return checked(module.ROOT / (role + ".npz"), d["sha"]), d


def partial(role, tag, keys, *, rings=False):
    module, pin = SOURCES[tag]
    path, meta = reader(module, pin, role)
    if tag == "c":
        prev, old = reader(closure.k1, closure.k2.K1, role)
        require(all(old[k] == meta[k] for k in ("owners", "slots")), "different K1 and K2")
    else:
        prev = path
    with np.load(prev, allow_pickle=False) as f:
        arrays = {name: f[name] for name in keys}
        require(
            io.sha(f["slots"]) == meta["slots"] and io.sha(f["owners"]) == meta["owners"],
            "different observation",
        )
    if rings:
        prefix = "" if tag == "c" else "two_"
        with np.load(path, allow_pickle=False) as f:
            arrays.update({k: f[prefix + k] for k in ("ring_off", "ring")})
    return SimpleNamespace(**arrays)


def load_source(role, tag):
    module, pin = SOURCES[tag]
    return module.load(pin, role)


def inputs():
    """Assign compact ids by exact SMILES. Cross-namespace integer ids cannot be joined."""
    menus = {}
    words = []
    for role, tag in ORDER:
        view = partial(role, tag, ("whole", "sid", "cuts", "cut_off", "names"), rings=True)
        labels = pl.Series("smiles", view.names).cast(pl.String)
        require(
            len(labels) + 1 == len(view.sid)
            and labels.n_unique() == len(labels)
            and view.sid[0] == -1
            and view.cut_off[1] == view.ring_off[1] == 0,
            "ambiguous drawing",
        )
        del view.names
        menus[role, tag] = view
        words.append(labels)
    source = pl.concat(words).to_frame()
    unique = source.unique("smiles", maintain_order=True).with_row_index("id", offset=1)
    flat = (
        source.join(unique, on="smiles", how="left", validate="m:1", maintain_order="left")["id"]
        .to_numpy()
        .astype(np.int32)
    )
    seen = np.zeros(len(unique) + 1, bool)
    seen[0] = True
    start = 0
    for v in menus.values():
        stop = start + len(v.sid) - 1
        v.index = np.r_[np.int32(0), flat[start:stop]]
        v.fresh = np.flatnonzero(~seen[v.index]).astype(np.int32)
        for prev in menus.values():
            if prev is v:
                break
            _, a, b = np.intersect1d(v.index[1:], prev.index[1:], assume_unique=True, return_indices=True)
            verify_overlap(v, prev, a + 1, b + 1)
        seen[v.index] = True
        start = stop
    require(seen.all() and start == len(source), "missing native address")
    return menus, unique


def verify_overlap(a, b, i, j):
    require(np.array_equal(a.whole[i], b.whole[j]), "same literal with different whole molecule")
    archive._check_overlap(a.cut_off, b.cut_off, a.cuts, b.cuts, i, j)
    archive._check_overlap(a.ring_off, b.ring_off, a.ring, b.ring, i, j)


@njit(cache=True, nogil=True)
def compact(rows, off, atoms):
    sizes = np.empty(len(rows), np.int64)
    for i, row in enumerate(rows):
        sizes[i] = off[row + 1] - off[row]
    offsets = np.zeros(len(rows) + 1, np.int64)
    offsets[1:] = sizes.cumsum()
    source = np.empty(offsets[-1], np.int64)
    for i, row in enumerate(rows):
        for j in range(sizes[i]):
            source[offsets[i] + j] = off[row] + j
    return offsets, atoms[source]


def gather(cols, rows):
    ao, atom = compact(rows, cols["atom_off"], cols["atom"])
    bo, bond = compact(rows, cols["bond_off"], cols["bond"])
    _, feat = compact(rows, cols["bond_off"], cols["bond_feat"])
    return dict(atom_off=ao, atom=atom, bond_off=bo, bond=bond, bond_feat=feat)


def project(v, arrays, native, positions):
    return op.block(v, v, gather(arrays, native), positions)


def source_positions(physical):
    common = physical.graph_cache()
    old = physical.DrawnCache(physical.rel_live_inputs.ROOT / "overlay" / common.root.name)
    overlay = physical.DrawnCache(physical.ROOT / "overlay" / common.root.name)
    return (common, old, overlay)


def sources(unique, missing):
    # Overlay contains the overwhelming majority of generated rows. Check
    # common first for the same backing authority as the original release.
    stores = source_positions(closure.k1)
    ids = np.flatnonzero(missing)
    for i, store in enumerate(stores):
        if not len(ids):
            break
        native = graph.addresses(store, unique["smiles"].gather(ids - 1))
        live = native >= 0
        selected = ids[live]
        ids = ids[~live]
        if not len(selected):
            continue
        columns = graph.columns() if i == 0 else store.columns()
        rows = native[live]
        require(not columns["status"][rows].any(), "unreadable native row")
        sparse = np.full(len(unique) + 1, -1, np.int32)
        sparse[selected] = rows
        yield columns, sparse
    require(not len(ids), "missing native drawing")


def tiles(menus, unique, missing):
    pending = deque()
    with ThreadPoolExecutor(max(1, grant() - 1)) as pool:
        for columns, sparse in sources(unique, missing):
            for v in menus.values():
                rows = sparse[v.index[v.fresh]]
                live = np.flatnonzero(rows >= 0)
                take = live[np.argsort(rows[live])]
                for a in range(0, len(take), 4096):
                    sl = take[a : a + 4096]
                    positions = v.fresh[sl]
                    pending.append(
                        (v.index[positions], pool.submit(project, v, columns, rows[sl], positions))
                    )
                    if len(pending) >= grant() * 2:
                        ids, f = pending.popleft()
                        yield ids, f.result()
        while pending:
            ids, f = pending.popleft()
            yield ids, f.result()


class Writer:
    def __init__(self, w, s, n):
        self.words = w
        self.span = s
        self.index = np.zeros((n + 1, 3), np.int32)
        self.done = np.zeros(n + 1, bool)
        self.done[0] = True
        self.first = self.pos = self.degree = 0

    def add(self, ids, layout):
        require(
            not self.done[ids].any() and len(ids) + 1 == len(layout.offset) == len(layout.pairs),
            "repeated topology allocation",
        )
        self.done[ids] = True
        self.index[ids, 0] = layout.offset[:-1] + self.first
        self.index[ids, 1] = np.diff(layout.offset)
        self.index[ids, 2] = layout.pairs[:-1] + self.pos
        self.first += int(layout.offset[-1])
        self.pos += int(layout.pairs[-1])
        self.degree = max(self.degree, int(layout.degree))
        require(
            self.first < 2**30
            and self.pos < 2**31
            and self.words.write(layout.words) == layout.words.nbytes
            and self.span.write(layout.span) == layout.span.nbytes,
            "topology write failure",
        )


def reuse(writer, menus, unique, count, offset):
    """Only an identical literal and orientation can reuse an existing projection."""
    summary = {}
    for role in ROLES:
        one, two = archive._inputs(role)
        shared = (
            graph.catalogue(one.sid[1:])
            .to_frame()
            .with_row_index("source", offset=1)
            .join(unique, on="smiles", how="inner", validate="m:1")
        )
        shared = shared.unique("id", maintain_order=True)
        src = shared["source"].to_numpy().astype(np.int32)
        ids = shared["id"].to_numpy().astype(np.int32)
        new = ~writer.done[ids]
        summary[role] = int(new.sum())
        if not new.any():
            continue
        ids, src = ids[new], src[new]
        # Bind directed geometry by exact raw atom endpoints. The same
        # constitutional key with a different literal is a different layout.
        for v in menus.values():
            _, a, b = np.intersect1d(v.index[v.fresh], ids, assume_unique=True, return_indices=True)
            verify_overlap(
                v,
                SimpleNamespace(
                    whole=one.whole, cuts=one.cuts, cut_off=one.cut_off, ring=two.ring, ring_off=two.ring_off
                ),
                v.fresh[a],
                src[b],
            )
        arc = archive.opened(role, prior.PINS[role])
        require(arc.sid == io.sha(one.sid), "wrong prior identity index")
        n = np.diff(one.cut_off)[src]
        positions = op.prefix(arc.index[src, 1])
        pairs = op.prefix(n * (n - 1) // 2)
        words = np.empty((positions[-1] * 2, 2), np.uint32)
        span = np.empty(pairs[-1], np.uint16)
        archive._copy(src, arc.index, arc.words, arc.span, positions, pairs, words, span)
        writer.add(ids, op.Layout(positions, pairs, words, span, arc.degree))
        copy_counts(src, one.cut_off, observed_geometry_probe.primary(role), ids, offset, count)
    return summary


@njit(cache=True, nogil=True)
def copy_counts(src, starts, values, ids, offset, out):
    for i, row in enumerate(src):
        key = ids[i]
        n = starts[row + 1] - starts[row]
        if n != offset[key + 1] - offset[key]:
            raise ValueError("changed primary count axis")
        for t in range(n):
            out[offset[key] + t] = values[starts[row] + t]


def issue(tmp):
    start = perf_counter()
    menus, unique = inputs()
    n = len(unique)
    lengths = np.zeros(n + 1, np.int32)
    for v in menus.values():
        lengths[v.index[v.fresh]] = np.diff(v.cut_off)[v.fresh]
    off = op.prefix(lengths)
    count = np.zeros(off[-1], np.uint8)
    ready = perf_counter()
    targets = (tmp / "words", tmp / "span", tmp / "geometry.npz")
    with targets[0].open("xb") as w, targets[1].open("xb") as s:
        writer = Writer(w, s, n)
        reused = reuse(writer, menus, unique, count, off)
        prior_s = perf_counter()
        missing = ~writer.done
        for v in menus.values():
            new = np.zeros(len(v.sid), bool)
            new[v.fresh] = missing[v.index[v.fresh]]
            a = primary.Geometry(v.sid, v.whole.view(np.uint64), v.cut_off, v.cuts.view(np.uint64))
            measured = np.empty(len(v.cuts), np.uint8)
            primary._counts(a, ~new, 1, len(v.sid), measured)
            positions = np.flatnonzero(new)
            copy_counts(positions, v.cut_off, measured, v.index[positions], off, count)
        primaries = perf_counter()
        print("ready", n, reused, "counts", len(count), usage.process(), flush=True)
        for ids, layout in tiles(menus, unique, missing):
            writer.add(ids, layout)
        require(writer.done.all() and count.all(), "incomplete extension")
    payload = {}
    records = {}
    for (role, tag), v in menus.items():
        name = role + "_" + tag
        payload[name] = v.index
        records[name] = dict(
            sid=io.sha(v.sid), cuts=io.sha(v.cuts), ring=io.sha(v.ring), n=len(v.sid), fresh=len(v.fresh)
        )
    with targets[2].open("xb") as f:
        np.savez(f, index=writer.index, off=off, count=count, **payload)
    doc = dict(
        binding=binding(),
        reports=records,
        n=n,
        reused=reused,
        primary=len(count),
        degree=writer.degree,
        edges=writer.first,
        paths=writer.pos,
        files={p.name: io.digest(p) for p in targets},
        read_s=ready - start,
        reuse_s=prior_s - ready,
        count_s=primaries - prior_s,
        project_s=perf_counter() - primaries,
    )
    for p in targets:
        require(not (ROOT / p.name).exists(), "duplicate geometry")
        p.rename(ROOT / p.name)
    return doc


def load(pin):
    doc = read_receipt(ROOT / "geometry.json", pin)
    require(doc["binding"] == binding(), "changed chemistry derivation")

    def column(name, kind):
        return np.memmap(checked(ROOT / name, doc["files"][name]), dtype=kind, mode="r")

    with np.load(checked(ROOT / "geometry.npz", doc["files"]["geometry.npz"]), allow_pickle=False) as f:
        rows = SimpleNamespace(**dict(f))
    words = column("words", "<u4").reshape(-1, 2)
    span = column("span", "<u2")
    require(
        len(rows.index) == doc["n"] + 1
        and len(words) == doc["edges"] * 2
        and len(span) == doc["paths"]
        and len(rows.count) == doc["primary"]
        and rows.count.all(),
        "incomplete physical axes",
    )
    return doc, rows, words, span


def gather_geometry(stage, role, tag, v, two):
    doc, rows, words, span = stage
    name = role + "_" + tag
    info = doc["reports"][name]
    ids = getattr(rows, name)
    require(
        io.sha(v.sid) == info["sid"]
        and io.sha(v.cuts) == info["cuts"]
        and io.sha(two.ring) == info["ring"]
        and len(ids) == info["n"],
        "unmatched chemical topology",
    )
    n = np.diff(v.cut_off)
    a = op.prefix(rows.index[ids, 1])
    b = op.prefix(n * (n - 1) // 2)
    out = np.empty((a[-1] * 2, 2), np.uint32)
    paths = np.empty(b[-1], np.uint16)
    archive._copy(ids, rows.index, words, span, a, b, out, paths)
    packed = observed_geometry.Graph(np.column_stack([a[:-1], np.diff(a), b[:-1]]), out, paths, doc["degree"])
    counts = np.empty(len(v.cuts), np.uint8)
    copy_counts(ids, rows.off, rows.count, np.arange(len(ids)), v.cut_off, counts)
    return counts, packed


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        doc = issue(Path(tmp))
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("binding", "reports")})
    io.stamp(ROOT / "geometry.json", doc)
