"""Apply every matched local action. No SMILES parsing, RDKit generation or answer access."""

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import local_drawings as drawings
from scripts.discovery import inverse_writer as io
from scripts.discovery import ion_bridge_graph, observed_sites, unified_graphs
from scripts.discovery import novel_parent_select as selection
from scripts.discovery import observed_bridge_issue as native
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery import rel_completion_raw_issue as earlier
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "fc41b75440b4631b47a0d6ff9dafdf4386a1c3eb4632b87f902a8097cb2b8516"
ROOT = selection.ROOT
parent = selection.parent


def binding():
    return dict(
        choices=PIN,
        graph=native.GRAPH_PIN,
        native=io.digest(observed_sites.__file__),
        rules=io.digest(parent.law.__file__),
        transport=io.digest(drawings.__file__),
        operator=io.digest(__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def graphs(sids):
    """Catalogue graphs via the signed, portable compressed native bundle.

    Spectral donors outside the catalogue are separately signed native store
    addresses. Never substitute another spelling for those positions.
    """
    physical = sids[sids < observed_sites.PHYSICAL]
    out = {}
    for sl, table in observed_sites.ordered(native.GRAPH, physical, native.GRAPH_PIN):
        for j, sid in enumerate(physical[sl]):
            out[sid] = edits.inputs(io.graph_arrays(table, j))
    extra = sids[len(physical) :]
    if len(extra):
        cols = ion_bridge_graph.columns()
        require((cols["status"][extra] == 0).all(), "unresolved library parent")
        for sid in extra:
            out[sid] = edits.inputs(io.graph_arrays(cols, sid))
        cache.release_random()
    require(len(out) == len(sids), "parent graph missing")
    return out


def expand(choices, table, tmp):
    block = choices["block"]
    active = block[:-1]
    sids, shifts = choices["sid"][active], choices["shift"][active]
    spectral = np.flatnonzero(choices["anchor"] >= 0)
    require(
        all(
            len(table[choices["sid"][i]][0]) == choices["atoms"][choices["anchor"][i]] for i in spectral
        ),
        "wrong spectral site axis",
    )

    def product(k):
        graph = table[sids[k]]
        codes, keys, handles = parent.law.products(*graph, parent.RULES[shifts[k]])
        live = keys > 0
        refused = int(len(keys) - live.sum())
        size, stream = earlier.flatten(codes[live])
        return size, stream, keys[live], handles[live].astype(np.int16), refused

    workers = grant()
    tasks = ((k,) for k in range(len(active)))
    counts, hashes, handles, widths = [], [], [], []
    skipped = 0
    path = tmp / "routes.i32"
    with path.open("xb", buffering=4 << 20) as f, ThreadPoolExecutor(max_workers=workers) as pool:
        for n, code, keys, move, refused in unified_graphs.bounded(pool, tasks, product, workers * 3):
            counts.append(len(n))
            skipped += refused
            if not len(n):
                continue
            widths.append(n)
            hashes.append(keys)
            handles.append(move)
            require(f.write(code) == code.nbytes, "incomplete drawing payload")
    raw = np.memmap(path, dtype="<i4", mode="r")
    off = np.r_[0, np.cumsum(np.concatenate(widths), dtype=np.int64)]
    return raw, off, np.concatenate(hashes), np.concatenate(handles), np.asarray(counts), skipped


def addresses(rows, count, handles, slot):
    """Each private offer has a single physical graph, retaining every distinct derivation."""
    # Repeat the graph edits under each owner allowed to use that parent.
    per = np.repeat(np.arange(len(count)), np.diff(rows["block"]))
    paths = count[per]
    request = np.repeat(np.arange(len(per), dtype=np.int32), paths)
    relative = np.arange(len(request)) - np.repeat(np.cumsum(paths) - paths, paths)
    which = (np.cumsum(count) - count)[per[request]] + relative
    delta = handles[which]
    support = drawings.site_values(delta, request, rows["anchor"], rows["site"])
    graph = slot[which]
    idx = np.lexsort((graph, request, rows["owner"][request]))
    # Symmetry-related edits count once. Preserve the strongest matched site.
    starts = np.flatnonzero(np.r_[True, (np.diff(graph[idx]) != 0) | (np.diff(request[idx]) != 0)])
    chosen = idx[starts]
    return dict(
        request=request[chosen],
        graph=graph[chosen],
        support=np.maximum.reduceat(support[idx], starts),
        rule=delta[chosen, 0],
        move=delta[chosen],
        orbit_off=np.r_[starts, len(idx)].astype(np.int32),
        orbit_move=delta[idx],
    )


def run(tmp):
    before = perf_counter()
    doc, choice = selection.load(PIN)
    table = graphs(np.unique(choice["sid"]))
    loaded = perf_counter()
    print("loaded", len(table), loaded - before, flush=True)
    raw, off, digests, handle, counts, refused = expand(choice, table, tmp)
    del table
    written = perf_counter()
    print("written", len(digests), written - loaded, flush=True)
    take, slot = drawings.collapse(raw, off, digests)
    codes, width = drawings.trim(raw, off, take)
    ptr = np.r_[0, np.cumsum(width, dtype=np.int64)]
    level = np.repeat(choice["block"][:-1], counts)[take]
    require(drawings.formula_matches(codes, ptr, choice["formula"], level), "incorrect product formula")
    assignment = addresses(choice, counts, handle, slot)
    seen = np.unique(choice["owner"][assignment["request"]])
    path = tmp / "drawings.npz"
    with path.open("xb") as f:
        np.savez(f, length=width, digest=digests[take], **assignment)
    exact = tmp / "exact.i32"
    with exact.open("xb") as f:
        require(f.write(codes) == codes.nbytes, "incomplete canonical stream")
    summary = dict(
        binding=binding(),
        n=doc["n"],
        roles=doc["roles"],
        addresses=io.digest(path),
        exact=io.digest(exact),
        physical=len(take),
        proposed=len(digests),
        paths=len(assignment["graph"]),
        decisions=int((counts > 0).sum()),
        active=len(seen),
        refused=refused,
        graph_load_s=loaded - before,
        writing_s=written - loaded,
        consolidate_s=perf_counter() - written,
    )
    for name in (path, exact):
        dest = ROOT / name.name
        require(not dest.exists(), "existing drawing issuance")
        name.rename(dest)
    return summary


def load(pin):
    doc = read_receipt(ROOT / "drawings.json", pin)
    require(doc["binding"] == binding(), "changed drawing issue")
    with np.load(checked(ROOT / "drawings.npz", doc["addresses"]), allow_pickle=False) as f:
        rows = dict(f)
    exact = np.memmap(checked(ROOT / "exact.i32", doc["exact"]), mode="r", dtype="<i4")
    off = np.r_[0, np.cumsum(rows["length"], dtype=np.int64)]
    require(len(exact) == off[-1] and len(off) == doc["physical"] + 1, "wrong exact transport")
    return doc, rows, exact, off


if __name__ == "__main__":
    from pathlib import Path

    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        doc = run(Path(tmp))
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("roles", "binding")})
    io.stamp(ROOT / "drawings.json", doc)
