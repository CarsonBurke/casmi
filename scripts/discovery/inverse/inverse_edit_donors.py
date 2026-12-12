"""Physical measured parents for the signed v13 literal archive, without access to targets."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import set_num_threads

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import local_transduction as law
from casmi.structure.digests import DigestStore
from scripts.discovery import historical_exposure_stats as hist
from scripts.discovery import incumbent_transfer as archive
from scripts.discovery import inverse_writer as io
from scripts.discovery import ion_bridge_graph as physical
from scripts.discovery import reference_v13 as ref
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33.masked_policy import opaque

ROOT = Path("data/tmp/discovery_inverse_edit_v13_20261212")
WIDTH = 25


def binding():
    return dict(
        orders=archive.ISSUED,
        slates=archive.SLATES,
        roster=hist.SHA,
        library=ref.PROFILE,
        operator=digest(__file__),
        dependencies={
            m.__name__: digest(m.__file__) for m in (law, physical, edits, ref, ref.measured, ref.raw.match)
        },
        role="history",
        allow_promotion=False,
        allow_evaluation=False,
    )


def literals(ids):
    ledger = pl.read_parquet(checked(hist.ROOT / "ledger.parquet", hist.SHA), columns=["uid", "qid"])
    lookup = {opaque(u): q for u, q in ledger.iter_rows()}
    require(set(lookup) == set(ids) and len(lookup) == 845, "wrong history")
    groups = pl.DataFrame(dict(qid=[lookup[q] for q in ids], ordinal=np.arange(len(ids))))
    prior = pl.scan_parquet(checked(archive.ROOT / "v13_slates.parquet", archive.SLATES))
    candidates = (
        prior.filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(groups["qid"].implode()))
        .select("qid", "ik14", "mk", "smiles", "member", "written", "score")
        .collect()
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .unique(["qid", "mk"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(WIDTH)
        .join(groups, on="qid", validate="m:1")
        .sort(["ordinal", "score", "ik14"], descending=[False, True, False])
    )
    emitted = pl.read_parquet(checked(archive.ROOT / "v13_issued.parquet", archive.ISSUED)).filter(
        pl.col("variant") == "ship_raw"
    )
    issued = dict(emitted.select("qid", "issued").iter_rows())
    for q, keys in candidates.group_by("qid", maintain_order=True).agg("mk").iter_rows():
        require(keys == issued[q], "different v13 order")
    require(
        np.array_equal(
            candidates["ordinal"].to_numpy(),
            np.repeat(np.arange(len(ids)), [len(issued.get(q, ())) for q in groups["qid"]]),
        ),
        "incomplete first 25",
    )
    return dict(
        owner=candidates["ordinal"].to_numpy(),
        keys=candidates["mk"].to_numpy().astype("S14"),
        member=candidates["member"].to_numpy(),
        written=candidates["written"].to_numpy(),
        score=candidates["score"].to_numpy(),
    ), candidates["smiles"]


def reference():
    data, reports = ref.load()
    lib = data["history"]
    search = ref.source.observed_search.load("history", ref.raw.release.PINS["history"][0])
    require(sha(search.ids) == reports["history"]["owners"], "different owners")
    query = ref.raw.match.acquisitions("history", search)
    return search.ids, query, lib


def catalogue(lib):
    panel = ref.metadata.panel_spectra
    meta = ref.raw.source._bound(panel.LIBRARY / "meta.parquet", panel.LIBRARY_META)
    owner = pl.read_parquet(meta, columns=["mol_id"])["mol_id"].to_numpy()[lib.row]
    ids, scan = np.unique(owner, return_inverse=True)
    source = ref.raw.source._bound(panel.STRUCTURES, ref.metadata.panel_allowlist.STRUCTURES_SHA)
    names = (
        pl.scan_parquet(source)
        .filter(pl.col("mol_id").is_in(pl.Series(ids).implode()))
        .select("mol_id", "smiles")
        .sort("mol_id")
        .collect()
    )
    require(np.array_equal(names["mol_id"], ids), "different reference")
    rows = physical.addresses(physical.graph_cache(), names["smiles"])
    store = DigestStore()
    store.check()
    require(np.all(rows >= 0), "missing graph row")
    order = np.argsort(scan)
    ptr = np.r_[0, np.bincount(scan).cumsum()]
    tokens = lib.key[order[ptr[:-1]]]
    require(
        np.array_equal(tokens[scan], lib.key) and len(np.unique(tokens)) == len(tokens), "nonunique memory"
    )
    cols = physical.columns()
    valid = (rows < len(store)) & (cols["status"][rows] == 0)
    identity = np.zeros(len(rows), np.uint64)
    identity[valid] = store.identity[rows[valid]]
    require(np.count_nonzero(identity) == 175837, "changed signed availability")
    print(
        "availability",
        len(rows),
        int((rows >= len(store)).sum()),
        int((cols["status"][rows] != 0).sum()),
        flush=True,
    )
    lookup = np.argsort(identity)
    return rows, order, ptr, lookup, identity[lookup]


def graph(cols, i):
    return edits.inputs(io.graph_arrays(cols, i))


def verify(cols, addr, rows, lookup, identity):
    if addr < 0 or cols["status"][addr]:
        return []
    child = graph(cols, addr)
    target = law.code(*child)
    forms, hashes, moves = law.products(*child, law.ALL)
    left, right = (np.searchsorted(identity, hashes, side=side) for side in ("left", "right"))
    out = []
    seen = set()
    for k in np.flatnonzero((hashes > 0) & (right > left)):
        rule = moves[k, 0] ^ 1
        for j in lookup[left[k] : right[k]]:
            if (j, rule) in seen or cols["status"][rows[j]]:
                continue
            parent = graph(cols, rows[j])
            if not np.array_equal(law.code(*parent), forms[k, : forms[k, -1]]):
                continue
            made, _, sites = law.products(*parent, np.array([rule], np.int64))
            hit = (made[:, -1] == len(target)) & (made[:, : len(target)] == target).all(1)
            require(len(target) and hit.any(), "invalid round trip")
            seen.add((j, rule))
            for move in sites[hit]:
                out.append((j, *move))
    return out


def contacts(occurrence, owner, rows, order, ptr, query, lib):
    """Compare every scan of every proposed parent for copy exclusion, including off-carrier."""
    links = []
    edges = []
    touched = {}
    carriers = {a: chem.parse_adduct(a) for a in set(query.adduct) if isinstance(a, str)}
    for position, options in enumerate(occurrence):
        who = owner[position]
        for p, *move in options:
            key = (who, p, move[0])
            if key not in touched:
                selected = []
                scans = order[ptr[p] : ptr[p + 1]]
                for i in range(query.starts[who], query.starts[who + 1]):
                    ion = carriers.get(query.adduct[i])
                    if ion is None or ion.n_mol != 1:
                        continue
                    delta = law.MASS[move[0]] / abs(ion.charge)
                    same = (lib.negative[scans] == (query.mode[i] < 0)) & (
                        lib.adduct[scans] == query.adduct[i]
                    )
                    error = np.abs(query.pmz[i] - lib.pmz[scans] - delta)
                    for j in scans[same & (error <= max(0.006, query.pmz[i] * 3e-5))]:
                        selected.append((i, j))
                touched[key] = len(links) if selected else -1
                if selected:
                    links.append((who, p, scans, selected))
            if touched[key] >= 0:
                edges.append((position, touched[key], rows[p], *move))
    require(len(links) > 0, "no parent links")
    edge = np.array(edges, np.int32)
    who = np.array([item[0] for item in links])
    allrows = np.concatenate([item[2] for item in links])
    full = np.repeat(np.arange(len(who)), [len(item[2]) for item in links])
    pairs = np.array([(k, i, j) for k, item in enumerate(links) for i, j in item[3]], np.int32)
    chosen = np.unique(allrows)
    source = ref.raw.source
    peaks = source._arrays(ref.metadata.panel_spectra.LIBRARY, source.PHYSICAL)
    raw = SimpleNamespace(off=peaks.peak_off, mz=peaks.mz, power=peaks.intensity)
    offset, lib.mz, lib.power = ref.measured.packed(raw, lib.row[chosen])
    length = np.zeros(len(lib.row), np.int64)
    length[chosen] = np.diff(offset)
    lib.off = np.r_[0, length.cumsum()]
    meta = SimpleNamespace(
        owner=who, all_rows=allrows, full_link=full, link=pairs[:, 0], qi=pairs[:, 1], ri=pairs[:, 2]
    )
    veto, alignment = ref.measured.evaluate(lib, query, meta)
    use = veto[pairs[:, 0]] == 0
    require(np.isfinite(alignment[use]).all() and (alignment[use, :2] < 0.950001).all(), "copy survives")
    return dict(edges=edge[veto[edge[:, 1]] == 0], pairs=pairs[use], nlinks=len(links)), int(
        (veto != 0).sum()
    )


def run():
    set_num_threads(grant())
    start = perf_counter()
    ids, query, lib = reference()
    literals_, names = literals(ids)
    rows, order, ptr, lookup, identity = catalogue(lib)
    child = physical.addresses(physical.graph_cache(), names)
    cols = physical.columns()
    distinct, first, back = np.unique(child, return_index=True, return_inverse=True)
    jobs = np.argsort(first)
    owner = literals_["owner"]
    split = np.searchsorted(first[jobs], np.searchsorted(owner, 16))
    print("coverage", len(child), int((child >= 0).sum()), len(distinct), perf_counter() - start, flush=True)

    def one(i):
        return verify(cols, distinct[i], rows, lookup, identity)

    with ThreadPoolExecutor(max_workers=grant()) as pool:
        outputs = [one(jobs[0]), *pool.map(one, jobs[1:split])]
        print("profile", split, sum(map(len, outputs)), perf_counter() - start, flush=True)
        outputs.extend(pool.map(one, jobs[split:]))
    occurrence = [outputs[j] for j in np.argsort(jobs)[back]]
    print("graph", sum(map(len, occurrence)), perf_counter() - start, flush=True)
    arrays, veto = contacts(occurrence, owner, rows, order, ptr, query, lib)
    edges = arrays["edges"]
    positions = np.unique(edges[:, 0])
    owners = np.unique(owner[positions])
    rivals = np.unique(edges[:, :2], axis=0)
    competing = np.unique(
        owner[edges[np.isin(edges[:, 1], np.flatnonzero(np.bincount(rivals[:, 1]) > 1)), 0]]
    )
    path = ROOT / "contacts.npz"
    with path.open("xb") as f:
        np.savez(f, **literals_, **arrays, child=child)
    return dict(
        binding=binding(),
        file=digest(path),
        owners=sha(ids),
        covered=len(owners),
        positions=len(positions),
        members=int(literals_["member"][positions].sum()),
        writes=int(literals_["written"][positions].sum()),
        parents=len(np.unique(edges[:, 2])),
        veto=veto,
        links=arrays["nlinks"],
        pairs=len(arrays["pairs"]),
        edges=len(edges),
        competing=len(competing),
        missing=int((child < 0).sum()),
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    print({k: v for k, v in report.items() if k != "binding"})
    io.stamp(ROOT / "contacts.json", report)
