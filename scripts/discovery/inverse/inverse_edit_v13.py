"""Post-grade ceiling for observed edits on v13's exposed history. No per-query outputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import novel_witness as witness
from scripts.discovery import reference_v13 as ref
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_inverse_edit_v13_20261212")


def inventory():
    data, reports = ref.load()
    lib = data["history"]
    panel = ref.metadata.panel_spectra
    path = ref.raw.source._bound(panel.LIBRARY / "meta.parquet", panel.LIBRARY_META)
    owner = pl.read_parquet(path, columns=["mol_id"])["mol_id"].to_numpy()[lib.row]
    ids, scan = np.unique(owner, return_inverse=True)
    source = ref.raw.source._bound(panel.STRUCTURES, ref.metadata.panel_allowlist.STRUCTURES_SHA)
    names = (
        pl.scan_parquet(source)
        .filter(pl.col("mol_id").is_in(pl.Series(ids).implode()))
        .select("mol_id", "smiles")
        .sort("mol_id")
        .collect()
    )
    require(np.array_equal(names["mol_id"], ids), "misaligned approved corpus")
    rows = witness.ion_bridge_graph.addresses(witness.graph_cache(), names["smiles"])
    cols = witness.ion_bridge_graph.columns()
    store = witness.DigestStore()
    store.check()
    good = (rows >= 0) & (rows < len(store)) & (cols["status"][np.maximum(rows, 0)] == 0)
    identity = np.zeros(len(rows), np.uint64)
    identity[good] = store.identity[rows[good]]
    order = np.argsort(scan)
    ptr = np.r_[0, np.bincount(scan).cumsum()]
    lookup = np.argsort(identity)
    info = dict(
        owners=len(ids),
        represented=int((identity != 0).sum()),
        missing=int((rows < 0).sum()),
        scans=len(scan),
        keys=len(np.unique(lib.key)),
    )
    print(info, flush=True)
    return lib, reports["history"], cols, rows, order, ptr, lookup, identity[lookup], info


def compatible(delta, query, rows, lib, owner):
    for i in range(query.starts[owner], query.starts[owner + 1]):
        ion = chem.parse_adduct(query.adduct[i]) if isinstance(query.adduct[i], str) else None
        if ion is None or ion.n_mol != 1:
            continue
        take = rows[(lib.adduct[rows] == query.adduct[i]) & (lib.negative[rows] == (query.mode[i] < 0))]
        error = np.abs(query.pmz[i] - lib.pmz[take] - delta / abs(ion.charge))
        if np.any(error <= max(0.006, query.pmz[i] * 3e-5)):
            return True
    return False


def run():
    lib, receipt, cols, rows, order, ptr, lookup, identity, info = inventory()
    search = ref.source.observed_search.load("history", ref.raw.release.PINS["history"][0])
    require(sha(search.ids) == receipt["owners"], "wrong roster")
    query = ref.raw.match.acquisitions("history", search)
    _, _, keys, names, _ = witness.observed_issue_grade.history(search)
    panel = audit.align(np.sort(search.ids))
    panel = panel[np.searchsorted(panel["owner"].to_numpy(), search.ids)]
    require(np.array_equal(panel["truth_key"].to_numpy(), keys), "misaligned history")
    target = witness.ion_bridge_graph.addresses(witness.graph_cache(), pl.Series("smiles", names))

    def graph(i):
        return witness.edits.inputs(witness.io.graph_arrays(cols, i))

    def assess(i):
        addr = target[i]
        if addr < 0 or cols["status"][addr]:
            return False, 0, 0
        reverse = witness.reverse(graph(addr))
        if reverse is None:
            return True, 0, 0
        truth, forms, hashes, rules = reverse
        left, right = (np.searchsorted(identity, hashes, side=side) for side in ("left", "right"))
        emitted = set()
        matched = set()
        for k in np.flatnonzero((hashes > 0) & (right > left)):
            for j in lookup[left[k] : right[k]]:
                if j in matched:
                    continue
                parent = graph(rows[j])
                if not np.array_equal(witness.lt.code(*parent), forms[k, : forms[k, -1]]):
                    continue
                made, _, _ = witness.lt.products(*parent, rules[k : k + 1])
                same = made[:, -1] == len(truth)
                require(len(truth) and np.any((made[same, : len(truth)] == truth).all(1)), "failed roundtrip")
                scans = order[ptr[j] : ptr[j + 1]]
                require(not np.any(lib.key[scans] == keys[i].encode()), "direct self alias")
                emitted.add(j)
                if compatible(witness.lt.MASS[rules[k]], query, scans, lib, i):
                    matched.add(j)
        return True, len(emitted), len(matched)

    first = assess(0)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        out = np.array([first, *pool.map(assess, range(1, len(target)))])
    raw = panel["v13_raw_window"].to_numpy()
    masked = panel["masked_c3"].to_numpy()
    hit = (
        sum(
            panel[k].to_numpy().astype(int)
            for k in ("v13_db_candidate", "v13_write_candidate", "v13_other_candidate")
        )
        > 0
    )
    weights = np.where(masked, 0.15 / 238, 0.85 / 607)
    require(abs(raw @ weights - 0.780506063017) < 1e-8 and np.all(hit[raw > 0]), "changed v13 credit")
    summary = {}
    for n, m in audit.cells(panel).items():
        if n not in ("all", "v13_C1C2", "c3", "C1", "C2", "C2_np", "C2_e180", "C3_np", "C3_e180"):
            continue
        stats = dict(n=int(m.sum()), drawings=int(out[m, 0].sum()))
        for k, col in (("graph", 1), ("carrier", 2)):
            flag = m & (out[:, col] > 0)
            stats[k] = dict(
                hits=int(flag.sum()),
                contacts=int(out[m, col].sum()),
                new=int((flag & ~hit).sum()),
                unpaid=int((flag & (raw == 0)).sum()),
                first=int((flag & (raw == 1)).sum()),
                gain=float(weights[flag] @ (1 - raw[flag])),
            )
        summary[n] = stats
    return dict(
        source=digest(__file__),
        reference=ref.PROFILE,
        ledger=audit.hist.SHA,
        witness=digest(witness.__file__),
        inventory=info,
        panels=summary,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True)
    witness.io.stamp(ROOT / "ceiling.json", result)
    print(result["panels"], result["process"], result["scope"])
