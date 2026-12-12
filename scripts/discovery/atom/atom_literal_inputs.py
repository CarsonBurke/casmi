"""Join only the two exposed 41161 acquisition and drawing axes. No judge or rank fields."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from casmi.queries import read_queries
from casmi.structure.featurise import _rows
from casmi.structure.graph import graph_cache
from scripts.discovery import atom_context_build as pack
from scripts.discovery import atom_context_w1, observed_search, refit_spectra_features
from scripts.discovery import atom_measurement_store as store
from scripts.discovery import retrieval_agree_inputs as inputs
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_atom_literal_20261212")
PREPARED = "29e24624e0ae1f96fa4f5b478be40434d5c34fc4e8030882a7f8b0e3455dec77"
PANELS = ("h1", "np500")


def panel(name):
    raw, query, _, n, _ = inputs.PANELS[name]
    proof = read_receipt(inputs.ROOT / "receipt.json", PREPARED)
    require(proof["allow_promotion"] is False, "unexpected permissions")
    record = proof[name]
    path = checked(inputs.ROOT / f"{name}.npz", record["sha256"])
    with np.load(path) as f:
        qid, owner, drawing = (f[k] for k in ("qid", "owner", "drawing"))
        sparse = tuple(f[k] for k in ("ptr", "idx", "w"))
    rows = inputs.slots(name)
    names = rows["smiles"].unique(maintain_order=True)
    require(
        sha(names.to_numpy().astype("S")) == record["names"]
        and np.array_equal(qid[owner], rows["qid"])
        and names.gather(drawing).equals(rows["smiles"]),
        "literal order",
    )
    q = read_queries(checked(*query)).select(pl.col("qid").cast(pl.Int64), "molecule_id")
    require(len(q) == q["molecule_id"].n_unique() == n, "query count")
    scans = (
        pl.scan_parquet(checked(*raw))
        .filter(pl.col("molecule_id").is_in(q["molecule_id"].implode()))
        .select(sorted(observed_search.live_writer._RAW))
        .collect()
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        selected = Path(tmp) / "scans.parquet"
        scans.write_parquet(selected)
        ids, observed, _, b = observed_search.read(selected)
    axis = pl.DataFrame({"molecule_id": ids}).join(
        q, on="molecule_id", how="left", validate="1:1", maintain_order="left"
    )
    require(
        len(scans) == record["scans"]
        and (observed > 0).all()
        and np.array_equal(axis["qid"], qid)
        and np.array_equal(np.diff(b.owner_offsets), observed)
        and all(
            np.array_equal(a, r)
            for a, r in zip(observed_search.inverse_live.observations(b), sparse, strict=True)
        ),
        "acquisition drift",
    )
    charge = refit_spectra_features._adducts(b._vocab)[:, 0][b.adduct_id]
    values = dict(
        scan=b.scan,
        owner_offsets=b.owner_offsets,
        peak_off=b.peak_off,
        mz=b.mz,
        intensity=b.intensity,
        pmz=b.precursor_mz,
        adduct=b.adduct_id,
        charge=charge,
        ce=b.ce,
    )
    values = {k: np.asarray(v, dtype=store.TYPES[k]) for k, v in values.items()}
    store.validate(store.Measurements(qid, **values))
    print(name, len(names), len(b), len(b.mz), flush=True)
    return rows["smiles"], dict(owners=qid, owner=owner, depth=np.diff(sparse[0]), **values)


def build(scope):
    ROOT.mkdir(exist_ok=True)
    program = digest(__file__)
    records = {name: panel(name) for name in PANELS}
    names = pl.concat([s for s, _ in records.values()]).unique(maintain_order=True)
    cache = graph_cache()
    rows = _rows(names, cache.found(names)).copy()
    print("profile", len(names), "missing", int(sum(rows < 0)), usage.process(), flush=True)
    old = atom_context_w1.fallback(names, cache, rows) if (rows < 0).any() else None
    live = np.flatnonzero(rows >= 0)
    order = live[np.argsort(rows[live])]
    p = np.searchsorted(rows[order], pack.native.PHYSICAL)
    cols = cache.columns()

    def blocks():
        if p:
            yield from pack.native.ordered(
                pack.graph.mount.CATALOGUE / "graph", rows[order[:p]], pack.graph.GRAPH
            )
        for s in range(p, len(order), 8192):
            yield None, pack.drawings.gather(cols, rows[order[s : s + 8192]])
        if old is not None:
            yield None, old

    joined = pack.graph.reader.join(blocks())
    restore = np.argsort(np.r_[order, np.flatnonzero(rows < 0)])
    require(
        len(names) == len(restore) == len(joined["status"]) and not joined["status"].any(), "missing graph"
    )
    a, b, isolated, split = pack.encode(
        *(joined[k] for k in ("atom_off", "atom", "bond_off", "bond", "bond_feat"))
    )
    graphs = dict(
        atom=a, bond=b, **{k: np.r_[0, joined[k]].astype(np.int32) for k in ("atom_off", "bond_off")}
    )
    maximum = int(np.diff(graphs["atom_off"]).max())
    print("graphs", len(a), len(b), maximum, isolated, split, flush=True)
    files = {}
    indexed = names.gather(np.argsort(restore)).to_frame().with_row_index("index", offset=1)
    for name, (literals, fields) in records.items():
        index = literals.to_frame().join(
            indexed, on="smiles", how="left", validate="m:1", maintain_order="left"
        )["index"]
        require(
            index.null_count() == 0
            and names.gather(np.argsort(restore)[index.to_numpy() - 1]).equals(literals),
            "wrong inverse",
        )
        files[name] = archive.save(ROOT / f"{name}.npz", index=index.to_numpy().astype(np.int32), **fields)
    files["graphs"] = archive.save(ROOT / "graphs.npz", **graphs)
    require(program == digest(__file__), "source changed")
    archive.publish(
        ROOT / "inputs.json",
        scope,
        code=program,
        archive=PREPARED,
        native=pack.graph.GRAPH,
        drawn=cache.generation(),
        files=files,
        maximum=maximum,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        build(scope)
