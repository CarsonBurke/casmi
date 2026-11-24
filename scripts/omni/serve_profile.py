"""omni serve's CPU stages timed one by one on a slice of a built table (`evaluate.pack`'s output, with its
edges.npz): the shared molecule cache's lookup, the records' copy into packed/, the spectra pack, the read set and
the reader's shape fit; and, apart, featurisation from cold (a fresh molecule cache) at several worker counts.

    python scripts/omni/serve_profile.py --src data/tmp/verifier_20261122/np500/table --queries 60 \
        --work data/tmp/omnirow_20261123/serveprof [--cold 2000 --workers 1,2,4]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl


def lap(stages: dict, name: str, t0: float) -> float:
    stages[name] = round(time.monotonic() - t0, 3)
    print(f"{name}: {stages[name]:.2f} s", flush=True)
    return time.monotonic()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--queries", type=int, default=60)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--cold", type=int, default=0)
    ap.add_argument("--workers", default="1,2,4")  # no pool above 4 (host rule)
    a = ap.parse_args()

    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import pack_store
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni import data as odata
    from casmi.omni import evaluate as ev
    from casmi.omni.serve import FWD_V2_PACKING
    from casmi.spectra import SpectrumStore

    build = json.loads((a.src / "build.json").read_text())
    t_all = pl.read_parquet(a.src / "table.parquet")
    q_all = pl.read_parquet(a.src / "queries.parquet")
    keep = q_all["qid"].head(a.queries)
    q = q_all.filter(pl.col("qid").is_in(keep.implode()))
    t = t_all.filter(pl.col("qid").is_in(keep.implode()))
    # (qid, ik14, smiles): the rows the table was built from (the verifier's rows.parquet beside it)
    smiles_of = pl.read_parquet(a.src.parent / "rows.parquet", columns=["qid", "ik14", "smiles"])
    out = {"rows": t.height, "queries": q.height}
    st = {}
    work = a.work / "pack"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    if True:
        smiles = t.join(smiles_of, on=["qid", "ik14"], how="left")["smiles"]
        t0 = time.monotonic()
        located = records(smiles.unique(maintain_order=True), 8, lambda m: None)
        t0 = lap(st, "records_lookup", t0)
        mols = MolStore(mol_cache())
        refs = [(mols, int(i)) for i in located["idx"].to_numpy()]
        t0 = time.monotonic()
        pack_store(refs, work / "packed")
        t0 = lap(st, "pack_store", t0)
        out["packed_bytes"] = sum(f.stat().st_size for f in (work / "packed").iterdir())
    spectra = SpectrumStore(Path(build["store"]))
    t0 = time.monotonic()
    ids = np.unique(np.concatenate([np.asarray(s, np.int64) for s in q["spectra"].to_list()]))
    ev.PackedSpectra.build(spectra, ids, max_peaks=FWD_V2_PACKING["max_peaks"],
                           power=FWD_V2_PACKING["intensity_power"]).save(work / "spectra")
    t0 = lap(st, "spectra_pack", t0)
    out["stages"] = st
    print(json.dumps(out), flush=True)

    if a.cold:

        smiles = smiles_of["smiles"].unique().sort().sample(a.cold, seed=0)
        cold = {}
        for w in map(int, a.workers.split(",")):
            with tempfile.TemporaryDirectory(dir=a.work) as d:
                cache = mol_cache(Path(d))
                t0 = time.monotonic()
                cache.rows(smiles, workers=w, chunk=256)
                cold[w] = round((time.monotonic() - t0) / a.cold * 1e3, 3)
                print(f"cold featurisation, {w} workers: {cold[w]} ms per molecule", flush=True)
        out["cold_ms_per_mol"] = cold
    print(json.dumps(out), flush=True)
    _ = (odata, SimpleNamespace)


if __name__ == "__main__":
    main()
