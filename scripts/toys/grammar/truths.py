"""Toy T-D: populations for closure.py beyond the temporal sample, cut as the world is (`mmp_reach._single`: the
stereo-free canonical tautomer, every single cut).

- `cleanz`: novel_z v3 clean z (z_np + z_other, 688; agents/novel-read/join/truths.parquet), corpus SMILES.
- `m4`: the 185 post-2017 NPs with library spectra (reach_20261111 temporal_spectra_targets.parquet).

Writes OUT/<name>/sample.parquet (id = corpus mol_id, ik14 = metric key, formula, heavy, pool, in_world) and
cuts.parquet. A truth whose key the world holds is marked `in_world` (listed, not a closure question).

    python truths.py OUT
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import polars as pl

from casmi.studies.mmp_reach import CUTS, MOLS, _single
from casmi.usage import Scope, process

ROOT = Path("/home/marvin/Documents/repositories/casmi")
MMP = ROOT / "data/tmp/mmp_20261109"


def populations() -> dict[str, pl.DataFrame]:
    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    z = pl.read_parquet(ROOT / "data/tmp/aligned_20261116/agents/novel-read/join/truths.parquet", columns=["qid", "pool"])
    z = z.join(corpus, left_on="qid", right_on="mol_id").select(id="qid", smiles="smiles", pool="pool")
    m4 = pl.read_parquet(ROOT / "data/tmp/reach_20261111/temporal_spectra_targets.parquet", columns=["mol_id", "smiles"])
    m4 = m4.select(id="mol_id", smiles="smiles", pool=pl.lit("m4"))
    return {"cleanz": z, "m4": m4}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    world_keys = pl.scan_parquet(MMP / "world/mols-*.parquet").select("key").unique().collect()["key"]
    meta = {}
    with Scope() as scope:
        for name, pop in populations().items():
            mols, cuts = [], []
            with mp.get_context("forkserver").Pool(8) as pool:
                for mol, rows in pool.imap(_single, pop.select("id", "smiles").iter_rows(), chunksize=4):
                    if mol is not None:
                        mols.append(mol)
                        cuts.extend(rows)
            m = pl.DataFrame(mols, schema=MOLS, orient="row").join(pop.select("id", "pool"), on="id")
            m = m.select("id", ik14="key", formula="formula", heavy=pl.col("heavy").cast(pl.Int64), pool="pool",
                         in_world=pl.col("key").is_in(world_keys.implode()), nn_tanimoto=pl.lit(None, pl.Float64))
            d = out / name
            d.mkdir(parents=True, exist_ok=True)
            m.write_parquet(d / "sample.parquet")
            pl.DataFrame(cuts, schema=CUTS, orient="row").write_parquet(d / "cuts.parquet")
            meta[name] = {"input": pop.height, "standardised": m.height, "in_world": int(m["in_world"].sum()),
                          "cuts": len(cuts)}
    meta |= {"scope": scope.report(), "main": process()}
    (out / "truths.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
