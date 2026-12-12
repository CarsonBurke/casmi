"""Hard same-formula decoys: for each corpus structure, the database isomers most similar to it.

A test query ranks its truth against every database isomer of its formula (median ~5,000), and the
isomers that outrank it are its structural relatives: the inverse model's confusers among eval C2
truths have mean Morgan Tanimoto 0.39 (np) / 0.49 (pub) to the truth against 0.23-0.26 for random
isomers, and 94 % are PubChem compounds outside COCONUT/LOTUS. The same-formula decoys
(`casmi.data.decoys`, a random 48 per formula) rarely contain them. Here each structure gets the
`--per-mol` isomers of highest Morgan (radius 2, 2048 bits) Tanimoto among the first `--scan` database
rows of its formula, in the decoys' order (`hash(ik14)`, so a superset of them), other than itself.

Rows carry their metric key, so training excludes held-out structures exactly (and the structure's own
tautomers).

Output: data/decoys/hard.parquet sorted by mol_id (mol_id, formula, key, smiles, tanimoto),
data/decoys/hard_fp/ (inverse-model fingerprints, same row order) and their graphs in the graph cache.

    uv run python -m casmi.data.hard
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

from casmi.eval.candidates import metric_keys
from casmi.inverse.data import build_fp_store
from casmi.molgraph import graph_cache

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/decoys"


def _fingerprints(smiles: list[str]) -> list:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        out.append(None if mol is None else gen.GetFingerprint(mol))
    return out


def _most_similar(task: tuple) -> list[tuple[int, int, float]]:
    """(mol_id, database row, tanimoto): each owner's `k` most similar isomers of one formula, other than
    the owner's own ik14s."""
    RDLogger.DisableLog("rdApp.*")
    mol_ids, owner_smiles, owner_ik14s, iso_smiles, iso_ik14, iso_rows, k = task
    fps = _fingerprints(iso_smiles)
    index = np.array([i for i, f in enumerate(fps) if f is not None], np.int64)
    valid = [fps[i] for i in index]
    iso_ik14, iso_rows = np.array(iso_ik14)[index], np.array(iso_rows)[index]
    out = []
    for m, fp, own in zip(mol_ids, _fingerprints(owner_smiles), owner_ik14s, strict=True):
        if fp is None or not valid:
            continue
        sim = np.array(DataStructs.BulkTanimotoSimilarity(fp, valid))
        sim[np.isin(iso_ik14, own)] = -1.0
        top = np.argsort(-sim, kind="stable")[:k]
        out += [(m, int(iso_rows[t]), float(sim[t])) for t in top if sim[t] >= 0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-mol", type=int, default=32)
    ap.add_argument("--scan", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    corpus = (pl.read_parquet(ROOT / "data/corpus/structures.parquet",
                              columns=["mol_id", "smiles", "formula", "charge", "key", "train_ik14s"])
              .filter(pl.col("charge") == 0))
    con = duckdb.connect()
    con.execute(f"SET threads={args.workers}")
    con.register("formulas", corpus.select("formula").unique().to_arrow())
    db = con.execute(f"""
        SELECT formula, ik14, smiles FROM (
            SELECT d.formula, d.ik14, d.smiles,
                   row_number() OVER (PARTITION BY d.formula ORDER BY hash(d.ik14)) AS r
            FROM read_parquet('{ROOT / "data/db/structures.parquet"}') d
            JOIN formulas f USING (formula)
        ) WHERE r <= {args.scan}
    """).pl().with_row_index("row")
    iso = db.group_by("formula").agg("row", "smiles", "ik14")
    groups = corpus.group_by("formula").agg("mol_id", "smiles", "train_ik14s").join(iso, on="formula", suffix="_iso")
    tasks = [(r["mol_id"], r["smiles"], r["train_ik14s"], r["smiles_iso"], r["ik14"], r["row"], args.per_mol)
             for r in groups.iter_rows(named=True)]
    tasks.sort(key=lambda t: -len(t[3]) * len(t[0]))  # largest first, for load balance
    del groups, iso
    picks = []
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for res in tqdm(pool.imap_unordered(_most_similar, tasks), total=len(tasks), desc="similar isomers"):
            picks += res
    chosen = pl.DataFrame(picks, schema={"mol_id": pl.UInt32, "row": pl.UInt32, "tanimoto": pl.Float32}, orient="row")
    chosen = chosen.join(db.select(pl.col("row").cast(pl.UInt32), "formula", "smiles"), on="row")
    keys = metric_keys(chosen["smiles"].unique().to_list(), args.workers)
    own = corpus.select(pl.col("mol_id").cast(pl.UInt32), pl.col("key").alias("own_key"))
    out = (chosen.join(keys, on="smiles", how="left").join(own, on="mol_id")
           .filter(pl.col("key").is_not_null() & (pl.col("key") != pl.col("own_key")))
           .unique(["mol_id", "key"], keep="first")  # tautomers of one another: one row
           .sort("mol_id", "tanimoto", descending=[False, True])
           .select("mol_id", "formula", "key", "smiles", "tanimoto"))
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT / "hard.parquet")
    build_fp_store(out["smiles"].to_list(), OUT / "hard_fp", args.workers)
    graph_cache().rows(out["smiles"], workers=args.workers)
    per = out.group_by("mol_id").len()["len"]
    print(f"hard rows {out.height} ({out['smiles'].n_unique()} structures) for {per.len()} of {corpus.height} "
          f"structures; per structure median {per.median()}; tanimoto median {out['tanimoto'].median():.3f}")


if __name__ == "__main__":
    main()
