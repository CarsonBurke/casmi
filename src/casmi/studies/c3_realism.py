"""How far does class-3 generation recall depend on the truth having a close known relative?

Eval C3 truths are known structures removed from retrieval, so their near relatives (glycosides,
methyl ethers, stereo series from the same paper) usually remain in COCONUT/LOTUS and seed the
generator. Hidden-test C3 molecules may be more novel. Per C3 query we compute the truth's nearest
neighbour Tanimoto (Morgan r2, 2048 bits) to the generator's seed universe (COCONUT and LOTUS
structures with the truth's own ik14 removed) and report generation recall, and the generated
haystack size, by similarity band. The recall curve lets any assumed novelty distribution of the
hidden C3 molecules be turned into an expected C3 recall.

    uv run python -m casmi.studies.c3_realism
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from casmi.eval.candidates import label_truth

ROOT = Path(__file__).resolve().parents[3]
BITS = 2048
BANDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def _fps(smiles: list[str]) -> np.ndarray:
    """Packed Morgan fingerprints as (n, BITS/64) uint64; unparsable molecules get all-zero rows."""
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)
    out = np.zeros((len(smiles), BITS // 8), np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(bool))
    return out.view(np.uint64)


def _ik14(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def fingerprints(smiles: list[str], workers: int = 8, chunk: int = 8192) -> np.ndarray:
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_fps, parts)))


def nearest(queries: np.ndarray, base: np.ndarray, exclude: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per query row: max Tanimoto to `base` rows other than `exclude[i]`, and that row's index."""
    base_pop = np.bitwise_count(base).sum(1)
    best, arg = np.zeros(len(queries)), np.full(len(queries), -1)
    for i, q in enumerate(queries):
        inter = np.bitwise_count(base & q).sum(1)
        sim = inter / np.maximum(base_pop + np.bitwise_count(q).sum() - inter, 1)
        sim[exclude[i]] = -1.0
        arg[i] = sim.argmax()
        best[i] = sim[arg[i]]
    return best, arg


def main() -> None:
    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").filter(pl.col("cls") == "C3")
    seeds = (pl.scan_parquet(ROOT / "data/db/structures.parquet").filter(pl.col("in_coconut") | pl.col("in_lotus"))
             .select("ik14", "smiles").collect())
    print(f"{queries.height} C3 queries, {seeds.height} seed-universe structures", flush=True)

    truth_fp = fingerprints(queries["smiles"].to_list())
    seed_fp = fingerprints(seeds["smiles"].to_list(), workers=12)
    seed_row = dict(zip(seeds["ik14"].to_list(), range(seeds.height), strict=True))
    # The truth itself (under its standard or tautomer-canonical ik14; stereoisomers share both) is not
    # a relative of itself.
    own = zip(queries["smiles"].map_elements(_ik14, return_dtype=pl.String).to_list(),
              queries["key"].str.slice(0, 14).to_list(), strict=True)
    exclude = [np.array([seed_row[k] for k in {a, b} if k in seed_row], np.int64) for a, b in own]
    print(f"truths still present in the seed universe: {sum(len(e) > 0 for e in exclude)}", flush=True)
    sim, arg = nearest(truth_fp, seed_fp, exclude)

    gen = pl.read_parquet(ROOT / "data/eval/generated.parquet", columns=["qid", "smiles", "formula"])
    gen = gen.join(queries.select("qid"), on="qid")
    truth = queries.select("qid", pl.col("key").alias("true_key"), pl.col("formula").alias("true_formula"),
                           pl.col("smiles").alias("true_smiles"))
    hit = gen.with_columns(label_truth(gen, truth, workers=12)).group_by("qid").agg(
        pl.col("is_true").any().alias("hit"), pl.len().alias("n_gen"))

    df = (queries.select("qid", "pool").with_columns(pl.Series("nn_sim", sim), pl.Series("nn_ik14", seeds["ik14"].gather(arg)))
          .join(hit, on="qid", how="left").with_columns(pl.col("hit").fill_null(False), pl.col("n_gen").fill_null(0)))
    labels = [f"[{a:.1f},{min(b, 1.0):.1f}{']' if b > 1 else ')'}" for a, b in itertools.pairwise(BANDS)]
    df = df.with_columns(band=pl.col("nn_sim").cut(BANDS[1:-1], labels=labels, left_closed=True))
    pl.Config.set_tbl_rows(60)
    print("C3 generation recall by nearest-seed Tanimoto band:")
    print(df.group_by("pool", "band").agg(pl.len().alias("n"), pl.col("hit").mean().alias("recall"),
                                          pl.col("n_gen").median().alias("median_n_gen")).sort("pool", "band"))
    print(df.group_by("pool").agg(pl.len().alias("n"), pl.col("hit").mean().alias("recall"),
                                  *[pl.col("nn_sim").quantile(q).alias(f"nn_q{int(q * 100)}") for q in (0.1, 0.25, 0.5, 0.75, 0.9)])
          .sort("pool"))
    out = ROOT / "data/eval/studies/c3_realism.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)


if __name__ == "__main__":
    main()
