"""Held-out rehearsal population: eval queries in the competition's test format, with the exclusions that put each
in the hidden test's condition (`casmi.exclusions`), and the fixed query manifest the judge reads.

Sample. The judge reads the offline LB-mix readout (`casmi.studies.poe.lb_mix`): within each class, queries
weighted by `wh`; classes at `LB_MIX`. Queries are drawn within class with probability proportional to that weight,
with replacement (`PPS`), so the Hansen-Hurwitz mean of a class's draws estimates its weighted mean without
weights; the class sizes are `LB_MIX` of `--draws`. The zero-weight e180 pool (test-instrument spectra of synthetic
chemistry) adds a uniform stratum for its own report. Query 910 has no eval pool and no fold, so it is not drawn.

Test format (`casmi.data.test_set`). Each query keeps the eval's spectra (`data/splits/queries.parquet`), copied
into a store of its own; spectrum labels are the corpus's (every library is conditioned as unseen at test time).
Pools with theoretical precursors (`EXACT_PRECURSOR_POOLS`) get the eval's jittered query mass
(`casmi.eval.candidates.eval_masses`): each precursor is moved so that the served median neutral mass equals it.
That move is a few ppm, except for queries whose recorded precursors disagree with their structure (a mislabelled
adduct or charge): the eval retrieved those at the jittered truth mass while its models read the recorded
precursors, which no served query can reproduce, so they are not drawn (`MAX_RECORDED_PPM`).

Exclusions, per query (the eval's leave-one-out, `casmi.data.splits`), in the ids of the serving library
(`--structures`, `--library-store`: whatever `casmi.submit` serves, whose spectrum store must hold the corpus's
spectra as its first rows); its truth structure is every library structure with the truth's metric key:
  C1  its withheld spectra: the eval's withheld query measurements, and every mirror of a query spectrum
      (`casmi.eval.library.c1_mirrors`) among the library spectra of its structure
  C2  its structure's library records and spectra (`withheld_mols`)
  C3  as C2, and its structure absent from every database (`absent`; generation may still make it)
  all the fold that held it out of the release's learned combiners (`fold`, the gate fold map)

    uv run python scripts/heldout_rehearsal/build.py --out data/tmp/heldout_rehearsal_20261108
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from casmi.data.library import STORE, STRUCTURES
from casmi.eval.candidates import EXACT_PRECURSOR_POOLS, eval_masses, metric_keys, query_masses
from casmi.eval.library import c1_mirrors
from casmi.exclusions import SCHEMA, Exclusions
from casmi.queries import read_queries
from casmi.spectra import CORPUS, LIBRARY, SpectrumStore
from casmi.studies.poe import LB_MIX, lb_mix

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data/splits"
WEIGHTS = ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet"
FOLDS = ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet"
OFFLINE = ROOT / "data/tmp/lb_diag_20261108/oof_query_rr.parquet"
E180 = {"C2": 30, "C3": 20}
MAX_RECORDED_PPM = 20.0  # the models' training precursor tolerance (`max_abs_ppm`)


def population(meta: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every drawable eval query: (qid, mol_id, pool, cls, spectra, key, smiles, formula, mass, wh, fold,
    eval_mass, median_mass), `wh` under `lb_mix`; and the undrawable ones whose recorded precursors contradict
    their eval masses."""
    queries = read_queries(SPLITS / "queries.parquet")
    # The eval's query masses, over the whole query table as the eval drew them.
    queries = (queries.join(eval_masses(queries, meta).rename({"query_mass": "eval_mass"}), on="qid", validate="1:1")
               .join(query_masses(queries, meta).rename({"query_mass": "median_mass"}), on="qid", validate="1:1")
               .with_columns(pl.col("qid").cast(pl.UInt32)))
    weights = lb_mix(pl.read_parquet(WEIGHTS).select("qid", "pool", "cls", "wh").cast({"qid": pl.UInt32}))
    folds = pl.read_parquet(FOLDS).select(pl.col("qid").cast(pl.UInt32), pl.col("fold").cast(pl.Int8))
    out = (queries.join(weights, on=["qid", "pool", "cls"], how="inner", validate="1:1")
           .join(folds, on="qid", how="inner", validate="1:1"))
    if out.height != queries.height - 1 or 910 in out["qid"].to_list():
        raise ValueError("expected every eval query but 910 to have a weight and a fold")
    exact = pl.col("pool").is_in(EXACT_PRECURSOR_POOLS)
    if out.filter(~exact, pl.col("eval_mass") != pl.col("median_mass")).height:
        raise ValueError("measured pools' eval masses must be their median neutral masses")
    contradicted = exact & ((pl.col("median_mass") / pl.col("mass") - 1).abs() * 1e6 > MAX_RECORDED_PPM)
    return out.filter(~contradicted), out.filter(contradicted)


def draw(pop: pl.DataFrame, draws: int, seed: int) -> pl.DataFrame:
    """The manifest: one row per draw (draw, qid, stratum, cls, pool, p)."""
    rng = np.random.default_rng(seed)
    rows = []
    for cls, share in LB_MIX.items():
        cell = pop.filter(pl.col("cls") == cls, pl.col("wh") > 0).sort("qid")
        p = (cell["wh"] / cell["wh"].sum()).to_numpy()
        picked = rng.choice(cell.height, size=round(draws * share), replace=True, p=p)
        rows.append(cell[picked].select("qid", "pool", "cls", pl.lit("pps").alias("stratum"),
                                        pl.Series("p", p[picked])))
    for cls, n in E180.items():
        cell = pop.filter(pl.col("pool") == "e180", pl.col("cls") == cls).sort("qid")
        picked = np.sort(rng.choice(cell.height, size=n, replace=False))
        rows.append(cell[picked].select("qid", "pool", "cls", pl.lit("e180").alias("stratum"),
                                        pl.lit(1 / cell.height).alias("p")))
    return pl.concat(rows).with_row_index("draw")


def power(pop: pl.DataFrame, manifest: pl.DataFrame) -> dict:
    """Standard errors of the PPS LB-mix estimate, of a combiner's level and of the A3 - P6 difference, from the
    offline out-of-fold RR of the whole population: sum over classes of LB_MIX^2 Var_p / n."""
    rr = pl.read_parquet(OFFLINE).select("qid", "A3", "P6full")
    t = pop.join(rr, on="qid", how="inner").with_columns(d=pl.col("A3") - pl.col("P6full"))
    out = {}
    for name in ("A3", "d"):
        var = 0.0
        for cls, share in LB_MIX.items():
            cell = t.filter(pl.col("cls") == cls, pl.col("wh") > 0)
            p = (cell["wh"] / cell["wh"].sum()).to_numpy()
            x = cell[name].to_numpy()
            n = manifest.filter(pl.col("stratum") == "pps", pl.col("cls") == cls).height
            var += share**2 * float((p * (x - (p * x).sum()) ** 2).sum()) / n
        out[f"se_{'level' if name == 'A3' else 'a3_minus_p6'}"] = var**0.5
    return out


def write_store(corpus: SpectrumStore, rows: np.ndarray, precursor: np.ndarray, owner: np.ndarray, out: Path) -> None:
    """A spectrum store of the corpus spectra `rows`, in that order, with new precursors and query mol ids."""
    out.mkdir(parents=True, exist_ok=True)
    lengths = corpus.peak_off[rows + 1] - corpus.peak_off[rows]
    spans = np.concatenate([np.arange(corpus.peak_off[r], corpus.peak_off[r + 1]) for r in rows])
    np.save(out / "mz.npy", np.asarray(corpus.mz[spans]))
    np.save(out / "intensity.npy", np.asarray(corpus.intensity[spans]))
    np.save(out / "peak_off.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    np.save(out / "ce.npy", corpus.ce[rows])
    meta = corpus.meta[rows].with_columns(pl.Series("mol_id", owner, pl.UInt32),
                                         pl.Series("precursor_mz", precursor, pl.Float64))
    meta.write_parquet(out / "meta.parquet")
    shutil.copyfile(corpus.path / "adducts.txt", out / "adducts.txt")


def withholding(chosen: pl.DataFrame, structures: pl.DataFrame, library: SpectrumStore, corpus: SpectrumStore,
                workers: int) -> pl.DataFrame:
    """(qid, structure, own, beyond): per chosen query, the serving library's ids of its truth structure (every record with
    its metric key, its corpus record included) and, for C1, the library spectra it withholds: the eval's withheld
    measurements of it and the mirrors of its spectra among the library spectra of any of those records (`beyond`:
    how many of those the eval had not withheld)."""
    if len(library) < len(corpus) or not np.array_equal(library.mol_id[:len(corpus)], corpus.mol_id):
        raise ValueError("the serving library store must hold the corpus spectra as its first rows")
    candidates = structures.join(chosen.select("formula").unique(), on="formula")
    keyed = candidates.join(metric_keys(candidates["smiles"].unique().to_list(), workers), on="smiles")
    same = (chosen.select("qid", "mol_id", "formula", "key")
            .join(keyed.select("formula", "key", pl.col("mol_id").alias("record")), on=["formula", "key"], how="left")
            .group_by("qid").agg(pl.concat_list(pl.col("mol_id").first(), pl.col("record").drop_nulls())
                                 .flatten().unique().sort().alias("structure")))
    withheld = np.load(SPLITS / "train_excluded_spectra.npy")
    measured = (pl.DataFrame({"spectrum": withheld, "mol_id": corpus.mol_id[withheld].astype(np.int64)})
                .join(chosen.filter(pl.col("cls") == "C1").select("qid", "mol_id"), on="mol_id")
                .select("qid", "spectrum"))
    # One mirror search per (query, record): `c1_mirrors` pairs query spectra with library spectra of its mol_id.
    pairs = (chosen.filter(pl.col("cls") == "C1").select("qid", "spectra").join(same, on="qid")
             .explode("structure").rename({"structure": "mol_id"}))
    mirrors = [pl.DataFrame({"qid": qid, "spectrum": c1_mirrors(
        library, pl.DataFrame({"cls": ["C1"], "mol_id": [mol], "spectra": [spectra]}), np.ones(len(library), bool))})
        for qid, spectra, mol in pairs.select("qid", "spectra", "mol_id").iter_rows()]
    found = pl.concat([measured.with_columns(eval=pl.lit(True)),
                       *(m.with_columns(eval=pl.lit(False)) for m in mirrors)], how="vertical_relaxed")
    own = found.group_by("qid").agg(pl.col("spectrum").unique().sort().alias("own"),
                                    beyond=pl.col("spectrum").filter(~pl.col("spectrum").is_in(
                                        pl.col("spectrum").filter(pl.col("eval")).implode())).n_unique())
    return same.join(own, on="qid", how="left")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--structures", type=Path, default=LIBRARY / STRUCTURES,
                    help="the serving library's structures (mol_id, smiles, formula)")
    ap.add_argument("--library-store", type=Path, default=LIBRARY / STORE,
                    help="the serving library's spectrum store (corpus rows first)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    corpus = SpectrumStore(CORPUS / "spectra_store")
    pop, contradicted = population(corpus.meta)
    manifest = draw(pop, args.draws, args.seed)
    chosen = pop.join(manifest.select("qid").unique(), on="qid").sort("qid").with_row_index("serve_qid")
    chosen = chosen.with_columns(molecule_id=pl.format("h{}", pl.col("qid").cast(pl.String).str.zfill(4)))

    spectra = chosen.select("serve_qid", "spectra", "pool", "eval_mass", "median_mass").explode(
        "spectra", empty_as_null=False)
    rows = spectra["spectra"].to_numpy().astype(np.int64)
    adducts = {a: parse_adduct(a) for a in corpus.meta["adduct"].unique().to_list()}
    names = corpus.meta["adduct"].to_list()
    scale = (spectra["eval_mass"] / spectra["median_mass"]).to_numpy()
    precursor = corpus.precursor_mz[rows].copy()
    for i in np.flatnonzero(spectra["pool"].is_in(EXACT_PRECURSOR_POOLS).to_numpy()):
        adduct = adducts[names[rows[i]]]
        precursor[i] = adduct.ion_mz(adduct.neutral_mass(precursor[i]) * scale[i])
    test = args.out / "test"
    write_store(corpus, rows, precursor, spectra["serve_qid"].to_numpy(), test / "spectra_store")
    position = spectra.with_row_index("idx").group_by("serve_qid", maintain_order=True).agg(pl.col("idx").alias("spectra"))
    queries = chosen.select("serve_qid", "molecule_id").join(position, on="serve_qid", maintain_order="left")
    queries.select(pl.col("serve_qid").alias("mol_id"), pl.col("spectra").cast(pl.List(pl.UInt32)),
                   "molecule_id").write_parquet(test / "queries.parquet")
    served = query_masses(read_queries(test / "queries.parquet"), pl.read_parquet(test / "spectra_store/meta.parquet"))
    error = np.abs(served["query_mass"].to_numpy() / chosen["eval_mass"].to_numpy() - 1)
    if error.max() > 1e-12:
        raise ValueError(f"served query masses differ from the eval's by up to {error.max():.2e}")
    chosen.select("molecule_id", pl.lit("CCO").alias("smiles")).write_csv(args.out / "sample_submission.csv")

    structures = pl.read_parquet(args.structures, columns=["mol_id", "smiles", "formula"]).cast({"mol_id": pl.Int64})
    library = corpus if args.library_store == CORPUS / "spectra_store" else SpectrumStore(args.library_store)
    held = withholding(chosen, structures, library, corpus, args.workers)
    table = (chosen.join(held, on="qid", how="left", validate="1:1")
             .select("molecule_id",
                     withheld_spectra=pl.when(pl.col("cls") == "C1").then(pl.col("own").fill_null([])).otherwise([]),
                     withheld_mols=pl.when(pl.col("cls") != "C1").then(pl.col("structure")).otherwise([]),
                     absent=pl.when(pl.col("cls") == "C3")
                     .then(pl.concat_list(pl.struct("key", "smiles", "formula"))).otherwise([]),
                     fold="fold")
             .cast(SCHEMA))
    c1 = chosen.filter(pl.col("cls") == "C1").join(table, on="molecule_id")
    if any(not set(s) <= set(w) for s, w in zip(c1["spectra"], c1["withheld_spectra"], strict=True)):
        raise ValueError("a C1 query's own measurements must be among its withheld spectra")
    Exclusions.from_table(table, read_queries(test / "queries.parquet"))  # validates
    table.write_parquet(args.out / "exclusions.parquet")

    manifest = manifest.join(chosen.select("qid", "serve_qid", "molecule_id", "wh"), on="qid", how="left")
    manifest.write_parquet(args.out / "manifest.parquet")
    chosen.drop("spectra").write_parquet(args.out / "queries.parquet")
    summary = {"seed": args.seed, "draws": manifest.height, "unique_queries": chosen.height,
               "draws_by_stratum_class": {f"{s}/{c}": n for s, c, n in manifest.group_by("stratum", "cls").len()
                                          .sort("stratum", "cls").iter_rows()},
               "queries_by_pool_class": {f"{p}/{c}": n for p, c, n in chosen.group_by("pool", "cls").len()
                                         .sort("pool", "cls").iter_rows()},
               "spectra": len(rows), "max_pub_shift_ppm": float(np.abs(scale - 1).max() * 1e6),
               "undrawable_contradicted_precursors": {f"{p}/{c}": n for p, c, n in contradicted.group_by("pool", "cls")
                                                      .len().sort("pool", "cls").iter_rows()},
               "structures_with_several_records": int((held["structure"].list.len() > 1).sum()),
               "c1_mirrors_beyond_the_eval_withheld": held["beyond"].fill_null(0).sum(),
               "library": {"structures": str(args.structures), "store": str(args.library_store)},
               **power(pop, manifest)}
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
