"""Estimate the test set's class-1 share from the data, instead of trusting the forum's 16 %.

A class-1 test molecule has reference spectra in the training library, so its spectra usually have a
near-identical library spectrum at the same precursor mass. Per query we take the best entropy
similarity between its spectra and same-polarity library spectra of structures within the mass
window. The detector (best similarity >= t) is calibrated on the np pool, whose classes are known and
whose spectra come from the same instrument and pipeline as the test, then applied to the test
queries. With sensitivity s and false-positive rate f at threshold t, an observed positive rate r
implies a class-1 share (r - f) / (s - f) (Rogan-Gladen); a query bootstrap gives its interval.

    uv run python -m casmi.studies.class_mix
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.candidates import query_masses, window_buckets
from casmi.eval.library import _pair_sims
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


def best_library_similarity(queries: pl.DataFrame, qstore: SpectrumStore, lstore: SpectrumStore,
                            usable: np.ndarray, mol_mass: pl.DataFrame, ppm: float = 10.0) -> pl.DataFrame:
    """Per qid: best entropy similarity (full and precursor-removed) to any usable library spectrum
    whose structure lies within `ppm` of the query mass, and the number of such structures."""
    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    w = window_buckets(masses.with_columns(lo=pl.col("query_mass") * (1 - ppm * 1e-6),
                                           hi=pl.col("query_mass") * (1 + ppm * 1e-6)))
    mols = mol_mass.with_columns(bucket=(pl.col("mass") * 100).floor().cast(pl.Int64))
    near = (w.join(mols, on="bucket").filter(pl.col("mass").is_between(pl.col("lo"), pl.col("hi")))
            .select("qid", "mol_id").unique())
    lib = lstore.meta.with_row_index("lidx").filter(pl.Series(usable) & pl.col("high_res")).select("lidx", "mol_id", "mode")
    qs = (queries.select("qid", "spectra").explode("spectra").rename({"spectra": "qidx"})
          .join(qstore.meta.with_row_index("qidx").select("qidx", "mode"), on="qidx"))
    pairs = near.join(lib, on="mol_id").join(qs, on=["qid", "mode"])
    full, frag = _pair_sims(
        pairs["qidx"].to_numpy().astype(np.int64), pairs["lidx"].to_numpy().astype(np.int64),
        np.asarray(qstore.mz), np.asarray(qstore.intensity), qstore.peak_off, qstore.precursor_mz,
        np.asarray(lstore.mz), np.asarray(lstore.intensity), lstore.peak_off, lstore.precursor_mz,
    )
    best = pairs.with_columns(pl.Series("sim", full), pl.Series("frag", frag)).group_by("qid").agg(
        pl.col("sim").max(), pl.col("frag").max())
    n_near = near.group_by("qid").len("n_lib_mols")
    return (queries.select("qid").join(best, on="qid", how="left").join(n_near, on="qid", how="left")
            .with_columns(pl.col("sim", "frag").fill_null(0.0), pl.col("n_lib_mols").fill_null(0)))


def rogan_gladen(rate: float, sens: float, fpr: float) -> float:
    return (rate - fpr) / (sens - fpr)


def main() -> None:
    corpus = SpectrumStore()
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "mass"])

    # Calibration: np-pool queries scored exactly as in the eval (withheld spectra and molecules removed).
    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").filter(pl.col("pool") == "np")
    usable = np.ones(len(corpus), bool)
    usable[np.load(ROOT / "data/splits/train_excluded_spectra.npy")] = False
    usable &= ~np.isin(corpus.mol_id, np.load(ROOT / "data/splits/train_excluded_mols.npy"))
    cal = best_library_similarity(queries, corpus, corpus, usable, structures).join(
        queries.select("qid", "cls"), on="qid")

    # Test: every library spectrum is usable.
    test_q = pl.read_parquet(ROOT / "data/test/queries.parquet").with_row_index("qid")
    test = best_library_similarity(test_q, SpectrumStore(ROOT / "data/test/spectra_store"), corpus,
                                   np.ones(len(corpus), bool), structures)

    print("best library similarity by class (np pool) and on the test set:")
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    rows = [(c, *np.quantile(cal.filter(pl.col("cls") == c)["sim"].to_numpy(), qs)) for c in ("C1", "C2", "C3")]
    rows.append(("test", *np.quantile(test["sim"].to_numpy(), qs)))
    print(pl.DataFrame(rows, schema=["set", *[f"q{int(q * 100)}" for q in qs]], orient="row"))

    rng = np.random.default_rng(0)
    is_c1 = cal["cls"].to_numpy() == "C1"
    sim_cal, sim_test = cal["sim"].to_numpy(), test["sim"].to_numpy()
    out = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        sens, fpr, rate = (sim_cal[is_c1] >= t).mean(), (sim_cal[~is_c1] >= t).mean(), (sim_test >= t).mean()
        boot = []
        for _ in range(2000):
            c = rng.integers(0, len(sim_cal), len(sim_cal))
            tq = rng.integers(0, len(sim_test), len(sim_test))
            s_, f_ = (sim_cal[c][is_c1[c]] >= t).mean(), (sim_cal[c][~is_c1[c]] >= t).mean()
            if s_ - f_ > 0.05:
                boot.append(rogan_gladen((sim_test[tq] >= t).mean(), s_, f_))
        lo, hi = np.quantile(boot, [0.05, 0.95])
        out.append((t, sens, fpr, rate, rogan_gladen(rate, sens, fpr), lo, hi))
    print(pl.DataFrame(out, schema=["threshold", "sensitivity", "fpr", "test_rate", "c1_share", "ci90_lo", "ci90_hi"],
                       orient="row"))
    print(f"test queries with no library structure in the mass window: {(test['n_lib_mols'] == 0).mean():.3f}; "
          f"np pool C1/C2/C3: " + " ".join(
              f"{(cal.filter(pl.col('cls') == c)['n_lib_mols'] == 0).mean():.3f}" for c in ("C1", "C2", "C3")))


if __name__ == "__main__":
    main()
