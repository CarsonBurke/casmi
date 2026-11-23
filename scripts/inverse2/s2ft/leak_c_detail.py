"""What leak check C's copies are (control arm: all 250 held), and which rows D's decoy selection mask leaves unmasked.

C: every (held spectrum of the 250, training spectrum of another structure) pair that is the same measurement (same
mode, precursor within 10 ppm, entropy similarity >= MIRROR_SIM). Per pair: whether the held spectrum is one a read
uses (a query spectrum of the 250), both libraries, the structures' relation (formula, Morgan Tanimoto, the training
structure on the held query's shortlist), and the similarity.
D: the decoy rows keyed by the 250's truths or shortlist rows that the selection mask leaves unmasked, and why.
usage: leak_c_detail.py CONFIG_JSON OUT_PARQUET OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_fingerprints, tanimoto
from casmi.eval.candidates import metric_keys
from casmi.eval.library import MIRROR_SIM, _pair_sims
from casmi.inverse.train import ROOT, populations, run_config
from casmi.spectra import SpectrumStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_check import FOLDS, held_spectra  # noqa: E402

if __name__ == "__main__":
    config, out_pairs, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    cfg, _ = run_config(["--config", str(config)])
    spectra = SpectrumStore()
    folds = pl.read_parquet(FOLDS, columns=["mol_id", "key", "metric_key", "fold"])
    np250 = folds["mol_id"].to_numpy().astype(np.int64)
    _, pop = populations(cfg, spectra)
    held = held_spectra(ROOT / cfg.splits, spectra, np250)
    meta = spectra.meta.with_row_index("idx").select("idx", "mol_id", "lib", "domain", "mode", "precursor_mz")
    bucket = float(meta[held]["precursor_mz"].max()) * 1e-5
    q = meta[held].with_columns(bucket=(pl.col("precursor_mz") / bucket).floor().cast(pl.Int64))
    t = meta.filter(pl.Series(pop.train)).with_columns(bucket=(pl.col("precursor_mz") / bucket).floor().cast(pl.Int64))
    q = q.with_columns(bucket=pl.int_ranges(pl.col("bucket") - 1, pl.col("bucket") + 2)).explode("bucket")
    pairs = (q.join(t, on=["bucket", "mode"], suffix="_t")
             .filter((pl.col("mol_id") != pl.col("mol_id_t"))
                     & ((pl.col("precursor_mz") - pl.col("precursor_mz_t")).abs() <= pl.col("precursor_mz") * 1e-5))
             .unique(["idx", "idx_t"]))
    mz, intensity = np.asarray(spectra.mz), np.asarray(spectra.intensity)
    full, _ = _pair_sims(pairs["idx"].to_numpy().astype(np.int64), pairs["idx_t"].to_numpy().astype(np.int64),
                         mz, intensity, spectra.peak_off, spectra.precursor_mz,
                         mz, intensity, spectra.peak_off, spectra.precursor_mz)
    hit = pairs.with_columns(sim=pl.Series(full)).filter(pl.col("sim") >= MIRROR_SIM)
    # the read's spectra: the 250 queries' own
    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["key", "spectra"]).with_row_index("qid")
    q250 = queries.join(folds.select("key", "mol_id"), on="key")
    query_spectra = q250.explode("spectra").select(pl.col("spectra").cast(pl.UInt32).alias("idx"), "qid", "key")
    hit = hit.join(query_spectra.select("idx", pl.lit(True).alias("query_spectrum")), on="idx", how="left")
    hit = hit.with_columns(pl.col("query_spectrum").fill_null(False))
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "formula"])
    hit = (hit.join(structures, on="mol_id").join(structures, left_on="mol_id_t", right_on="mol_id", suffix="_t"))
    fa, fb = morgan_fingerprints(hit["smiles"].to_list(), 8), morgan_fingerprints(hit["smiles_t"].to_list(), 8)
    hit = hit.with_columns(tanimoto=pl.Series([float(tanimoto(fa[i:i + 1], fb[i:i + 1])[0, 0]) for i in range(len(fa))]),
                           same_formula=pl.col("formula") == pl.col("formula_t"))
    # the training structure on its held structure's query shortlist (a rival trained as the positive)
    roster = pl.read_parquet(ROOT / "data/tmp/inverse2_20261121/shortlist/roster.parquet", columns=["qid", "smiles"])
    roster = roster.join(q250.select(pl.col("qid").cast(pl.UInt32), "mol_id"), on="qid")
    rk = metric_keys(roster["smiles"].unique().to_list(), 8)
    rkeys = roster.join(rk, on="smiles").select("mol_id", rival_key="key").unique()
    tkey = metric_keys(hit["smiles_t"].unique().to_list(), 8).rename({"smiles": "smiles_t", "key": "key_t"})
    hit = hit.join(tkey, on="smiles_t", how="left").join(
        rkeys.with_columns(rival=pl.lit(True)), left_on=["mol_id", "key_t"], right_on=["mol_id", "rival_key"],
        how="left").with_columns(pl.col("rival").fill_null(False))
    cols = ["idx", "idx_t", "mol_id", "mol_id_t", "lib", "lib_t", "domain", "domain_t", "sim", "query_spectrum",
            "tanimoto", "same_formula", "rival", "smiles", "smiles_t"]
    hit.select(cols).write_parquet(out_pairs)
    report = {"pairs": hit.height, "held_spectra": int(hit["idx"].n_unique()),
              "training_spectra": int(hit["idx_t"].n_unique()),
              "held_structures": int(hit["mol_id"].n_unique()), "training_structures": int(hit["mol_id_t"].n_unique()),
              "query_spectrum_pairs": int(hit["query_spectrum"].sum()),
              "query_spectra_copied": int(hit.filter("query_spectrum")["idx"].n_unique()),
              "queries_with_a_copied_spectrum": int(hit.filter("query_spectrum")["mol_id"].n_unique()),
              "same_formula": int(hit["same_formula"].sum()), "rival_pairs": int(hit["rival"].sum()),
              "tanimoto_q10_q50_q90": [round(float(v), 3) for v in np.quantile(hit["tanimoto"].to_numpy(), [.1, .5, .9])],
              "by_libs": hit.group_by("lib", "lib_t").len().sort("len", descending=True).head(15).rows(),
              "query_pairs_by_lib_t": hit.filter("query_spectrum").group_by("lib_t").len().rows()}
    # D: decoy rows keyed by the 250's keys that the selection mask leaves unmasked
    manifest = json.loads((ROOT / cfg.negative_exclusions).read_text())
    source = manifest["sources"]["decoys"]
    decoys = pl.read_parquet(ROOT / source["table"]["path"]).with_row_index("row")
    mask = np.load(ROOT / source["selection_exclusion_mask"]["path"])
    train_mask = np.load(ROOT / source["corrected_exclusion_mask"]["path"])
    hold = pl.read_parquet(ROOT / "data/e2s/npft/v1/hold.parquet", columns=["key", "metric_key"])
    roster_all = pl.read_parquet(ROOT / "data/tmp/inverse2_20261121/shortlist/roster.parquet",
                                 columns=["qid", "ik14", "smiles"]).filter(
        pl.col("qid").is_in(q250["qid"].cast(pl.UInt32).implode()))
    keys = pl.concat([metric_keys(roster_all["smiles"].to_list(), 8)["key"].drop_nulls(), roster_all["ik14"],
                      folds["metric_key"], hold["key"], hold["metric_key"]]).unique()
    d = decoys.filter(pl.col("key").is_in(keys.implode()) & ~pl.Series(mask))
    report["D_unmasked_selection_rows"] = d.with_columns(
        masked_for_training=pl.Series([bool(train_mask[r]) for r in d["row"].to_list()])).to_dicts()
    out_json.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str), flush=True)
    print(usage.process(), flush=True)
