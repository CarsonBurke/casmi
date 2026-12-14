from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.core.data import mirrors
from casmi.core.spectra import SpectrumStore
from casmi.pipeline.crossfit import ROOT, catalogue, fame, folds, lb_calibrate, panel, roster

OUT = panel.RUNS / "c2_np_bench_f0"
SEED = 20261213
PER_BIN = 150
LIT_BINS = ("le10", "11_100", "101_1000", "gt1000")


def select_bench_bags(
    table: pl.DataFrame,
    panel_bags: pl.DataFrame,
    *,
    per_bin: int = PER_BIN,
    seed: int = SEED,
) -> pl.DataFrame:
    panel_clusters = set(panel_bags.filter(pl.col("fold") == 0)["cluster"].to_list())
    cand = table.filter(
        (pl.col("fold") == 0)
        & pl.col("mass_ok").fill_null(False)
        & (~pl.col("store_dropped").fill_null(False))
        & (~pl.col("absent"))
        & pl.col("np")
        & (~pl.col("synth"))
        & pl.col("domain").is_in(["orbitrap", "qtof"])
        & (~pl.col("cluster").is_in(list(panel_clusters)))
    )
    cat = catalogue.Catalogue()
    names = cat.manifest["prior"]
    tr = cand["truth_row"].to_numpy()
    have = np.flatnonzero((tr >= 0) & (tr < cat.n))
    prior = np.zeros((cand.height, len(names)), dtype=np.float32)
    if have.size:
        order = np.argsort(tr[have])
        prior[have[order]] = np.asarray(cat.prior[tr[have][order]])
    in_pc = prior[:, names.index("in_pubchem")] > 0
    lit_row = np.expm1(prior[:, names.index("log1p_pc_literature")]).astype(np.float64)
    ft = fame.load()
    fm = cand.select("mol_id").join(
        ft.select(pl.col("mol_id").cast(cand.schema["mol_id"]), _fame_lit=pl.col("literature")),
        on="mol_id",
        how="left",
    )
    fame_lit = fm["_fame_lit"].fill_null(-1.0).to_numpy().astype(np.float64)
    lit = np.where(fame_lit >= 0.0, np.maximum(fame_lit, lit_row), lit_row)

    cand = cand.with_columns(
        in_pc=pl.Series(in_pc, dtype=pl.Boolean),
        literature=pl.Series(lit, dtype=pl.Float64),
    ).filter(pl.col("in_pc")).with_columns(
        lit_bin=pl.when(pl.col("literature") <= lb_calibrate.LOWLIT_THRESHOLD)
        .then(pl.lit("le10"))
        .when(pl.col("literature") <= 100.0)
        .then(pl.lit("11_100"))
        .when(pl.col("literature") <= lb_calibrate.MODLIT_THRESHOLD)
        .then(pl.lit("101_1000"))
        .otherwise(pl.lit("gt1000"))
    )

    rng = np.random.default_rng(seed)
    chosen_parts: list[pl.DataFrame] = []
    used_clusters: set[int] = set()
    used_mols: set[int] = set()
    for lbin in LIT_BINS:
        sub = cand.filter(
            (pl.col("lit_bin") == lbin)
            & (~pl.col("cluster").is_in(list(used_clusters)))
            & (~pl.col("mol_id").is_in(list(used_mols)))
        )
        half = per_bin // 2
        picked_bin: list[pl.DataFrame] = []
        bin_clusters: set[int] = set()
        for dom in ("orbitrap", "qtof"):
            dsub = sub.filter((pl.col("domain") == dom) & (~pl.col("cluster").is_in(list(bin_clusters))))
            cl_ids = sorted(dsub["cluster"].unique().to_list())
            rng.shuffle(cl_ids)
            take_cl = cl_ids[:half]
            if not take_cl:
                continue
            rows_dom = dsub.filter(pl.col("cluster").is_in(take_cl)).sort("bag").unique("cluster", keep="first")
            picked_bin.append(rows_dom)
            bin_clusters.update(rows_dom["cluster"].to_list())
        cur = pl.concat(picked_bin, how="vertical") if picked_bin else sub.head(0)
        rem = per_bin - cur.height
        if rem > 0:
            extra_sub = sub.filter(~pl.col("cluster").is_in(list(bin_clusters)))
            cl_ids = sorted(extra_sub["cluster"].unique().to_list())
            rng.shuffle(cl_ids)
            take_cl = cl_ids[:rem]
            if take_cl:
                extra_rows = extra_sub.filter(pl.col("cluster").is_in(take_cl)).sort("bag").unique("cluster", keep="first")
                cur = pl.concat([cur, extra_rows], how="vertical")
                bin_clusters.update(extra_rows["cluster"].to_list())
        used_clusters.update(cur["cluster"].to_list())
        used_mols.update(cur["mol_id"].to_list())
        chosen_parts.append(cur)

    out = pl.concat(chosen_parts, how="vertical").sort("bag")
    salt = hashlib.sha256(f"c2_np_bench_f0-{folds.generation()}".encode()).digest()[:16]
    mids = [
        "m_c2b_" + hashlib.sha256(salt + int(b).to_bytes(8, "little")).hexdigest()[:10]
        for b in out["bag"].to_list()
    ]
    return out.with_columns(molecule_id=pl.Series(mids, dtype=pl.String))


def _stage_selected(chosen: pl.DataFrame, out_dir: Path, tag: str, table: pl.DataFrame, t0: float) -> dict:
    assert (chosen["fold"] == 0).all()
    fit_clusters = set(table.filter(pl.Series(folds.fit_mask(table["fold"].to_numpy(), table["buffer"].to_numpy(), (0,))))["cluster"].to_list())
    assert not (set(chosen["cluster"].to_list()) & fit_clusters)

    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    spec_of = store.meta["spec_id"].to_numpy()
    scan_rows = chosen.select("bag", "molecule_id", "scans").explode("scans", keep_nulls=False, empty_as_null=False)
    s_idx = scan_rows["scans"].to_numpy().astype(np.int64)
    filled = np.diff(store.peak_off)[s_idx] > 0
    scan_rows = scan_rows.filter(pl.Series(filled)).with_columns(
        spec_id=pl.Series(spec_of[s_idx[filled]].astype(np.uint32))
    )

    want = np.unique(scan_rows["spec_id"].to_numpy().astype(np.int64))
    raw = pq.ParquetFile(panel.TRAIN)
    got, base = [], 0
    for g in range(raw.num_row_groups):
        n = raw.metadata.row_group(g).num_rows
        sel = want[(want >= base) & (want < base + n)]
        if len(sel):
            got.append(
                pl.from_arrow(raw.read_row_group(g, columns=[*panel.QUERY_COLUMNS, "inchikey14"]))[sel - base].with_columns(
                    spec_id=pl.Series(sel.astype(np.uint32))
                )
            )
        base += n
    salt = hashlib.sha256(f"{tag}-{folds.generation()}-spec".encode()).digest()[:16]
    spectra = (
        pl.concat(got)
        .join(scan_rows.select("bag", "molecule_id", "spec_id"), on="spec_id", validate="1:m")
        .with_columns(
            spectrum_id=pl.col("spec_id").map_elements(
                lambda s: "s_" + hashlib.sha256(salt + int(s).to_bytes(8, "little")).hexdigest()[:10],
                return_dtype=pl.String,
            )
        )
        .sort("molecule_id", "spectrum_id")
    )
    keys = panel.molecule_keys()
    own = chosen.select("bag", "mol_id").join(keys, on="mol_id").select("bag", "k").unique()
    bad_spec = spectra.select("bag", "inchikey14").unique().join(own, left_on=["bag", "inchikey14"], right_on=["bag", "k"], how="anti")
    assert bad_spec.is_empty(), f"{bad_spec.height} spectra mismatch own molecule key"

    rows_q = s_idx[filled]
    starts, stops = store.peak_off[rows_q], store.peak_off[rows_q + 1]
    take = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)])
    off = np.concatenate([[0], np.cumsum(stops - starts)]).astype(np.int64)
    pairs = mirrors.pairs_with(
        store,
        np.asarray(store.mz[take], np.float64),
        np.asarray(store.intensity[take], np.float32),
        off,
        store.precursor_mz[rows_q],
        store.meta["mode"].to_numpy()[rows_q],
    )
    copy_hit = mirrors.is_copy(pairs) & (pairs["a"] < len(store)) & (pairs["a"] != rows_q[pairs["b"] - len(store)])
    copy_rows = spec_of[pairs["a"][copy_hit]].astype(np.int64)

    train_ik = pl.scan_parquet(panel.TRAIN).select("inchikey14").with_row_index("spec_id")
    rem_ik = (
        train_ik.filter(pl.col("inchikey14").is_in(own["k"].unique().implode()))
        .select("spec_id")
        .collect()["spec_id"]
        .to_numpy()
        .astype(np.int64)
    )
    rem_rows = np.unique(np.concatenate([rem_ik, copy_rows]))

    out_dir.mkdir(parents=True, exist_ok=True)
    keep_cols = [c for c in ("bag", "mol_id", "molecule_id", "key", "cluster", "fold", "domain", "source", "lit_bin", "literature", "truth_row", "ppm") if c in chosen.columns]
    chosen.select(keep_cols).write_parquet(out_dir / "bags.parquet")
    spectra.select("molecule_id", "spectrum_id", *panel.QUERY_COLUMNS).write_parquet(out_dir / "test.parquet")
    np.save(out_dir / "remove_rows_all.npy", rem_rows)

    summary = {
        "tag": tag,
        "fold_generation": folds.generation(),
        "fold": 0,
        "bags": chosen.height,
        "clusters": int(chosen["cluster"].n_unique()),
        "spectra": spectra.height,
        "removed_train_rows": int(len(rem_rows)),
        "removed_copy_rows": int(len(np.unique(copy_rows))),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if "lit_bin" in chosen.columns:
        summary["counts_by_lit_domain"] = {
            f"{b}|{d}": int(c)
            for b, d, c in chosen.group_by("lit_bin", "domain").len().sort("lit_bin", "domain").iter_rows()
        }
    else:
        summary["counts_by_domain_source"] = {
            f"{d}|{s}": int(c)
            for d, s, c in chosen.group_by("domain", "source").len().sort("domain", "source").iter_rows()
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def stage_bench(out_dir: Path = OUT, *, per_bin: int = PER_BIN, seed: int = SEED) -> dict:
    t0 = time.time()
    table = roster.load()
    p_bags = panel.bags(table)
    chosen = select_bench_bags(table, p_bags, per_bin=per_bin, seed=seed)
    assert chosen["cluster"].n_unique() == chosen.height
    assert chosen["mol_id"].n_unique() == chosen.height
    return _stage_selected(chosen, out_dir, "c2_np_bench_f0", table, t0)


def stage_ext_bench(out_dir: Path = panel.RUNS / "ext_bench_f0") -> dict:
    t0 = time.time()
    table = roster.load()
    cat = catalogue.Catalogue()
    chosen = table.filter(
        (pl.col("fold") == 0)
        & (pl.col("truth_row") >= cat.n)
        & (~pl.col("absent"))
        & pl.col("mass_ok").fill_null(False)
        & (~pl.col("store_dropped").fill_null(False))
    ).sort("bag")
    salt = hashlib.sha256(f"ext_bench_f0-{folds.generation()}".encode()).digest()[:16]
    mids = [
        "m_ext_" + hashlib.sha256(salt + int(b).to_bytes(8, "little")).hexdigest()[:10]
        for b in chosen["bag"].to_list()
    ]
    chosen = chosen.with_columns(molecule_id=pl.Series(mids, dtype=pl.String))
    return _stage_selected(chosen, out_dir, "ext_bench_f0", table, t0)


def main() -> None:
    rep_c2 = stage_bench()
    rep_ext = stage_ext_bench()
    print(json.dumps({"c2_np_bench_f0": rep_c2, "ext_bench_f0": rep_ext}, indent=2), flush=True)


if __name__ == "__main__":
    main()
