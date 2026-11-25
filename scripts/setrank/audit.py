"""Replay frozen SetRank inputs and compute query-wise reader and structural arbitration ceilings."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import CACHE, cached_values, write_durable
from casmi.chem import metric_keys, morgan_cache, pack_morgan, tanimoto
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.eval.report import query_weights
from casmi.fusion import fused
from casmi.metric import grouped_rr
from casmi.queries import read_queries
from scripts.bench.refit_rank_data import structure_chunk

ID = ["qid", "ik14"]
DRAWING = [*ID, "smiles"]
STRUCTURE = ("neighbor_max", "neighbor_mean", "scaffold_share", "consensus_tanimoto", "set_fusion")
LIMIT = 64
BOARD_MIX = {"C1": .22, "C2": .55, "C3": .19}


@dataclass
class Panel:
    queries: pl.DataFrame
    rows: pl.DataFrame
    readers: tuple[str, ...]
    fusion: dict[str, float]
    comparisons: tuple[str, ...] = ()
    diagnostic: tuple[str, ...] = ()


def attach(rows: pl.DataFrame, path: Path, columns: dict[str, str], keys=ID) -> pl.DataFrame:
    extra = pl.read_parquet(path, columns=[*keys, *columns]).cast(
        {key: rows.schema[key] for key in keys},
    ).rename(columns)
    return rows.join(extra, on=keys, how="left", validate="m:1", maintain_order="left")


def np500(data: Path) -> Panel:
    tmp = data / "tmp"
    n = tmp / "verifier_20261122/np500"
    s = tmp / "simdata_20261124"
    q = pl.read_parquet(n / "query_list.parquet", columns=["qid", "stratum", "spectra", "formula", "heavy"])
    rows = pl.read_parquet(s / "np500-native/panel.parquet").join(
        pl.read_parquet(n / "rows.parquet", columns=[*ID, "pool", "is_true", "isomer_row"])
        .filter((pl.col("pool") == "db") | pl.col("is_true")).select(*ID, "isomer_row"),
        on=ID, validate="1:1",
    )
    rows = attach(rows, n / "table/scores/kin2_channels.parquet",
                  {"score": "kin2", "r_cell": "omni_r_cell"})
    rows = attach(rows, tmp / "inverse2_20261121/s1b/np500/s1-p/inverse.parquet", {"xe_mean": "s1p_xe"})
    rows = attach(rows, tmp / "writer_lossless_20261123/eval/lossless_s0/np500_db.parquet",
                  {"writer_canon": "lossless_q", "writer_pmi": "lossless_pmi"})
    matched = pl.concat([
        pl.read_parquet(path, columns=[*DRAWING, "cut_only", "acquisition", "rearrangement", "fwd_ll"])
        for path in sorted(s.glob("np500-matched-*/scores.parquet"))
    ]).rename({"fwd_ll": "exposed_fwd_ll"})
    if matched.height != rows.height:
        raise ValueError("np500 matched forward receipt has different row support")
    rows = rows.join(matched, on=DRAWING, validate="1:1").join(q.select("qid", "formula"), on="qid", validate="m:1")
    return Panel(q, rows, ("kin2", "omni_ll", "omni_r_cell", "s1p_xe", "lossless_pmi", "rearrangement"),
                 {"kin2": 1, "s1p_xe": .5}, ("lossless_q", "cut_only", "acquisition"), ("exposed_fwd_ll",))


def h1(data: Path) -> Panel:
    tmp = data / "tmp"
    s = tmp / "simdata_20261124"
    q = pl.read_parquet(s / "h1-compact/queries.parquet")
    rows = pl.read_parquet(s / "h1-matched-gate/scores.parquet")
    lead = tmp / "lead/h1e2e/run"
    rows = attach(rows, lead / "stage2/3308800-0.parquet", {
        c: c for c in ("formula", "query_mass", "omni_total", "omni_r_cell", "fwd_readout",
                       "xe_mean", "anb_wmean", "anb_max", "anb_t1", "anb_tmax5", "anb_s1")
    }, DRAWING)
    rows = attach(rows, lead / "tree/writer/work/rows.parquet", {"writer": "legacy_q", "prior": "legacy_prior"})
    rows = rows.with_columns(legacy_pmi=pl.col("legacy_q") - pl.col("legacy_prior"))
    astra = tmp / "toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"
    aq = pl.read_parquet(astra / "input/test/queries.parquet", columns=["qid", "molecule_id"])
    writer = pl.read_parquet(tmp / "writer_lossless_20261123/eval/lossless_s0/h1.parquet",
                             columns=[*ID, "writer_canon", "writer_pmi"])
    drawing = (pl.scan_parquet(astra / "w1/stage2/ranked.parquet").select(DRAWING)
               .join(writer.lazy().select(ID), on=ID, how="semi").collect())
    writer = (writer.join(drawing, on=ID, validate="1:1").join(aq, on="qid", validate="m:1")
              .drop("qid").join(q.select("molecule_id", "qid"), on="molecule_id", validate="m:1").drop("molecule_id")
              .rename({"writer_canon": "lossless_q", "writer_pmi": "lossless_pmi"}))
    rows = rows.join(writer, on=DRAWING, how="left", validate="m:1")
    q = q.join(
        rows.group_by("qid").agg(pl.col("query_mass").first()), on="qid", how="left", validate="1:1",
    )
    fusion = dict.fromkeys(("omni_total", "fwd_readout", "xe_mean", "legacy_pmi", "anb_wmean"), 1.0)
    return Panel(q, rows, ("omni_total", "omni_ll", "omni_r_cell", "fwd_ll", "fwd_readout", "xe_mean",
                           "anb_wmean", "anb_max", "anb_t1", "anb_tmax5", "anb_s1", "legacy_pmi",
                           "rearrangement"), fusion, ("cut_only", "acquisition"), ("lossless_q", "lossless_pmi"))


def clean_z(data: Path, runs: Path, store: IsomerStore) -> Panel:
    tmp = data / "tmp"
    q = pl.read_parquet(tmp / "aligned_20261116/agents/one/clean_z_qids.parquet").cast({"qid": pl.UInt32})
    compact = tmp / "simdata_20261124/clean-z-compact"
    queries = pl.read_parquet(compact / "queries.parquet", columns=["qid", "spectra"]).cast({"qid": pl.UInt32})
    q = q.join(queries, on="qid", validate="1:1")
    archive = data / "aligned/cands_holdout/table.parquet"
    rows = (pl.scan_parquet(archive).join(q.lazy().select("qid"), on="qid", how="semi")
            .select(*ID, "is_true", pl.col("row").alias("isomer_row")).collect())
    rows = attach(rows, tmp / "writer_lossless_20261123/eval/lossless_s0/clean_z.parquet",
                  {"writer_canon": "lossless_q", "writer_pmi": "lossless_pmi"})
    rows = attach(rows, runs / "one/forward/f0/holdout_bucket/scores/f_ll.parquet", {"score": "archive_f_ll"})
    # Every archived K1 bucket contains same-formula DB draws plus the injected truth.
    # Their physical drawings and keys are resolved only for the selected prefix.
    truth = pl.read_parquet(compact / "panel.parquet", columns=["qid", "smiles", "mkey"]).cast({"qid": pl.UInt32})
    q = q.join(truth.rename({"smiles": "truth_smiles", "mkey": "truth_key"}), on="qid", validate="1:1")
    # The archived bucket holds one DB row per identity of this formula and
    # one injected truth. The catalogue's sparse keys cover rows of a common
    # skeleton, including its documented representative collisions.
    db = rows["isomer_row"].to_numpy()
    injected = db < 0
    if not np.array_equal(injected, rows["is_true"].to_numpy()) or injected.sum() != q.height:
        raise ValueError("clean-z archive does not have exactly one injected truth per bucket")
    where = np.searchsorted(store.key_rows, db)
    where = np.minimum(where, len(store.key_rows) - 1)
    stored = store.key_rows[where] == db
    keys = np.full(rows.height, b"", dtype="S14")
    keys[stored] = store.key[where[stored]]
    truth_rows = rows.filter(pl.col("is_true")).select("qid").join(q.select("qid", "truth_key"), on="qid",
                                                                  maintain_order="left", validate="1:1")
    keys[injected] = truth_rows["truth_key"].to_numpy()
    rows = rows.with_columns(pl.Series("bucket_key", keys).cast(pl.String).replace("", None))
    return Panel(q, rows, ("lossless_pmi", "archive_f_ll"), {"lossless_pmi": 1, "archive_f_ll": 1}, ("lossless_q",))


def matrix_columns(lab: Path, variant: str, names: tuple[str, ...]) -> list[pl.Series]:
    directory = lab / "variants" / variant
    columns = json.loads((directory / "prep.json").read_text())["names"]
    own = np.load(directory / "X_full.npy", mmap_mode="r")
    offset = len(columns) - own.shape[1]
    parent = None
    if offset:
        layout = json.loads((directory / "layout.json").read_text())
        location = lab / "variants" / layout["parent"] if layout["parent"] else lab
        parent = np.load(location / "X_full.npy", mmap_mode="r")
        if parent.shape[1] != offset:
            raise ValueError("unexpected nested matrix layout")
    return [pl.Series(name, parent[:, idx] if idx < offset else own[:, idx - offset])
            for name in names for idx in [columns.index(name)]]


def w1(data: Path) -> Panel:
    tmp = data / "tmp"
    lab = tmp / "ranker_20261121"
    q = pl.read_parquet(lab / "queries.parquet", columns=["qid", "pool", "cls", "member", "truth_key", "truth_formula"])
    rows = pl.read_parquet(lab / "rows_full.parquet", columns=[*ID, "formula", "mkey", "is_true"]).cast(
        {"mkey": pl.String},
    )
    slate = pl.read_parquet(data / "eval_v2g/shortlist_v3_frag_nosid_f.parquet")
    if not rows.select(ID).equals(slate.select(ID)):
        raise ValueError("W1 slate does not bind to ranker row order")
    mk = ("omni_total", "omni_ll", "omni_r_cell", "fwd_ll", "fwd_readout", "anb_wmean", "anb_max",
          "anb_t1", "anb_tmax5", "anb_s1", "spec_n", "query_mass")
    rows = rows.with_columns(slate["smiles"], *matrix_columns(lab, "mk", mk),
                             matrix_columns(lab, "mk-s1p", ("xe_mean",))[0].alias("s1p_xe"))
    q = q.join(rows.group_by("qid").agg(pl.col("spec_n", "query_mass").first()), on="qid", how="left")
    arm = lab / "arms/e-m1-noprov:mk"
    index = json.loads((arm / "fit.json").read_text())["ladder"].index(300)
    rows = rows.with_columns(noprov=pl.Series(np.load(arm / "oof.npy", mmap_mode="r")[index]).fill_nan(None))
    rows = attach(rows, tmp / "writer_lossless_20261123/eval/lossless_s0/w1_all_q.parquet", {"q": "lossless_q"})
    c2 = pl.read_parquet(tmp / "omnifull_20261120/readout/cands_base.parquet",
                         columns=[*ID, "c2_q", "c2_pmi"])
    if not rows.select(ID).equals(c2.select(ID)):
        raise ValueError("served c2 channels do not bind to W1 row order")
    rows = rows.with_columns(c2["c2_q"].fill_nan(None), c2["c2_pmi"].alias("partial_legacy_pmi"))
    f = rows.select("qid", "formula", pl.col("noprov").alias("noprov_2q"), "c2_q").filter(
        pl.col("noprov_2q").is_finite(),
    )
    reranked = np.full(rows.height, np.nan)
    reranked[rows["noprov"].is_finite().fill_null(False).to_numpy()] = fused(f, "c2_q", 2, ["noprov_2q"])[
        "noprov_2q"
    ].to_numpy()
    rows = (rows.with_columns(pl.Series("noprov_2q", reranked)).filter(pl.col("mkey").str.len_chars() == 14)
            .join(q.select("qid", "truth_key"), on="qid", validate="m:1")
            .with_columns(is_true=pl.col("mkey") == pl.col("truth_key")).drop("truth_key"))
    weights = query_weights(read_queries(data / "splits/queries.parquet"),
                            pl.read_parquet(tmp / "anatomy_20261120/s2/popularity.parquet"),
                            pools={"np": 1., "pub": 1.})
    q = q.join(weights, on="qid", how="left", validate="1:1").with_columns(pl.col("w").fill_null(1.))
    fusion = dict.fromkeys(("omni_total", "fwd_readout", "s1p_xe", "anb_wmean"), 1.0)
    return Panel(q, rows, mk[:10] + ("s1p_xe",), fusion, ("lossless_q",),
                 ("noprov", "noprov_2q", "partial_legacy_pmi"))


def z_fusion(rows: pl.DataFrame, weights: dict[str, float]) -> pl.Series:
    """Per-query equal support normalization, with an absent channel contributing zero."""
    channel = [pl.when(pl.col(c).is_finite()).then(pl.col(c)) for c in weights]
    active = pl.any_horizontal(c.is_not_null() for c in channel)
    z = [(c - c.mean().over("qid")) / c.std(ddof=0).over("qid") for c in channel]
    total = pl.sum_horizontal(
        pl.when(v.is_finite()).then(v * w).otherwise(0.0) for v, w in zip(z, weights.values(), strict=True)
    )
    return rows.select(fusion=pl.when(active).then(total))["fusion"]


def rank_rows(rows: pl.DataFrame, truth: pl.Series, cols: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Expected-tie RR on the original qid denominator, with missing candidates scored zero."""
    x = rows.sort("qid")
    qid = x["qid"].to_numpy()
    if not len(qid):
        return {c: np.zeros(len(truth)) for c in cols}
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    eval_qids = truth.to_numpy()
    loc = np.searchsorted(eval_qids, qid[starts])
    if (loc == len(eval_qids)).any() or not np.array_equal(eval_qids[loc], qid[starts]):
        raise ValueError("candidate qids outside the evaluation roster")
    key = "mkey" if "mkey" in x else "bucket_key"
    keys = x[key].to_numpy() if key in x else None
    label = x["is_true"].to_numpy()
    result = {}
    for c in cols:
        score = x[c].to_numpy().astype(np.float64, copy=False)
        rr = np.zeros(len(truth))
        rr[loc] = np.nan_to_num(grouped_rr(starts, label, np.where(np.isfinite(score), score, np.nan), keys), nan=0)
        result[c] = rr
    return result


def shortlist(rows: pl.DataFrame, panel: Panel, isomers: IsomerStore, workers: int) -> pl.DataFrame:
    eligible = (rows.filter(pl.col("fusion").is_finite())
                .sort(["qid", "fusion", "ik14"], descending=[False, True, False]))
    if "mkey" in rows.columns:
        return (eligible.filter(pl.col("mkey").is_not_null() & (pl.col("mkey") != ""))
                .unique(["qid", "mkey"], maintain_order=True).group_by("qid", maintain_order=True).head(LIMIT))
    # Clean-z has no full keyed archive. Expand only queries whose exact-key prefix underfills.
    pending, selected, cap = eligible, [], LIMIT
    truth = panel.queries.select("qid", "truth_smiles", "truth_key")
    while pending.height:
        prefix = pending.group_by("qid", maintain_order=True).head(cap).join(
            truth, on="qid", validate="m:1", maintain_order="left",
        )
        db = prefix["isomer_row"].to_numpy()
        smiles = np.asarray(prefix["truth_smiles"].to_list(), dtype=object)
        smiles[db >= 0] = isomers.smiles(db[db >= 0])
        keys = np.char.decode(metric_keys(smiles.tolist(), workers), "ascii")
        keyed = (prefix.with_columns(pl.Series("smiles", smiles.tolist()), pl.Series("mkey", keys.tolist()))
                 .filter(pl.col("mkey") != "").with_columns(is_true=pl.col("mkey") == pl.col("truth_key"))
                 .unique(["qid", "mkey"], maintain_order=True).group_by("qid", maintain_order=True).head(LIMIT))
        more = (pending.group_by("qid").len().filter(pl.col("len") > cap).select("qid")
                .join(keyed.group_by("qid").len().filter(pl.col("len") == LIMIT).select("qid"), on="qid", how="anti"))
        selected.append(keyed.join(more, on="qid", how="anti"))
        pending = pending.join(more, on="qid", how="semi")
        cap *= 2
    return pl.concat(selected)


def structural(rows: pl.DataFrame, isomers: IsomerStore, workers: int) -> pl.DataFrame:
    drawings = rows["smiles"].unique(maintain_order=True)
    cache = morgan_cache()
    if "isomer_row" in rows.columns:
        lookup = (rows.select("smiles", "isomer_row").group_by("smiles").agg(pl.col("isomer_row").max())
                  .filter(pl.col("isomer_row") >= 0))
    else:
        lookup = pl.DataFrame(schema={"smiles": pl.String, "isomer_row": pl.Int64})
    ids = (pl.DataFrame({"smiles": drawings}).with_row_index("drawing_id")
           .join(lookup, on="smiles", how="left", validate="1:1", maintain_order="left"))
    dense = ids["isomer_row"].is_not_null().to_numpy()
    fps = np.empty((len(drawings), isomers.fp.shape[1]), dtype=np.uint64)
    fps[dense] = isomers.fp[ids["isomer_row"].drop_nulls().to_numpy()]
    if not dense.all():
        sparse = cache.rows(drawings.filter(~dense), workers)
        idx, _, off = cache.arrays()
        fps[~dense] = pack_morgan(idx, off, sparse)
    fields = cached_values(CACHE / "murcko_stereo_free_v1", drawings.to_list(), structure_chunk,
                           {"parsed_scaffold": pl.String, "parsed_hill": pl.String}, workers)
    rows = (rows.join(ids.select("smiles", "drawing_id"), on="smiles", validate="m:1")
            .join(fields, on="smiles", validate="m:1").sort(["qid", "fusion", "ik14"], descending=[False, True, False]))
    scores = []
    for x in rows.partition_by("qid", maintain_order=True):
        sim = tanimoto(fps[x["drawing_id"].to_numpy()], fps[x["drawing_id"].to_numpy()])
        scaf = x["parsed_scaffold"].fill_null("").to_numpy()
        same = (scaf[:, None] == scaf[None, :]) & (scaf[:, None] != "")
        np.fill_diagonal(sim, 0)
        np.fill_diagonal(same, False)
        n = len(x)
        core = min(n, 5)
        consensus = sim[:, :core].sum(1) / np.maximum(1, core - (np.arange(n) < core))
        scores.append(np.column_stack((sim.max(1), sim.sum(1) / max(1, n - 1),
                                       same.sum(1) / max(1, n - 1), consensus)))
    x = np.concatenate(scores)
    rows = rows.with_columns(pl.Series(c, xs) for c, xs in zip(STRUCTURE[:4], x.T, strict=True))
    return rows.with_columns(z_fusion(rows, {"fusion": 1, "consensus_tanimoto": .25}).alias("set_fusion"))


def summaries(q: pl.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    groups = {"all": np.ones(len(q), dtype=bool)}
    for col in ("pool", "stratum"):
        if col in q:
            groups.update({str(v): (q[col] == v).to_numpy() for v in q[col].unique()})
    if "member" in q:
        for pool in ("np", "pub"):
            groups[f"{pool}_non"] = ((q["pool"] == pool) & ~q["member"]).to_numpy()
    if "spectra" in q or "spec_n" in q:
        scans = q["spectra"].list.len() if "spectra" in q else q["spec_n"].fill_null(0)
        groups.update({"single_scan": (scans == 1).to_numpy(), "multi_scan": (scans > 1).to_numpy()})
    if "query_mass" in q:
        mass = q["query_mass"].fill_null(float("nan")).to_numpy()
        for lo, hi in zip((0, 300, 450, 650), (300, 450, 650, np.inf), strict=True):
            groups[f"mass_{lo}_{hi}"] = (lo <= mass) & (mass < hi)
    if "heavy" in q:
        heavy = q["heavy"].to_numpy()
        groups.update({"heavy_le_22": heavy <= 22, "heavy_gt_22": heavy > 22})
    result = {
        name: {"n": int(mask.sum()), **{k: round(float(v[mask].mean()), 6) for k, v in scores.items()}}
        for name, mask in groups.items() if mask.any()
    }
    if "w" in q:
        cell = {}
        for pool in ("np", "pub"):
            for cls, mass in BOARD_MIX.items():
                cell[pool, cls] = ((q["pool"] == pool) & (q["cls"] == cls)).to_numpy(), mass / 1.92
        w = q["w"].to_numpy()
        result["boardw"] = {
            k: round(float(sum(mass * np.average(v[take], weights=w[take]) for take, mass in cell.values())), 6)
            for k, v in scores.items()
        }
    return result


def evaluate(panel: Panel, isomers: IsomerStore, workers: int) -> dict:
    q = panel.queries.sort("qid")
    rows = panel.rows.with_columns(z_fusion(panel.rows, panel.fusion))
    columns = (*panel.readers, *panel.comparisons, *panel.diagnostic, "fusion")
    if {"kin2", "s1p_xe", "lossless_pmi"} <= set(panel.readers):
        rows = rows.with_columns(
            z_fusion(rows, panel.fusion | {"lossless_pmi": .5}).alias("fusion_lossless"),
            z_fusion(rows, panel.fusion | {"lossless_q": .5}).alias("fusion_lossless_q"),
        )
        columns += ("fusion_lossless", "fusion_lossless_q")
    baseline = (*panel.readers, "fusion")
    report = {"rows": rows.height, "queries": q.height, "finite": {
        c: int(rows[c].is_finite().sum()) for c in columns}}
    if missing := [c for c in columns if report["finite"][c] == 0]:
        raise ValueError(f"score exports have no finite coverage: {missing}")
    if "mkey" in rows or "bucket_key" in rows:
        raw = rank_rows(rows, q["qid"], columns)
        raw["reader_oracle"] = np.maximum.reduce([raw[c] for c in baseline])
        raw["expanded_oracle"] = np.maximum.reduce([raw[c] for c in columns if c not in panel.diagnostic])
        report["full"] = summaries(q, raw)
    def score_prefix(candidates: pl.DataFrame) -> dict:
        top = structural(shortlist(candidates, panel, isomers, workers), isomers, workers)
        truth = np.isin(q["qid"].to_numpy(), top.filter("is_true")["qid"].to_numpy())
        scores = rank_rows(top, q["qid"], (*columns, *STRUCTURE))
        scores["key_recall"] = truth.astype(float)
        scores["reader_oracle"] = np.maximum.reduce([scores[c] for c in baseline])
        scores["with_structure_oracle"] = np.maximum.reduce([scores[c] for c in (*baseline, *STRUCTURE)])
        scores["expanded_oracle"] = np.maximum.reduce([scores[c] for c in (*columns, *STRUCTURE)
                                                        if c not in panel.diagnostic])
        return summaries(q, scores)

    report["top64"] = score_prefix(rows)
    if "truth_formula" in q or "query_mass" in q:
        if "truth_formula" in q:
            formulas = q.select("qid", pl.col("truth_formula").alias("formula"))
        else:
            formulas = rows.filter("is_true").select("qid", "formula").unique()
        fixed = rows.join(formulas, on=["qid", "formula"], how="semi")
        report["truth_formula_top64"] = score_prefix(fixed.with_columns(z_fusion(fixed, panel.fusion)))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--panel", action="append", choices=("np500", "H1", "clean_z", "noprov_W1"))
    args = parser.parse_args()
    if CACHE.parent.resolve() != (args.data / "cache").resolve():
        parser.error("set CASMI_CACHE_ROOT to the shared --data/cache directory")
    isomers = IsomerStore.open(args.data / "e2s/isomers", unmasked=True)
    report = {}
    for name, load in (("np500", np500), ("H1", h1),
                       ("clean_z", lambda data: clean_z(data, args.runs, isomers)), ("noprov_W1", w1)):
        if args.panel and name not in args.panel:
            continue
        with usage.Scope() as scope:
            report[name] = evaluate(load(args.data), isomers, grant())
        report[name]["usage"] = scope.report()
        print(name, report[name]["usage"], report[name]["top64"]["all"], flush=True)
        write_durable(json.dumps(report, indent=2) + "\n", args.out)


if __name__ == "__main__":
    main()
