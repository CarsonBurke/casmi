"""Plan and publish a fixed, unrelated spectrum background for f0 evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import parse_formula
from casmi.data.mirrors import Mirrors
from casmi.receipt import file_digest

ROOT = Path(__file__).resolve().parents[2] / "data"
MANIFEST = ROOT / "eval_lists/v1"
PAIRS = ROOT / "aligned/c2tables/v1/eval/pairs.parquet"
NATIVE = MANIFEST / "f0_step4737"
PREVIOUS = [
    ROOT / "tmp/rerank_20261119/listed_placebo/scoring/f_results.parquet",
    ROOT / "tmp/toys_20261119/astra/challenge_f0_placement/displacement/placebo/scoring/f_results.parquet",
]
ASTRA_SCORING = ROOT / "tmp/toys_20261119/astra/challenge_f0_placement/scoring"
PROCESSED = ROOT / "tmp/mirror_20261120/c1_rows.parquet"
KEY = ["sid", "spectrum_row"]
CELL = ["formula", "adduct_id"]
K = 4
PRIOR = 2.0


def select_bank(meta: pl.LazyFrame, structures: pl.LazyFrame, needed: pl.LazyFrame,
                ignored_keys: pl.Series, copies: np.ndarray) -> pl.DataFrame:
    return (
        meta.filter(pl.col("adduct_id") >= 0, pl.col("high_res"), pl.col("n_peaks") >= 4)
        .filter(~pl.col("spectrum_row").is_in(pl.Series(np.flatnonzero(copies), dtype=pl.UInt32).implode()))
        .join(structures.filter(~pl.col("key").is_in(ignored_keys.implode())), on="mol_id")
        .join(needed, on=CELL, how="semi")
        .with_columns(order=pl.col("key").hash(0), view_order=pl.col("spectrum_row").hash(0))
        .select(*CELL, "key", "spectrum_row", "order", "view_order")
        .collect()
    )


def plan(out: Path) -> dict:
    queries = pl.read_parquet(MANIFEST / "queries.parquet", columns=["qid", "key", "spectra"])
    meta = (pl.scan_parquet(ROOT / "corpus/spectra_store/meta.parquet").with_row_index("spectrum_row")
            .select("spectrum_row", "mol_id", "adduct_id", "high_res", "n_peaks"))
    view_ids = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).drop_nulls("spectra").rename(
        {"spectra": "spectrum_row"}).cast({"spectrum_row": pl.UInt32})
    modes = view_ids.lazy().join(meta.select("spectrum_row", "adduct_id"), on="spectrum_row").collect()
    pairs = (pl.scan_parquet(PAIRS).select("qid", "drawing_id", "formula")
             .join(pl.scan_parquet(MANIFEST / "structures.parquet").select("drawing_id", "sid", drawing_key="metric_key"),
                   on="drawing_id", validate="m:1")
             .join(pl.scan_parquet(NATIVE / "scores.parquet").select("qid", "drawing_id", "n_views", "f0_sum"),
                   on=["qid", "drawing_id"], validate="1:1")
             .filter(pl.col("f0_sum").is_finite(), pl.col("n_views") > 0)
             .collect())
    aq = modes.group_by("qid", "adduct_id").agg(n=pl.len())
    structures = pl.scan_parquet(ROOT / "corpus/structures.parquet").select("mol_id", "key", "formula")
    pairs_cells = pairs.join(aq, on="qid").select(*CELL, "sid", "drawing_key").unique()
    needed = pairs_cells.select(CELL).unique().lazy()
    known = pl.read_parquet(PROCESSED).filter(pl.col("kind") == "processed")["row"].to_numpy()
    mirrors = Mirrors.open()
    excluded = mirrors.copies(np.r_[view_ids["spectrum_row"].to_numpy(), known])
    # Copy components are deduplicated in the same fixed priority order as identity within each cell.
    bank = select_bank(meta, structures, needed, queries["key"].unique(), excluded)
    bank = (
        bank.with_columns(copy_group=pl.Series(mirrors.group[bank["spectrum_row"].to_numpy()]))
        .sort([*CELL, "order", "view_order", "spectrum_row"])
        .unique([*CELL, "key"], maintain_order=True)
        .unique([*CELL, "copy_group"], maintain_order=True)
        .group_by(CELL, maintain_order=True).head(K)
        .drop("order", "view_order")
    )
    request_groups = (pairs_cells.join(bank, on=CELL).filter(pl.col("drawing_key") != pl.col("key"))
                      .select(*KEY, *CELL))
    req = request_groups.select(KEY).unique().sort(KEY).cast({key: pl.Int64 for key in KEY})
    sources = [pl.scan_parquet(NATIVE / "view_ll.parquet").select(*KEY, "f0_ll")]
    sources += [pl.scan_parquet(p).select(*KEY, f0_ll="new_f") for p in PREVIOUS]
    known = pl.concat([
        s.cast({k: pl.Int64 for k in KEY} | {"f0_ll": pl.Float32}).filter(pl.col("f0_ll").is_finite())
        .join(req.lazy(), on=KEY, how="semi").collect()
        for s in sources
    ]).unique(KEY, keep="first", maintain_order=True)
    req = req.join(known, on=KEY, how="left", validate="1:1")
    # Append actual native controls to the shared scorer's request input where reuse supplies fewer than six.
    ctrls = (pl.scan_parquet(NATIVE / "view_ll.parquet").select(*KEY, "f0_ll")
             .filter(pl.col("f0_ll").is_finite()).head(6).collect().cast({k: pl.Int64 for k in KEY}))
    req = pl.concat([req, ctrls]).unique(KEY, keep="first", maintain_order=True)
    out.mkdir(parents=True, exist_ok=False)
    bank.write_parquet(out / "bank.parquet")
    request_groups.write_parquet(out / "groups.parquet")
    req.write_parquet(out / "f_requests.parquet")
    aq.write_parquet(out / "acquisitions.parquet")
    pairs.write_parquet(out / "native.parquet")
    (out / "scoring").mkdir()
    (out / "scoring/shared_f.json").write_text(json.dumps({
        "scoring": "data/tmp/rerank_20261119/listed_placebo/scoring",
    }))
    return dict(native_pairs=len(pairs), eligible_sid=pairs["sid"].n_unique(), bank_views=len(bank),
                bank_cells=bank.select(CELL).unique().height, physical_pairs=len(req),
                cached=req["f0_ll"].count(), fresh=req["f0_ll"].null_count(),
                sid_with_requests=request_groups["sid"].n_unique(),
                native_query_cells=len(pairs_cells), requested_cells=request_groups.select("sid", *CELL).unique().height,
                pair_table=file_digest(PAIRS))




def controls(bind: pl.DataFrame) -> pl.DataFrame:
    reads = (pl.scan_parquet(NATIVE / "view_ll.parquet").select(*KEY, "f0_ll")
             .cast({k: pl.Int64 for k in KEY})
             .filter(pl.col("f0_ll").is_finite()).join(bind.lazy().select("sid"), on="sid", how="semi").collect())
    return reads[np.linspace(0, len(reads) - 1, min(6, len(reads)), dtype=int)]

def frontier(source: Path, out: Path) -> dict:
    # Fixed frontier rule uses only the released scores and resolves tie order by drawing.
    key = ["qid", "drawing_id"]
    pairs = pl.read_parquet(PAIRS, columns=[*key, "source", "w1_score", "q_cond"])
    listed = (pairs.filter(pl.col("source") == "listed", pl.col("w1_score").is_finite())
              .sort(["qid", "w1_score", "drawing_id"], descending=[False, True, False]).group_by("qid").head(25))
    writer = (pairs.filter(pl.col("q_cond").is_finite())
              .sort(["qid", "q_cond", "drawing_id"], descending=[False, True, False]).group_by("qid").head(25))
    selected = pl.concat([listed.select(key), writer.select(key)]).unique(key)
    native = pl.scan_parquet(source / "native.parquet").join(selected.lazy(), on=key, how="semi")
    aq = pl.scan_parquet(source / "acquisitions.parquet")
    cells = native.join(aq, on="qid").select("sid", *CELL).unique()
    groups = (pl.scan_parquet(source / "groups.parquet").join(cells, on=["sid", *CELL], how="semi").collect())
    have = groups.select(KEY).unique().cast({k: pl.Int64 for k in KEY})
    full_req = pl.read_parquet(source / "f_requests.parquet")
    req = full_req.join(have, on=KEY, how="semi")
    needed = req.filter(pl.col("f0_ll").is_null())["sid"].unique()
    # Bind the original native row order first, then look up registered exact fragment records.
    with np.load(ASTRA_SCORING / "assignment.npz") as assignment, np.load(ASTRA_SCORING / "instances.npz") as instances:
        sids = assignment["keys"][assignment["pos"]] >> 32
        mask = np.isin(sids, needed.to_numpy(), kind="sort")
        bind = pl.DataFrame({"sid": sids[mask], "row": instances["row"][mask]}).unique()
    absent = needed.to_frame().join(bind, on="sid", how="anti")
    if absent.height:
        raw = (pl.scan_parquet(MANIFEST / "structures.parquet").select(pl.col("sid").cast(pl.Int64), "smiles")
               .join(absent.lazy(), on="sid", how="semi").unique("sid").collect())
        existing = raw.join(pl.read_parquet(ASTRA_SCORING / "fragment_existing.parquet")
                            .join(pl.read_parquet(MANIFEST / "structures.parquet", columns=["drawing_id", "sid"]),
                                  on="drawing_id").select(pl.col("sid").cast(pl.Int64), row="mrow").drop_nulls("row")
                            .unique("sid"), on="sid")
        unresolved = raw.join(existing, on="sid", how="anti")
        if unresolved.height:
            from casmi.molstore import mol_cache

            resolved = unresolved.join(mol_cache().found(unresolved["smiles"]), on="smiles")
            existing = pl.concat([existing.select("sid", pl.col("row").cast(pl.Int64)), resolved.select("sid", "row")])
        bind = pl.concat([bind, existing.select("sid", pl.col("row").cast(pl.Int64))])
    native_controls = controls(bind)
    out.mkdir(parents=True, exist_ok=False)
    selected.write_parquet(out / "frontier.parquet")
    groups.write_parquet(out / "groups.parquet")
    full_req.join(have, on=KEY, how="semi").write_parquet(out / "f_requests_all.parquet")
    req = pl.concat([req.filter(pl.col("f0_ll").is_null()).join(bind.select("sid"), on="sid", how="semi"),
                     native_controls])
    req.write_parquet(out / "f_requests.parquet")
    bind.write_parquet(out / "fragments.parquet")
    for name in ("native", "acquisitions", "bank"):
        (out / f"{name}.parquet").symlink_to((source / f"{name}.parquet").resolve())
    (out / "scoring").mkdir()
    (out / "scoring/shared_f.json").write_text(json.dumps({"scoring": str(PREVIOUS[1].parent.resolve())}))
    return dict(selected=len(selected), sites=len(groups), native=len(req) - req["f0_ll"].null_count(),
                fresh=req["f0_ll"].null_count(), bound_sids=bind.height, unbound_sids=len(needed) - bind.height,
                excluded_fresh=full_req.join(have, on=KEY, how="semi")["f0_ll"].null_count() - req["f0_ll"].null_count())

def formula_family(formula: str) -> str:
    atom = parse_formula(formula)
    atom["H"] = atom.get("H", 0) - 2 * atom.pop("C", 0)
    return repr(sorted((k, v) for k, v in atom.items() if v))


def logmeanexp(col: str, beta: float) -> pl.Expr:
    x = pl.col(col)
    if not beta:
        return x.mean()
    top = x.max()
    return top + ((beta * (x - top)).exp().mean()).log() / beta


def fit_centres(groups: pl.DataFrame, scores: pl.DataFrame, *, beta: float = 0.) -> pl.DataFrame:
    family = pl.DataFrame({"formula": groups["formula"].unique()}).with_columns(
        family=pl.col("formula").map_elements(formula_family, return_dtype=pl.String))
    per = (groups.join(scores, on=KEY, how="left", validate="m:1")
           .group_by("sid", *CELL).agg(n_requested=pl.len(), n_read=pl.col("f0_ll").count(),
                                     bg_mean=logmeanexp("f0_ll", beta))
           .join(family, on="formula", validate="m:1"))
    prior = per.group_by("family", "adduct_id").agg(family_mean=logmeanexp("bg_mean", beta))
    joined = per.join(prior, on=["family", "adduct_id"], validate="m:1")
    n, bg, family_mean = pl.col("n_read"), pl.col("bg_mean"), pl.col("family_mean")
    if beta:
        top = pl.max_horizontal(bg, family_mean)
        mass = n * (beta * (bg.fill_null(top) - top)).exp() + PRIOR * (beta * (family_mean - top)).exp()
        centre = top + (mass / (n + PRIOR)).log() / beta
    else:
        centre = (n * bg.fill_null(0) + PRIOR * family_mean) / (n + PRIOR)
    return joined.with_columns(centre=centre)


def with_frontier(keys: pl.DataFrame, scores: pl.DataFrame, frontier: pl.DataFrame) -> pl.DataFrame:
    """Bind the serving selection independently of the success of a candidate score."""
    pair = ["qid", "drawing_id"]
    return (keys.select(pair)
            .join(scores, on=pair, how="left", validate="1:1", maintain_order="left")
            .join(frontier.select(*pair, f0_frontier=pl.lit(1, dtype=pl.UInt8)),
                  on=pair, how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col("f0_frontier").fill_null(0)))

def verified_background(out: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    scored = json.loads((out / "scoring/gpu.json").read_text())["result"]
    if (scored["backend"] not in ("compile", "dynamo-package") or scored["unread"] or scored["controls"] != 6
            or scored["control_abs_median"] > .001 or scored["control_abs_max"] > .006):
        raise ValueError("f0 package failed the frozen archived-control gate")
    group = pl.read_parquet(out / "groups.parquet").cast({key: pl.Int64 for key in KEY})
    req = pl.read_parquet(out / "f_requests_all.parquet")
    fresh = pl.read_parquet(out / "scoring/f_results.parquet").cast({key: pl.Int64 for key in KEY})
    sent = pl.read_parquet(out / "f_requests.parquet").filter(pl.col("f0_ll").is_null())
    if not sent.join(fresh.filter(pl.col("new_f").is_finite()), on=KEY, how="anti").is_empty():
        raise ValueError("f0 result is missing a readable requested row")
    scores = req.join(fresh, on=KEY, how="left", validate="1:1").select(
        *KEY, f0_ll=pl.coalesce("f0_ll", "new_f").cast(pl.Float64))
    scores = scores.with_columns(pl.when(pl.col("f0_ll").is_finite()).then("f0_ll").alias("f0_ll"))
    return group, scores


def feature_rows(out: Path, ctr: pl.DataFrame) -> pl.DataFrame:
    pair_keys = pl.read_parquet(PAIRS, columns=["qid", "drawing_id", "metric_key"])
    native = (pl.read_parquet(out / "native.parquet").cast({"sid": pl.Int64})
              .join(pair_keys,
                    on=["qid", "drawing_id"], validate="1:1")
              .filter(pl.col("drawing_key") == pl.col("metric_key")))
    aq = pl.read_parquet(out / "acquisitions.parquet")
    means = ctr.select("family", "adduct_id", "family_mean").unique()
    fmap = pl.DataFrame({"formula": native["formula"].unique()}).with_columns(
        family=pl.col("formula").map_elements(formula_family, return_dtype=pl.String))
    rows = (native.join(aq, on="qid").join(fmap, on="formula", validate="m:1")
            .join(ctr.select("sid", *CELL, "centre", "n_read"), on=["sid", *CELL], how="left", validate="m:1")
            .join(means, on=["family", "adduct_id"], how="left", validate="m:1")
            .with_columns(centre=pl.coalesce("centre", "family_mean")))
    observed = rows.group_by("qid", "drawing_id").agg(
        centre=(pl.col("centre") * pl.col("n")).sum() / pl.col("n").filter(pl.col("centre").is_not_null()).sum(),
        direct_support=(pl.col("n") * (pl.col("n_read").fill_null(0) > 0)).sum() / pl.col("n").sum(),
        background_reads=(pl.col("n") * pl.col("n_read").fill_null(0)).sum() / pl.col("n").sum(),
        centre_views=pl.col("n").filter(pl.col("centre").is_not_null()).sum() / pl.col("n").sum())
    f = (native.join(observed, on=["qid", "drawing_id"], how="left", validate="1:1")
         .select("qid", "drawing_id", f0_raw=pl.col("f0_sum") / pl.col("n_views"), f0_centre=pl.col("centre").fill_nan(None).fill_null(0),
                 f0_direct_support=pl.col("direct_support"), f0_background_reads=pl.col("background_reads"),
                 f0_centre_views=pl.col("centre_views")))
    return with_frontier(pair_keys, f, pl.read_parquet(out / "frontier.parquet"))


def publish(out: Path) -> dict:
    groups, scores = verified_background(out)
    ctr = fit_centres(groups, scores)
    ctr.write_parquet(out / "centres.parquet")
    f = feature_rows(out, ctr)
    f.write_parquet(out / "features.parquet")
    return dict(pairs=len(f), frontier=int(f["f0_frontier"].sum()), native=f["f0_raw"].count(),
                direct=f.filter(pl.col("f0_direct_support") > 0).height,
                centre=f.filter(pl.col("f0_centre_views") > 0).height, support_rows=len(ctr), misses=scores["f0_ll"].null_count())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan", "frontier", "publish"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.phase == "frontier":
            report = frontier(args.source, args.out)
        else:
            report = {"plan": plan, "publish": publish}[args.phase](args.out)
    report["scope"] = scope.report()
    (args.out / f"{args.phase}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
