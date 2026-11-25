"""Freeze a blind clean-z formula and structure slate for writer and IsoFormer replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_loop import draw_id
from scripts.editsearch.c3_formula_reach import FORMAT as DIRECT_FORMAT
from scripts.editsearch.c3_macro_inputs import _guarded_catalogue
from scripts.editsearch.c3_neighbor_beam import _slates
from scripts.editsearch.c3_site_benchmark import C3, DIRECT, FIT, POOLS, _formulas, _late

FORMAT = "c3-neural-formula-catalogue-v1"
SLATES = Path("tmp/c3_macro_20261125/slates")
ARMS = ("precursor", "fitted", "fitted_msg")
FORMULA_CAP = 5
CATALOGUE_CAP = 96
DIRECT_CAP = 8
WRITER_CAP = 24
BUDGET = FORMULA_CAP * 50
FIELDS = ("qid", "mkey", "formula", "smiles", "source")


def formulas_for(queries: pl.DataFrame, fitted: pl.DataFrame) -> pl.DataFrame:
    keys = ["qid", "formula", "formula_rank", "posterior"]
    blind = (queries.select("qid", "guard_formula").rename({"guard_formula": "formula"}).drop_nulls("formula")
             .with_columns(formula_rank=pl.lit(1, pl.UInt32), posterior=pl.lit(None, pl.Float64),
                           menu=pl.lit("precursor")))
    ranked = (fitted.rename({"rank": "formula_rank"}).select(keys)
              .with_columns(menu=pl.lit("fitted")).cast(blind.schema))
    return pl.concat([blind, ranked]).sort("qid", "menu", "formula_rank")


def draw_plan(formulas: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    """Allocate the same number of attempts per active query; absent menus have zero attempts."""
    return (formulas.join(queries.filter(pl.col("spectra").list.len() > 0).select("qid"), on="qid", how="semi")
            .sort("qid", "menu", "formula_rank").with_columns(n=pl.len().over("qid", "menu"))
            .with_columns(quanta=(FORMULA_CAP // pl.col("n")
                                  + (pl.col("formula_rank") <= FORMULA_CAP % pl.col("n")).cast(pl.UInt32)))
            .drop("n"))


def nominate(menu: pl.DataFrame, catalogue: pl.DataFrame, direct: pl.DataFrame) -> pl.DataFrame:
    """Merge separate formula-ranked and measured 10 ppm lanes into complete bounded bags."""
    cat = (catalogue.join(menu.select("formula").unique(), on="formula", how="semi").sort("isomer_row")
           .group_by("formula", maintain_order=True).head(CATALOGUE_CAP)
           .with_columns(local_rank=pl.col("mkey").cum_count().over("formula"), source=pl.lit("catalogue")))
    base = (menu.join(cat, on="formula", validate="m:m")
            .sort("qid", "menu", "local_rank", "formula_rank", "isomer_row")
            .unique(["qid", "menu", "mkey"], keep="first", maintain_order=True)
            .group_by("qid", "menu", maintain_order=True).head(CATALOGUE_CAP))
    variants = direct.filter(source="variant")
    arms = []
    for arm in ARMS:
        formula_menu = "precursor" if arm == "precursor" else "fitted"
        core = base.filter(menu=formula_menu).select(*FIELDS)
        supplement = direct if arm == "fitted_msg" else variants
        supplement = (supplement.with_columns(variant=pl.col("source").eq("variant"))
                      .sort("qid", "variant", "abs_ppm", "mkey", "smiles",
                            descending=[False, True, False, False, False])
                      .join(core.select("qid", "mkey"), on=["qid", "mkey"], how="anti", maintain_order="left")
                      .unique(["qid", "mkey"], keep="first", maintain_order=True))
        # Give MSG its own remaining slots after the common variant prefix. Keep experiments paired.
        supplement = (supplement
                      .group_by("qid", maintain_order=True).head(DIRECT_CAP).select(*FIELDS))
        arms.append(pl.concat([core, supplement]).with_columns(arm=pl.lit(arm)))
    return (pl.concat(arms).with_columns(rank=pl.col("mkey").cum_count().over("qid", "arm"))
            .sort("arm", "qid", "rank"))


def _frozen(path: Path, signed: dict) -> Path:
    return require_digest(path, signed["outputs"][path.name])


def _inferred(data: Path, paths: tuple[Path, Path], queries: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    from scripts.editsearch.c3_feedback_verify import snapshot
    from scripts.editsearch.c3_formula_predict import FORMAT as PREDICTION_FORMAT

    root, roster = paths
    seal = root / "prediction.json"
    info = read_json(seal)
    if (info["config"]["format"] != PREDICTION_FORMAT
            or info["config"]["physical"] != snapshot(data / "corpus/spectra_store")):
        raise ValueError("the fitted menu requires predictions from the signed physical scan store")
    require_digest(roster, info["inputs"]["query_roster"])
    require_digest(data / FIT / "fit/manifest.json", info["inputs"]["fit"])
    q = pl.read_parquet(roster, columns=["qid", "spectra"]).sort("qid").cast(queries.select("qid", "spectra").schema)
    if not q.equals(queries.select("qid", "spectra")):
        raise ValueError("formula predictions were derived from different physical queries")
    masses = pl.read_parquet(_frozen(root / "queries.parquet", info)).sort("qid")
    if not masses.equals(queries.select("qid", "query_mass").cast(masses.schema)):
        raise ValueError("formula predictions were derived from different measured neutral masses")
    ranks = _frozen(root / "ranks.parquet", info)
    menu = (pl.scan_parquet(ranks).filter(pl.col("rank") <= FORMULA_CAP)
            .select("qid", "formula", "rank", "posterior").collect()
            .join(queries.select("qid", "pool"), on="qid", how="left", validate="m:1")
            .sort("qid", "rank"))
    if (menu.select("qid", "formula").is_duplicated().any() or menu["pool"].null_count()
            or not menu["posterior"].is_between(0., 1., closed="right").all()
            or menu.filter(pl.col("rank") != pl.col("formula").cum_count().over("qid")).height):
        raise ValueError("the fitted formula prediction has an invalid top-five menu")
    return menu, {"predictions": receipt.file_digest(seal), "model": info["inputs"]["fit"],
                  "formula_ranks": info["outputs"]["ranks.parquet"]}


def stage(data: Path, out: Path, prediction: tuple[Path, Path] | None = None) -> None:
    official = data / C3 / "manifest.json"
    c3 = receipt.file_digest(official)
    registry = read_json(official)
    panel_entry = registry["outputs"]["queries.parquet"]
    panel = require_digest(official.with_name("queries.parquet"),
                           {name: panel_entry[name] for name in ("bytes", "sha256")})
    macro, _, veto, slate = _slates(data, data / SLATES)
    clean = (pl.read_parquet(panel, columns=["qid", "pool", "panel", "spectra"])
             .filter(panel="clean_z").sort("qid"))
    blind = (macro.filter(panel="clean_z").sort("qid")
             .select(*clean.columns, "query_mass", guard_formula="formula"))
    if (not blind.select(clean.columns).equals(clean) or clean["qid"].is_duplicated().any()
            or dict(clean.group_by("pool").len().iter_rows()) != POOLS):
        raise ValueError("the blind formula slate must cover the exact signed clean-z acquisitions")
    with usage.Scope() as scope:
        fitted, formula_binding = (_inferred(data, prediction, blind) if prediction is not None
                                   else _formulas(data, clean, c3))
        formula_menu = formulas_for(blind, fitted)
        requests = draw_plan(formula_menu, blind)
        direct_seal = data / DIRECT / "nomination.json"
        direct_meta = read_json(direct_seal)
        if direct_meta["config"]["format"] != DIRECT_FORMAT or direct_meta["inputs"]["panel"] != c3:
            raise ValueError("the MassSpecGym mass window belongs to another panel")
        direct_path = _frozen(direct_seal.with_name("direct.parquet"), direct_meta)
        mass_path = _frozen(direct_seal.with_name("queries.parquet"), direct_meta)
        if not pl.read_parquet(mass_path).select("qid", "pool", "query_mass").sort("qid").equals(
            blind.select("qid", "pool", "query_mass")
        ):
            raise ValueError("the catalogue windows use different measured query masses")
        direct = pl.read_parquet(direct_path)
        if (not direct["source"].is_in(("msg", "variant")).all()
                or direct.join(blind.select("qid"), on="qid", how="anti").height
                or not direct["abs_ppm"].is_between(0., 10.000000001).all()
                or direct.select("qid", "source", "mkey").is_duplicated().any()):
            raise ValueError("invalid archived 10 ppm drawing roster")
        catalogue, index = _guarded_catalogue(data, veto)
        issued = nominate(formula_menu, catalogue, direct)
        unique = issued.select("smiles").unique()
        issued = issued.join(unique.with_columns(ik14=pl.Series([draw_id(s) for s in unique["smiles"]])),
                             on="smiles", validate="m:1", maintain_order="left")
        census = issued.group_by("arm", "source").len().sort("arm", "source").to_dicts()

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        for filename, table in (("queries", blind), ("formulas", formula_menu), ("decode", requests), ("slates", issued)):
            table.write_parquet(dest / f"{filename}.parquet")
        meta = receipt.receipt({"c3": official, "queries": panel, "guarded": slate, "direct": direct_seal,
                                "direct_rows": direct_path, "code": Path(__file__)},
                               {"format": FORMAT, "formula_fit": formula_binding, "catalogue": index, "census": census,
                                "budget": BUDGET, "scope": scope.report()})
        meta["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}
        receipt.write(dest / "portfolio.json", meta)
    print(census, flush=True)


def open_stage(root: Path, names: tuple[str, ...]) -> tuple[dict, dict[str, pl.DataFrame]]:
    meta = read_json(root / "portfolio.json")
    if meta["config"]["format"] != FORMAT or meta["config"]["budget"] != BUDGET:
        raise ValueError("expected the frozen neural formula portfolio")
    return meta, {name: pl.read_parquet(_frozen(root / f"{name}.parquet", meta)) for name in names}


def read(data: Path, root: Path, out: Path) -> None:
    meta, rows = open_stage(root, ("queries", "formulas", "slates"))
    require_digest(data / C3 / "manifest.json", meta["inputs"]["c3"])
    with usage.Scope() as scope:
        queries, menus, slates = (rows[name] for name in ("queries", "formulas", "slates"))
        truth, path = _late(data, queries)
        groups = ["qid", "pool"]
        formulas = (menus.join(truth, left_on=["qid", "formula"], right_on=["qid", "truth_formula"], how="semi")
                    .group_by("qid").agg(**{f"formula_{arm}": (pl.col("menu") == arm).any()
                                           for arm in ("precursor", "fitted")}))
        hits = (slates.join(truth, left_on=["qid", "mkey", "formula"],
                            right_on=["qid", "truth_key", "truth_formula"], how="semi")
                .group_by("qid").agg(**{arm: pl.col("rank").filter(pl.col("arm") == arm).min() for arm in ARMS},
                                     msg=(pl.col("source") == "msg").any()))
        per = (queries.select(groups).join(formulas, on="qid", how="left", validate="1:1")
               .join(hits, on="qid", how="left", validate="1:1").sort("qid"))
        summary = per.group_by("pool").agg(
            pl.len(), pl.col("formula_precursor", "formula_fitted", "msg").fill_null(False).sum(),
            *[pl.col(arm).is_not_null().sum().alias(arm) for arm in ARMS],
            msg_gains=(pl.col("fitted").is_null() & pl.col("fitted_msg").is_not_null()).sum(),
            msg_losses=(pl.col("fitted").is_not_null() & pl.col("fitted_msg").is_null()).sum()).sort("pool")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        payload = dest / "per-query.parquet"
        per.write_parquet(payload)
        result = receipt.receipt({"portfolio": root / "portfolio.json", "truth": path},
                                 {"format": FORMAT, "summary": summary.to_dicts(), "scope": scope.report()})
        result["outputs"] = {payload.name: receipt.file_digest(payload)}
        receipt.write(dest / "read.json", result)
    print(summary, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "read"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--portfolio", type=Path)
    parser.add_argument("--prediction", nargs=2, metavar=("PREDICTION_DIR", "INPUT_ROSTER"), type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.mode == "stage":
        stage(opts.data.resolve(), opts.out, opts.prediction)
    elif opts.portfolio is not None:
        read(opts.data.resolve(), opts.portfolio, opts.out)
    else:
        parser.error("read requires --portfolio")


if __name__ == "__main__":
    main()
