"""Freeze served W1 and precursor-only clean-z founder slates for macro search."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import parse_adduct
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.eval.candidates import query_masses
from casmi.generate.delta import source_formulas
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_inputs import _verified_output
from scripts.editsearch.c3_mixed_pack import CATALOGUE, ISOMERS, copy_guard
from scripts.editsearch.c3_neighbor import SIZES
from scripts.editsearch.c3_neighbor_inputs import C3, CAP, KEY, SEEDS, _rerank
from scripts.editsearch.c3_neighbor_w1 import GUARD, _cohort, w1_live_inputs

SPECTRAL_CAP = 4
PPM = 10.0
CORPUS_META = Path("corpus/spectra_store/meta.parquet")
FORMULA_POLICY = "nearest allowed NP catalogue formula to median acquisition neutral mass, 10 ppm"


def _neutral_masses(queries: pl.DataFrame, metadata: Path) -> pl.DataFrame:
    """Use only the signed acquisition ordinals and the production adduct mass conversion."""
    scans = queries.select("qid", "spectra").explode("spectra", empty_as_null=False)
    local = (pl.scan_parquet(metadata).with_row_index("row").select(
        pl.col("row").cast(pl.Int64), "adduct", "precursor_mz"
    ).join(scans.select(pl.col("spectra").alias("row")).unique().lazy(), on="row", how="semi").collect())
    if len(local) != scans["spectra"].n_unique():
        raise ValueError("clean-z spectra point outside the verified precursor store")
    names = local["adduct"].drop_nulls().unique()
    interpretable = [name for name in names if parse_adduct(name) is not None]
    valid = local.filter(pl.col("adduct").is_in(interpretable) & pl.col("precursor_mz").is_finite()
                         & (pl.col("precursor_mz") > 0)).with_row_index("local")
    remapped = (scans.join(valid.select("row", "local"), left_on="spectra", right_on="row",
                           validate="m:1").group_by("qid").agg(spectra=pl.col("local")))
    return query_masses(remapped, valid.select("adduct", "precursor_mz")).filter(
        pl.col("query_mass").is_finite() & (pl.col("query_mass") > 0))


def _mass_windows(masses: pl.DataFrame, catalogue: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Choose one blind formula and up to eight founders from each indexed mass window."""
    neutral = catalogue["neutral_mass"].to_numpy()
    formulas = catalogue["formula"].to_numpy()
    physical = catalogue["isomer_row"].to_numpy()
    qids, issued, selections = [], [], []
    for qid, observed in masses.iter_rows():
        lo, hi = np.searchsorted(neutral, [observed * (1 - PPM * 1e-6), observed * (1 + PPM * 1e-6)])
        idx = np.arange(lo, hi)
        if not len(idx):
            continue
        best = idx[np.lexsort((physical[idx], np.abs(neutral[idx] - observed)))[0]]
        formula = formulas[best]
        choice = idx[formulas[idx] == formula]
        choice = choice[np.argsort(physical[choice], kind="stable")[:CAP]]
        issued.append((qid, formula))
        qids.extend([qid] * len(choice))
        selections.extend(choice.tolist())
    selected = catalogue[selections].select("mkey", "smiles", "formula").with_columns(
        qid=pl.Series(qids, dtype=pl.Int64), panel=pl.lit("clean_z"), source=pl.lit("db_mass_window")
    ).with_columns(rank=pl.col("mkey").cum_count().over("qid").cast(pl.Int64))
    selected = selected.with_columns(score=1. / pl.col("rank")).select(*SEEDS)
    formulae = pl.DataFrame(issued, schema={"qid": pl.Int64, "formula": pl.String}, orient="row")
    return formulae, selected


def _guarded_catalogue(data: Path, blocked: pl.Series) -> tuple[pl.DataFrame, dict]:
    """Open the sorted, exact-key-vetoed physical NP catalogue used by the blind formula selector."""
    source = data / CATALOGUE
    signed = read_json(source)
    store = data / ISOMERS / "meta.json"
    joint = data / GUARD / "manifest.json"
    if (signed["format"] != 2 or signed["catalogue"] != read_json(store)["build"]
            or signed["inputs"]["guard"] != receipt.file_digest(joint)):
        raise ValueError("the blind mass catalogue is not bound to the current guarded NP index")
    path = require_digest(source.with_name("np-catalogue.parquet"), signed["outputs"]["np-catalogue.parquet"])
    mass_path = require_digest(source.with_name("neutral-mass.npy"), signed["outputs"]["neutral-mass.npy"])
    cat = pl.read_parquet(path, columns=["isomer_row", "flags", "metric_key", "formula", "smiles", "neutral_mass"])
    if (not np.array_equal(cat["neutral_mass"].to_numpy(), np.load(mass_path, mmap_mode="r", allow_pickle=False))
            or not cat["neutral_mass"].is_sorted() or cat["metric_key"].is_duplicated().any()
            or not ((cat["flags"] & (COCONUT | LOTUS)) != 0).all()):
        raise ValueError("the guarded NP drawing table differs from its sorted neutral mass index")
    cat = (cat.rename({"metric_key": "mkey"}).filter(~pl.col("mkey").is_in(blocked.implode())
           & pl.col("mkey").str.contains(r"^[A-Z]{14}$") & pl.col("smiles").str.len_chars().gt(0)))
    return cat, {"catalogue": receipt.file_digest(source), "catalogue_rows": signed["outputs"][path.name],
                 "mass_index": signed["outputs"][mass_path.name], "isomer_build": signed["catalogue"]}


def _clean_db(data: Path, queries: pl.DataFrame, panels: dict,
              blocked: pl.Series) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    meta = (data / CORPUS_META).resolve()
    require_digest(meta, panels["inputs"][str(meta)])
    cat, proof = _guarded_catalogue(data, blocked)
    masses = _neutral_masses(queries, meta)
    formulae, donors = _mass_windows(masses, cat)
    issued = (queries.join(masses, on="qid", how="left", validate="1:1")
              .join(formulae, on="qid", how="left", validate="1:1").with_columns(
                  formula_status=pl.when(pl.col("query_mass").is_null()).then(pl.lit("no_neutral_mass"))
                  .when(pl.col("formula").is_null()).then(pl.lit("no_clean_db_formula"))
                  .otherwise(pl.lit("mass_window"))))
    return issued, donors, proof | {"policy": FORMULA_POLICY, "ppm": PPM, "precursors": panels["inputs"][str(meta)]}


def _spectral_lanes(allowed: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    source = (allowed.select(*SEEDS).with_columns(source=pl.lit("spectral")))
    general = _rerank(source, SPECTRAL_CAP)
    remainder = source.join(general.select(*KEY, "mkey"), on=[*KEY, "mkey"], how="anti")
    choices = {qid: source_formulas(formula) - {formula} for qid, formula in
               queries.drop_nulls("formula").select("qid", "formula").iter_rows()}
    eligible = pl.Series([formula in choices.get(qid, ()) for qid, formula in
                          remainder.select("qid", "formula").iter_rows()], dtype=pl.Boolean)
    delta = _rerank(remainder.filter(eligible).with_columns(source=pl.lit("spectral_delta")), SPECTRAL_CAP)
    return pl.concat([general, delta])


def _clean_spectral(data: Path, root: Path, manifest: dict, queries: pl.DataFrame, blocked: pl.Series,
                    verified_inputs: tuple[Path, ...]) -> tuple[pl.DataFrame, dict]:
    source = root / "analogs.json"
    signed = read_json(require_digest(source, manifest["inputs"][str(source.resolve())]))
    for path in verified_inputs:
        require_digest(path, signed["inputs"][str(path.resolve())])
    library_ref = data / "library/structures.parquet"
    require_digest(library_ref, signed["inputs"][str(library_ref.resolve())])
    path = _verified_output(root, signed, "analogs.parquet")
    rows = (pl.scan_parquet(path).filter(panel="clean_z", source="analog_any").filter("seed_ok")
            .select(*SEEDS, "lib_row", "query_row").collect())
    linked = rows.join(queries.select(*KEY, "spectra"), on=KEY, how="left", validate="m:1")
    roots, held, proof = copy_guard(data, root / "panels.json")
    refs = linked["lib_row"].to_numpy()
    if (any(linked.null_count().row(0)) or (refs < 0).any() or (refs >= len(roots)).any()
            or not linked.select(pl.col("spectra").list.contains(pl.col("query_row")).all()).item()):
        raise ValueError("the unrestricted spectral archive does not bind the exact clean-z physical bags")
    safe = (~pl.col("mkey").is_in(blocked.implode())
            & pl.Series(~np.isin(roots[refs], held, kind="table")))
    allowed = linked.filter(safe)
    result = _spectral_lanes(allowed, queries)
    counts = dict(result.group_by("source").len().sort("source").iter_rows())
    return result, {"receipt": receipt.file_digest(source), "rows": receipt.file_digest(path), "v3_copy": proof,
                    "unrestricted_rows": len(rows), "guarded_rows": len(allowed), "lane_rows": counts,
                    "delta": "compatible unused donors from unrestricted ranks using the blind formula"}


def stage(data: Path, out: Path) -> None:
    root = data / C3
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    panel_path = root / "panels.json"
    panels = read_json(require_digest(panel_path, manifest["inputs"][str(panel_path.resolve())]))
    query_path = _verified_output(root, panels, "queries.parquet")
    guard = _verified_output(root, panels, "guard_keys.parquet")
    rows = _verified_output(root, panels, "guard_rows.npy")
    if manifest["outputs"][query_path.name] != panels["outputs"][query_path.name]:
        raise ValueError("the C3 parent archive uses a different query roster")
    with usage.Scope() as measured:
        cohort, _, label_binding = _cohort(data)
        w1_q, w1_db, w1_binding = w1_live_inputs(data, cohort["qid"], served_only=True)
        roster = w1_q.select(*KEY, "subset")
        if not roster.sort(*KEY).equals(cohort.select(*KEY, "subset").cast(roster.schema).sort(*KEY)):
            raise ValueError("the served founder projection differs from the masked W1 cohort")
        w1_q = w1_q.with_columns(pool=pl.lit("w1_c3"), formula_status=pl.when(pl.col("formula").is_null())
                                  .then(pl.lit("no_w1_formula")).otherwise(pl.lit("plain_w1")))
        outer = require_digest(data / GUARD / "outer-keys.parquet", w1_binding["guard"]["outer_keys"])
        blocked = pl.concat([pl.read_parquet(guard)["mkey"],
                             pl.read_parquet(outer, columns=["metric_key"])["metric_key"]]).unique()
        clean_q = (pl.scan_parquet(query_path).filter(panel="clean_z")
                   .select(*KEY, "pool", "spectra", "stratum").collect())
        clean_q, clean_db, db_proof = _clean_db(data, clean_q, panels, blocked)
        clean_spec, spec_proof = _clean_spectral(data, root, manifest, clean_q, blocked, (query_path, guard, rows))
        queries = pl.concat([clean_q, w1_q], how="diagonal_relaxed").sort(*KEY)
        seeds = pl.concat([clean_db, clean_spec, w1_db.select(*SEEDS)]).sort(*KEY, "source", "rank")
        if (dict(queries.group_by("pool").len().iter_rows()) != SIZES
                or queries.select(*KEY).is_duplicated().any()
                or seeds.join(queries.select(*KEY), on=KEY, how="anti").height
                or seeds.select(*KEY, "source", "rank").is_duplicated().any()
                or seeds.select(*KEY, "source", "mkey").is_duplicated().any()
                or seeds["mkey"].is_in(blocked.implode()).any()
                or not seeds["rank"].is_between(1, CAP).all()):
            raise ValueError("founder slates differ from the signed C3 denominator or exact-key guard")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        queries.write_parquet(dest / "queries.parquet")
        seeds.write_parquet(dest / "seeds.parquet")
        config = {
            "format": "c3-neighbor-slates-v1", "cap": CAP,
            "w1": w1_binding | label_binding | {"denominator": dict(cohort.group_by("subset").len().iter_rows())},
            "clean_z": {"db": db_proof, "spectral": spec_proof},
            "formula_coverage": queries.group_by("pool", "formula_status").len().sort("pool", "formula_status").to_dicts(),
            "scope": measured.report(),
        }
        seal = receipt.receipt({"c3": manifest_path, "guard": guard, "w1_adapter": Path(__file__).with_name(
            "c3_neighbor_w1.py"), "clean_adapter": Path(__file__)}, config)
        seal["outputs"] = {path.name: receipt.file_digest(path) for path in dest.glob("*.parquet")}
        receipt.write(dest / "slates.json", seal)
    print(config["formula_coverage"], flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    stage(args.data.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
