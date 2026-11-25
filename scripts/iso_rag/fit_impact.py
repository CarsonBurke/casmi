"""Sign measured W1 and independent-selection impact of fit-side copy witnesses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.chem import TEST_ADDUCTS
from casmi.queries import read_queries

RAG = Path("tmp/iso_rag_20261124")
W1_NATIVE = Path("tmp/iso_unified_20261124/eval/w1")
W1_SOURCE = Path("splits/queries.parquet")
FIT_MEMBERS = Path("tmp/omni_np_20261124/fit-v3/members.parquet")
LIBRARY_META = Path("library/spectra_store/meta.parquet")
CORPUS_META = Path("corpus/spectra_store/meta.parquet")
FORMAT = "iso-rag-fit-impact-v1"
W1_BAGS = 2750
WITNESS_FIELDS = ("panel", "held_row", "fit_row", "cosine", "evidence")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _check(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"signed copy-audit dependency changed: {path}")
    return path


def _output(folder: Path, manifest: dict, file: str) -> Path:
    return _check(folder / file, manifest["outputs"][file])


def _scans(frame: pl.DataFrame) -> pl.DataFrame:
    rows = (frame.select("qid", "spectra").explode("spectra", empty_as_null=False)
            .rename({"spectra": "spec_row"}).cast({"spec_row": pl.Int64}))
    if rows["spec_row"].null_count() or rows.select("qid", "spec_row").is_duplicated().any():
        raise ValueError("one native bag has missing or repeated spectra")
    return rows


def resolve_w1(
    native: pl.DataFrame, source: pl.DataFrame, metadata: pl.DataFrame, witnesses: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Map each witness to its full acquisition source and exact scored subset."""
    source = source.select("qid", "key", "mol_id", "pool", "cls", "spectra").sort("qid")
    bound = native.select("qid", "pool", "cls", "spectra", key="truth_key").sort("qid")
    if (native["qid"].is_duplicated().any()
            or not bound.equals(source.select(bound.columns).cast(bound.schema))):
        raise ValueError("native W1 bags differ from the signed source in identity or acquisitions")

    raw = _scans(source)
    active = raw.join(metadata.select("spec_row", "mol_id", "lib"), on="spec_row", how="left", validate="m:1")
    if active["lib"].null_count() or active["mol_id"].null_count():
        raise ValueError("a native W1 scan has no signed physical identity")
    source_scan = active.group_by("qid").agg(
        pl.col("lib").n_unique().alias("collections"), pl.col("lib").first(),
        pl.col("mol_id").n_unique().alias("owners"), pl.col("mol_id").first().alias("scan_owner"),
    )
    declared = source.select("qid", "mol_id", "pool").join(source_scan, on="qid", how="left", validate="1:1")
    good = ((pl.col("collections") == 1) & (pl.col("owners") == 1)
            & (pl.col("mol_id") == pl.col("scan_owner")))
    if not declared.select(good.fill_null(False).all()).item():
        raise ValueError("a W1 source mixes acquisition collections or addresses the wrong owner")

    identities = declared.select("qid", "mol_id", "pool", "lib")
    held = metadata.rename({"spec_row": "held_row"})
    w = witnesses.with_row_index("edge").join(held, on="held_row", how="left", validate="m:1")
    w = (w.join(identities, on=("mol_id", "lib"), how="inner", validate="m:m")
         .filter(pl.col("adduct").is_in(TEST_ADDUCTS) & ((pl.col("pool") != "pub") | pl.col("high_res"))))
    if w["edge"].n_unique() != witnesses.height:
        raise ValueError("a W1 witness is outside every signed complete query-source acquisition roster")
    w = (w.join(source.select("qid", "spectra"), on="qid", validate="m:1")
         .with_columns(scored_acquisition=pl.col("spectra").list.contains(pl.col("held_row"))))
    w = w.with_columns(
        held_role=pl.when(pl.col("scored_acquisition")).then(pl.lit("w1_scored"))
        .otherwise(pl.lit("w1_query_source")),
    ).select(*WITNESS_FIELDS, "qid", "held_role", "scored_acquisition",
             held_owner="mol_id", held_release_id="spec_id", held_collection="lib")
    counts = w.group_by("qid").agg(
        source_copy_witnesses=pl.len(),
        scored_copy_witnesses=pl.col("scored_acquisition").sum(),
        source_copy_scans=pl.col("held_row").n_unique(),
        scored_copy_scans=pl.col("held_row").filter(pl.col("scored_acquisition")).n_unique(),
    )
    flags = (native.select("bag_id", "qid", "pool", "cls", "truth_key")
             .join(source.select("qid", "mol_id"), on="qid", validate="1:1")
             .join(counts, on="qid", how="left", validate="1:1")
             .with_columns(pl.col("source_copy_witnesses", "scored_copy_witnesses",
                                  "source_copy_scans", "scored_copy_scans").fill_null(0))
             .with_columns(
                 source_acquisition_copy=pl.col("source_copy_witnesses") > 0,
                 scored_acquisition_copy=pl.col("scored_copy_witnesses") > 0,
                 exclude_from_strict_w1=pl.col("source_copy_witnesses") > 0,
             ).sort("qid"))
    return flags, w


def resolve_selection(
    decisions: pl.DataFrame, roster: pl.DataFrame, metadata: pl.DataFrame, witnesses: pl.DataFrame,
) -> pl.DataFrame:
    """Require each raw selection-reserve witness to be outside both issued lanes."""
    issued = (roster.select("qid", "lane", "spectra").explode("spectra", empty_as_null=False)
              .rename({"spectra": "held_row"}).cast({"held_row": pl.Int64}))
    lookup = decisions.select("spec_row", "mol_id", "spec_id", "lib", "fit_copy", "kept_for_lane").rename(
        {"spec_row": "held_row", "mol_id": "held_owner", "spec_id": "held_release_id", "lib": "held_collection"},
    )
    rows = (witnesses.join(lookup, on="held_row", how="left", validate="m:1")
            .join(issued, on="held_row", how="left", validate="m:1"))
    safe = pl.col("fit_copy") & ~pl.col("kept_for_lane") & pl.col("lane").is_null()
    if not rows.select(safe.fill_null(False).all()).item():
        raise ValueError("an implicated selection reserve acquisition escaped scored-lane quarantine")
    expected = metadata.select(held_row="spec_row", held_owner="mol_id", held_release_id="spec_id", held_collection="lib")
    cols = expected.columns
    if rows.select(cols).cast(expected.schema).join(expected, on=cols, how="anti").height:
        raise ValueError("selection reserve decisions address another native acquisition namespace")
    return (rows.with_columns(
                qid=pl.lit(None, pl.UInt32), held_role=pl.lit("selection_reserve_quarantined"),
                scored_acquisition=pl.lit(False),
            ).select(*WITNESS_FIELDS, "qid", "held_role", "scored_acquisition",
                     pl.col("held_owner").cast(pl.UInt32), "held_release_id", "held_collection"))


def physical_metadata(path: Path, rows: pl.Series) -> pl.DataFrame:
    return (pl.scan_parquet(path).with_row_index("spec_row")
            .select("spec_row", "mol_id", "spec_id", "lib", "adduct", "high_res")
            .with_columns(pl.col("spec_row").cast(pl.Int64))
            .filter(pl.col("spec_row").is_in(rows.implode())).collect())


def run(data: Path, fit: Path, selection: Path, native: Path, out: Path) -> dict:
    paths = {"fit": fit / "input.json", "selection": selection / "manifest.json", "native_w1": native / "eval.json",
             "implementation": Path(__file__)}
    stamps = {name: receipt.file_digest(path) for name, path in paths.items()}
    f, s, n = [_read(paths[name]) for name in ("fit", "selection", "native_w1")]
    if (f["format"] != "iso-rag-input-v1" or f["lane"] != "fit" or s["format"] != "iso-rag-selection-v1"
            or n["panel"] != "w1"):
        raise ValueError("fit, selection and native W1 require the authoritative receipt formats")
    witness_path = _output(fit, f, "held-copy-witnesses.parquet")
    blocked_path = _check(fit / f["blocked_fit_bags"]["path"], f["blocked_fit_bags"]["digest"])
    decisions_path = _output(selection, s, "scan-decisions.parquet")
    roster_path = _output(selection, s, "roster.parquet")
    bags_path = _output(native, n, "bags.parquet")
    src = _check(data / W1_SOURCE, f["inputs"]["w1_queries"])
    _check(src, n["inputs"]["source_queries"])
    lib = _check(data / LIBRARY_META, f["stores"]["reference_store"]["files"]["meta.parquet"])
    corpus = _check(data / CORPUS_META, f["stores"]["query_store"]["files"]["meta.parquet"])
    _check(corpus, n["inputs"]["spectrum_metadata"])
    members = _check(data / FIT_MEMBERS, f["inputs"]["fit_members"])
    stamps |= {
        "held_copy_witnesses": f["outputs"][witness_path.name],
        "blocked_fit_bags": f["blocked_fit_bags"]["digest"],
        "selection_decisions": s["outputs"][decisions_path.name],
        "selection_roster": s["outputs"][roster_path.name],
        "w1_bags": n["outputs"][bags_path.name],
        "w1_source": f["inputs"]["w1_queries"],
        "library_meta": f["stores"]["reference_store"]["files"]["meta.parquet"],
        "corpus_meta": f["stores"]["query_store"]["files"]["meta.parquet"],
        "backbone_members": f["inputs"]["fit_members"],
    }

    if out.exists():
        report = _read(out / "manifest.json")
        if report["format"] != FORMAT or report["inputs"] != stamps:
            raise ValueError("the existing fit-impact output has other signed dependencies")
        for name in report["outputs"]:
            _output(out, report, name)
        return report

    witnesses = pl.read_parquet(witness_path, columns=list(WITNESS_FIELDS))
    if set(witnesses["panel"]) - {"w1", "selection"}:
        raise ValueError("a newly implicated benchmark requires an explicit native acquisition impact audit")
    native_bags = pl.read_parquet(bags_path, columns=["bag_id", "qid", "truth_key", "pool", "cls", "spectra"])
    if native_bags.height != W1_BAGS or native_bags["bag_id"].n_unique() != W1_BAGS:
        raise ValueError("native W1 report requires its complete frozen 2,750-bag denominator")
    source = read_queries(src)
    all_rows = pl.concat([
        witnesses["held_row"], witnesses["fit_row"],
        native_bags["spectra"].explode(empty_as_null=False).cast(pl.Int64),
    ]).drop_nulls().unique()
    metadata = physical_metadata(lib, all_rows)
    corpus_meta = physical_metadata(corpus, all_rows)
    if (metadata.height != len(all_rows) or not metadata.sort("spec_row").equals(corpus_meta.sort("spec_row"))):
        raise ValueError("witness or native W1 rows do not bind the held corpus prefix")
    w1_flags, w1 = resolve_w1(native_bags, source, metadata, witnesses.filter(panel="w1"))
    selected = resolve_selection(pl.read_parquet(decisions_path), pl.read_parquet(roster_path),
                                 metadata, witnesses.filter(panel="selection"))
    details = pl.concat([w1, selected], how="vertical_relaxed")
    backbone = (pl.scan_parquet(members).select("mol_id", "spectra").explode("spectra", empty_as_null=False)
                .rename({"spectra": "fit_row"}).cast({"mol_id": pl.UInt32, "fit_row": pl.Int64})
                .filter(pl.col("fit_row").is_in(details["fit_row"].unique().implode()))
                .unique().collect().rename({"mol_id": "fit_owner"}).with_columns(sealed_backbone_member=pl.lit(True)))
    details = (details.join(metadata.select(fit_row="spec_row", fit_owner="mol_id", fit_release_id="spec_id",
                                            fit_collection="lib"), on="fit_row", validate="m:1")
               .join(backbone, on=("fit_row", "fit_owner"), how="left", validate="m:1")
               .with_columns(pl.col("sealed_backbone_member").fill_null(False))
               .sort("panel", "qid", "held_row", "fit_row"))
    if not details["sealed_backbone_member"].all():
        raise ValueError("a fit-copy witness points outside the sealed backbone fit population")
    if pl.read_parquet(blocked_path, columns=["bag_id"]).height != f["retrieval"]["blocked_fit_bags"]:
        raise ValueError("blocked Stage 3 fit-bag witness count changed")
    counts = {
        "w1_denominator": w1_flags.height,
        "w1_source_copy_qids": w1_flags.filter("source_acquisition_copy")["qid"].to_list(),
        "w1_scored_copy_qids": w1_flags.filter("scored_acquisition_copy")["qid"].to_list(),
        "w1_scope_witnesses": w1.height,
        "w1_scored_acquisition_witnesses": int(w1["scored_acquisition"].sum()),
        "selection_reserve_witnesses": selected.height,
        "selection_reserve_held_scans": selected["held_row"].n_unique(),
        "selection_reserve_held_owners": selected["held_owner"].n_unique(),
        "selection_issued_witnesses": 0,
        "blocked_stage3_fit_bags": f["retrieval"]["blocked_fit_bags"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fit-impact-", dir=out.parent) as tmp:
        stage = Path(tmp) / "proof"
        stage.mkdir()
        w1_flags.write_parquet(stage / "w1-query-flags.parquet")
        details.write_parquet(stage / "copy-witnesses.parquet")
        report = {
            "format": FORMAT, "inputs": stamps,
            "outputs": {item.name: receipt.file_digest(item) for item in stage.iterdir()},
            "counts": counts, "reported_backbone_copy_closure": f["new_held_copy_exposures"],
            "w1_scope": "full source acquisition lists for quarantine, frozen native spectra for scored-exposure flags",
            "selection_scope": "raw reserved acquisitions compared with the final issued selection and calibration lanes",
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--native-w1", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = args.data.resolve()
    with usage.Scope() as scope:
        report = run(data, args.fit or data / RAG / "fit-input", args.selection or data / RAG / "selection",
                     args.native_w1 or data / W1_NATIVE, args.out)
    print(json.dumps(report["counts"] | {"usage": scope.report()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
