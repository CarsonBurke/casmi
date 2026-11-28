"""Bind held formula-picking roles to physical query stores and separate the late labels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from scripts.frag_physics.roster import Inputs

SCORE_FORMAT = "casmi.specworld.formula-picker-score-panels.v1"
TRUTH_FORMAT = "casmi.specworld.formula-picker-truth-panels.v1"
OUT = Path("tmp/ranker_union_20261128/formula-picker-panels")
WIDE = Path("tmp/iso_rag_20261125/wide-donors")
EVAL = Path("tmp/iso_unified_20261124/eval")
CORPUS = Path("corpus/spectra_store")
W1_LEDGER = Path("tmp/lead_ideas_20261126/error_budget_w1.parquet")
W1_SHA256 = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"
FEATURES = Path("tmp/forward_v3_20261126/held-peak-features")
REBIND = Path("tmp/codex_fwd_cascade_20261127/device-rebind.json")
REBIND_SHA256 = "adbe6477e0488e9d716f78fa581f8efac37eedae52e5d74cb2a2bb01baf503cf"
DIAGNOSIS = Path("tmp/c3_formula_20261125/diagnosis/stage")
DIAGNOSIS_SHA256 = "ff152e4a89d773309c450439cf232c38417f9d0dc9307ea2202412e071b62c82"
C3 = Path("tmp/c3_search_20261124/inputs")
SCAFFOLDS = Path("tmp/e2s_20261109/scaffolds_487733202f37cf89.parquet")
CORPUS_PEAK_SHA256 = "1dbb4bceae39ffa2f8961361c1e2010c44e40d1f4840960f963d6ceb01a26fab"
ARCHIVES = {
    "w1": (
        1713, "aaa8df766f816dc2c38e79127fa2e84b3cb396b0ce3fc7eaf8f91208af3de25a",
        Path("corpus/spectra_store"), None,
    ),
    "h1-k128": (
        154, "cdf74198f625b14a5ad62b23a92249a343a44077d9b75bdd21c14a5dff95d646",
        Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store"),
        "272961fe9bb7f85f92e8a99678e2d33a8a75a16cbe70c0c749abdab8943a700e",
    ),
    "np500-k128": (
        500, "94f1c7100e792ad042789bb00cd7fd7f116782a2a963c5971b90034a535152d2",
        Path("bench/np-series/input-v1/input/spectra_store"),
        "fecbd8b7c8469392f18f42522fd896a1b2cd45bd558d40abd70f216c2a976f37",
    ),
}
PANELS = (*ARCHIVES, "z_np")
LABELS = ("truth_formula", "truth_key", "family", "pool", "cls")
OBSERVATIONS = ("spec_id", "precursor_mz", "adduct", "mode", "domain", "high_res", "lib", "n_peaks")


def bound_json(inputs: Inputs, path: Path, expected: dict | str) -> dict:
    return json.loads(inputs.bind(path, expected).read_text())


def verify_bags(labels: pl.DataFrame, bags: pl.DataFrame, expected: int) -> None:
    """Check exact physical scan lists using independent signed bag roles."""
    paired = labels.select("bag_id", "spectra").join(
        bags.rename({"spectra": "physical"}), on="bag_id", how="left", validate="1:1",
    )
    if (len(paired) != expected or labels["qid"].n_unique() != expected
            or paired.filter(pl.col("physical").is_null() | pl.col("physical").ne(pl.col("spectra"))).height):
        raise ValueError("the held query roster does not match its physical acquisition bags")


def archived_roles(data: Path, panel: str, inputs: Inputs) -> tuple[pl.DataFrame, Path, dict]:
    count, wide_sha, raw_rel, eval_sha = ARCHIVES[panel]
    wide_path = data / WIDE / f"{panel}-input"
    wide = bound_json(inputs, wide_path / "input.json", wide_sha)
    physical = wide["tables"]["bags"]
    bags = pl.read_parquet(inputs.bind(wide_path / physical["path"], physical["digest"]),
                           columns=["bag_id", "spectra"])
    if panel == "w1":
        ledger = inputs.bind(data / W1_LEDGER, W1_SHA256)
        columns = ["qid", "bag_id", "spectra", *LABELS, "guarded", "any_candidate_identity_donor"]
        roles = pl.read_parquet(ledger, columns=columns).filter(
            pl.col("guarded") & ~pl.col("any_candidate_identity_donor"),
        )
    else:
        base = data / EVAL / panel
        signed = bound_json(inputs, base / "eval.json", eval_sha)
        columns = ["qid", "bag_id", "spectra", "variant", "truth_key", "truth_formula", "family"]
        if panel == "np500-k128":
            columns.append("pool")
        roles = (
            pl.read_parquet(inputs.bind(base / "bags.parquet", signed["outputs"]["bags.parquet"]), columns=columns)
            .filter(variant="primary").with_columns(cls=pl.lit(None, pl.String))
        )
        if panel == "h1-k128":
            roles = roles.with_columns(pool=pl.lit("h1"))
    verify_bags(roles, bags, count)
    source = wide["stores"]["query_store"]
    if Path(source["path"]).resolve() != (data / raw_rel).resolve():
        raise ValueError(f"{panel}: archived bag ordinals name another raw store")
    return roles, data / raw_rel, source["files"]


def clean_z_roles(data: Path, inputs: Inputs) -> tuple[pl.DataFrame, Path, dict]:
    diagnosis_dir = data / DIAGNOSIS
    diagnosis = bound_json(inputs, diagnosis_dir / "stage.json", DIAGNOSIS_SHA256)
    root = data / C3
    c3 = bound_json(inputs, root / "manifest.json", diagnosis["inputs"]["c3"])
    panels_path = root / "panels.json"
    panels = bound_json(inputs, panels_path, c3["inputs"][str(panels_path.resolve())])
    truth_stamp = {key: value for key, value in panels["outputs"]["truths.parquet"].items() if key != "path"}
    labels = (
        pl.read_parquet(inputs.bind(root / "truths.parquet", truth_stamp),
                        columns=["qid", "panel", "pool", "formula", "mkey"])
        .filter(panel="clean_z", pool="z_np").drop("panel").rename({"formula": "truth_formula", "mkey": "truth_key"})
    )
    queries = (
        pl.read_parquet(inputs.bind(diagnosis_dir / "queries.parquet", diagnosis["outputs"]["queries.parquet"]),
                        columns=["qid", "pool", "spectra"]).filter(pool="z_np")
    )
    signed_scans = pl.read_parquet(inputs.bind(diagnosis_dir / "scans.parquet", diagnosis["outputs"]["scans.parquet"]),
                                   columns=["qid", "spectrum_row"])
    published = signed_scans.join(queries.select("qid"), on="qid", how="semi").sort("qid", "spectrum_row")
    expected = (queries.select("qid", spectrum_row="spectra").explode("spectrum_row", empty_as_null=False)
                .sort("qid", "spectrum_row"))
    if not published.equals(expected) or len(queries) != 204 or len(labels) != 204:
        raise ValueError("clean z_np acquisitions or evaluation denominator changed")
    scaffold_path = data / SCAFFOLDS
    scaffold = pl.read_parquet(inputs.bind(scaffold_path, panels["inputs"][str(scaffold_path.resolve())]),
                               columns=["mol_id", "key", "scaffold"])
    scaffold = scaffold.select(pl.col("mol_id").cast(pl.Int64).alias("qid"), family=pl.when(
        pl.col("scaffold").is_not_null() & (pl.col("scaffold") != ""),
    ).then("scaffold").otherwise("key"))
    roles = (
        queries.join(labels, on=["qid", "pool"], validate="1:1")
        .join(scaffold, on="qid", validate="1:1", how="left")
        .with_columns(bag_id=pl.col("qid"), cls=pl.lit("C3"))
    )
    wide_path = data / WIDE / "w1-input/input.json"
    wide = bound_json(inputs, wide_path, ARCHIVES["w1"][1])
    stamps = wide["stores"]["query_store"]["files"]
    if stamps["meta.parquet"] != diagnosis["config"]["catalogue"]["precursors"]:
        raise ValueError("clean z_np and W1 use different recorded precursor namespaces")
    return roles, data / CORPUS, stamps


def physical_roster(roles: pl.DataFrame, metadata: pl.LazyFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Project original scan metadata while preserving one unique physical bag per query."""
    queries = roles.select(
        pl.col("qid", "bag_id").cast(pl.Int64), pl.col("spectra").cast(pl.List(pl.Int64)),
    ).sort("qid")
    slots = queries.select("qid", "bag_id", spectrum_row="spectra").explode("spectrum_row", empty_as_null=False)
    if (queries.is_empty() or any(queries.null_count().row(0)) or queries["qid"].n_unique() != len(queries)
            or queries["bag_id"].n_unique() != len(queries) or slots["spectrum_row"].null_count()
            or slots.is_empty() or slots["spectrum_row"].min() < 0
            or slots["spectrum_row"].n_unique() != len(slots)):
        raise ValueError("invalid or shared physical scan assignments")
    physical = (
        metadata.with_row_index("spectrum_row")
        .select(pl.col("spectrum_row").cast(pl.Int64), "mol_id", *OBSERVATIONS)
        .join(slots.select("spectrum_row").lazy(), on="spectrum_row", how="semi").collect()
    )
    scans = slots.join(physical, on="spectrum_row", how="left", validate="1:1", maintain_order="left")
    if (scans["spec_id"].null_count() or scans["spec_id"].n_unique() != len(scans)
            or scans["mol_id"].null_count()
            or scans.group_by("qid").agg(pl.col("mol_id").n_unique()).filter(pl.col("mol_id") != 1).height):
        raise ValueError("physical scan owners or acquisition IDs do not reproduce the archive")
    return queries, scans.drop("mol_id")


def bind_raw(data: Path, raw: Path, signed: dict, inputs: Inputs) -> dict:
    files = ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy")
    if raw.resolve() == (data / CORPUS).resolve():
        native = bound_json(inputs, data / FEATURES / "w1/manifest.json", CORPUS_PEAK_SHA256)
        if Path(native["raw_path"]).resolve() != raw.resolve():
            raise ValueError("the recorded corpus store identity differs from the archived peak reader")
        rebind = inputs.bind(data / REBIND, REBIND_SHA256)
        os.environ.setdefault(receipt.IDENTITY_REBIND, str(rebind))
        for file in files:
            if receipt.file_identity(raw / file) != native["raw"][file]:
                raise ValueError(f"the archived corpus peak payload changed: {file}")
        inputs.bind(raw / "meta.parquet", signed["meta.parquet"])
    else:
        for file in files:
            inputs.bind(raw / file, signed[file])
    return {file: receipt.raw_file_identity(raw / file) for file in files}


def build(data: Path, stage: Path, selected: tuple[str, ...]) -> tuple[dict, dict]:
    inputs = Inputs()
    score_dir, truth_dir = stage / "score", stage / "truth"
    score_dir.mkdir()
    truth_dir.mkdir()
    panels, labels = {}, []
    for panel in selected:
        roles, raw, signed = (clean_z_roles(data, inputs) if panel == "z_np"
                              else archived_roles(data, panel, inputs))
        files = bind_raw(data, raw, signed, inputs)
        queries, scans = physical_roster(roles, pl.scan_parquet(raw / "meta.parquet"))
        panel_dir = score_dir / panel
        panel_dir.mkdir()
        queries.write_parquet(panel_dir / "queries.parquet")
        scans.write_parquet(panel_dir / "scans.parquet")
        panels[panel] = {
            "raw_store": str(raw.resolve()), "physical": files,
            "counts": {"queries": len(queries), "scans": len(scans),
                       "empty_queries": int(queries.filter(pl.col("spectra").list.len() == 0).height)},
            "outputs": {name: receipt.file_digest(panel_dir / name) for name in ("queries.parquet", "scans.parquet")},
        }
        labels.append(
            roles.select(pl.col("qid", "bag_id").cast(pl.Int64), pl.col(*LABELS).cast(pl.String), panel=pl.lit(panel)),
        )
    joined = pl.concat(labels).sort("panel", "qid")
    if (len(joined) != sum(x["counts"]["queries"] for x in panels.values())
            or any(joined.select("truth_formula", "truth_key", "family").null_count().row(0))):
        raise ValueError("missing labels on the complete held scoreboard")
    joined.write_parquet(truth_dir / "queries.parquet")
    score = {
        "format": SCORE_FORMAT, "panels": panels, "inputs": inputs.digests, "source": receipt.source_digests(),
        "precursor": "recorded precursor_mz and adduct from each physical SpectrumStore acquisition",
        "scope": "No truth-derived mass overrides. Some public sources may carry theoretical precursor metadata.",
    }
    return score, {"format": TRUTH_FORMAT, "outputs": {"queries.parquet": receipt.file_digest(truth_dir / "queries.parquet")}}


def open_score_panel(score: Path, panel: str) -> tuple[Path, Path]:
    """Verify the predictor input without reading any held formula or metric-key labels."""
    manifest = json.loads((score / "manifest.json").read_text())
    if manifest["format"] != SCORE_FORMAT or panel not in manifest["panels"]:
        raise ValueError("unknown signed formula-picking input")
    role = manifest["panels"][panel]
    queries, raw = score / panel / "queries.parquet", Path(role["raw_store"])
    if (receipt.file_digest(queries) != role["outputs"]["queries.parquet"]
            or any(not receipt.matches_file_identity(raw / file, identity)
                   for file, identity in role["physical"].items())):
        raise ValueError("the signed predictor roster or physical spectra changed")
    return queries, raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--panels", choices=PANELS, nargs="+", default=PANELS)
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.out or data / OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp)
        with usage.Scope() as scope:
            score, truth = build(data, stage, args.panels)
        score_path = stage / "score/manifest.json"
        receipt.write(score_path, score | {"usage": scope.report()})
        receipt.write(stage / "truth/manifest.json", truth | {"score_manifest": receipt.file_digest(score_path)})
        stage.rename(out)
    print(json.dumps({panel: role["counts"] for panel, role in score["panels"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
