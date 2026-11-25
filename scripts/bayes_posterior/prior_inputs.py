"""Bind frozen Stage 3 slates to archived catalogue evidence and comparators."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_w1_inject_score import admit
from scripts.iso_unified.evaluate import read_oof

PANELS = {
    "w1": ("w1", "w1", 2750),
    "h1": ("h1-k128", "h1_k128", 154),
    "np500": ("np500-k128", "np500_k128", 500),
}
JOIN = ("qid", "ik14")
SLOT = ("bag_id", *JOIN)
IDENTITY = (*SLOT, "key", "formula", "rank", "ok")
METADATA = ("pc_synonyms", "in_coconut", "in_lotus")
CHECKPOINT = Path("runs/isoformer/stage3-v2clean-rag/ema_fixed.pt")
BACKBONE = Path("runs/omni/omni-np/v2-clean/ema_9627.pt")
ADMISSION = Path("tmp/iso_kaggle_20261124/stage3-v2-corrected-gate-binding.json")
PERMUTATION = Path("tmp/gemini_20261124/true_perm_check/s3v2_true_perm_report.json")


@dataclass(frozen=True)
class PriorInputs:
    queries: pl.DataFrame
    rows: pl.DataFrame
    sources: dict[str, Path]
    benchmark: str | None
    missing_baselines: dict[str, str]


def _attach(rows: pl.DataFrame, extra: pl.DataFrame, on: tuple[str, ...]) -> pl.DataFrame:
    """Require one source record for every exact issued identity, even if its features are null."""
    result = rows.join(extra.with_columns(pl.lit(True).alias("_matched")), on=on, how="left",
                       validate="m:1", maintain_order="left")
    if result["_matched"].null_count():
        raise ValueError(f"frozen candidate projection incomplete on {on}")
    return result.drop("_matched")


def _open(data: Path, panel: str) -> tuple[pl.DataFrame, pl.DataFrame, dict, dict[str, Path]]:
    panel_dir, tape_stem, n = PANELS[panel]
    archived = data / "tmp/iso_unified_20261124/eval" / panel_dir
    native = data / "tmp/iso_rag_20261124" / f"eval-{panel_dir}-input"
    tape = data / "tmp/gemini_20261124/stage3_v2_eval" / f"{tape_stem}_norag.parquet"
    paths = {"slate_receipt": archived / "eval.json", "score_receipt": tape.with_suffix(".receipt.json"),
             "score": tape, "native_receipt": native / "stage.json", "implementation": Path(__file__)}
    slate = read_json(paths["slate_receipt"])
    score = read_json(paths["score_receipt"])
    native_receipt = read_json(paths["native_receipt"])
    approval, perm = data / ADMISSION, data / PERMUTATION
    checkpoint, backbone = data.parent / CHECKPOINT, data.parent / BACKBONE
    model = admit(checkpoint, approval, perm)
    if (slate.get("panel") != panel or slate["counts"]["queries"] != n
            or score["config"]["library_ablated"] is not True or score["config"]["candidates"] != 128
            or score["config"]["ctx_k"] != 32 or score["config"]["bag_lane"] is not None
            or score["inputs"]["checkpoint"] != model
            or score["inputs"]["backbone"] != read_json(approval)["backbone"]):
        raise ValueError(f"{panel} does not bind the no-library Stage 3 V2 slate and admission")
    paths.update(checkpoint=checkpoint, backbone=require_digest(backbone, score["inputs"]["backbone"]),
                 admission=approval, permutation=perm)
    for field, filename in (("bags", "bags.parquet"), ("candidates", "lists_s3.parquet")):
        if score["inputs"][field] != native_receipt["outputs"][filename]:
            raise ValueError(f"native {field} does not agree with the {panel} score receipt")
        paths[field] = require_digest(archived / filename, slate["outputs"][filename])
        paths[f"native_{field}"] = require_digest(native / filename, score["inputs"][field])
    table = (data / "tmp/iso_unified_20261124/w1-packed" if panel == "w1" else native / "read-table")
    paths["physical_table"] = require_digest(table / "build.json", score["inputs"]["default/table"])
    paths["native_drawings"] = require_digest(native / "drawings.parquet",
                                              native_receipt["outputs"]["drawings.parquet"])
    paths["baselines"] = require_digest(archived / "baselines.parquet", slate["outputs"]["baselines.parquet"])
    prior_columns = ("bag_id", "qid", "truth_key", "truth_smiles", "truth_formula", "family",
                     "variant", "bag_has_truth", "nn_tanimoto", "mass", "minor_adduct")
    if panel == "w1":
        prior_columns += ("fold_family", "pool", "cls", "member")
    elif panel == "np500":
        prior_columns += ("pool",)
    q = pl.read_parquet(paths["bags"], columns=prior_columns).filter(pl.col("variant") == "primary")
    rows = pl.read_parquet(paths["candidates"], columns=[*IDENTITY, "is_true"])
    packed = pl.read_parquet(paths["native_candidates"], columns=[*IDENTITY, "row"])
    scored = pl.read_parquet(require_digest(tape, score["output"]), columns=[*SLOT, "score"])
    baseline = pl.read_parquet(paths["baselines"])
    if (not packed.select(IDENTITY).equals(rows.select(IDENTITY))
            or not all(rows.select(SLOT).equals(p.select(SLOT)) for p in (scored, baseline))
            or len(rows) != slate["counts"]["rows"] or len(q) != n or q["qid"].n_unique() != n
            or q["family"].null_count() or not q["truth_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or not rows["key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or (rows["ok"] != scored["score"].is_finite().fill_null(False)).any()):
        raise ValueError(f"{panel} score, native subset, or comparator is out of frozen drawing order")
    rows = rows.hstack([packed["row"], scored["score"], *[baseline[c] for c in baseline.columns if c not in SLOT]])
    rows = rows.join(q.select("bag_id", "qid", "truth_key"), on=("bag_id", "qid"),
                     how="inner", validate="m:1", maintain_order="left")
    if not rows["is_true"].equals((rows["key"] == rows["truth_key"]).alias("is_true")):
        raise ValueError(f"{panel} labels differ from the frozen metric keys")
    return q, rows.drop("truth_key"), slate, paths


def _w1(data: Path, rows: pl.DataFrame, slate: dict, paths: dict[str, Path]) -> pl.DataFrame:
    native = data / "tmp/ranker_20261121"
    model = native / "arms/e-m1:mk"
    paths["archived_ranker_rows"] = require_digest(native / "rows_full.parquet", slate["inputs"]["oof_rows"])
    paths["archived_ranker_fit"] = require_digest(model / "fit.json", slate["inputs"]["w1_e_m1_fit"])
    paths["archived_ranker_scores"] = require_digest(model / "oof.npy", slate["inputs"]["w1_e_m1_predictions"])
    paths["prior_source"] = require_digest(data / "tmp/omnifull_20261120/readout/cands_base.parquet",
                                           slate["inputs"]["writer_q"])
    host = pl.read_parquet(paths["archived_ranker_rows"], columns=[*JOIN, "formula", "mkey"])
    features = pl.read_parquet(paths["prior_source"], columns=[*JOIN, "formula", *METADATA])
    if not host.select(*JOIN, "formula").equals(features.select(*JOIN, "formula")):
        raise ValueError("W1 catalogue fields are not aligned to the frozen LightGBM input rows")
    prior = host.select(*JOIN, "formula", pl.col("mkey").cast(pl.String).alias("key")).hstack(
        [read_oof(host, model, "e-m1:mk", "lightgbm_raw"), *[features[c] for c in METADATA]],
    )
    return _attach(rows, prior, (*JOIN, "formula", "key")).with_columns(lightgbm=pl.col("w1_e_m1_2q"))


def _compact(data: Path, panel: str, slate: dict, paths: dict[str, Path]) -> pl.DataFrame:
    name = "h1-compact" if panel == "h1" else "np500-native"
    paths["compact_receipt"] = require_digest(
        data / "tmp/simdata_20261124" / name / "manifest.json", slate["inputs"]["panel_receipt"],
    )
    root = paths["compact_receipt"].parent
    bound = read_json(paths["compact_receipt"])["inputs"]
    if bound["panel.parquet"] != slate["inputs"]["registered_rows"]:
        raise ValueError(f"{panel} compact drawings differ between signed measurements")
    paths["compact_drawings"] = require_digest(root / "panel.parquet", bound["panel.parquet"])
    return pl.read_parquet(paths["compact_drawings"], columns=[*JOIN, "mkey", "smiles"]).rename({"mkey": "key"})


def _drawings(rows: pl.DataFrame, compact: pl.DataFrame, path: Path) -> pl.DataFrame:
    """Compare the physical native drawing with the compact metric-key witness."""
    drawing = pl.read_parquet(path, columns=["row", "smiles"]).rename({"smiles": "native_smiles"})
    rows = _attach(rows, drawing, ("row",))
    rows = _attach(rows, compact, (*JOIN, "key"))
    if not rows["smiles"].equals(rows["native_smiles"].alias("smiles")):
        raise ValueError("native and compact drawing witnesses differ")
    return rows.drop("native_smiles")


def _h1(data: Path, rows: pl.DataFrame, slate: dict, paths: dict[str, Path]) -> pl.DataFrame:
    rows = _drawings(rows, _compact(data, "h1", slate, paths), paths["native_drawings"])
    paths["prior_source"] = require_digest(data / "tmp/lead/h1e2e/run/stage2/3308800-0.parquet",
                                           slate["inputs"]["stage2"])
    prior = pl.read_parquet(paths["prior_source"], columns=[*JOIN, "formula", "smiles", "stage2_score", *METADATA])
    prior = prior.rename({"stage2_score": "lightgbm_raw"})
    rows = _attach(rows, prior, (*JOIN, "formula", "smiles"))
    if not rows["stage2_score"].equals(rows["lightgbm_raw"].alias("stage2_score")):
        raise ValueError("H1 deployed LightGBM scores differ from the frozen evaluator baseline")
    return rows.drop("smiles").with_columns(lightgbm=pl.col("lightgbm_raw"))


def _project_db(source: pq.ParquetFile, positions: np.ndarray) -> pl.DataFrame:
    """Project three catalogue fields and formula through occupied DB row groups only."""
    offsets = np.cumsum([0] + [source.metadata.row_group(i).num_rows for i in range(source.num_row_groups)])
    parts = []
    if len(positions) == 0 or positions[0] < 0 or positions[-1] >= offsets[-1] or (np.diff(positions) <= 0).any():
        raise ValueError("catalogue rows require sorted, unique, in-range ordinals")
    borders = np.searchsorted(positions, offsets)
    for group, (start, stop) in enumerate(zip(borders[:-1], borders[1:], strict=True)):
        if stop > start:
            pos = positions[start:stop]
            values = source.read_row_group(group, columns=["formula", *METADATA], use_threads=False)
            parts.append(pl.from_arrow(values.take(pos - offsets[group])).with_columns(db_row=pl.Series(pos)))
    return pl.concat(parts)


def _np500(data: Path, rows: pl.DataFrame, slate: dict, paths: dict[str, Path]) -> pl.DataFrame:
    rows = _drawings(rows, _compact(data, "np500", slate, paths), paths["native_drawings"])
    paths["ordinal_witness"] = data / "tmp/verifier_20261122/np500/rows.parquet"
    ordinals = (pl.scan_parquet(paths["ordinal_witness"]).filter(pl.col("pool") == "db")
                .select(*JOIN, "formula", "smiles", "isomer_row")
                .join(rows.lazy().select(*JOIN), on=JOIN, how="semi").collect())
    rows = _attach(rows, ordinals, (*JOIN, "formula", "smiles"))
    index = data / "e2s/isomers"
    paths["catalogue_index_receipt"] = index / "meta.json"
    db = data / "db/structures.parquet"
    info = read_json(paths["catalogue_index_receipt"])
    require_digest(db, {k: info["database"][k] for k in ("bytes", "sha256")})
    index_rows = np.load(index / "db_row.npy", mmap_mode="r", allow_pickle=False)
    if hashlib.sha256(memoryview(index_rows)).hexdigest() != info["build"]:
        raise ValueError("isomer store ordinal map has changed")
    selected = rows["isomer_row"].to_numpy()
    keys = np.load(index / "ik14.npy", mmap_mode="r", allow_pickle=False)
    if ((selected < 0) | (selected >= len(index_rows))).any() or not np.array_equal(
            keys[selected], rows["ik14"].to_numpy().astype("S14")):
        raise ValueError("NP500 catalogue witness differs from the bound isomer index")
    database_rows = index_rows[selected].astype(np.int64)
    values = _project_db(pq.ParquetFile(db), np.unique(database_rows))
    rows = rows.with_columns(db_row=pl.Series(database_rows))
    return _attach(rows, values, ("db_row", "formula")).drop("smiles", "db_row", "isomer_row").with_columns(
        lightgbm=pl.lit(None, pl.Float64), lightgbm_raw=pl.lit(None, pl.Float64),
    )


def load(data: Path, panel: str) -> PriorInputs:
    """Project label-independent prior metadata and matched comparators on fixed primary bags."""
    if panel not in PANELS:
        raise ValueError(f"{panel}: no compatible no-library Stage 3 V2 and exact-candidate prior tape")
    data = data.resolve()
    q, rows, slate, paths = _open(data, panel)
    benchmark = None
    if panel == "w1":
        from scripts.bayes_posterior.beam_inputs import guard_w1

        flags, lineage = guard_w1(data, q, paths["backbone"])
        q = q.join(flags, on="qid", validate="1:1", maintain_order="left")
        paths.update(lineage)
        rows = _w1(data, rows, slate, paths)
        benchmark = "family-OOF e-m1:mk@300 plus frozen writer +2q"
    else:
        q = q.with_columns(guarded=pl.lit(True))
        if panel == "h1":
            rows = _h1(data, rows, slate, paths)
            benchmark = "released v7-fix e-m1:mk@300 stage2"
        else:
            rows = _np500(data, rows, slate, paths)

    if rows.filter(pl.col("pc_synonyms") < 0).height:
        raise ValueError(f"{panel} prior has invalid catalogue metadata")
    # Null catalogue fields are unsupported, and receive neutral feature values.
    rows = rows.with_columns(log1p_pc_synonyms=pl.col("pc_synonyms").fill_null(0).log1p(),
                             np_registry=pl.any_horizontal(pl.col("in_coconut", "in_lotus")).fill_null(False))
    return PriorInputs(q, rows, paths, benchmark, slate["missing_baselines"])
