"""Bind the frozen physical acquisition, drawing, and comparator panels."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import formula_mass, morgan_cache, pack_morgan, parse_formula
from casmi.forward.refit import signed
from scripts.aligned.pmi_margin_eval import nominal_rows
from scripts.iso_unified.evaluate import align_spectra

EVAL = Path("tmp/iso_unified_20261124/eval")
WIDE = Path("tmp/iso_rag_20261125/wide-donors")
ISO = Path("tmp/gemini_20261125/e2e_v7")
FWD = Path("tmp/forward_v3_20261126/held-scores")
NP = Path("tmp/verifier_20261122/np500")
C3 = Path("tmp/c3_search_20261124/inputs")
WRITER = Path("tmp/writer_analog_20261124")
NP_SPECTRA = Path("bench/np-series/input-v1/input/spectra_store")
H1_SPECTRA = Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store")
Z_SPECTRA = Path("corpus/spectra_store")
DRAW = ["qid", "ik14"]
MODEL_ROW = ["bag_id", *DRAW]
DRAW_ID = [*MODEL_ROW, "key", "formula", "ok"]
SPEC_FILES = ("adducts.txt", "ce.npy", "intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy")
Z_REACH_SHA = "e17db221264743ef23d090d493c6cb9bb7fc538b9cee7217ec036f863264fee1"
Z_META_SHA = "5f3e662069ec9d69e817f22a6562dc55684adea0785a90ae002fa1990d8b5db8"


@dataclass(frozen=True)
class Panel:
    """Frozen query and candidate rows. Spectrum IDs are mmap row ordinals."""

    name: str
    queries: pl.DataFrame
    spectra: Path
    rows: pl.DataFrame | None
    inputs: list[Path]


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _output(path: Path, seal: dict) -> Path:
    stamp = seal["outputs"][path.name]
    return signed(path, {c: stamp[c] for c in ("sha256", "bytes")})


def _require_same(frame: pl.DataFrame, other: pl.DataFrame, ids: list[str], label: str) -> None:
    if not frame.select(ids).sort(ids).equals(other.select(ids).sort(ids)):
        raise ValueError(f"{label} physical archive identities disagree")


def _forward(data: Path, rows: pl.DataFrame, name: str, ids: list[str]) -> tuple[pl.DataFrame, list[Path]]:
    path = data / FWD / f"{name}.parquet"
    proof = path.with_suffix(".json")
    meta = _read(proof)
    if meta["binding"]["panel"] != name:
        raise ValueError(f"{name} points to a different Forward-v3 score lane")
    scores = pl.read_parquet(signed(path, meta["output"]), columns=[*ids, "forward_v3_ll"])
    _require_same(rows, scores, ids, f"{name} Forward-v3")
    return rows.join(scores, on=ids, validate="1:1"), [proof, path]


def _wide_panel(data: Path, name: str, size: int, spectra: Path) -> Panel:
    evaluation = data / EVAL / name
    eval_path = evaluation / "eval.json"
    seal = _read(eval_path)
    if seal["nomination"]["limit"] != 128:
        raise ValueError(f"{name} is not the frozen K128 view")
    files = {f: _output(evaluation / f, seal) for f in ("bags.parquet", "lists_s3.parquet", "baselines.parquet")}
    archive_bags = pl.read_parquet(files["bags.parquet"])
    queries = archive_bags.filter(variant="primary").drop("variant")
    if "pool" not in queries.columns:
        queries = queries.with_columns(pool=pl.lit("h1"))
    if queries.height != size or queries["qid"].n_unique() != size:
        raise ValueError(f"{name} primary query roster changed")

    wide = data / WIDE / f"{name}-input"
    wide_path = wide / "input.json"
    wide_seal = _read(wide_path)

    def table(role: str) -> Path:
        ref = wide_seal["tables"][role]
        return signed(wide / ref["path"], ref["digest"])

    model_bags, candidates, drawings = (table(role) for role in ("bags", "candidates", "drawings"))
    _require_same(archive_bags, pl.read_parquet(model_bags), ["bag_id", "spectra"], name)
    model = pl.read_parquet(candidates)
    original = pl.read_parquet(files["lists_s3.parquet"])
    _require_same(original, model, DRAW_ID, name)
    baseline = pl.read_parquet(files["baselines.parquet"])
    _require_same(original, baseline, MODEL_ROW, name)
    rows = (model.join(pl.read_parquet(drawings), on="row", how="left", validate="m:1")
            .join(original.select(*MODEL_ROW, "is_true"), on=MODEL_ROW, validate="1:1")
            .join(baseline, on=MODEL_ROW, validate="1:1"))
    if rows.filter(pl.col("ok") & pl.col("smiles").is_null()).height:
        raise ValueError(f"{name} has readable rows without their native drawing")

    iso = data / ISO / f"{name}.parquet"
    iso_proof = iso.with_suffix(".receipt.json")
    model_seal = _read(iso_proof)
    iso_summary = data / ISO / "e2e-v7-summary.json"
    if (model_seal["inputs"]["candidates"] != wide_seal["tables"]["candidates"]["digest"]
            or model_seal["inputs"]["checkpoint"] != _read(iso_summary)["checkpoint"]
            or model_seal["config"]["library_ablated"]):
        raise ValueError(f"{name} E2E v7 scores do not bind the original K128 slate")
    model_scores = pl.read_parquet(signed(iso, model_seal["output"]), columns=[*MODEL_ROW, "score"])
    _require_same(model, model_scores, MODEL_ROW, name)
    rows = (rows.join(model_scores.rename({"score": "e2e"}), on=MODEL_ROW, validate="1:1")
            .join(queries.select("bag_id"), on="bag_id", how="semi"))
    rows, forward = _forward(data, rows, name, MODEL_ROW)

    spectra_files = [signed(spectra / f, wide_seal["stores"]["query_store"]["files"][f]) for f in SPEC_FILES]
    used = [eval_path, *files.values(), wide_path, model_bags, candidates, drawings, iso, iso_proof, iso_summary,
            *forward, *spectra_files]
    return Panel(name, queries, spectra, rows, used)


def _k64_panel(data: Path, np: Panel, variant: str) -> Panel:
    archive = data / NP
    table = archive / variant / "table.parquet"
    proposal = archive / variant / "scores/kin2.parquet"
    proposal_seal = proposal.with_suffix(".json")
    spectra_path = archive / variant / "queries.parquet"
    historical = archive / ("queries_perm.parquet" if variant == "table_perm" else "queries.parquet")
    if _read(proposal_seal)["tables_read_together"] != [str(table.parent.resolve())]:
        raise ValueError(f"{variant} uses another acquisition table's Kin2 scores")
    picked = nominal_rows(table, proposal)

    compact = data / "tmp/simdata_20261124/np500-native"
    manifest = compact / "manifest.json"
    physical = signed(compact / "panel.parquet", _read(manifest)["inputs"]["panel.parquet"])
    labelled = pl.scan_parquet(physical).select(*DRAW, "mkey", "is_true", "smiles")
    raw = (pl.scan_parquet(table).select(*DRAW, "formula", "row", "ok", archive_truth="is_true")
           .join(picked.lazy(), on=DRAW, how="semi").collect())
    rows = raw.join(labelled.collect(), on=DRAW, validate="1:1").rename({"mkey": "key"})
    if (len(rows) != len(picked) or rows["smiles"].null_count() or rows["key"].null_count()
            or not rows["is_true"].equals(rows["archive_truth"])):
        raise ValueError(f"{variant} does not align with the signed exact NP500 identities")
    rows = rows.drop("archive_truth").with_columns(bag_id=pl.col("qid"))
    old_scores = pl.scan_parquet(proposal).select(*DRAW, kin2="score").join(picked.lazy(), on=DRAW, how="semi").collect()
    rows = rows.join(old_scores, on=DRAW, validate="1:1")
    iso = data / ISO / f"np500-{variant}-k64.parquet"
    e2e = (pl.scan_parquet(iso).filter("scored_by_iso").select(*DRAW, e2e="score").collect())
    _require_same(picked, e2e, DRAW, variant)
    rows = rows.join(e2e, on=DRAW, validate="1:1")
    rows, forward = _forward(data, rows, f"np500-{variant}", DRAW)

    acquisitions = pl.read_parquet(spectra_path, columns=["qid", "spectra"])
    align_spectra(acquisitions, pl.read_parquet(historical))
    if variant == "table":
        align_spectra(acquisitions, np.queries)
    reach = rows.group_by("qid").agg(bag_has_truth=pl.col("is_true").any(), n_keys=pl.col("key").n_unique())
    queries = (np.queries.drop("bag_id", "spectra", "bag_has_truth", "n_keys")
               .join(acquisitions, on="qid", validate="1:1")
               .join(reach, on="qid", how="left", validate="1:1")
               .with_columns(pl.col("bag_has_truth").fill_null(False), pl.col("n_keys").fill_null(0), bag_id=pl.col("qid")))
    if len(queries) != 500 or len(rows) != 24787:
        raise ValueError(f"{variant} changed the historical K64 population")
    return Panel(f"np500-{variant}", queries, np.spectra, rows,
                 [*np.inputs, table, proposal, proposal_seal, spectra_path, historical, manifest, physical, iso, *forward])


def _clean_z(data: Path) -> Panel:
    directory = data / C3
    proof_path = directory / "panels.json"
    proof = _read(proof_path)
    query_path = _output(directory / "queries.parquet", proof)
    truth_path = _output(directory / "truths.parquet", proof)
    queries = (pl.read_parquet(query_path).filter(panel="clean_z", pool="z_np")
               .join(pl.read_parquet(truth_path), on=["qid", "panel", "pool", "formula"], validate="1:1")
               .rename({"formula": "truth_formula", "mkey": "truth_key", "smiles": "truth_smiles"}))
    writer = data / WRITER / "c3_single_v4_24k/mixed"
    writer_meta = writer / "clean_z_meta.parquet"
    reach_path = writer / "clean_z_w0p00_reach.parquet"
    for path, sha in ((writer_meta, Z_META_SHA), (reach_path, Z_REACH_SHA)):
        if receipt.file_digest(path)["sha256"] != sha:
            raise ValueError(f"the registered single-prompt clean_z archive changed: {path}")
    keys = ["qid", "pool", "truth_key", "truth_formula"]
    reach = (pl.read_parquet(reach_path).filter(pool="z_np").rename({"key": "truth_key", "formula": "truth_formula"})
             .select(*keys, never_sampled=(pl.col("rank_cond").fill_null(513) > 512)))
    meta = (pl.read_parquet(writer_meta).filter(pool="z_np")
            .rename({"key": "truth_key", "formula": "truth_formula"}))
    _require_same(queries, meta, keys, "z_np original decoder")
    _require_same(queries, reach, keys, "z_np original generation reach")
    queries = queries.join(reach, on=keys, validate="1:1").with_columns(
        pl.col("qid").cast(pl.UInt32),
        mass=pl.Series([formula_mass(parse_formula(f)) for f in queries["truth_formula"]]),
    ).with_columns(bag_id=pl.col("qid"))
    if len(queries) != 204 or queries["never_sampled"].sum() != 180:
        raise ValueError("z_np no longer matches the original 24/204 generation coverage")
    spectra = data / Z_SPECTRA
    spectrum_files = [spectra / f for f in SPEC_FILES]
    signed(spectra / "meta.parquet", proof["inputs"][str((spectra / "meta.parquet").resolve())])
    return Panel("z_np", queries, spectra, None, [proof_path, query_path, truth_path, writer_meta, reach_path,
                                                 *spectrum_files])


def _with_precursor_tani(data: Path, panel: Panel, name: str) -> Panel:
    """Read cache-only structure similarity to the writer's usual top-four precursor donors."""
    root = data / WRITER
    source = root / "analog_store_v4_clean"
    analogs = source / "eval_analogs" / f"{name}.parquet"
    clean_meta = source / "meta.json"
    original_meta = root / "analog_store/meta.json"
    fingerprints = root / "analog_store/m_fp2048_bits.npy"
    clean_key = root / "wpack2_p128_guarded/m_key.npy"
    original_key = data / "tmp/writer_lossless_20261123/wpack2_p128/m_key.npy"
    if (clean_key.resolve() != original_key.resolve()
            or _read(clean_meta)["n_mols"] != _read(original_meta)["n_mols"]):
        raise ValueError("precursor analog and fingerprint stores disagree on molecule rows")
    lookup = pl.read_parquet(analogs, columns=["qid", "nb_mol"]).cast({"qid": pl.UInt32})
    q = panel.queries.join(lookup, on="qid", how="left", validate="1:1", maintain_order="left")
    cache = morgan_cache()
    bridge = cache.found(q["truth_smiles"].rename("smiles")).rename({"smiles": "truth_smiles"})
    resolved = q.join(bridge, on="truth_smiles", how="left", validate="m:1", maintain_order="left")
    idx, _, off = cache.arrays()
    fp = np.load(fingerprints, mmap_mode="r", allow_pickle=False).view(np.uint64)
    if len(fp) != _read(clean_meta)["n_mols"]:
        raise ValueError("before matching precursor analogs, bind the shared fingerprint row count")
    tani: list[float | None] = []
    absent: list[bool | None] = []
    for row, neighbor in resolved.select("row", "nb_mol").iter_rows():
        if neighbor is None:
            tani.append(None)
            absent.append(None)
            continue
        take = np.asarray(neighbor[:4], dtype=np.int64)
        take = take[take >= 0]
        absent.append(not len(take))
        if not len(take):
            tani.append(0.)
            continue
        if row is None:
            tani.append(None)
            continue
        qfp = pack_morgan(idx, off, np.asarray([row], dtype=np.int64))[0]
        refs = fp[take]
        union = np.bitwise_count(refs | qfp).sum(axis=1)
        inter = np.bitwise_count(refs & qfp).sum(axis=1)
        tani.append(float((inter / np.maximum(union, 1)).max()))
    q = q.drop("nb_mol").with_columns(pl.Series("precursor_tani", tani, dtype=pl.Float64),
                                     pl.Series("analog_absent", absent, dtype=pl.Boolean)).with_columns(
        low_tani=pl.col("precursor_tani") < .3,
    )
    return Panel(panel.name, q, panel.spectra, panel.rows,
                 [*panel.inputs, analogs, clean_meta, original_meta, fingerprints, clean_key])


def panels(data: Path) -> Iterator[Panel]:
    """Yield original denominators with read-only comparator and acquisition tapes."""
    yield _with_precursor_tani(data, _wide_panel(data, "h1-k128", 154, data / H1_SPECTRA), "h1")
    np500 = _with_precursor_tani(data, _wide_panel(data, "np500-k128", 500, data / NP_SPECTRA), "np500")
    yield np500
    yield _k64_panel(data, np500, "table")
    yield _k64_panel(data, np500, "table_perm")
    yield _with_precursor_tani(data, _clean_z(data), "clean_z")
