"""Score and evaluate Forward-v5-Physics on locked W1 (1,181), H1 (154), NP500 (500) & SwapGuard vs Forward-v4.0."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage

DEFAULT_REBIND = Path("/home/marvin/Documents/repositories/casmi/data/tmp/codex_fwd_cascade_20261127/device-rebind.json")
if DEFAULT_REBIND.is_file() and "CASMI_FILE_IDENTITY_REBIND" not in os.environ:
    _boot_p = Path("/proc/sys/kernel/random/boot_id")
    if _boot_p.is_file():
        _rebind_boot = json.loads(DEFAULT_REBIND.read_text()).get("boot_id")
        if _rebind_boot == _boot_p.read_text().strip():
            os.environ["CASMI_FILE_IDENTITY_REBIND"] = str(DEFAULT_REBIND)

_SIGNED_DATA = Path("/home/marvin/Documents/repositories/casmi/data/tmp/forward_data_scaling_20261128/forward_data_46d61740.py")
_SIGNED_DATA_DIGEST = {"bytes": 31020, "sha256": "bf6ef382a044f0cdab425aef267301ac7348ee15b1d6f6471b1982104e18d91a"}
if _SIGNED_DATA.is_file() and "casmi.forward.data" not in sys.modules:
    if receipt.file_digest(_SIGNED_DATA) != _SIGNED_DATA_DIGEST:
        raise ValueError("signed native14 peak law digest mismatch")
    _spec = spec_from_file_location("casmi.forward.data", _SIGNED_DATA)
    assert _spec is not None and _spec.loader is not None
    _mod = module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)

from casmi.cuda_graph import (  # noqa: E402
    GraphedForward,
    StaticBatch,
    compile_static,
    use_expandable_segments,
)
from casmi.data.domains import DOMAINS  # noqa: E402
from casmi.forward.data import N_PEAK_FEATURES  # noqa: E402
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config, RaggedForwardV5  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from scripts.forward_v3 import report as native_report  # noqa: E402
from scripts.forward_v3 import score as scorer  # noqa: E402
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path  # noqa: E402
from scripts.forward_v5.train import checked_v5_endpoint  # noqa: E402
from scripts.fwd_gap import fit_eval  # noqa: E402
from scripts.iso_unified.evaluate import paired  # noqa: E402
from scripts.path_ion_fit.inputs import StagedEval, open_staged  # noqa: E402
from scripts.path_ion_fit.replay import replay_buffers  # noqa: E402

SCORE_FORMAT = "casmi-forward-v5-held-scores-v1"
REPORT_FORMAT = "casmi-forward-v5-held-report-v1"
STOCK_SHA = "f6bc19850481ab8b46c29cc65816e1f1a4742702b9f3343c1b8f93c66b15a7be"
STOCK_SCORES = "tmp/codex_fwd_cascade_20261127/held-scores"
STOCK_RUN = "runs/forward/v4-cascade-normuon"
LABELS = "tmp/specworld_physics_v6_20261128/continuation-eval"
STOCK75_DIR = Path("/home/marvin/Documents/repositories/casmi/data/tmp/forward_data_scaling_20261128")
PANELS = ("w1", native_report.H1, native_report.NP500, native_report.RIGHT, native_report.PERM)
IDENTITY = ["panel", "bag_id", "qid", "row", "ik14", "scan_count"]


class V5ScoreTile(RaggedForwardV5):
    """Static-shape Forward-v5 tile returning observed LL, bilateral LL, absence stats, and overflow counters."""

    def _forward_tensor(self, views):
        out = super()._forward_tensor(views)
        return (
            out["spec_ll"],
            out["bilateral_ll"],
            out["smooth_log_m"],
            out["unmatched_mass"],
            out["explained"],
            out["edges"],
            out["edge_overflow"],
            out["hit_overflow"],
        )


def panel_paths(data: Path, seals: native_report.Inputs, *, full_w1: bool = False):
    _, lanes, peaks, _ = fit_eval.registered_inputs(data, seals)
    stages = {lane.name: lane for lane in lanes}
    if not full_w1:
        # Use the locked 1,181-bag compact W1 stage (exact same denominator as stock75 / scaling-sweep).
        stages["w1"] = STOCK75_DIR / "stock75-stage/w1"
    return stages, peaks


@torch.inference_mode()
def score_panel_v5(
    net: ForwardPhysicsV5,
    panel: StagedEval,
    sidecar: PeakFeatureSidecar,
    workers: int,
    device: torch.device,
) -> tuple[pl.DataFrame, dict]:
    n_inst = len(panel.cell_index)
    spec_ll = torch.empty(n_inst, device=device)
    bilat_ll = torch.empty(n_inst, device=device)
    smooth_m = torch.empty(n_inst, device=device)
    unmatched = torch.empty(n_inst, device=device)
    explained = torch.empty(n_inst, device=device)

    readers = []
    peak_bufs = []
    for shape in panel.shapes:
        if shape.peak_feats:
            raise ValueError("held tape already has peak feature columns")
        augmented = replace(shape, peak_feats=N_PEAK_FEATURES)
        tile = V5ScoreTile(net, augmented, panel.hits).eval()
        static = StaticBatch(shape, device)
        pb = scorer.PeakBuffer(shape, device)
        static.views["p_feat"] = pb.output
        peak_bufs.append(pb)
        readers.append(GraphedForward(tile, compile_static(tile, variants=1, fullgraph=True), static, torch.bfloat16))

    matching = torch.zeros(3, dtype=torch.int64, device=device)
    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[step : step + 2])
        views = panel.shapes[bucket].views(raw)
        scans = scorer.physical_slots(views["i_spec"][: b - a].numpy(), panel.i_spec[a:b])
        counts = views["s_peaks"].numpy()
        if int(views["n"][1]) != b - a or np.count_nonzero(counts) != len(scans):
            raise ValueError(f"{panel.panel}: instance or distinct spectrum count differs from sealed tape")
        readers[bucket].batch.load(raw)
        peak_bufs[bucket].load(sidecar, scans, counts[: len(scans)])
        ll, bl, sm, um, ex, edges, e_ov, h_ov = readers[bucket](None)
        spec_ll[a:b].copy_(ll[: b - a])
        bilat_ll[a:b].copy_(bl[: b - a])
        smooth_m[a:b].copy_(sm[: b - a])
        unmatched[a:b].copy_(um[: b - a])
        explained[a:b].copy_(ex[: b - a])
        matching.add_(torch.stack((edges, e_ov, h_ov)))
        if (step + 1) % 1024 == 0:
            print(f"{panel.panel} {step + 1}/{len(panel)} tiles", flush=True)

    edges_tot, e_ov_tot, h_ov_tot = matching.tolist()
    if edges_tot <= 0 or e_ov_tot or h_ov_tot:
        raise ValueError(f"{panel.panel}: invalid matching totals {edges_tot}, {e_ov_tot}, {h_ov_tot}")

    physical = panel.rows.select("panel", "bag_id", "qid", "row", "ik14")
    if not np.array_equal(panel.rows["cell_index"].to_numpy(), np.arange(physical.height)):
        raise ValueError(f"{panel.panel}: score owners differ from physical candidate order")
    cells = panel.cell_index
    data = torch.stack((spec_ll, bilat_ll, smooth_m, unmatched, explained)).cpu().numpy()
    counts = np.bincount(cells, minlength=physical.height)
    if not np.isfinite(data).all() or len(counts) != physical.height or (counts == 0).any():
        raise ValueError(f"{panel.panel}: missing or nonfinite scan score")

    values = physical.with_columns(
        pl.Series("spec_ll", np.bincount(cells, data[0], minlength=physical.height)),
        pl.Series("bilateral_ll", np.bincount(cells, data[1], minlength=physical.height)),
        pl.Series("smooth_log_m", np.bincount(cells, data[2], minlength=physical.height)),
        pl.Series("mean_unmatched", np.bincount(cells, data[3], minlength=physical.height) / counts),
        pl.Series("mean_explained", np.bincount(cells, data[4], minlength=physical.height) / counts),
        pl.Series("scan_count", counts.astype(np.uint32)),
    )
    return values, {
        "monoisotopic_edges": edges_tot,
        "archived_packing_edges": int(panel.edges.sum()),
        "edge_overflow": e_ov_tot,
        "hit_overflow": h_ov_tot,
    }


def score_all(
    data: Path,
    run_dir: Path,
    out: Path,
    workers: int,
    *,
    full_w1: bool = False,
    panels: tuple[str, ...] = PANELS,
) -> None:
    audit = data / fit_eval.GUARD
    saved, finish = checked_v5_endpoint(run_dir, audit)
    vocab = tuple(saved["config"]["adducts"])
    device = torch.device("cuda")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    model = ForwardPhysicsV5(PhysicsV5Config(**saved["config"]["model"])).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)

    seals = native_report.Inputs()
    stages, peaks = panel_paths(data, seals, full_w1=full_w1)
    out.mkdir(parents=True, exist_ok=True)
    release = {
        "format": SCORE_FORMAT,
        "checkpoint": finish["checkpoint"],
        "fit_result": receipt.file_digest(run_dir / "result.json"),
        "guard": finish["guard"],
        "endpoint_admission": saved["config"]["endpoint_admission"],
    }
    manifest_path = out / "scores.json"
    results: dict[str, dict] = {}
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text())
        if prev.get("binding") == release:
            results.update(prev.get("panels", {}))
    with usage.Scope() as scope:
        for pname in panels:
            if pname not in PANELS:
                raise ValueError(f"unknown panel {pname!r}; expected one of {PANELS}")
            started = time.monotonic()
            stage_path = stages[pname]
            sidecar_path = peaks[pname]
            packed = packed_eval_path(stage_path)
            sidecar = PeakFeatureSidecar.open(sidecar_path, packed)
            panel = open_staged(stage_path)
            if panel.adducts != vocab:
                raise ValueError(f"{pname}: adduct vocabulary mismatch")
            torch.cuda.reset_peak_memory_stats()
            values, match_counts = score_panel_v5(model, panel, sidecar, workers, device)
            tape = out / f"{pname}.parquet"
            tmp = tape.with_suffix(".tmp")
            values.write_parquet(tmp)
            tmp.replace(tape)
            marker = out / f"{pname}.json"
            rec = {
                "format": SCORE_FORMAT,
                "panel": pname,
                "checkpoint": finish["checkpoint"],
                "output": receipt.file_digest(tape),
                "rows": values.height,
                "instances": len(panel.cell_index),
                "steps": len(panel),
                "matching": match_counts,
                "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                "wall_s": time.monotonic() - started,
            }
            receipt.write(marker, rec)
            results[pname] = receipt.file_digest(marker)
            print(json.dumps(rec), flush=True)
            del panel, values
            torch.cuda.empty_cache()
    receipt.write(manifest_path, {"format": SCORE_FORMAT, "binding": release, "panels": results, "usage": scope.report()})


def _bag_meta(stage_path: Path) -> pl.DataFrame:
    """Extract per-bag instrument domain, stepped-CE flag, and primary adduct from the staged panel."""
    panel = open_staged(stage_path)
    sp = panel.spectra
    # Map bag_id -> unique scan_ids via panel.rows["bag_id"][panel.cell_index] and panel.i_spec
    row_bags = panel.rows["bag_id"].to_numpy()
    inst_bags = row_bags[panel.cell_index]
    # Collect unique (bag_id, scan_id) pairs in deterministic scan order
    df = pl.DataFrame({"bag_id": inst_bags, "scan": panel.i_spec}).unique().sort(["bag_id", "scan"])
    sids = df["scan"].to_numpy()
    dom_ids = sp.domain_id[sids]
    ad_ids = sp.adduct_id[sids]
    ce_mat = sp.ce[sids]
    n_ce = np.isfinite(ce_mat).sum(axis=1)
    df = df.with_columns(
        pl.Series("domain", [DOMAINS[int(d)] if 0 <= int(d) < len(DOMAINS) else "unknown" for d in dom_ids]),
        pl.Series("adduct", [panel.adducts[int(a)] for a in ad_ids]),
        pl.Series("is_stepped", n_ce > 1),
        pl.Series("has_ce", n_ce > 0),
        pl.Series("pmz", sp.precursor_mz[sids].astype(np.float64)),
    )
    return df.group_by("bag_id", maintain_order=True).agg(
        pl.col("domain").mode().sort().first().alias("domain"),
        pl.col("domain").n_unique().alias("n_domains"),
        pl.col("adduct").mode().sort().first().alias("adduct"),
        pl.col("is_stepped").any().alias("has_stepped_ce"),
        pl.col("has_ce").any().alias("has_any_ce"),
        pl.col("pmz").median().alias("median_pmz"),
    )


def _reduction(rows: pl.DataFrame, bags: pl.DataFrame, col: str, *, competitive: bool = False) -> dict:
    rows = rows.sort("bag_id", "ik14")
    ids = rows["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    truth, keys = rows["is_true"].to_numpy(), rows["key"].to_numpy()
    vals = {
        "bag_id": ids[starts],
        "stock": grouped_rr(starts, truth, rows["stock"].to_numpy(), keys),
        "arm": grouped_rr(starts, truth, rows[col].to_numpy(), keys),
    }
    q = pl.DataFrame(vals).join(bags.select("bag_id", "truth_formula"), on="bag_id", validate="1:1")
    if not competitive:
        q = bags.select("bag_id", "truth_formula").join(q.drop("truth_formula"), on="bag_id", how="left", validate="1:1")
        q = q.with_columns(pl.col("stock", "arm").fill_nan(0.0).fill_null(0.0))
    st, ar, cl = q["stock"].to_numpy(), q["arm"].to_numpy(), q["truth_formula"].to_numpy()
    return {
        "bags": len(q),
        "stock_mrr25": float(st.mean()),
        "arm_mrr25": float(ar.mean()),
        "arm_minus_stock": paired(ar - st, cl, draws=5000),
    }


def _slice_reductions(rows: pl.DataFrame, bags: pl.DataFrame, meta: pl.DataFrame, col: str, *, competitive: bool) -> dict:
    rows = rows.sort("bag_id", "ik14")
    ids = rows["bag_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    truth, keys = rows["is_true"].to_numpy(), rows["key"].to_numpy()
    q = pl.DataFrame(
        {
            "bag_id": ids[starts],
            "stock": grouped_rr(starts, truth, rows["stock"].to_numpy(), keys),
            "arm": grouped_rr(starts, truth, rows[col].to_numpy(), keys),
        }
    ).join(bags.select("bag_id", "truth_formula"), on="bag_id", validate="1:1")
    if not competitive:
        q = bags.select("bag_id", "truth_formula").join(q.drop("truth_formula"), on="bag_id", how="left", validate="1:1")
        q = q.with_columns(pl.col("stock", "arm").fill_nan(0.0).fill_null(0.0))
    q = q.join(meta, on="bag_id", how="left")
    out = {"by_domain": {}, "by_ce_type": {}, "by_mass": {}, "by_adduct": {}}

    def _agg(sub: pl.DataFrame) -> dict:
        st, ar, cl = sub["stock"].to_numpy(), sub["arm"].to_numpy(), sub["truth_formula"].to_numpy()
        return {
            "bags": len(sub),
            "stock": float(st.mean()),
            "arm": float(ar.mean()),
            "delta": paired(ar - st, cl, draws=2000),
        }

    for dom in ("timstof", "orbitrap", "qtof", "itft"):
        sub = q.filter(pl.col("domain") == dom)
        if sub.height >= 5:
            out["by_domain"][dom] = _agg(sub)
    for label, cond in (
        ("stepped_ce", pl.col("has_stepped_ce")),
        ("single_ce", (~pl.col("has_stepped_ce")) & pl.col("has_any_ce")),
        ("no_ce", ~pl.col("has_any_ce")),
    ):
        sub = q.filter(cond)
        if sub.height >= 5:
            out["by_ce_type"][label] = _agg(sub)
    for label, cond in (
        ("<350", pl.col("median_pmz") < 350.0),
        ("350-550", (pl.col("median_pmz") >= 350.0) & (pl.col("median_pmz") < 550.0)),
        ("550-650", (pl.col("median_pmz") >= 550.0) & (pl.col("median_pmz") < 650.0)),
        (">=650", pl.col("median_pmz") >= 650.0),
        (">=550", pl.col("median_pmz") >= 550.0),
    ):
        sub = q.filter(cond)
        if sub.height >= 5:
            out["by_mass"][label] = _agg(sub)
    for ad in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+CH2O2-H]-", "[M+NH4]+", "[M+Cl]-"):
        sub = q.filter(pl.col("adduct") == ad)
        if sub.height >= 5:
            out["by_adduct"][ad] = _agg(sub)
    return out


LOCKED_W1 = Path("tmp/specworld_physics_v6_20261128/continuation-eval")
LOCKED_W1_BAGS = 1181
LOCKED_W1_SCANS = 327674


def _locked_w1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Load the exact sealed 1,181-bag / 327,674-instance disjoint W1 scope (same contract as `stock75.locked`)."""
    from casmi.aligned.feedback_contract import require_digest

    path = data / LOCKED_W1
    rep = json.loads((path / "report.json").read_text())
    score_path = require_digest(path / "w1.parquet", rep["outputs"]["w1.parquet"])
    bags_path = require_digest(path / "w1-rr.parquet", rep["outputs"]["w1-rr.parquet"])
    bags = pl.read_parquet(bags_path, columns=["bag_id", "qid", "disjoint_1713", "truth_formula", "spectra"])
    bags = bags.filter("disjoint_1713").drop("disjoint_1713")
    cols = list(dict.fromkeys([*IDENTITY, "formula", "key", "scan_count", "is_true", "forward_v4"]))
    rows = (
        pl.read_parquet(score_path, columns=cols)
        .join(bags.select("bag_id", "qid", "truth_formula"), on=["bag_id", "qid"], validate="m:1")
        .filter(pl.col("formula") == pl.col("truth_formula"))
        .filter(pl.col("is_true").any().over("bag_id") & (~pl.col("is_true")).any().over("bag_id"))
        .sort(["bag_id", "ik14"])
    )
    bags = bags.join(rows.select("bag_id").unique(), on="bag_id", how="semi")
    if len(bags) != LOCKED_W1_BAGS or int(rows["scan_count"].sum()) != LOCKED_W1_SCANS:
        raise ValueError(f"locked W1 scope mismatch: {len(bags)} bags, {int(rows['scan_count'].sum())} scans")
    return rows, bags, receipt.file_digest(path / "report.json")


def _full_w1(data: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load the full sealed W1 evaluation ledger (`351,632` rows, `2,749` bags including all `250` enveda-np-examples)."""
    from casmi.aligned.feedback_contract import require_digest

    path = data / LOCKED_W1
    rep = json.loads((path / "report.json").read_text())
    score_path = require_digest(path / "w1.parquet", rep["outputs"]["w1.parquet"])
    bags_path = require_digest(path / "w1-rr.parquet", rep["outputs"]["w1-rr.parquet"])
    bags = pl.read_parquet(bags_path, columns=["bag_id", "qid", "disjoint_1713", "truth_formula", "spectra"])
    cols = list(dict.fromkeys([*IDENTITY, "formula", "key", "scan_count", "is_true", "forward_v4"]))
    rows = pl.read_parquet(score_path, columns=cols).sort(["bag_id", "ik14"])
    return rows, bags


def _w1_library_map(stage_path: Path, data: Path) -> pl.DataFrame:
    """Deterministic per-bag majority library name (`enveda-np-examples`, `enveda-180`, etc.) from staged spectra."""
    panel = open_staged(stage_path)
    sp = panel.spectra
    inst_bags = panel.rows["bag_id"].to_numpy()[panel.cell_index]
    df = pl.DataFrame({"bag_id": inst_bags, "scan": panel.i_spec}).unique().sort(["bag_id", "scan"])
    df = df.with_columns(pl.Series("lib_id", sp.lib_id[df["scan"].to_numpy()]))
    meta = pl.read_parquet(data / "corpus/spectra_store/meta.parquet", columns=["lib_id", "lib"]).unique()
    return (
        df.group_by("bag_id", maintain_order=True)
        .agg(pl.col("lib_id").mode().sort().first().alias("lib_id"))
        .join(meta, on="lib_id", how="left")
        .select("bag_id", "lib")
    )


def export_v8_unify(arm_tapes: dict[str, pl.DataFrame], export_dir: Path, finish: dict) -> dict:
    """Export clean v8-unify-ready parquets (`w1`, `h1`, `np500`, `sg_right`, `sg_perm`) keyed uniquely on `(qid, ik14)`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "w1": "w1",
        "h1": native_report.H1,
        "np500": native_report.NP500,
        "sg_right": native_report.RIGHT,
        "sg_perm": native_report.PERM,
    }
    outputs = {}
    for dst_name, src_name in mapping.items():
        df = arm_tapes[src_name]
        out_df = df.select(
            pl.col("qid").cast(pl.Int64).alias("qid"),
            pl.col("ik14").cast(pl.String).alias("ik14"),
            pl.col("spec_ll").cast(pl.Float64).alias("fwd_v5_ll"),
            pl.col("bilateral_ll").cast(pl.Float64).alias("fwd_v5_bilat"),
            pl.col("bilateral_ll").cast(pl.Float64).alias("fwd5_ll"),
            pl.col("smooth_log_m").cast(pl.Float64).alias("smooth_log_m"),
            pl.col("mean_unmatched").cast(pl.Float64).alias("mean_unmatched"),
            pl.col("mean_explained").cast(pl.Float64).alias("mean_explained"),
        )
        if out_df.select("qid", "ik14").unique().height != out_df.height:
            raise ValueError(f"export {dst_name}: duplicate (qid, ik14) keys")
        if any("pc_sid" in c.lower() for c in out_df.columns):
            raise ValueError(f"export {dst_name}: forbidden pc_sid column")
        for c in ("fwd_v5_ll", "fwd_v5_bilat", "fwd5_ll", "smooth_log_m", "mean_unmatched", "mean_explained"):
            if out_df[c].is_null().any() or out_df[c].is_nan().any() or out_df[c].is_infinite().any():
                raise ValueError(f"export {dst_name}: non-finite values in {c}")
        dst = export_dir / f"{dst_name}.parquet"
        tmp = dst.with_suffix(".tmp")
        out_df.write_parquet(tmp)
        tmp.replace(dst)
        outputs[f"{dst_name}.parquet"] = {"rows": out_df.height, "digest": receipt.file_digest(dst)}
    manifest = {
        "format": "casmi-forward-v5-v8-unify-export-v1",
        "checkpoint": finish["checkpoint"],
        "guard": finish["guard"],
        "columns": ["qid", "ik14", "fwd_v5_ll", "fwd_v5_bilat", "fwd5_ll", "smooth_log_m", "mean_unmatched", "mean_explained"],
        "files": outputs,
    }
    receipt.write(export_dir / "export_manifest.json", manifest)
    return manifest


def report_all(
    data: Path,
    run_dir: Path,
    score_dir: Path,
    out: Path,
    *,
    export_v8: Path | None = None,
) -> dict:
    seals = native_report.Inputs()
    saved, finish = checked_v5_endpoint(run_dir, data / fit_eval.GUARD)

    # Verify score-tape receipts bind cleanly to `run_dir`'s sealed checkpoint before loading.
    from casmi.aligned.feedback_contract import require_digest

    score_manifest = json.loads((score_dir / "scores.json").read_text())
    if (
        score_manifest.get("format") != SCORE_FORMAT
        or score_manifest.get("binding", {}).get("checkpoint") != finish["checkpoint"]
        or score_manifest.get("binding", {}).get("guard") != finish["guard"]
    ):
        raise ValueError(f"scores.json at {score_dir} does not bind checkpoint {finish['checkpoint']}")

    stock_dir = data / STOCK_SCORES
    stock_tapes = {p: pl.read_parquet(stock_dir / f"{p}.parquet") for p in PANELS}
    arm_tapes = {}
    for p in PANELS:
        marker_path = require_digest(score_dir / f"{p}.json", score_manifest["panels"][p])
        marker = json.loads(marker_path.read_text())
        if marker.get("panel") != p or marker.get("checkpoint") != finish["checkpoint"]:
            raise ValueError(f"panel marker {marker_path} does not match checkpoint {finish['checkpoint']}")
        tape_path = require_digest(score_dir / f"{p}.parquet", marker["output"])
        arm_tapes[p] = pl.read_parquet(tape_path)

    full_w1 = arm_tapes["w1"].height == stock_tapes["w1"].height
    stages, _ = panel_paths(data, seals, full_w1=full_w1)

    # Load exact locked W1, H1, NP500 labels
    w1_rows, w1_bags, _ = _locked_w1(data)
    w1_rows = w1_rows.with_columns(panel=pl.lit("w1"))
    labels_root = data / LABELS
    seal = native_report.read(seals.bind(labels_root / "report.json"))

    metas = {p: _bag_meta(stages[p]) for p in ("w1", native_report.H1, native_report.NP500)}

    def _align(rows: pl.DataFrame, st_df: pl.DataFrame, ar_df: pl.DataFrame, *, subset: bool = False) -> pl.DataFrame:
        st_sel = st_df.select(*IDENTITY, pl.col(scorer.LL).alias("stock"))
        ar_sel = ar_df.select(*IDENTITY, "spec_ll", "bilateral_ll", "smooth_log_m", "mean_unmatched")
        if subset:
            keys_id = rows.select(IDENTITY)
            st_sel = st_sel.join(keys_id, on=IDENTITY, how="semi")
            ar_sel = ar_sel.join(keys_id, on=IDENTITY, how="semi")
        out_df = rows.join(st_sel, on=IDENTITY, how="left", validate="1:1")
        out_df = out_df.join(ar_sel, on=IDENTITY, how="left", validate="1:1")
        if not out_df["stock"].equals(out_df["forward_v4"]):
            raise ValueError("stock scores disagree with signed Forward-v4.0 comparator")
        return out_df

    w1_df = _align(w1_rows, stock_tapes["w1"], arm_tapes["w1"], subset=True)
    panel_dfs = {"w1": (w1_df, w1_bags, True)}

    # If full W1 was scored, also evaluate ALL 250 enveda-np-examples (timsTOF NPs) and full/disjoint W1!
    extra_w1: dict[str, tuple[pl.DataFrame, pl.DataFrame, bool]] = {}
    if full_w1:
        fw_rows, fw_bags = _full_w1(data)
        fw_rows = fw_rows.with_columns(panel=pl.lit("w1"))
        fw_df = _align(fw_rows, stock_tapes["w1"], arm_tapes["w1"], subset=False)
        lib_map = _w1_library_map(stages["w1"], data)
        np_ex_bags = fw_bags.join(lib_map.filter(pl.col("lib") == "enveda-np-examples"), on="bag_id", how="semi")
        np_ex_df = fw_df.join(np_ex_bags.select("bag_id"), on="bag_id", how="semi")
        extra_w1["enveda_np_examples"] = (np_ex_df, np_ex_bags, False)
        np_ex_sf = (
            np_ex_df.join(np_ex_bags.select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
            .filter(pl.col("formula") == pl.col("truth_formula"))
            .filter(pl.col("is_true").any().over("bag_id") & (~pl.col("is_true")).any().over("bag_id"))
            .drop("truth_formula")
        )
        np_ex_sf_bags = np_ex_bags.join(np_ex_sf.select("bag_id").unique(), on="bag_id", how="semi")
        extra_w1["enveda_np_examples_sf"] = (np_ex_sf, np_ex_sf_bags, True)
        disj_bags = fw_bags.filter("disjoint_1713")
        disj_df = fw_df.join(disj_bags.select("bag_id"), on="bag_id", how="semi")
        extra_w1["w1_disjoint_all"] = (disj_df, disj_bags, False)
        extra_w1["w1_all"] = (fw_df, fw_bags, False)

    for p in (native_report.H1, native_report.NP500):
        rows = pl.read_parquet(
            seals.bind(labels_root / f"{p}.parquet", seal["outputs"][f"{p}.parquet"]),
            columns=[*IDENTITY, "formula", "key", "truth_key", "is_true", "forward_v4"],
        )
        bags = pl.read_parquet(
            seals.bind(labels_root / f"{p}-rr.parquet", seal["outputs"][f"{p}-rr.parquet"]),
            columns=["bag_id", "truth_formula"],
        )
        panel_dfs[p] = (_align(rows, stock_tapes[p], arm_tapes[p]), bags, False)

    # Evaluate BOTH spec_ll (c=0) and exact bilateral_ll (c=absence_weight) across all panels + SwapGuard!
    results: dict = {
        "format": REPORT_FORMAT,
        "checkpoint": finish["checkpoint"],
        "stock_sha256": STOCK_SHA,
        "full_w1": full_w1,
        "model": saved["config"]["model"],
        "ema_observation_head": finish.get("ema_observation_head"),
        "score_modes": {},
    }
    for col in ("spec_ll", "bilateral_ll"):
        mode_res = {}
        for pname, (df, bags, comp) in panel_dfs.items():
            mode_res[pname] = {
                "overall": _reduction(df, bags, col, competitive=comp),
                "slices": _slice_reductions(df, bags, metas[pname], col, competitive=comp),
            }
            if not comp:
                sf = (
                    df.join(bags, on="bag_id", validate="m:1")
                    .filter(pl.col("formula") == pl.col("truth_formula"))
                    .filter(pl.col("is_true").any().over("bag_id") & (~pl.col("is_true")).any().over("bag_id"))
                    .drop("truth_formula")
                )
                sf_bags = bags.join(sf.select("bag_id"), on="bag_id", how="semi")
                mode_res[pname]["same_formula"] = _reduction(sf, sf_bags, col, competitive=True)
        for ename, (df, bags, comp) in extra_w1.items():
            mode_res[ename] = _reduction(df, bags, col, competitive=comp)
        # SwapGuard on NP500 table / table_perm using native_report.perm_read
        renamed = {
            k: arm_tapes[k].select(*IDENTITY, pl.col(col).alias(scorer.LL))
            for k in (native_report.RIGHT, native_report.PERM)
        }
        swap, _ = native_report.perm_read(data, renamed, seals, spearman_max=0.25)
        mode_res["swap_guard"] = swap
        results["score_modes"][col] = mode_res

    # Also report stock SwapGuard for direct side-by-side comparison
    stock_swap, _ = native_report.perm_read(
        data, {k: stock_tapes[k] for k in (native_report.RIGHT, native_report.PERM)}, seals, spearman_max=0.25
    )
    results["stock_swap_guard"] = stock_swap

    if export_v8 is not None:
        results["v8_unify_export"] = export_v8_unify(arm_tapes, export_v8, finish)

    receipt.write(out, results)
    # Compact console summary
    for col in ("spec_ll", "bilateral_ll"):
        m = results["score_modes"][col]
        w1 = m["w1"]["overall"]
        np5 = m[native_report.NP500]["overall"]
        h1 = m[native_report.H1]["overall"]
        sg = m["swap_guard"]
        extra_s = ""
        if "enveda_np_examples" in m:
            enp = m["enveda_np_examples"]
            extra_s = f" | NP250={enp['arm_mrr25']:.5f} (d={enp['arm_minus_stock']['delta']:+.5f}, n={enp['bags']})"
        print(
            f"[{col:12s}] W1={w1['arm_mrr25']:.5f} (d={w1['arm_minus_stock']['delta']:+.5f} CI={w1['arm_minus_stock']['ci95']}) | "
            f"NP500={np5['arm_mrr25']:.5f} (d={np5['arm_minus_stock']['delta']:+.5f} CI={np5['arm_minus_stock']['ci95']}) | "
            f"H1={h1['arm_mrr25']:.5f} (d={h1['arm_minus_stock']['delta']:+.5f} CI={h1['arm_minus_stock']['ci95']}){extra_s} | "
            f"SwapGuard perm={sg['np500-table_perm']['mrr_at_25']['forward_v3_ll']:.5f} rho={sg['right_vs_perm']['median_rho']:.4f}",
            flush=True,
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--data", type=Path, default=Path("data"))
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--full-w1", action="store_true", help="Score full 5,737-tile W1 stage (incl. all 250 enveda-np-examples)")
    s.add_argument("--panels", nargs="+", default=list(PANELS), choices=PANELS, help="Subset of panels to score")

    r = sub.add_parser("report")
    r.add_argument("--data", type=Path, default=Path("data"))
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--scores", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--export-v8", type=Path, default=None, help="Export v8-unify-ready parquets to this directory")

    args = p.parse_args()
    data = args.data.resolve()
    if args.cmd == "score":
        score_all(data, args.run.resolve(), args.out.resolve(), args.workers, full_w1=args.full_w1, panels=tuple(args.panels))
    else:
        report_all(
            data,
            args.run.resolve(),
            args.scores.resolve(),
            args.out.resolve(),
            export_v8=args.export_v8.resolve() if args.export_v8 is not None else None,
        )


if __name__ == "__main__":
    main()
