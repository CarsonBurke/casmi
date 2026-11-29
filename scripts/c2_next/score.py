"""Score the selected final-order head on frozen, blind writer slot rows."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.absent.slotfill import Weights
from casmi.aligned.feedback_contract import require_digest
from casmi.c2_next.reader import DecisionHead
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.device import inference_autocast_dtype
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.resident_data import SpectrumRows
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from scripts.c2_next.fit import DEFAULT_FORWARD, FORMAT, HITS, open_forward
from scripts.c2_next.replay import KEYS, LANES, PANEL_RUN, PANELS, WEIGHT_FILE, WEIGHTS_SHA, bound, inputs
from scripts.c2_next.z_np import PLAN as Z_PLAN
from scripts.c2_next.z_np import PROPOSALS as Z_PROPOSALS
from scripts.c2_next.z_np import opens as open_z_np
from scripts.specworld.prepare_fragment_reader_drawings import exact_proposal_repairs, native_drawings
from scripts.specworld.score_fragment_reader import ScoringTiles

W1_SCANS_SHA = "033b8a4aa304d5e780deeee1baf44b051bedcf6147350ec44c7b8bf967fead0e"
H1_PLAN_SHA = "1cb951db148dda3d9a38ba993d8a9c1cd7ceb5db706d52e9d3e98ceb23df1dbf"
NP500_PLAN_SHA = "d8f16dc086a0bae47976b2b1b82af536a24062f416c6e750aa991fcc872e1863"
SCAN_FILES = ("adducts.txt", "ce.npy", "intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy")


def panel_observations(data, panel):
    source = data / PANEL_RUN
    if panel in LANES:
        root = source / "w1-full-acquisition"
        plan_path = bound(root / "manifest.json", W1_SCANS_SHA)
        plan = json.loads(plan_path.read_text())
        queries = bound(root / "queries.parquet", plan["outputs"]["queries.parquet"])
        spectra = check_unsealed(Path(plan["query_store"]))
        files = {name: receipt.file_identity(check_unsealed(spectra / name)) for name in SCAN_FILES}
    else:
        root = source / ("h1" if panel == "h1" else "np500-right")
        plan_path = bound(root / "plan.json", H1_PLAN_SHA if panel == "h1" else NP500_PLAN_SHA)
        plan = json.loads(plan_path.read_text())
        queries = inputs(data, panel).queries
        spectra = check_unsealed(Path(plan["spectra"]))
        files = {name: plan["inputs"][str(check_unsealed(spectra / name))] for name in SCAN_FILES}
        for name, identity in files.items():
            require_digest(check_unsealed(spectra / name), identity)
    rows = pl.read_parquet(queries, columns=["qid", "spectra"]).cast({"qid": pl.Int64})
    if rows["qid"].n_unique() != len(rows) or rows["spectra"].list.len().min() < 1:
        raise ValueError("every held owner must have an exact signed acquisition bag")
    return rows, spectra, {"query_plan": receipt.file_digest(plan_path), "queries": receipt.file_digest(queries),
                           "spectrum_files": files}


def read_target(root, name, stamp):
    path = require_digest(check_unsealed(root / f"{name}.parquet"), stamp)
    data = pl.read_parquet(path).sort(KEYS)
    if data.select(KEYS).is_duplicated().any() or data["q"].null_count() or not data["q"].is_finite().all():
        raise ValueError("expected unique finite-q target rows")
    return data


def drawing_groups(native, names, work, workers):
    local, binding = native_drawings(native, names)
    refs = np.column_stack((np.zeros(len(names), np.int64), local))
    missing = local < 0
    stores = [native]
    if missing.any():
        cache = mol_cache()
        generation = cache.generation()
        found = cache.rows(names.filter(missing), workers=workers)
        if (found < 0).any() or cache.generation() != generation:
            raise ValueError("holdout geometry cache changed during drawing resolution")
        refs[missing, 0], refs[missing, 1] = 1, found
        stores.append(MolStore(cache))
        binding["cache"] = {"root": str(cache.root.resolve()), "generation": generation}
    status = np.empty(len(names), np.int8)
    for i, store in enumerate(stores):
        is_source = refs[:, 0] == i
        status[is_source] = store.status[refs[is_source, 1]]
    repair = status == 1
    if repair.any():
        exact, custody = exact_proposal_repairs(work / "exact-geometry", names.filter(repair), stores, refs[repair], workers)
        refs[repair, 0], refs[repair, 1] = len(stores), np.arange(repair.sum())
        stores.append(exact)
        binding["repair"] = custody
    refs[status > 1] = -1
    return stores, refs, binding


def full_spectra(raw, physical):
    if len(physical) == 0 or (physical < 0).any() or (physical >= len(raw)).any():
        raise ValueError("invalid physical scan IDs")
    peaks = raw.peak_off[physical + 1] - raw.peak_off[physical]
    result = PackedSpectra.build(SpectrumRows(raw, physical), max_peaks=int(peaks.max()), features=True)
    if not np.array_equal(np.diff(result.off), peaks) or not result.kept.all():
        raise ValueError("a held acquisition was truncated or lacked complete input metadata")
    return result


class OrderedTiles(ScoringTiles):
    annotated = False

    def __init__(self, evidence, head, device):
        super().__init__(head, device)
        self.evidence = evidence

    def _runner(self, shape):
        if shape not in self.runners:
            def forward(values):
                delta = self.model(*self.evidence(values, shape.raw, HITS))
                return delta, torch.zeros((), device=delta.device, dtype=torch.int32)

            self.runners[shape] = GraphedForward(
                self.model, compiled(forward, variants=1, fullgraph=True), StaticBatch(shape, self.device),
                inference_autocast_dtype(self.device, fp32=False),
            )
        return self.runners[shape]


def to_q_delta(delta, prior_present, weights):
    coeff = dict(zip(weights.names, weights.coef, strict=True))
    slope = coeff["q_gap"] + np.where(prior_present, coeff["pmi_gap"], 0.)
    if np.any(slope <= 0):
        raise ValueError("incumbent q contributions must be positively oriented for this score conversion")
    return delta / slope


def score_panel(panel, candidate, queries, raw, native, head, weights, work, workers):
    drawings = candidate["smiles"].unique().sort()
    stores, refs, binding = drawing_groups(native, drawings, work, workers)
    names = drawings.to_frame().with_row_index("drawing")
    slate = (candidate.with_row_index("cell").join(names, on="smiles", validate="m:1", maintain_order="left")
             .join(queries, on="qid", how="left", validate="m:1", maintain_order="left"))
    if slate["spectra"].null_count():
        raise ValueError("frozen candidate qid does not have a signed scan list")
    positions = slate["drawing"].to_numpy()
    supported = refs[positions, 0] >= 0
    slate = slate.filter(supported)
    physical = slate["spectra"].explode().unique().sort().to_numpy().astype(np.int64)
    packed = full_spectra(raw, physical)
    total = np.zeros(len(candidate), np.float64)
    stats = []
    for i, store in enumerate(stores):
        at = refs[slate["drawing"].to_numpy(), 0] == i
        if not at.any():
            continue
        expanded = slate.filter(at).select("cell", "drawing", "spectra").explode("spectra", empty_as_null=False)
        mol = refs[expanded["drawing"].to_numpy(), 1]
        scans = np.searchsorted(physical, expanded["spectra"].to_numpy())
        order = np.lexsort((scans, mol))
        result, timing = head.score(store, packed, None, mol[order], scans[order])
        total += np.bincount(expanded["cell"].to_numpy()[order], weights=result, minlength=len(total))
        stats.append({"acquisitions": len(result), **timing})
        print(json.dumps({"panel": panel, "draw_store": i, **stats[-1]}), flush=True)
    supported_rows = candidate.filter(supported)
    delta = pl.Series("delta", total[supported])
    centered = (supported_rows.select(*KEYS, "prior").with_columns(delta)
                .with_columns(pl.col("delta") - pl.col("delta").mean().over("qid")))
    result = centered.select(KEYS).with_columns(q_delta=pl.Series(to_q_delta(
        centered["delta"].to_numpy(), centered["prior"].is_not_null().to_numpy(), weights,
    )))
    return result, {"rows": len(candidate), "scored": len(result), "drawings": binding,
                    "physical_scans": len(physical), "tiles": stats}


def run(data, targets, fit, forward, out, panels):
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("held scoring requires a GPU through mlq and gpuscope")
    target_plan = json.loads((targets / "manifest.json").read_text())
    if target_plan.get("format") != "casmi-c2-next-held-targets-v1":
        raise ValueError("held target tape lacks the frozen scope manifest")
    state_path = fit / "best.pt"
    selected = json.loads((fit / "result.json").read_text())
    if selected["endpoint"] != "validation_plateau" or selected["format"] != FORMAT:
        raise ValueError("held scoring requires a plateau-selected final-order head")
    require_digest(state_path, selected["checkpoint"])
    state = torch.load(state_path, weights_only=True, map_location="cpu")
    if state["format"] != FORMAT or state["binding"] != selected["binding"]:
        raise ValueError("selected endpoint lacks the signed V4 fit binding")
    device = torch.device("cuda")
    raw_law, stamp = open_forward(forward, device)
    if stamp != selected["binding"]["forward"]:
        raise ValueError("deployment Forward model differs from fit")
    head = DecisionHead().to(device).eval()
    head.load_state_dict(state["head"], strict=True)
    runner = OrderedTiles(raw_law, head, device)
    weights = Weights.load(bound(data / WEIGHT_FILE, WEIGHTS_SHA))
    native = PackedStore(check_unsealed(data / "e2s/kmine2/packed"))
    workers = min(4, grant())
    out.mkdir(parents=True, exist_ok=False)
    timer = time.monotonic()
    store, last_path = None, None
    report = {}
    with usage.Scope() as scope, torch.inference_mode():
        for name in panels:
            if name == "z_np":
                _, queries, _, candidate = open_z_np(data)
                spectra = check_unsealed(data / "corpus/spectra_store")
                binding = {"plan": Z_PLAN, "proposals": Z_PROPOSALS}
            else:
                candidate = read_target(targets, name, target_plan["outputs"][f"{name}.parquet"])
                queries, spectra, binding = panel_observations(data, name)
            if spectra != last_path:
                store, last_path = SpectrumStore(spectra), spectra
            with TemporaryDirectory(prefix=f".{name}-", dir=out) as work:
                result, stats = score_panel(name, candidate, queries, store, native, runner, weights, Path(work), workers)
            path = out / f"{name}.parquet"
            result.write_parquet(path)
            report[name] = {**binding, **stats, "output": receipt.file_digest(path)}
        receipt.write(out / "manifest.json", {
            "format": "casmi-c2-next-held-q-v1", "selected": receipt.file_digest(fit / "result.json"),
            "inputs": receipt.file_digest(targets / "manifest.json"), "panels": report,
            "device": torch.cuda.get_device_name(device), "wall_s": time.monotonic() - timer,
            "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--forward", default=DEFAULT_FORWARD, type=Path)
    for name in ("targets", "fit", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--panel", choices=(*PANELS, "z_np"), action="append")
    args = parser.parse_args()
    run(*(check_unsealed(getattr(args, name)) for name in ("data", "targets", "fit", "forward", "out")),
        args.panel or (*PANELS, "z_np"))


if __name__ == "__main__":
    main()
