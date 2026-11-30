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
from casmi.e2s.kpack import GatheredStore, PackedSpectra, PackedStore
from casmi.forward.resident_data import SpectrumRows
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from scripts.c2_next.fit import DEFAULT_FORWARD, FORMAT, open_forward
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
    binding["native_packed"] = receipt.file_digest(native.path / "packed.json")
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
    return refs, binding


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
        self.pool = torch.cuda.graph_pool_handle()

    def _runner(self, shape):
        if shape not in self.runners:
            def forward(values):
                features, overflow = self.evidence.measure(values, shape.raw, hits=32)
                return self.model(*features), overflow

            self.runners[shape] = GraphedForward(
                self.model, compiled(forward, variants=1, fullgraph=True), StaticBatch(shape, self.device),
                inference_autocast_dtype(self.device, fp32=False), pool=lambda: self.pool,
            )
        return self.runners[shape]


def to_q_delta(delta, prior_present, weights):
    coeff = dict(zip(weights.names, weights.coef, strict=True))
    slope = coeff["q_gap"] + np.where(prior_present, coeff["pmi_gap"], 0.)
    if np.any(slope <= 0):
        raise ValueError("incumbent q contributions must be positively oriented for this score conversion")
    return delta / slope


def score_panel(panel, candidate, queries, raw, stores, drawings, head, weights):
    names, refs = drawings
    positions = names.search_sorted(candidate["smiles"]).to_numpy()
    if (positions >= len(names)).any() or not names.gather(positions).equals(candidate["smiles"]):
        raise ValueError("held geometry preparation does not contain the exact target spellings")
    slate = (candidate.select("qid").with_row_index("cell").with_columns(drawing=pl.Series(positions))
             .join(queries, on="qid", how="left", validate="m:1", maintain_order="left"))
    if slate["spectra"].null_count():
        raise ValueError("frozen candidate qid does not have a signed scan list")
    supported = refs[positions, 0] >= 0
    slate = slate.filter(supported)
    physical = slate["spectra"].explode(empty_as_null=False).unique().sort().to_numpy().astype(np.int64)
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
    return result, {"rows": len(candidate), "scored": len(result),
                    "physical_scans": len(physical), "tiles": stats}


def open_targets(targets):
    plan = json.loads((targets / "manifest.json").read_text())
    if plan.get("format") != "casmi-c2-next-held-targets-v1":
        raise ValueError("held target tape lacks the frozen scope manifest")
    return plan


def candidate_observations(data, targets, target_plan, name):
    if name == "z_np":
        _, queries, _, candidate = open_z_np(data)
        spectra = check_unsealed(data / "corpus/spectra_store")
        binding = {"plan": Z_PLAN, "proposals": Z_PROPOSALS, "spectrum_files": {
            name: receipt.file_identity(check_unsealed(spectra / name)) for name in SCAN_FILES
        }}
    else:
        candidate = read_target(targets, name, target_plan["outputs"][f"{name}.parquet"])
        queries, spectra, binding = panel_observations(data, name)
    return candidate, queries, spectra, binding


def input_census(data, targets, out, panels):
    target_plan = open_targets(targets)
    report = {}
    with usage.Scope() as scope:
        for name in panels:
            candidate, queries, spectra, _ = candidate_observations(data, targets, target_plan, name)
            counts = candidate.group_by("qid").len().join(queries, on="qid", how="left", validate="1:1")
            if counts["spectra"].null_count():
                raise ValueError("held candidate lacks its signed acquisitions")
            by_scan = counts.explode("spectra", empty_as_null=False)
            scan = by_scan["spectra"].to_numpy()
            peak_off = np.load(spectra / "peak_off.npy", mmap_mode="r", allow_pickle=False)
            if (scan < 0).any() or (scan >= len(peak_off) - 1).any():
                raise ValueError("held score roster has out-of-bounds physical scans")
            peaks = peak_off[scan + 1] - peak_off[scan]
            report[name] = {"queries": len(counts), "rows": len(candidate),
                            "drawings": candidate["smiles"].n_unique(),
                            "scans": int(np.unique(scan).size),
                            "candidate_scans": int(by_scan["len"].sum()),
                            "candidate_peaks": int(by_scan["len"].to_numpy() @ peaks)}
        receipt.write(out, {"format": "casmi-c2-next-held-census-v1", "panels": report, "usage": scope.report()})


def prepare_geometry(data, targets, out, panels):
    """Resolve held drawings on CPU against the shared graph stores."""
    target_plan = open_targets(targets)
    names = []
    with usage.Scope() as scope:
        for name in panels:
            candidate, _, _, _ = candidate_observations(data, targets, target_plan, name)
            names.append(candidate["smiles"].unique())
        names = pl.concat(names).unique().sort()
        native = PackedStore(check_unsealed(data / "e2s/kmine2/packed"))
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            raise FileExistsError(out)
        workers = min(4, grant())
        print(json.dumps({"unique_drawings": len(names), "panels": panels}), flush=True)
        with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
            stage = Path(temp)
            refs, binding = drawing_groups(native, names, stage, workers)
            mapping = stage / "drawings.parquet"
            names.to_frame().with_columns(store=pl.Series(refs[:, 0]), row=pl.Series(refs[:, 1])).write_parquet(mapping)
            receipt.write(stage / "manifest.json", {
                "format": "casmi-c2-next-held-geometry-v1", "targets": receipt.file_digest(targets / "manifest.json"),
                "panels": list(panels), "binding": binding, "drawing_map": receipt.file_digest(mapping),
                "drawings": len(refs), "unsupported": int((refs[:, 0] < 0).sum()),
                "usage": scope.report(),
            })
            stage.rename(out)


def open_geometry(data, targets, root, panels):
    info = json.loads((root / "manifest.json").read_text())
    if (info.get("format") != "casmi-c2-next-held-geometry-v1"
            or info.get("targets") != receipt.file_digest(targets / "manifest.json")
            or set(panels) - set(info["panels"])):
        raise ValueError("held geometry does not address the frozen targets")
    binding = info["binding"]
    packed = check_unsealed(data / "e2s/kmine2/packed")
    require_digest(packed / "packed.json", binding["native_packed"])
    stores = [PackedStore(packed)]
    drawings = pl.read_parquet(require_digest(root / "drawings.parquet", info["drawing_map"]))
    names = drawings["smiles"]
    if not names.is_sorted() or names.n_unique() != len(drawings):
        raise ValueError("held geometry map must identify each distinct spelling once in sorted order")
    refs = drawings.select("store", "row").to_numpy().copy()
    if "cache" in binding:
        cache = mol_cache()
        if cache.generation() != binding["cache"]["generation"] or str(cache.root.resolve()) != binding["cache"]["root"]:
            raise ValueError("shared held graph store was replaced")
        rows = refs[:, 0] == len(stores)
        used, compact = np.unique(refs[rows, 1], return_inverse=True)
        stores.append(GatheredStore(MolStore(cache), used))
        refs[rows, 1] = compact
    repaired_files = {}
    if "repair" in binding:
        repaired = check_unsealed(root / "exact-geometry")
        repaired_files = {path.name: receipt.file_identity(path) for path in sorted(repaired.iterdir())}
        stores.append(PackedStore(repaired))
    return stores, (names, refs), repaired_files


def score_receipt(out, binding):
    plan = out / "plan.json"
    if (out / "manifest.json").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    if plan.exists():
        if json.loads(plan.read_text()) != binding:
            raise ValueError("held scoring resume changed its endpoint, geometry or panels")
    else:
        receipt.write(plan, binding)


def selected_endpoint(fit, yielded):
    state_path = check_unsealed(fit / "best.pt")
    if yielded:
        source = check_unsealed(fit / "last.pt")
        latest = torch.load(source, weights_only=True, map_location="cpu")
        selected = {"format": FORMAT, "endpoint": "yielded_tranche", "binding": latest["binding"],
                    "history": latest["history"], "checkpoint": receipt.file_digest(state_path)}
    else:
        source = check_unsealed(fit / "result.json")
        selected = json.loads(source.read_text())
        if selected["endpoint"] != "validation_plateau":
            raise ValueError("expected the plateau receipt or explicit --yielded-fit")
    require_digest(state_path, selected["checkpoint"])
    state = torch.load(state_path, weights_only=True, map_location="cpu")
    best = min(selected["history"], key=lambda row: row["held_loss"])
    if (state["format"] != FORMAT or selected["format"] != FORMAT or state["binding"] != selected["binding"]
            or state["epoch"] != best["epoch"]):
        raise ValueError("selected endpoint lacks the signed V4 fit binding")
    return state, {"endpoint": selected["endpoint"], "selection": receipt.file_digest(source),
                   "checkpoint": selected["checkpoint"], "epoch": state["epoch"]}


def run(data, targets, geometry, fit, forward, out, panels, *, yielded=False):
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("held scoring requires a GPU through mlq and gpuscope")
    target_plan = open_targets(targets)
    state, selection = selected_endpoint(fit, yielded)
    device = torch.device("cuda")
    raw_law, stamp = open_forward(forward, device)
    if stamp != state["binding"]["forward"]:
        raise ValueError("deployment Forward model differs from fit")
    head = DecisionHead().to(device).eval()
    head.load_state_dict(state["head"], strict=True)
    runner = OrderedTiles(raw_law, head, device)
    weights = Weights.load(bound(data / WEIGHT_FILE, WEIGHTS_SHA))
    stores, drawings, repaired_files = open_geometry(data, targets, geometry, panels)
    job = {"selected": selection,
           "inputs": receipt.file_digest(targets / "manifest.json"),
           "geometry": receipt.file_digest(geometry / "manifest.json"),
           "repaired_files": repaired_files, "source": receipt.file_digest(Path(__file__)),
           "reader": receipt.file_digest(Path(type(raw_law).forward.__code__.co_filename)),
           "fit_reader": state["binding"]["reader"], "device": torch.cuda.get_device_name(device),
           "requested_panels": list(panels)}
    score_receipt(out, job)
    timer = time.monotonic()
    store, last_path = None, None
    report = {}
    with usage.Scope() as scope, torch.inference_mode():
        for name in panels:
            path = out / f"{name}.parquet"
            progress = out / f"{name}.json"
            if progress.exists():
                report[name] = json.loads(progress.read_text())
                require_digest(path, report[name]["output"])
                continue
            start = time.monotonic()
            print(json.dumps({"panel": name, "event": "held_score"}), flush=True)
            candidate, queries, spectra, binding = candidate_observations(data, targets, target_plan, name)
            if spectra != last_path:
                store, last_path = SpectrumStore(spectra), spectra
            result, stats = score_panel(name, candidate, queries, store, stores, drawings, runner, weights)
            tmp = path.with_suffix(".tmp")
            result.write_parquet(tmp)
            tmp.replace(path)
            report[name] = {**binding, **stats, "output": receipt.file_digest(path),
                            "wall_s": time.monotonic() - start}
            receipt.write(progress, report[name])
        receipt.write(out / "manifest.json", {
            "format": "casmi-c2-next-held-q-v1", **job, "panels": report,
            "wall_s": time.monotonic() - timer, "scoring_s": sum(x["wall_s"] for x in report.values()),
            "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--forward", default=DEFAULT_FORWARD, type=Path)
    for name in ("targets", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--fit", type=Path)
    job.add_argument("--yielded-fit", type=Path)
    job.add_argument("--input-census", action="store_true")
    job.add_argument("--prepare-geometry", action="store_true")
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--panel", choices=(*PANELS, "z_np"), action="append")
    args = parser.parse_args()
    data, targets, out = map(check_unsealed, (args.data, args.targets, args.out))
    panels = args.panel or (*PANELS, "z_np")
    if args.input_census:
        input_census(data, targets, out, panels)
    elif args.prepare_geometry:
        prepare_geometry(data, targets, out, panels)
    else:
        if args.geometry is None:
            parser.error("--fit requires --geometry from --prepare-geometry")
        run(data, targets, check_unsealed(args.geometry), check_unsealed(args.fit or args.yielded_fit),
            check_unsealed(args.forward), out, panels, yielded=args.yielded_fit is not None)


if __name__ == "__main__":
    main()
