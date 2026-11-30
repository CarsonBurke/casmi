"""Score a signed V4 teacher slate with the stock Forward-v4.0 likelihood."""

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
from casmi.aligned.feedback_contract import require_digest
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.e2s.kpack import GatheredStore, PackedSpectra, PackedStore, _copy_rows
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import training_device
from scripts.forward_v3.peak_features import PeakFeatureSidecar
from scripts.specworld.anchor_fragment_reader import SERVED_PEAKS, single_caps
from scripts.specworld.forward_parity_fragment_reader import CHECKPOINT, ForwardTiles
from scripts.specworld.forward_v4_fold import ARCHIVED_INPUTS
from scripts.specworld.pack_fragment_reader_overflow import ROSTER_ROOT, sealed_roster_fold
from scripts.specworld.physics_data import AUDIT, FIT_FEATURES, FORWARD_CHECKPOINT, open_signed_fit
from scripts.specworld.prepare_fragment_reader_drawings import native_drawings
from scripts.specworld.score_fragment_reader import TILE_CAPS
from scripts.specworld.score_union_physics_v5 import _physical_stamps
from scripts.specworld.train_v4_fragment_reader import ROSTER_SHA256
from scripts.specworld.union_native_stock import _stock_endpoint
from scripts.specworld.union_spectrum_views import CONDITIONS

FORMAT = "casmi-c2-next-forward-teacher-v1"
KEYS = ("qid", "metric_key")
IDENTITY = (*KEYS, "formula", "smiles")
OWNER_BLOCK = 2048
TRUTH_DRAWINGS = {"bytes": 18689694, "sha256": "31044efea4b0170fecc6566dd93699b0c382f4fe6132e77d6965910e0511f765"}


def read_slate(path: Path, digest: str) -> tuple[pl.DataFrame, dict]:
    path = check_unsealed(path)
    stamp = receipt.file_digest(path)
    if stamp["sha256"] != digest:
        raise ValueError("the Forward teacher slate differs from the registered slate")
    slate = pl.read_parquet(path, columns=list(IDENTITY))
    if (slate.schema != {"qid": pl.Int64, "metric_key": pl.String, "formula": pl.String, "smiles": pl.String}
            or slate.is_empty() or any(slate.null_count().row(0)) or slate["qid"].min() < 0
            or not slate["metric_key"].str.contains(r"^[A-Z]{14}$").all()
            or not (slate["formula"].str.len_bytes() > 0).all() or not (slate["smiles"].str.len_bytes() > 0).all()
            or slate.select(KEYS).is_duplicated().any()):
        raise ValueError("expected one exact drawing per owner and metric key")
    return slate.sort(KEYS), stamp


def admit_slate(slate: pl.DataFrame, source, roster: Path, fold: int) -> tuple[pl.DataFrame, dict]:
    root, root_binding = sealed_roster_fold(roster, fold)
    if root_binding["sha256"] != ROSTER_SHA256:
        raise ValueError("the Forward teacher requires the registered V4 proposal root")
    manifest_path = check_unsealed(roster / "manifest.json")
    manifest = json.loads(manifest_path.read_text())

    def table(name: str) -> Path:
        return require_digest(check_unsealed(roster / name), manifest["outputs"][name])

    owners = pl.read_parquet(table("owners.parquet"), columns=["qid", "truth_key", "formula"])
    chosen = slate.select("qid").unique()
    labels = owners.join(chosen, on="qid", how="semi")
    if not labels.height == chosen.height:
        raise ValueError("a teacher owner is absent from its signed fold")
    truth = labels.join(source.members.select(qid="mol_id", metric_key="key", row="row", spectra="spectra",
                                              formula="formula"),
                        left_on=["qid", "truth_key", "formula"], right_on=["qid", "metric_key", "formula"],
                        how="left", validate="1:1").rename({"truth_key": "metric_key"})
    if truth["row"].null_count():
        raise ValueError("a signed teacher truth disagrees with its physical V4 owner")
    mapping = require_digest(check_unsealed(source.packed.parent / "smiles.parquet"), TRUTH_DRAWINGS)
    spellings = (pl.scan_parquet(mapping).select("row", "smiles")
                 .join(truth.select("row").unique().lazy(), on="row", how="semi").collect(engine="streaming"))
    truth = truth.join(spellings, on="row", how="left", validate="m:1")
    if truth["smiles"].null_count() or truth.join(slate, on=IDENTITY, how="anti").height:
        raise ValueError("the teacher slate is missing a signed physical truth spelling")

    rivals = slate.join(truth.select(KEYS), on=KEYS, how="anti")
    if not rivals.is_empty():
        offered = (pl.scan_parquet(table("negatives.parquet")).select(IDENTITY)
                   .join(rivals.select(KEYS).lazy(), on=KEYS, how="semi"))
        if rivals.lazy().join(offered, on=IDENTITY, how="anti").collect(engine="streaming").height:
            raise ValueError("a teacher rival is absent from the exact signed same-formula offers")

    cells = (slate.join(truth.select(*KEYS, "row"), on=KEYS, how="left", validate="1:1", maintain_order="left")
             .join(truth.select("qid", "spectra"), on="qid", how="left", validate="m:1", maintain_order="left"))
    return cells, {"root": root_binding, "fold": root["parts"][fold]["manifest"],
                   "truth_drawings": TRUTH_DRAWINGS}


def drawing_rows(cells: pl.DataFrame, native: PackedStore, workers: int):
    """Resolve each literal once and keep the native V4 truth drawing by physical ordinal."""
    proposals = cells["row"].is_null().to_numpy()
    names = cells.filter(proposals)["smiles"].unique().sort()
    stores = [native]
    binding: dict = {}
    bank = np.zeros(len(cells), np.int8)
    rows = cells["row"].fill_null(-1).to_numpy().copy()
    if len(names):
        matched, binding["native_drawings"] = native_drawings(native, names)
        matched = matched.copy()
        missing = matched < 0
        if missing.any():
            cache = mol_cache()
            generation = cache.generation()
            cached = cache.rows(names.filter(missing), workers=workers)
            if (cached < 0).any() or cache.generation() != generation:
                raise ValueError("the shared geometry cache failed to resolve the exact slate")
            stores.append(GatheredStore(MolStore(cache), cached))
            matched[missing] = np.arange(len(cached))
            binding["cache"] = {"path": str(cache.root.resolve()), "generation": generation, "drawings": len(cached)}
        ids = names.search_sorted(cells.filter(proposals)["smiles"]).to_numpy()
        rows[proposals], bank[proposals] = matched[ids], missing[ids]
    for i, store in enumerate(stores):
        active = rows[bank == i]
        if ((active < 0) | (active >= len(store))).any() or (store.status[active] > 1).any():
            raise ValueError("a signed teacher drawing has no usable stock Forward geometry")
    return stores, bank, rows, binding


def compact_native(spectra: PackedSpectra, sidecar, scans: np.ndarray) -> PackedSpectra:
    """Gather distinct physical rows without recomputing any peaks or changing scan conditions."""
    if (not len(scans) or scans[0] < 0 or scans[-1] >= len(spectra.kept)
            or (scans[1:] <= scans[:-1]).any() or not spectra.kept[scans].all()):
        raise ValueError("Forward requires ascending distinct signed physical acquisition ordinals")
    counts = spectra.off[scans + 1] - spectra.off[scans]
    if (np.any((counts < 1) | (counts > SERVED_PEAKS))
            or not np.array_equal(counts, sidecar.off[scans + 1] - sidecar.off[scans])):
        raise ValueError("the stock Forward peak features do not cover the exact measured scans")
    offsets = np.r_[0, counts.cumsum(dtype=np.int64)]
    mz = np.empty(offsets[-1], np.float64)
    w = np.empty(offsets[-1], np.float32)
    features = np.empty((offsets[-1], N_PEAK_FEATURES), np.float32)
    for dst, live in ((mz, spectra.mz), (w, spectra.w)):
        _copy_rows(dst, np.asarray(live), spectra.off, scans, 1)
    sidecar.copy(features, scans, counts)
    return PackedSpectra(mz=mz, w=w, off=offsets, feat=features, kept=np.ones(len(scans), bool),
                         **{name: getattr(spectra, name)[scans] for name in CONDITIONS})


def open_fit_spectra(audit_path: Path) -> tuple[PackedSpectra, PeakFeatureSidecar, dict]:
    """Open the unchanged feature outputs the checkpoint consumed, using its archived file identities."""
    layout = json.loads(audit_path.read_text())["fit_binding"]["layout"]
    packed_path = check_unsealed(Path(layout["spectra"]))
    _physical_stamps(packed_path, layout["spectrum_files"], {p.name for p in packed_path.glob("*.npy")})
    spectra = PackedSpectra.load(packed_path)
    manifest = check_unsealed(FIT_FEATURES)
    binding = receipt.file_digest(manifest)
    spec = json.loads(manifest.read_text())
    if (binding["sha256"] != ARCHIVED_INPUTS["fit_peak_features"] or spec["packed_path"] != str(packed_path)
            or spec["width"] != N_PEAK_FEATURES or spec["physical_scans"] != len(spectra.kept)):
        raise ValueError("the native14 feature archive differs from the registered Forward fit")
    _physical_stamps(manifest.parent, spec["output_stamps"], {"off.npy", "feat.npy"})
    off, features = (np.load(manifest.parent / name, mmap_mode="r", allow_pickle=False)
                     for name in ("off.npy", "feat.npy"))
    if (off.shape != spectra.off.shape or off.dtype != np.int64 or off[0] != 0 or off[-1] != spec["peaks"]
            or features.dtype != np.float32 or features.shape != (off[-1], N_PEAK_FEATURES)):
        raise ValueError("the Forward peak feature archive contradicts its sealed layout")
    return spectra, PeakFeatureSidecar(off, features, binding), layout["spectrum_files"]


def owner_blocks(cells: pl.DataFrame, width: int = OWNER_BLOCK):
    """Bound host staging by owner count without splitting an owner's acquisitions."""
    qid = cells["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1, len(qid)]
    for group in range(0, len(starts) - 1, width):
        yield int(starts[group]), int(starts[min(group + width, len(starts) - 1)])


def score_cells(cells, stores, bank, rows, spectra, sidecar, runner):
    values = np.empty(len(cells), np.float64)
    counters = dict(instances=0, unique_scans=0, tiles=0, split_tiles=0)
    started = time.monotonic()
    for lo, hi in owner_blocks(cells):
        bag = cells.slice(lo, hi - lo)["spectra"]
        widths = bag.list.len().to_numpy()
        scans, slots = np.unique(bag.explode(empty_as_null=False).to_numpy(), return_inverse=True)
        packed = compact_native(spectra, sidecar, scans)
        cell = np.repeat(np.arange(len(bag)), widths)
        terms = np.repeat(rows[lo:hi], widths)
        origin = np.repeat(bank[lo:hi], widths)
        total = np.zeros(len(bag), np.float64)
        for i, store in enumerate(stores):
            keep = origin == i
            if keep.any():
                ll, work = runner.score(store, packed, None, terms[keep], slots[keep])
                total += np.bincount(cell[keep], weights=ll, minlength=len(bag))
                for key, value in work.items():
                    counters[key] += value
        values[lo:hi] = total
        counters["instances"] += len(terms)
        counters["unique_scans"] += len(scans)
        print(json.dumps({"cells": hi, "cells_total": len(cells), "elapsed_s": time.monotonic() - started, **counters}),
              flush=True)
    if not np.isfinite(values).all():
        raise ValueError("missing or nonfinite Forward teacher scores")
    return cells.select(*KEYS).with_columns(score=pl.Series(values)), counters


def score(slate_path: Path, slate_sha256: str, fold: int, out: Path):
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("Forward teacher scoring requires mlq and gpuscope")
    out = check_unsealed(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    use_expandable_segments()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "forward"
        stage.mkdir()
        slate, slate_binding = read_slate(slate_path, slate_sha256)
        source = open_signed_fit(read_peak_features=False)
        cells, role_binding = admit_slate(slate, source, check_unsealed(ROSTER_ROOT / f"fold-{fold}"), fold)
        native = PackedStore(check_unsealed(source.packed))
        stores, bank, rows, drawings = drawing_rows(cells, native, workers=min(4, grant()))

        audit_path = check_unsealed(AUDIT)
        spectra, sidecar, spectrum_binding = open_fit_spectra(audit_path)
        used_scan = cells.select("qid", "spectra").unique("qid")["spectra"].explode(empty_as_null=False).to_numpy()
        packed_counts = spectra.off[used_scan + 1] - spectra.off[used_scan]
        raw_counts = source.raw.peak_off[used_scan + 1] - source.raw.peak_off[used_scan]
        if not np.array_equal(packed_counts, np.minimum(raw_counts, SERVED_PEAKS)):
            raise ValueError("the signed acquisitions use a different retained-peak limit than Forward-v4.0")

        checkpoint_path = check_unsealed(CHECKPOINT)
        model_type, saved, finish, release, _ = _stock_endpoint(
            check_unsealed(Path("data")), checkpoint_path, audit_path, "forward-v4.0",
        )
        checkpoint = finish["checkpoint"]
        config = saved["config"]
        if (checkpoint["sha256"] != FORWARD_CHECKPOINT
                or tuple(config["adducts"]) != tuple(source.raw.adducts.names)
                or config["fit_peak_features"] != sidecar.digest):
            raise ValueError("the native teacher endpoint differs from the registered Forward-v4.0 input law")
        use_blocking_sync()
        device = training_device()
        net = model_type(ForwardConfig(**config["model"])).to(device).eval()
        net.load_state_dict(saved["weights"], strict=True)
        references = [(store, np.unique(rows[bank == i])) for i, store in enumerate(stores)]
        caps = np.maximum(TILE_CAPS, single_caps(references, spectra))
        runner = ForwardTiles(net, device, caps)
        with torch.inference_mode():
            values, counters = score_cells(cells, stores, bank, rows, spectra, sidecar, runner)
        output = stage / "forward.parquet"
        values.write_parquet(output)
        manifest = {
            "format": FORMAT, "fold": fold, "producer": "Forward-v4.0", "zero_exposure": True,
            "matching_law": "monoisotopic",
            "slate": slate_binding, "checkpoint": checkpoint, "stock_release": receipt.file_digest(release),
            "roles": role_binding, "fit": source.binding, "drawings": drawings,
            "peak_features": sidecar.digest, "packed_spectra": spectrum_binding,
            "owners": cells["qid"].n_unique(), "cells": len(cells), "peak_limit": SERVED_PEAKS,
            "counters": counters, "vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "output": receipt.file_digest(output), "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--slate", type=Path, required=True)
    parser.add_argument("--slate-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score(args.slate, args.slate_sha256, args.fold, args.out)


if __name__ == "__main__":
    main()
