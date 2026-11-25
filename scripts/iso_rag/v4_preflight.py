"""Project the signed wide donor packs through the Omni V4 copy embargo and test CPU input wiring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.disk import clone
from casmi.isoformer.data import load_kmine2_splits, pack_unit_batches
from casmi.isoformer.library_data import LibrarySidecar
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.isoformer.stage3 import stage3_binding
from casmi.isoformer.stage3_data import Stage3BagDataset, load_stage3_splits, transfer_s3_meta
from casmi.isoformer.train_s3 import _s3_geometry
from casmi.omni.data import unit_keys
from casmi.omni.startup import file_identity

NATIVE = Path("tmp/iso_unified_20261124/lists-s3-strict")
WIDE = Path("tmp/iso_rag_20261125/wide-donors")
ORIGINAL = Path("tmp/iso_rag_20261124")
V4 = Path("tmp/omni_np_v4_20261125")


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def verified(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"signed source differs from {path}")
    return path


def signed_table(spec: Path, role: str) -> Path:
    row = read(spec)["tables"][role]
    return verified(spec.parent / row["path"], row["digest"])


def embargo(spec: Path, v4_spec: Path) -> tuple[np.ndarray, pl.Series, Path]:
    """Check the V4 copy rows and the R25 fit use the same physical scan IDs."""
    native, v4 = read(spec), read(v4_spec)
    packed = spec.parent / native["stores"]["packed"]["path"]
    for name, expected in v4["layout"]["spectrum_files"].items():
        if file_identity(packed / name) != expected:
            raise ValueError(f"V4 copy embargo addresses other packed scans: {name}")
    scans = verified(v4_spec.with_name("blocked-copy-scans.npy"), v4["outputs"]["blocked-copy-scans.npy"])
    keys = verified(v4_spec.with_name("blocked-keys.parquet"), v4["outputs"]["blocked-keys.parquet"])
    prior = native["blocked_fit_bags"]
    return (np.load(scans, mmap_mode="r", allow_pickle=False),
            pl.read_parquet(keys, columns=["metric_key"])["metric_key"],
            verified(spec.parent / prior["path"], prior["digest"]))


def embargoed_rows(frame: pl.DataFrame, physical: str, scans: np.ndarray, keys: pl.Series) -> pl.DataFrame:
    return frame.filter(
        pl.col(physical).is_in(pl.Series(scans, dtype=frame.schema[physical]).implode())
        | pl.col("key").is_in(keys.implode())
    )


def fit_guard(fit: Path, scans: np.ndarray, keys: pl.Series, original: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    bags = pl.read_parquet(signed_table(fit, "bags"), columns=["bag_id", "spectra", "truth_key"])
    prior = pl.read_parquet(original, columns=["bag_id"])
    new = (bags.join(prior, on="bag_id", how="anti")
           .select("bag_id", "spectra", key="truth_key").explode("spectra", empty_as_null=False))
    hits = embargoed_rows(new, "spectra", scans, keys).sort("bag_id", "spectra")
    blocked = pl.concat([prior, hits.select("bag_id")]).unique().sort("bag_id")
    retained = (pl.scan_parquet(signed_table(fit, "candidates")).join(blocked.lazy(), on="bag_id", how="anti")
                .filter(pl.col("key").is_in(keys.implode())).select("bag_id").collect())
    donors = pl.read_parquet(signed_table(fit, "donors"), columns=["key", "lib_row"])
    if retained.height or embargoed_rows(donors, "lib_row", scans, keys).height:
        raise ValueError("the V4 embargo requires repacking fit candidates or donor slots")
    return blocked, hits


def fit_view(source: Path, out: Path, prior: dict, blocked: Path, guard: dict) -> None:
    original = read(source / "manifest.json")
    if original["inputs"]["blocked-fit-bags.parquet"] != prior:
        raise ValueError("the original sidecar binds another Stage 3 exclusion roster")
    clone(source, out)
    original["inputs"]["blocked-fit-bags.parquet"] = receipt.file_digest(blocked)
    receipt.write(out / "manifest.json", original | {"v4_guard": guard})


def held_view(source: Path, out: Path, affected: pl.DataFrame, guard: dict) -> int:
    """Veto donor-only slots without moving anything in the aligned prefix."""
    manifest = read(source / "manifest.json")
    if affected.height and (affected["rank"].min() < manifest["peak_width"] or
                            affected["rank"].max() >= manifest["width"]):
        raise ValueError("a newly vetoed reference addresses an aligned or invalid held slot")
    clone(source, out)
    mask_name = "donor_present.npy"
    source_mask = verified(source / mask_name, manifest["outputs"][mask_name])
    bag_ids = np.load(verified(source / "bag_ids.npy", manifest["outputs"]["bag_ids.npy"]), allow_pickle=False)
    bags, slots = (affected[name].to_numpy() for name in ("bag_id", "rank"))
    indexed = np.searchsorted(bag_ids, bags)
    if np.any(indexed >= len(bag_ids)) or not np.array_equal(bag_ids[indexed], bags):
        raise ValueError("a newly vetoed donor addresses a missing held bag")
    presence = np.load(source_mask, allow_pickle=False)
    removed = int(presence[indexed, slots].sum())
    presence[indexed, slots] = False
    np.save(out / mask_name, presence, allow_pickle=False)
    manifest["outputs"][mask_name] = receipt.file_digest(out / mask_name)
    receipt.write(out / "manifest.json", manifest | {"v4_guard": guard})
    return removed


def prepare(data: Path, out: Path) -> dict:
    wide, old = data / WIDE, data / ORIGINAL
    v4 = data / V4 / "corpus/manifest.json"
    fit = wide / "fit-input/input.json"
    scans, keys, prior = embargo(fit, v4)
    blocked, hits = fit_guard(fit, scans, keys, prior)
    blocked_path = out / "blocked-fit-bags.parquet"
    blocked.write_parquet(blocked_path)
    hits.write_parquet(out / "additional-fit-witnesses.parquet")
    fit_guard_binding = {
        "embargo": receipt.file_digest(v4),
        "additional_fit_witnesses": receipt.file_digest(out / "additional-fit-witnesses.parquet"),
    }
    for width, original in ((4, old / "fit-sidecar"), (25, wide / "fit-sidecar")):
        fit_view(original, out / f"fit-r{width}", receipt.file_digest(prior), blocked_path,
                 fit_guard_binding | {"original": receipt.file_digest(original / "manifest.json")})
    ref = wide / "held-input/input.json"
    refs = pl.read_parquet(signed_table(ref, "donors"), columns=["bag_id", "rank", "key", "lib_row"])
    held = embargoed_rows(refs, "lib_row", scans, keys).sort("bag_id", "rank")
    held.write_parquet(out / "held-donor-veto.parquet")
    removed = held_view(wide / "held-sidecar", out / "held-r25", held, {
        "embargo": receipt.file_digest(v4),
        "held_donor_veto": receipt.file_digest(out / "held-donor-veto.parquet"),
        "original": receipt.file_digest(wide / "held-sidecar/manifest.json"),
    })
    return {"blocked": blocked["bag_id"].to_list(), "fit_hits": hits.to_dicts(), "held_slots_vetoed": removed,
            "inputs": {"omni_v4": receipt.file_digest(v4), "fit": receipt.file_digest(fit),
                       "wide_w1_flags": receipt.file_digest(wide / "fit-impact/w1-query-flags.parquet")}}


def open_sidecar(spec: Path, sidecar: Path, *, flash_analog: bool = False) -> LibrarySidecar:
    root = spec.parent
    roles = read(spec)
    bags = signed_table(spec, "bags")
    lists = signed_table(spec, "candidates")
    # Artifact ledgers use conventional filenames even when the receipt references absolute paths.
    if not bags.samefile(lists.with_name("bags.parquet")):
        raise ValueError("sidecar arrays bind a split native ledger")
    p = root / roles["stores"]["packed"]["path"]
    g = root / roles["stores"]["graph"]["path"]
    return LibrarySidecar.open(sidecar, lists.parent, p, g, donor_readout=True, flash_analog=flash_analog)


def v4_splits(data: Path):
    omni = data / V4
    joint = read(omni / "joint/manifest.json")
    if not joint["zero_exposure"]:
        raise ValueError("Omni V4 donor input lacks its zero-overlap role proof")
    groups = omni / "joint/groups"
    raw_spectra = data / "corpus/spectra_store"
    for name, role in (("members.parquet", "members"), ("cands.parquet", "cands"), ("spectra/off.npy", "spectra_offsets")):
        verified(groups / name, joint["training"][role])
    verified(data / "e2s/ksel/s2.parquet", joint["training"]["s2"])
    return load_kmine2_splits(
        groups, data / "e2s/ksel",
        lists_path=verified(omni / "rivals/lists.parquet", joint["training"]["mined"]),
        edges_path=verified(omni / "joint-coverage/edges.npz",
                            read(omni / "joint-coverage/edges.json")["output"]),
        raw_spectra_store=raw_spectra,
    )


def count_s2_plan(data: Path) -> dict:
    """Check the standard Stage 3 co-training cycle against existing V4 counted edges."""
    split = v4_splits(data)
    counts = {}
    streams = {
        "fit_epoch_0": (split.g_train, split.lists_train, {"epoch": 0}),
        "fit_epoch_1": (split.g_train, split.lists_train, {"epoch": 1}),
        "val": (split.g_val, split.lists_val, {"epoch": 0, "seed": 1000, "delete_share": 0.0}),
    }
    for name, (groups, lists, options) in streams.items():
        batches, _, _ = pack_unit_batches(groups, lists, split.ct, **options)
        needed = unit_keys(batches, lists)
        missing = np.setdiff1d(needed, split.ct.keys, assume_unique=True)
        counts[name] = {"batches": len(batches.ends), "pairs": len(needed), "uncounted_pairs": len(missing)}
    return counts


def fit_probe(data: Path, out: Path, *, flash_analog: bool = False) -> dict:
    wide, s3 = data / WIDE, data / NATIVE
    splits = v4_splits(data)
    raw_spectra = data / "corpus/spectra_store"
    exclusions = out / "blocked-fit-bags.parquet"
    native = stage3_binding(s3, s3 / "edges.npz", fit_exclusions=exclusions, raw_spectra_store=raw_spectra)
    blocked = pl.read_parquet(exclusions)["bag_id"]
    fit, val, store, spectra, peaks = load_stage3_splits(
        s3, splits.val_groups, n_ev_channels=0, require_inherited_val=True, blocked_bags=blocked,
        raw_spectra_store=raw_spectra,
    )
    if np.isin(np.concatenate((fit.query_to_bag, val.query_to_bag)), blocked).any():
        raise ValueError("an embargoed physical bag was scheduled by Stage 3")
    sidecars = {w: open_sidecar(wide / "fit-input/input.json", out / f"fit-r{w}", flash_analog=flash_analog)
                for w in (4, 25)}
    for w, sx in sidecars.items():
        if read(out / f"fit-r{w}/manifest.json")["inputs"]["blocked-fit-bags.parquet"] != receipt.file_digest(
            out / "blocked-fit-bags.parquet"
        ):
            raise ValueError("the fit view binds different exclusions")
        if not np.isin(fit.query_to_bag, sx.bag_ids).all():
            raise ValueError("a Stage 3 fit bag has no signed donor view")
    examples = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config = IsoFormerConfig(d_model=32, d_mol=32, d_row=16, n_heads=4, cross_heads=4,
                                 q_layers=1, ax_layers=1, library_analog=True, library_donor_readout=True,
                                 library_separate_alignments=True, axial_peak_atom=True,
                                 library_flash_analog=flash_analog)
        model = IsoFormer(config).eval()
        readout = model.library_donor
        with torch.no_grad():
            readout.analog_out.weight.fill_(0.01)
            if flash_analog:
                readout.analog_flash_proj.weight.fill_(0.01)
            for w, sx in sidecars.items():
                ds = Stage3BagDataset(store, spectra, fit, peaks, compute_ann=False, library_sidecar=sx)
                _, _, pre, meta = ds[0]
                features = transfer_s3_meta(meta, torch.device("cpu")).library_features
                valid = meta.cand_formula_id >= 0
                probe = readout(features, pre.bag_valid, valid, valid, pre.bag_valid.float())
                if features.donor.shape[1] != w or not torch.isfinite(probe).all():
                    raise ValueError("Stage 3 batch produced invalid donor features")
                examples[w] = {"donor": list(features.donor.shape), "peak": list(features.peak.shape),
                               "candidate_cells": int(valid.sum()), "nonzero_readout": int(probe.count_nonzero())}
                if flash_analog:
                    examples[w]["available_flash"] = int(features.flash_entropy.count_nonzero())
                    examples[w]["literal_own_pairs"] = int(features.same_metric_key.sum())
                    no_flash = features._replace(flash_entropy=torch.zeros_like(features.flash_entropy))
                    control = readout(no_flash, pre.bag_valid, valid, valid, pre.bag_valid.float())
                    examples[w]["flash_changes_probe"] = not torch.equal(probe, control)
    return {"train": {"bags": fit.n_bags, "batches": len(fit.rs.ends), "geometry": _s3_geometry(fit)},
            "val": {"bags": val.n_bags, "geometry": _s3_geometry(val)}, "batch_probes": examples,
            "native_stage3": native}


def check_data(data: Path, out: Path) -> dict:
    wide, old, omni = (data / p for p in (WIDE, ORIGINAL, V4))
    fit = fit_probe(data, out)
    paths = {
        "w1": (wide / "w1-input/input.json", wide / "w1-sidecar"),
        "held-r4": (old / "held-library-input/input.json", old / "held-sidecar"),
        "held-r25": (wide / "held-input/input.json", out / "held-r25"),
        **{lane: (wide / f"{lane}-input/input.json", wide / f"{lane}-sidecar")
           for lane in ("h1-k128", "np500-k128")},
        **{path.name: (path / "input.json", wide / "clean-z-sidecars" / path.name)
           for path in sorted((wide / "clean-z-input").glob("z-*"))},
    }
    lanes = {}
    for name, (spec, directory) in paths.items():
        sx = open_sidecar(spec, directory)
        lanes[name] = {"bags": len(sx.bag_ids), "candidates": len(sx.candidate_keys), "donors": sx.donor.shape[1],
                       "peak_width": sx.peak.shape[1], "manifest": receipt.file_digest(directory / "manifest.json")}
    flags_path = wide / "fit-impact/w1-query-flags.parquet"
    flags = pl.read_parquet(flags_path, columns=["qid", "exclude_from_strict_w1"])
    return fit | {"eval": lanes, "w1_exposure_qualified": flags.filter(~pl.col("exclude_from_strict_w1")).height,
            "donor_counted_edges": receipt.file_digest(omni / "joint-coverage/edges.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count-s2-plan", action="store_true",
                        help="report counted pair coverage of the standard co-trainer recipe as JSON")
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.count_s2_plan:
        with usage.Scope() as scope:
            counts = count_s2_plan(data)
        proof = {"counts": counts, "usage": scope.report(), "source": receipt.source_digests()}
        receipt.write(out, proof)
        print(json.dumps(counts), flush=True)
        return
    with TemporaryDirectory(dir=out.parent, prefix=".v4-preflight-") as scratch:
        stage = Path(scratch) / "preflight"
        stage.mkdir()
        with usage.Scope() as scope:
            prepared = prepare(data, stage)
            checked = check_data(data, stage)
        proof = {"guard": prepared, "cpu": checked, "usage": scope.report(), "source": receipt.source_digests()}
        receipt.write(stage / "preflight.json", proof)
        stage.rename(out)
    print(json.dumps(proof, indent=1), flush=True)


if __name__ == "__main__":
    main()
