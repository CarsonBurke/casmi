"""Fit the V4 kinetic precursor from signed positives, with no initializer or evaluation feedback.

A CPU plan records the native four-scan A (non-R) and B (all) draws and their exact exposures. Each
phase has a bounded tape of shuffled native epochs; the GPU replays that phase's tape, with one fixed
cosine schedule and one native step graph. Archive rotations and lease boundaries never reset training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi import receipt
from casmi.cache import locked
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import StaticBatch, compile_static, use_blocking_sync, use_expandable_segments
from casmi.e2s import ktrain
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.forward.model import ForwardConfig
from casmi.forward.train import TrainConfig
from casmi.omni import data as odata
from casmi.omni import startup
from casmi.omni.contracts import DROP_BITS, OmniShape
from casmi.omni.model import OmniConfig, OmniLoss, OmniModel
from casmi.omni.train import _Bypasses, kinetics_parts
from casmi.training import EMA, Waited, ema_decay, lr_at, set_lr_scale

FORMAT = "omni-v4-mle-v1"
PLAN_FORMAT = "omni-v4-mle-plan-v1"
TAPE_FORMAT = "omni-v4-mle-tape-v1"
MIN_STEPS = 16_400
MIN_SCANS = 16_765_641
MIN_PUBLIC = 4_990_000
PHASE_B = .15
DROP = .2
DROPOUT_RATES = tuple(0. if name == "domain" else DROP for name in DROP_BITS)
HITS = 17
LOG_EVERY = 100
COUNTS = ("scans", "public_scans", "public_np_scans", "public_heavy_ge550_scans",
          "public_heavy_ge550_minor_scans", "public_heavy_ge650_scans", "fragment_peak_pairs")
TRAIN_FIELDS = ("lr", "muon_lr", "weight_decay", "muon_wd", "optimizer", "ema_epochs", "warmup_epochs", "min_lr_frac")
SOURCES = ("casmi.omni.startup", "casmi.omni.model", "casmi.training")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def corpus_binding(corpus: Path) -> dict:
    manifest_path = corpus / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest["format"] != 3 or manifest.get("scope") != "omni-np-v4-corpus":
        raise ValueError("the precursor requires the signed full-positive V4 corpus")
    report = manifest["report"]
    if not report["overlap"] or any(report["overlap"].values()) or not report["final_owner_mirror_closure"]:
        raise ValueError("the corpus requires a final owner/mirror closure and zero held-out overlap")
    checked = {name: receipt.file_digest(corpus / name) for name in ("members.parquet", "blocked-copy-scans.npy")}
    if any(digest != manifest["outputs"][name] for name, digest in checked.items()):
        raise ValueError("the signed positive roster or containment closure changed")
    return {"corpus": receipt.file_digest(manifest_path), "copy_closure": checked["blocked-copy-scans.npy"],
            "members": checked["members.parquet"], "overlap": report["overlap"],
            "final_owner_mirror_closure": report["final_owner_mirror_closure"],
            "inventory_scans": report["fit_scans"], "inventory_owners": report["fit_owners"],
            "physical_source": report["physical_source"], "layout": manifest["layout"]}


def input_files(data: Path, edges: Path) -> dict:
    groups = data / "e2s/kgroups"
    raw = data / "corpus/spectra_store"
    paths = [*startup.file_tree(groups / "packed"), *startup.file_tree(groups / "spectra"), edges,
             raw / "meta.parquet", raw / "adducts.txt", raw / "peak_off.npy", data / "corpus/structures.parquet",
             data / "e2s/isomers/anchors/own.npy", data / "e2s/isomers/flags.npy"]
    return {str(p.resolve()): startup.file_identity(p) for p in paths}


def positive_groups(corpus: Path) -> ktrain.Groups:
    members = pl.read_parquet(corpus / "members.parquet", columns=["mol_id", "row", "group", "split", "e180", "spectra"])
    members = members.sort("mol_id")
    ids = members["mol_id"].to_numpy()
    if (np.diff(ids) <= 0).any():
        raise ValueError("the positive roster must have one row per owner")
    scans = members["spectra"].explode(empty_as_null=False).to_numpy().astype(np.int64)
    if not len(scans) or len(np.unique(scans)) != len(scans):
        raise ValueError("the signed positive draws must be unique physical scans before planning")
    blocked = np.load(corpus / "blocked-copy-scans.npy", allow_pickle=False)
    if np.intersect1d(scans, blocked).size:
        raise ValueError("a positive scan belongs to a held acquisition copy component")
    z = np.empty(0, np.int64)
    rows = members["row"].to_numpy()
    scan_counts = members["spectra"].list.len().to_numpy().astype(np.int64)
    return ktrain.Groups(mol_id=ids, row=rows, list_row=rows, group=members["group"].to_numpy(),
                         is_r=(members["split"] == "R").to_numpy(), held=np.zeros(len(ids), bool),
                         e180=members["e180"].to_numpy(), spec_off=np.r_[0, np.cumsum(scan_counts)],
                         spec=scans, truth_pos=np.full(len(ids), -1, np.int64), g_off=np.zeros(1, np.int64),
                         l_row=z, l_kind=z, l_owner=z, l_drawn=z)


def source_classes(data: Path, spectra, groups: ktrain.Groups, fit: dict) -> tuple[np.ndarray, ...]:
    scan = pl.read_parquet(data / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib", "lib_id", "adduct"])
    source = (scan["lib"] == "enveda-180").to_numpy()
    spec = groups.spec
    if len(source) != len(spectra.kept) or spec.min() < 0 or spec.max() >= len(source) or not spectra.kept[spec].all():
        raise ValueError("the positive scans are outside the original kgroups spectrum pack")
    e180 = fit["physical_source"]
    if (not np.array_equal(scan["lib_id"].to_numpy()[spec], spectra.lib_id[spec])
            or not np.array_equal(source[spec], spectra.lib_id[spec] == e180["e180_lib_id"])
            or int(source[spec].sum()) != e180["e180_scans"]
            or int((~source[spec]).sum()) != e180["public_scans"]):
        raise ValueError("the original packed spectrum library IDs and physical sources disagree")
    if not np.array_equal(scan["mol_id"].to_numpy()[spec], np.repeat(groups.mol_id, np.diff(groups.spec_off))):
        raise ValueError("a positive scan is attached to a different physical owner")
    owners = scan["mol_id"].to_numpy()
    structures = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "mass"]).sort("mol_id")
    if not np.array_equal(structures["mol_id"].to_numpy(), np.arange(len(structures))):
        raise ValueError("structure masses must be indexed by corpus owner")
    mass = structures["mass"].to_numpy()[owners]
    anchors = np.load(data / "e2s/isomers/anchors/own.npy", mmap_mode="r")[owners]
    flags = np.load(data / "e2s/isomers/flags.npy", mmap_mode="r")
    public = ~source
    np_member = (anchors >= 0) & ((flags[np.maximum(anchors, 0)] & (COCONUT | LOTUS)) != 0)
    minor = (~scan["adduct"].is_in(["[M+H]+", "[M-H]-"]).fill_null(False)).to_numpy()
    ge550 = public & (mass >= 550)
    return public, public & np_member, ge550, ge550 & minor, public & (mass >= 650)


def cycle_prefix(plan: ktrain.Plan, classes: tuple[np.ndarray, ...], costs: ktrain.CostTables) -> np.ndarray:
    stream = plan.nll
    scans = stream.spec
    mols = np.repeat(stream.item, np.diff(stream.spec_off))
    ends = np.r_[0, stream.spec_off[stream.ends]]
    counts = [np.diff(ends), *(np.add.reduceat(cls[scans], ends[:-1], dtype=np.int64) for cls in classes),
              np.add.reduceat(costs.frags[mols] * costs.npk[scans], ends[:-1])]
    cum = np.cumsum(np.stack(counts, axis=1), axis=0)
    return np.vstack((np.zeros(len(COUNTS), np.int64), cum))


def phase_boundary(updates: int) -> int:
    return round(updates * (1 - PHASE_B))


def tally(prefix: np.ndarray, a_steps: int, updates: int, done: int) -> np.ndarray:
    """Exact cumulative scan opportunities with both tapes rotated independently."""
    boundary = phase_boundary(updates)
    a_repeats, a_tail = divmod(min(done, boundary), a_steps)
    b_repeats, b_tail = divmod(max(done - boundary, 0), len(prefix) - 1 - a_steps)
    return (a_repeats * prefix[a_steps] + prefix[a_tail] + b_repeats * (prefix[-1] - prefix[a_steps])
            + prefix[a_steps + b_tail] - prefix[a_steps])


def fixed_updates(prefix: np.ndarray, a_steps: int) -> int:
    """Lowest fixed horizon meeting the prespecified opportunities, using training counts only."""
    def enough(n: int) -> bool:
        scans, public = tally(prefix, a_steps, n, n)[:2]
        return scans >= MIN_SCANS and public >= MIN_PUBLIC

    lo, hi = MIN_STEPS - 1, MIN_STEPS
    while not enough(hi):
        hi *= 2
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if enough(middle):
            hi = middle
        else:
            lo = middle
    return hi


def summary(v: np.ndarray) -> dict:
    return {key: int(n) for key, n in zip(COUNTS, v, strict=True)}


def source_stamp() -> dict:
    return {"planner": receipt.file_digest(Path(__file__)), "modules": startup.source_closure(SOURCES),
            "glue": startup.glue_source(("casmi.omni.train:_Bypasses", "casmi.omni.train:kinetics_parts"))}


def prepare(args) -> None:
    data, corpus, edges = args.data.resolve(), args.corpus.resolve(), args.edges.resolve()
    fit, inputs = corpus_binding(corpus), input_files(data, edges)
    layout = fit["layout"]
    for subdir, name, files in (("packed", "pack", "packed_files"), ("spectra", "spectra", "spectrum_files")):
        base = data / "e2s/kgroups" / subdir
        if str(base.resolve()) != layout[name] or any(
                inputs.get(str((base / file).resolve())) != identity for file, identity in layout[files].items()):
            raise ValueError(f"the signed positive corpus belongs to a different {subdir} layout")
    groups = positive_groups(corpus)
    if len(groups.spec) != fit["inventory_scans"] or int(groups.trains.sum()) != fit["inventory_owners"]:
        raise ValueError("the signed positive population and receipt counts disagree")
    store = ktrain.PackedStore(data / "e2s/kgroups/packed")
    spectra = ktrain.PackedSpectra.load(data / "e2s/kgroups/spectra")
    classes = source_classes(data, spectra, groups, fit)
    public = classes[0]
    costs = ktrain.CostTables(store, spectra, edges)
    # Certify the entire allowed inventory, including draws an individual tape may not sample.
    rows = np.repeat(groups.row, np.diff(groups.spec_off))
    keys = (rows.astype(np.int64) << 32) | groups.spec
    found = np.searchsorted(costs.keys, keys)
    covered = (found < len(costs.keys)) & (costs.keys[np.minimum(found, len(costs.keys) - 1)] == keys)
    if (np.diff(costs.keys) <= 0).any():
        raise ValueError("the original kinetic edge counts must have unique sorted keys")
    if not covered.all():
        raise ValueError(f"{np.count_nonzero(~covered)} signed positive pairs have no original kinetic edge count")
    cycle = args.a_steps + args.b_steps
    cfg = ktrain.KConfig(arm="mle", steps=cycle, phase_b=args.b_steps / cycle, seed=args.seed, nll_pairs=args.pairs)
    plan = ktrain.build_plan(cfg, groups, costs)
    a_steps = cfg.boundary
    if a_steps != args.a_steps or plan.steps_per_epoch >= a_steps or not a_steps < len(plan.nll.ends) == cycle:
        raise ValueError("the A tape must hold its full native schedule epoch and B must hold training steps")
    if plan.info["nll"]["epochs_b"] < 2:
        raise ValueError("the B tape must hold at least one complete native epoch; increase --b-steps")
    prefix = cycle_prefix(plan, classes, costs)
    if prefix[a_steps, 1] <= 0 or prefix[-1, 1] <= prefix[a_steps, 1]:
        raise ValueError("both likelihood phases must see public acquisitions")
    schedule = fixed_updates(prefix, a_steps)
    sh = OmniShape(**asdict(plan.nll_shape), raw_peaks=True, drop=True)
    omni_plan = odata.OmniPlan(**(vars(plan) | {"nll_shape": sh}))
    spec = plan.nll.spec
    n_a = int(prefix[a_steps, 0])
    distinct = np.unique(spec)
    audit = {"inventory": {"owners": int(groups.trains.sum()), "scans": int(len(groups.spec)),
                            "unmatched_counts": 0} | {name: int(cls[groups.spec].sum())
                                                      for name, cls in zip(COUNTS[1:-1], classes, strict=True)},
             "archive": {"A": summary(prefix[a_steps]), "B": summary(prefix[-1] - prefix[a_steps]),
                         "distinct_scans": len(distinct), "distinct_public_scans": int(public[distinct].sum()),
                         "distinct_scans_A": len(np.unique(spec[:n_a])), "distinct_scans_B": len(np.unique(spec[n_a:]))},
             "fixed_schedule": summary(tally(prefix, a_steps, schedule, schedule))}
    source = source_stamp()
    metadata = {"format": PLAN_FORMAT, "fit_binding": fit, "data": str(data), "corpus": str(corpus),
                "input_files": inputs, "source": source, "plan_info": plan.info, "audit": audit,
                "seed": args.seed, "a_steps": a_steps, "b_steps": args.b_steps, "steps": schedule,
                "phase_boundary": phase_boundary(schedule), "shape": asdict(sh), "hits": HITS,
                "neutral_domain": True, "condition_dropout": dict(zip(DROP_BITS, DROPOUT_RATES, strict=True)),
                "tape_bytes_uncompressed": sh.layout()[1] * cycle}
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.plan.parent, prefix=".mle-plan-") as temp:
        stage = Path(temp)
        metadata["payload"] = startup.save_plan(omni_plan, stage)
        np.save(stage / "prefix.npy", prefix, allow_pickle=False)
        metadata["prefix"] = receipt.file_digest(stage / "prefix.npy")
        if corpus_binding(corpus) != fit or input_files(data, edges) != inputs:
            raise ValueError("the positive corpus or its source arrays changed while planning")
        receipt.write(stage / "manifest.json", metadata)
        if args.plan.exists():
            raise FileExistsError(args.plan)
        stage.rename(args.plan)
    print(json.dumps({k: metadata[k] for k in ("plan_info", "audit", "steps", "phase_boundary", "shape", "tape_bytes_uncompressed")}),
          flush=True)


def plan_metadata(path: Path, archive: dict | None = None) -> dict:
    manifest = path / "manifest.json"
    meta = read_json(manifest)
    matches = (meta["source"] == source_stamp() if archive is None else receipt.file_digest(manifest) == archive)
    if meta["format"] != PLAN_FORMAT or not matches:
        raise ValueError("the likelihood plan's code or format changed")
    if corpus_binding(Path(meta["corpus"])) != meta["fit_binding"]:
        raise ValueError("the likelihood plan's signed positive corpus or copy roster changed")
    for file, identity in meta["input_files"].items():
        if startup.file_identity(Path(file)) != identity:
            raise ValueError(f"the likelihood plan's source changed: {file}")
    if receipt.file_digest(path / "prefix.npy") != meta["prefix"]:
        raise ValueError("the likelihood plan's opportunity ledger changed")
    return meta


def completed_archive(checkpoint: Path) -> tuple[dict, dict]:
    """Permit byte-for-byte tape replay from a completed native precursor, with no initializer."""
    proof = read_json(checkpoint.with_name("likelihood-ancestry.json"))
    if (proof.get("format") != FORMAT or proof.get("stage_complete") is not True
            or proof.get("initializer", False) is not None or proof.get("checkpoint") != receipt.file_digest(checkpoint)):
        raise ValueError("archive reuse requires the checkpoint named by its completed clean fit proof")
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    binding, config = saved["fit_binding"], saved["config"]
    if (saved.get("weights") != "ema" or saved["step"] != proof["step"] or saved["step"] < MIN_STEPS
            or binding != proof["fit_binding"] or config.get("capacity") is not None
            or config.get("initializer", False) is not None or config.get("neutral_domain") is not True):
        raise ValueError("archive reuse requires the full-dose native V4 baseline")
    return binding, proof["audit"]["fixed_schedule"]


def precursor_model(adducts: tuple[str, ...], capacity: str) -> OmniConfig:
    model = ForwardConfig(n_adducts=len(adducts), noise_gate="peak", noise_dim=64, noise_ffn=2, library=False)
    if capacity == "wide":
        model = replace(model, d_model=512, n_heads=16, attn_pool_heads=8)
    elif capacity != "native":
        raise ValueError(f"unregistered precursor capacity {capacity!r}")
    return OmniConfig(model, emission="kinetics", prior="none", adducts=adducts, neutral_domain=True)


def tape(path: Path, meta: dict) -> tuple[startup.Steps, dict]:
    place = path / "tape"
    tm = read_json(place / "manifest.json")
    n = meta["a_steps"] + meta["b_steps"]
    if (tm["format"] != TAPE_FORMAT or tm["codec"] != list(startup.STEP_CODEC) or tm["steps"] != n
            or tm["plan"] != receipt.file_digest(path / "manifest.json")):
        raise ValueError("the tape belongs to another likelihood plan or codec")
    for name, identity in tm["identity"].items():
        if startup.file_identity(place / name) != identity:
            raise ValueError(f"the likelihood tape changed: {place / name}")
    with np.load(place / "index.npz", allow_pickle=False) as ix:
        offsets, sizes = ix["offsets"], ix["nbytes"]
    if (offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != tm["payload"]["bytes"]
            or (np.diff(offsets) <= 0).any() or sizes.shape != (n,)
            or (sizes != OmniShape(**meta["shape"]).layout()[1]).any()):
        raise ValueError("the likelihood tape's index is inconsistent with the signed shape")
    return startup.Steps(place, 0, n, offsets, np.zeros(n, np.int64), sizes), tm


def pack(args) -> None:
    place = args.plan
    meta = plan_metadata(place)
    with locked(place / "pack.lock"):
        if (place / "tape").exists():
            _, ready = tape(place, meta)
            print(json.dumps(ready), flush=True)
            return
        plan = startup.load_plan(place, meta["payload"])
        data = Path(meta["data"])
        store = ktrain.PackedStore(data / "e2s/kgroups/packed")
        spectra = ktrain.PackedSpectra.load(data / "e2s/kgroups/spectra")
        raw = odata.store_peak_counts(spectra, data / "corpus/spectra_store")
        # No list units are passed to the collator; it never reads Groups or alternative structures.
        collate = odata.OmniCollator(store, spectra, plan.nll_shape, None, raw_peaks=raw,
                                    dropout=DROPOUT_RATES, seed=meta["seed"])
        n = meta["a_steps"] + meta["b_steps"]
        workers = min(args.workers, grant())
        batches = DataLoader(startup.PackedSteps(plan, [collate], 0, n, False), batch_size=None,
                             num_workers=workers, prefetch_factor=2 if workers else None)
        # Clean interrupted private stages under the same lock through TemporaryDirectory on ordinary exits.
        with TemporaryDirectory(dir=place, prefix=".mle-tape-") as temp:
            stage = Path(temp)
            digest, offsets, sizes = hashlib.sha256(), [0], []
            with (stage / "steps.bin").open("wb") as f:
                for step, bucket, nbytes, blob in batches:
                    if step != len(sizes) or bucket or nbytes != collate.nbytes:
                        raise ValueError(f"misordered or inconsistent likelihood batch at {step}")
                    f.write(blob)
                    digest.update(blob)
                    offsets.append(offsets[-1] + len(blob))
                    sizes.append(nbytes)
                    if offsets[-1] > args.max_gib * 1024**3:
                        raise ValueError("the bounded likelihood tape exceeds its registered disk budget")
                    if (step + 1) % 250 == 0:
                        print(json.dumps({"packed": step + 1, "bytes": offsets[-1]}), flush=True)
                f.flush()
                os.fsync(f.fileno())
            if len(sizes) != n or plan_metadata(place) != meta:
                raise ValueError("the likelihood tape is incomplete or its plan changed during packing")
            np.savez(stage / "index.npz", offsets=np.asarray(offsets, np.int64), nbytes=np.asarray(sizes, np.int64))
            tm = {"format": TAPE_FORMAT, "plan": receipt.file_digest(place / "manifest.json"), "steps": n,
                  "codec": list(startup.STEP_CODEC), "payload": {"bytes": offsets[-1], "sha256": digest.hexdigest()},
                  "identity": {name: startup.file_identity(stage / name) for name in ("steps.bin", "index.npz")}}
            receipt.write(stage / "manifest.json", tm)
            stage.rename(place / "tape")
    print(json.dumps(tm), flush=True)


class Replay(IterableDataset):
    """Round-robin loader workers over global steps, including tape and phase rollovers."""

    def __init__(self, steps: startup.Steps, first: int, stop: int, a_steps: int, boundary: int, nbytes: int):
        self.steps, self.first, self.stop = steps, first, stop
        self.a_steps, self.boundary, self.nbytes = a_steps, boundary, nbytes

    def __iter__(self):
        info = get_worker_info()
        for step in range(self.first + (info.id if info else 0), self.stop, info.num_workers if info else 1):
            slot = (step % self.a_steps if step < self.boundary else
                    self.a_steps + (step - self.boundary) % (self.steps.stop - self.a_steps))
            yield step, self.steps.load(slot, self.nbytes)


def finish(out: Path, net: OmniModel, ema: EMA, state: dict, conf: dict, meta: dict, binding: dict) -> None:
    step = int(state["step"])
    if step != conf["steps"] or int(ema.n.item()) != step or state["opportunities"] != meta["audit"]["fixed_schedule"]:
        raise ValueError("cannot publish an unfinished or inconsistent V4 precursor")
    ck = out / f"ema_{step}.pt"
    proof_path = out / "likelihood-ancestry.json"
    if proof_path.exists():
        existing = read_json(proof_path)
        if (existing["fit_binding"] != binding or existing["checkpoint"] != receipt.file_digest(ck)
                or existing["stage_complete"] is not True):
            raise ValueError("an existing precursor publication disagrees with the finished state")
        print(json.dumps({"stage_complete": True, "checkpoint": str(ck), "proof": str(proof_path)}), flush=True)
        return
    with ema.applied():
        weights = {"f." + prefix + key: value.detach().to("cpu", copy=True)
                   for prefix, part in kinetics_parts(net).values() for key, value in part.state_dict().items()}
    model_config = asdict(net.cfg.model) | {"head": "kinetics", "adducts": list(net.cfg.adducts)}
    save_atomic({"model": weights, "weights": "ema", "step": step, "model_config": model_config,
                 "config": conf, "fit_binding": binding}, ck)
    fit = meta["fit_binding"]
    proof = {"format": FORMAT, "checkpoint": receipt.file_digest(ck), "checkpoint_name": ck.name,
             "stage_complete": True, "initializer": None, "step": step, "schedule": conf["steps"],
             "corpus": fit["corpus"], "copy_closure": fit["copy_closure"], "fit_binding": binding,
             "audit": meta["audit"] | {"overlap": fit["overlap"], "final_owner_mirror_closure": fit["final_owner_mirror_closure"]}}
    receipt.write(proof_path, proof)
    print(json.dumps({"stage_complete": True, "checkpoint": str(ck), "proof": str(out / "likelihood-ancestry.json"),
                      "opportunities": state["opportunities"]}), flush=True)


def run(args) -> None:
    parent, dose = (None, None) if args.reuse_baseline is None else completed_archive(args.reuse_baseline)
    if args.capacity == "wide" and parent is None:
        raise ValueError("wide capacity requires the native baseline's immutable tape")
    meta = plan_metadata(args.plan, None if parent is None else parent["plan"])
    steps, tm = tape(args.plan, meta)
    sh = OmniShape(**meta["shape"])
    prefix = np.load(args.plan / "prefix.npy", allow_pickle=False)
    boundary, total, a_steps = meta["phase_boundary"], meta["steps"], meta["a_steps"]
    epoch = meta["plan_info"]["nll"]["steps_per_epoch_a"]
    data = Path(meta["data"])
    adducts = tuple((data / "corpus/spectra_store/adducts.txt").read_text().splitlines())
    model_cfg = precursor_model(adducts, args.capacity)
    tc = TrainConfig(model=model_cfg.model)
    conf = {"format": FORMAT, "steps": total, "phase_boundary": boundary, "seed": meta["seed"], "hits": HITS,
            "model": asdict(model_cfg.model), "train": {field: getattr(tc, field) for field in TRAIN_FIELDS},
            "initializer": None, "neutral_domain": True, "condition_dropout": meta["condition_dropout"]}
    binding = {"format": FORMAT, "initializer": None, "corpus": meta["fit_binding"]["corpus"],
               "copy_closure": meta["fit_binding"]["copy_closure"], "members": meta["fit_binding"]["members"],
               "plan": tm["plan"], "tape": tm["payload"], "steps": total, "phase_boundary": boundary}
    if parent is not None and (binding != parent or meta["audit"]["fixed_schedule"] != dose):
        raise ValueError("the replay's exact tape, schedule or clean data differ from the baseline")
    if args.capacity != "native":
        conf["capacity"] = args.capacity
        binding["capacity"] = args.capacity
    print(json.dumps(binding), flush=True)
    if args.check:
        with torch.device("meta"):
            dry = OmniModel(model_cfg)
        print(json.dumps({"parameters": sum(p.numel() for p in dry.parameters()), "shape": meta["shape"],
                          "capacity": args.capacity, "dose": meta["audit"]["fixed_schedule"]}), flush=True)
        return
    out = args.run_dir
    live = out / "ckpt.pt"
    if args.profile and args.resume:
        raise ValueError("a representative profile runs from scratch and publishes no training state")
    if not args.profile and not args.resume and out.exists():
        raise FileExistsError(out)
    if args.resume and not live.is_file():
        raise FileNotFoundError(live)
    if args.profile and out.exists():
        raise FileExistsError(out)
    use_expandable_segments()
    use_blocking_sync()
    _Bypasses.installed()
    torch.manual_seed(meta["seed"])
    device = torch.device("cuda")
    net = OmniModel(model_cfg).to(device)
    opts = net.optimizers(tc)["core"]
    ema = EMA([p for p in net.parameters() if p.requires_grad], ema_decay(tc, epoch))
    done = 0
    if args.resume:
        ck = torch.load(live, map_location=device, weights_only=False)
        if (ck["fit_binding"] != binding or ck["config"] != conf or read_json(out / "config.json") != conf
                or read_json(out / "plan.json") != meta["plan_info"]):
            raise ValueError("resume requires the exact fixed schedule, signed corpus and tape")
        done = int(ck["state"]["step"])
        if (not 0 < done <= total or ck["state"]["opportunities"] != summary(tally(prefix, a_steps, total, done))
                or int(ck["ema"]["n"].item()) != done):
            raise ValueError("the resume cursor and exact opportunity ledger disagree")
        net.load_state_dict(ck["model"])
        for opt, state in zip(opts, ck["opts"], strict=True):
            opt.load_state_dict(state)
        ema.load_state_dict(ck["ema"])
        del ck
        ktrain.truncate_jsonl(out / "log.jsonl", done)
        if done == total:
            finish(out, net, ema, {"step": done, "opportunities": summary(tally(prefix, a_steps, total, done))},
                   conf, meta, binding)
            return
    else:
        out.mkdir(parents=True)
        receipt.write(out / "config.json", conf)
        receipt.write(out / "plan.json", meta["plan_info"])
    end = min(done + args.slice_updates, total)
    warmup = max(1, round(tc.warmup_epochs * epoch))
    start = done
    step = ktrain.KStep(SimpleNamespace(f=net), compile_static(OmniLoss(net, sh, HITS)), (opts, []), [ema],
                        StaticBatch(sh, device), meta["plan_info"]["nll"]["instances_per_batch"], 0,
                        torch.zeros((), device=device))
    workers = min(args.workers, grant())
    batches = Waited(DataLoader(Replay(steps, done, end, a_steps, boundary, sh.layout()[1]), batch_size=None,
                                num_workers=workers, pin_memory=True, prefetch_factor=2 if workers else None))
    marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(LOG_EVERY)]
    window, t_window, steady = 0, time.monotonic(), []
    with (out / "log.jsonl").open("a") as log:
        for cursor, buffer in batches:
            if cursor != done:
                raise ValueError(f"step {cursor} arrived where {done} was due")
            lr = lr_at(cursor, total, warmup, tc)
            set_lr_scale(opts, lr / tc.lr)
            marks[window][0].record()
            step(buffer)
            marks[window][1].record()
            done, window = done + 1, window + 1
            if window < LOG_EVERY and done not in (start + step.warmup + 1, end):
                continue
            totals = dict(zip(ktrain.TOTALS, step.totals.tolist(), strict=True))
            step.totals.zero_()
            busy = sum(a.elapsed_time(b) for a, b in marks[:window]) / 1e3
            wall, wait = time.monotonic() - t_window, batches.take()
            begin = done - window
            new = summary(tally(prefix, a_steps, total, done) - tally(prefix, a_steps, total, begin))
            if (totals["nonfinite"] or totals["edge_overflow"] or totals["hit_overflow"]
                    or totals["n_nll"] != new["scans"] or totals["steps"] != window):
                raise ValueError(f"unusable likelihood step at {done}: {totals}, registered window {new}")
            record = {"step": done, "window": window, "wall_seconds": wall, "gpu_seconds": busy,
                      "gpu_busy": min(1., busy / max(wall, 1e-9)), "loader_wait_seconds": wait,
                      "ms_per_step": 1e3 * wall / window, "lr": lr, "counts": new,
                      "nll": totals["nll"] / totals["n_nll"], "grad_norm": totals["grad_norm"] / window,
                      "logit_absmax": totals["logit_absmax"], "startup": begin == start}
            if not record["startup"]:
                steady.append(record)
            print(line := json.dumps(record), flush=True)
            log.write(line + "\n")
            log.flush()
            if not args.profile and (done == end or done // args.checkpoint_every != begin // args.checkpoint_every):
                save_atomic({"model": net.state_dict(), "opts": [o.state_dict() for o in opts], "ema": ema.state_dict(),
                             "state": {"step": done, "opportunities": summary(tally(prefix, a_steps, total, done))},
                             "config": conf, "fit_binding": binding}, live)
            window, t_window = 0, time.monotonic()
    if done != end:
        raise ValueError(f"the likelihood lease ended at {done}, expected {end}")
    receipt.write(out / ("profile.json" if args.profile else f"slice-{done}.json"), {
        "first": start, "stop": done, "peak_vram_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "counts": summary(tally(prefix, a_steps, total, done) - tally(prefix, a_steps, total, start)),
        "gpu_seconds": sum(item["gpu_seconds"] for item in steady),
        "wall_seconds": sum(item["wall_seconds"] for item in steady),
        "steady_steps": sum(item["window"] for item in steady), "fit_binding": binding})
    if not args.profile and done == total:
        finish(out, net, ema, {"step": done, "opportunities": summary(tally(prefix, a_steps, total, done))},
               conf, meta, binding)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    plan = sub.add_parser("prepare")
    plan.add_argument("--data", type=Path, default=Path("data"))
    plan.add_argument("--corpus", type=Path, required=True)
    plan.add_argument("--edges", type=Path, default=Path("runs/e2s/ktrain/kin_counts/kgroups.npz"))
    plan.add_argument("--plan", type=Path, required=True)
    plan.add_argument("--a-steps", type=int, default=2048)
    plan.add_argument("--b-steps", type=int, default=1024)
    plan.add_argument("--pairs", type=int, default=600_000)
    plan.add_argument("--seed", type=int, default=0)
    plan.set_defaults(action=prepare)
    packed = sub.add_parser("pack")
    packed.add_argument("--plan", type=Path, required=True)
    packed.add_argument("--workers", type=int, default=4)
    packed.add_argument("--max-gib", type=float, default=14)
    packed.set_defaults(action=pack)
    train = sub.add_parser("run")
    train.add_argument("--plan", type=Path, required=True)
    train.add_argument("--run-dir", type=Path, required=True)
    train.add_argument("--slice-updates", type=int, required=True)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--checkpoint-every", type=int, default=2048)
    train.add_argument("--capacity", choices=("native", "wide"), default="native")
    train.add_argument("--reuse-baseline", type=Path, help="Bind an unchanged replay to this completed native EMA.")
    train.add_argument("--profile", action="store_true")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--check", action="store_true")
    train.set_defaults(action=run)
    args = p.parse_args()
    for name in ("a_steps", "b_steps", "pairs", "max_gib", "slice_updates", "checkpoint_every"):
        if getattr(args, name, 1) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if getattr(args, "workers", 0) < 0:
        p.error("--workers must be nonnegative")
    args.action(args)


if __name__ == "__main__":
    main()
