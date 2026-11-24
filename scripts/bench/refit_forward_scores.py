"""Build clean forward and held-fold W1 readout features for a signed donor shortlist."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import rank, receipt, usage
from casmi.cache import locked
from casmi.checkpoint import save_atomic
from casmi.config import apply_overrides
from casmi.cuda_graph import use_expandable_segments
from casmi.eval.report import TRAIN_POOLS, query_weights, truth_popularity
from casmi.forward import predict, refit
from casmi.forward.readout import PeakCache
from casmi.forward.readout_fit import fit_oof
from casmi.forward.train import TrainConfig
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from scripts.bench.incumbent_blocks import save_block
from scripts.bench.refit_evidence_run import exit_on_sigterm
from scripts.bench.refit_rank_data import DRAWINGS, KEYS, output, read_manifest, require_file

SCORE_FILES = ("forward.parquet", "readout.parquet", "readout-model.pt", "readout-fit.parquet")
WARM_FILES = ("mol-rows.npy", "labels.parquet", "query-weights.parquet")
# Streamed peaks pack the collation units in this seeded order (`predict.host_inputs`): physical (query) order packs
# alike neighbours and leaves blocks part full, 1,178 blocks for the donor roster against 768 shuffled.
SHUFFLE_SEED = 0
MIN_FREE = 150 * 10**9  # a staged pack never leaves the shared scratch disk with less free
# The warm stage collates this many shuffled blocks as a lease would, to declare the leases from a measurement.
PROBE_BLOCKS = 16


@dataclass(frozen=True)
class Donors:
    binding: dict
    freeze: dict
    candidates: pl.DataFrame
    queries: pl.DataFrame
    folds: pl.DataFrame
    pool: Path
    ranked: Path
    ranked_receipt: dict

    @classmethod
    def open(cls, work: Path) -> Donors:
        donor, guided, fitted = work / "freeze", work / "guide", work / "fit-guided"
        inputs = read_manifest(donor / "manifest.json")
        folds = output(donor, "fold-map.parquet")
        roster = output(fitted, "shortlist.parquet")
        binding = {"donors": receipt.file_digest(donor / "manifest.json"), "folds": receipt.file_digest(folds),
                   "roster": receipt.file_digest(roster)}
        guide = read_manifest(guided / "manifest.json")
        stage1 = read_manifest(fitted / "manifest.json")
        if any(info.get(name) != binding[name] for name in ("donors", "folds") for info in (stage1, guide)):
            raise ValueError("the forward shortlist does not bind the guided donor folds")
        pool_digest = guide["outputs"]["pool.parquet"]
        if stage1["inputs"]["pool"] != pool_digest:
            raise ValueError("forward labels and stage-one shortlist used different guided pools")
        pool = guided / "pool.parquet"
        queries = pl.read_parquet(output(donor, "queries.parquet"))
        map_ = rank.read_fold_map(folds)
        if not queries["qid"].sort().equals(map_["qid"]):
            raise ValueError("the frozen donor queries and assigned folds differ")
        candidates = pl.read_parquet(roster, columns=list(DRAWINGS))
        if (not candidates.height or candidates.select(*KEYS).n_unique() != candidates.height
                or not candidates["qid"].is_sorted() or any(candidates[k].null_count() for k in DRAWINGS)):
            raise ValueError("forward shortlist must contain unique, complete, physically ordered donor rows")
        rank.folds_of(candidates["qid"].to_numpy(), map_, 5)
        return cls(binding, inputs, candidates, queries, map_, pool, fitted / "ranked.parquet", stage1)

    def labels_and_weights(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        path = require_file(self.ranked, self.ranked_receipt["outputs"]["ranked.parquet"])
        ranked = (pl.scan_parquet(path).select(*KEYS, "is_true", "fold")
                  .join(self.candidates.select(*KEYS).lazy(), on=KEYS, how="semi").collect(engine="streaming"))
        labels = self.candidates.select(*KEYS).join(ranked, on=KEYS, how="left", validate="1:1", maintain_order="left")
        expected = pl.Series("fold", rank.folds_of(labels["qid"].to_numpy(), self.folds, 5).astype(np.int8))
        if labels["is_true"].null_count() or not labels["fold"].equals(expected):
            raise ValueError("stage-one truth labels or fold assignments do not align to the shortlist")
        cols = rank.prior_score().meta.root_names()
        pool = require_file(self.pool, self.ranked_receipt["inputs"]["pool"])
        true = (pl.scan_parquet(pool).filter(pl.col("is_true")).select("qid", "is_true", *cols)
                .collect(engine="streaming"))
        return labels, query_weights(self.queries, truth_popularity(true), pools=TRAIN_POOLS)

    def acquisitions(self, spectra: SpectrumStore) -> dict:
        q = self.queries.join(self.candidates.select("qid").unique(), on="qid", how="semi")
        specs = q.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=False)
        ids = specs["spectra"]
        if (ids.null_count() or ids.min() < 0 or ids.max() >= len(spectra) or ids.n_unique() != len(ids)
                or not np.array_equal(spectra.mol_id[ids.to_numpy()], specs["mol_id"].to_numpy())):
            raise ValueError("donor bags do not match bound physical spectrum ordinals and owners")
        return dict(q.select("qid", "spectra").iter_rows())


def complete_checkpoint(prepared: Path, run: Path, donors: Donors, data: Path) -> tuple[Path, dict]:
    fit = refit.PreparedFit.open(prepared)
    donor_inputs = donors.freeze["inputs"]
    if (fit.data != data or fit.manifest["corpus_meta"] != donor_inputs["spectra"]
            or fit.manifest["guard"]["series-guard/v2/manifest.json"] != donor_inputs["series_manifest"]
            or fit.manifest["guard"]["series-guard/weights-v3/report.json"] != donor_inputs["series_supplement"]
            or fit.manifest["zenodo"]["descriptor"] != donor_inputs["embargo"]):
        raise ValueError("the guarded forward fit and donor freeze do not share the same corpus and vetoes")
    last, best = run / "last.pt", run / "best.pt"
    completed = torch.load(last, map_location="cpu", weights_only=False)
    selection = torch.load(best, map_location="cpu", weights_only=False)
    if completed.get("split_binding") != selection.get("split_binding"):
        raise ValueError("last and selected forward checkpoints use different guarded inputs")
    for record in (completed, selection):
        fit.require_checkpoint(record, prepared)
        cfg = record["config"]
        if cfg.get("init") or cfg.get("fit_lib") or cfg.get("ranking_manifest") or cfg["architecture"] != "graph":
            raise ValueError("the forward checkpoint has inherited weights or used a different selection")
    if (completed["status"] not in ("culled", "completed")
            or selection["selection_metric"] != "val_ll"
            or selection["step"] > completed["step"]
            or selection["selection_value"] != completed["best"]):
        raise ValueError("the forward refit has not published its terminal, guard-selected best checkpoint")
    return best, {"checkpoint": receipt.file_digest(best), "terminal": receipt.file_digest(last),
                  "guarded_fit": fit.binding["guarded_forward"], "selected_step": selection["step"]}


def stage_native(donors: Donors, spectra: SpectrumStore, cfg: TrainConfig, records, out: Path,
                 workers: int, max_bytes: int, min_free: int = MIN_FREE, *, shuffle_seed: int | None = None,
                 lease: tuple[int, int] | None = None) -> dict:
    """Pack the collated blocks to disk for a GPU lease to read: all of them, or (`lease`) the k-th slice of the
    `shuffle_seed` order alone, so the CPU collation runs in a CPU job ahead of the lease that scores it."""
    out.mkdir()
    (out / "blocks").mkdir()
    queries = donors.acquisitions(spectra)
    cands = donors.candidates.select(*DRAWINGS)
    qids = predict.validate_inputs(cands, queries, spectra)
    host = predict._host_binding(cands, qids, queries, spectra)
    plan, loader = predict.host_inputs(out, cands, qids, queries, spectra, cfg, records, workers,
                                       shuffle_seed=shuffle_seed, lease=lease)
    np.savez(out / "plan.npz", offsets=plan.offsets, acquisitions=plan.acquisitions, supported=plan.supported)
    block_bytes = 0 if plan.shape is None else plan.shape.layout()[1]
    # the pack is scratch on a shared disk: it may take the cap, and never what would leave under `min_free` free
    free = shutil.disk_usage(out).free
    limit = min(max_bytes, free - min_free)
    packed = plan.parts if lease is None else len(predict.lease_parts(plan.parts, lease))
    lower_bound = 0 if plan.shape is None else block_bytes * packed
    if lower_bound > limit:
        raise ValueError(f"forward pack needs at least {lower_bound:,} bytes; scratch cap is {limit:,} (the budget "
                         f"{max_bytes:,}, or {free:,} free less {min_free:,} kept free)")
    blocks, stored, covered = [], 0, 0
    for i, batch in enumerate(loader):
        if stored + block_bytes > limit:
            raise ValueError(f"forward pack exceeded the {limit:,}-byte scratch budget")
        batch = {"buf": batch["buf"], "base": batch["base"],
                 "spectrum_position": batch["spectrum_position"], "n_spectra": int(batch["n_spectra"])}
        path = out / "blocks" / f"{i:06d}.pt"
        record = save_block(batch, path) | {"ctime_ns": path.stat().st_ctime_ns}
        blocks.append(record)
        stored += record["bytes"]
        if stored > limit:
            raise ValueError(f"forward pack exceeded the {limit:,}-byte scratch budget")
        covered += batch["n_spectra"]
    if len(blocks) != (packed if plan.shape is not None else 0) or lease is None and covered != int(plan.acquisitions.sum()):
        raise ValueError("forward packing lost candidate acquisitions")  # a slice's are checked when all are scored
    meta = {"format": 1, "host": host, "shape": asdict(plan.shape) if plan.shape else None, "parts": plan.parts,
            "lease": None if lease is None else list(lease), "shuffle_seed": shuffle_seed,
            "recipe": predict.host_recipe(cfg), "spectrum_rows": len(spectra), "blocks": blocks,
            "query_acquisitions": plan.query_acquisitions,
            "outputs": {n: receipt.file_digest(out / n) for n in (*predict.HOST_TABLES, "plan.npz")}}
    receipt.write(out / "manifest.json", meta)
    return {"staged": receipt.file_digest(out / "manifest.json"), "blocks": len(blocks),
            "bytes": stored, "apparent_minimum_bytes": lower_bound, "packed_acquisitions": covered}


def probe_collation(loader, blocks: int) -> dict:
    """Collate the first `blocks` blocks as a lease's loader does (its workers, nothing consuming them): the wall to
    the first block (worker start-up), the steady wall per block after it, and the anonymous memory peak of this
    job's scope while the workers run (sampled every 0.2 s), which a lease's host side repeats."""
    with usage.Scope(interval=0.2) as scope:
        started = time.monotonic()
        stamps = []
        batches = iter(loader)
        for batch in batches:
            stamps.append(time.monotonic())
            del batch
            if len(stamps) == blocks:
                break
        del batches  # shuts the workers down inside the sampled window
    if len(stamps) < 2:
        raise ValueError("the collation probe needs at least two blocks")
    report = scope.report()
    return {"blocks": len(stamps), "first_block_s": stamps[0] - started,
            "block_s": (stamps[-1] - stamps[0]) / (len(stamps) - 1),
            "anon_peak_gb": None if report is None else report["anon_peak_gb"], "scope": report}


def plan_stream(donors: Donors, spectra: SpectrumStore, cfg: TrainConfig, records, out: Path,
                loader_workers: int) -> dict:
    """The streamed peaks' plan: how many blocks the shuffled live collation packs (the leases' sizes), its peak
    pairs (the last lease's validation), and a probe of the collation with a lease's `loader_workers`."""
    started = time.monotonic()
    queries = donors.acquisitions(spectra)
    cands = donors.candidates.select(*DRAWINGS)
    qids = predict.validate_inputs(cands, queries, spectra)
    with tempfile.TemporaryDirectory(prefix=".plan.", dir=out) as scratch:
        plan, loader = predict.host_inputs(Path(scratch), cands, qids, queries, spectra, cfg, records,
                                           loader_workers, shuffle_seed=SHUFFLE_SEED)
        planned = time.monotonic() - started
        probe = probe_collation(loader, min(PROBE_BLOCKS, plan.parts)) if plan.parts > 1 else None
    if probe is not None and probe["anon_peak_gb"] is None:
        raise RuntimeError("the collation probe needs cgroup v2 accounting to declare the leases")
    return {"mode": "stream", "blocks": plan.parts, "shuffle_seed": SHUFFLE_SEED, "recipe": predict.host_recipe(cfg),
            "shape": asdict(plan.shape) if plan.shape else None, "packed_acquisitions": int(plan.acquisitions.sum()),
            "peak_pairs": int(plan.offsets[-1]), "plan_s": planned, "loader_workers": loader_workers,
            "probe": probe}


def warm(data: Path, donors: Donors, prepared: Path, out: Path, workers: int, staged: bool, max_bytes: int,
         min_free: int, loader_workers: int | None = None) -> dict:
    labels, weights = donors.labels_and_weights()
    labels.write_parquet(out / "labels.parquet")
    weights.write_parquet(out / "query-weights.parquet")
    cache = mol_cache(data / "cache")
    rows = cache.rows(donors.candidates["smiles"], workers=workers, chunk=256)
    np.save(out / "mol-rows.npy", rows)
    fit = refit.PreparedFit.open(prepared)
    if fit.data != data or fit.manifest["corpus_meta"] != donors.freeze["inputs"]["spectra"]:
        raise ValueError("the packed forward input must share the signed corpus with its guarded fit")
    cfg = TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    spectra, records = SpectrumStore(data / "corpus/spectra_store"), (MolStore(cache), rows)
    packed = (stage_native(donors, spectra, cfg, records, out / "native", min(workers, 4), max_bytes, min_free)
              | {"mode": "staged"} if staged
              else plan_stream(donors, spectra, cfg, records, out, 2 if loader_workers is None else loader_workers))
    return {"cache_recipe": cache.root.name, "cache_generation": cache.generation(),
            "outputs": {name: receipt.file_digest(out / name) for name in WARM_FILES}, "rows": len(rows),
            "native": packed, "guarded_fit": fit.binding["guarded_forward"]}


def pack(data: Path, donors: Donors, warm_dir: Path, prepared: Path, out: Path, workers: int,
         lease: tuple[int, int], max_bytes: int, min_free: int) -> dict:
    """Lease k's slice of the streamed plan, collated by `workers` loader workers and packed to `out/native`."""
    preparation = require_warm(donors, warm_dir)
    native = preparation["native"]
    if native["mode"] != "stream":
        raise ValueError("slices are packed from the streamed plan")
    cache = mol_cache(data / "cache")
    if cache.root.name != preparation["cache_recipe"] or cache.generation() != preparation["cache_generation"]:
        raise ValueError("the molecule cache changed since the warm stage bound its rows")
    rows = np.load(require_file(warm_dir / "mol-rows.npy", preparation["outputs"]["mol-rows.npy"]))
    fit = refit.PreparedFit.open(prepared)
    if fit.binding["guarded_forward"] != preparation["guarded_fit"]:
        raise ValueError("the forward plan was bound to a different guarded fit")
    cfg = TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    spectra = SpectrumStore(data / "corpus/spectra_store")
    started = time.monotonic()
    staged = stage_native(donors, spectra, cfg, (MolStore(cache), rows), out / "native", workers, max_bytes, min_free,
                          shuffle_seed=native["shuffle_seed"], lease=lease)
    header = json.loads((out / "native/manifest.json").read_text())
    if header["parts"] != native["blocks"] or header["recipe"] != native["recipe"]:
        raise ValueError("the packed slice differs from the warm stage's plan")
    return staged | {"lease": list(lease), "seconds": time.monotonic() - started, "workers": workers}


def require_warm(donors: Donors, warm_dir: Path) -> dict:
    preparation = read_manifest(warm_dir / "manifest.json")
    if any(preparation[k] != v for k, v in donors.binding.items()):
        raise ValueError("the forward CPU preparation used a different donor shortlist")
    return preparation


def peaks(data: Path, donors: Donors, warm_dir: Path, prepared: Path, model_run: Path, out: Path, workers: int,
          loader_workers: int | None, lease: tuple[int, int] | None, packed: bool = False) -> dict | None:
    """The native peak export: streamed from the live collation (by default, in `lease` slices) or read from the
    warm stage's staged pack. A lease short of the last returns None: the export is not complete until the last."""
    preparation = require_warm(donors, warm_dir)
    ckpt, provenance = complete_checkpoint(prepared, model_run, donors, data)
    if preparation["guarded_fit"] != provenance["guarded_fit"]:
        raise ValueError("the forward plan was bound to a different guarded fit")
    native = preparation["native"]
    path = out / "peaks"
    done = (path / "complete.json").is_file()
    if native["mode"] == "stream":
        spectra = SpectrumStore(data / "corpus/spectra_store")
        queries = donors.acquisitions(spectra)
        cache = mol_cache(data / "cache")
        if cache.root.name != preparation["cache_recipe"] or cache.generation() != preparation["cache_generation"]:
            raise ValueError("the molecule cache changed since the warm stage bound its rows")
        rows = np.load(require_file(warm_dir / "mol-rows.npy", preparation["outputs"]["mol-rows.npy"]))
        if done:
            cands = donors.candidates.select(*KEYS, "smiles")
            host = predict._host_binding(cands, predict.validate_inputs(cands, queries, spectra), queries, spectra)
        elif packed:
            if lease is None or loader_workers is not None:
                raise ValueError("a packed slice is read by its own lease, without loader workers")
            slice_dir = warm_dir.parent / f"forward-pack-{lease[0]}"
            signed = read_manifest(slice_dir / "manifest.json")
            if signed["lease"] != list(lease) or any(signed[k] != v for k, v in donors.binding.items()):
                raise ValueError("the packed slice belongs to another lease or shortlist")
            stage = require_file(slice_dir / "native/manifest.json", signed["staged"]).parent
            run = partial(predict.forward_scores_with_peaks, ckpt, donors.candidates, queries, None, workers,
                          peaks=path, staged=stage, shuffle_seed=native["shuffle_seed"], lease=lease,
                          expected={"parts": native["blocks"], "recipe": native["recipe"]})
        else:
            run = partial(predict.forward_scores_with_peaks, ckpt, donors.candidates, queries, spectra, workers,
                          peaks=path, records=(MolStore(cache), rows), shuffle_seed=native["shuffle_seed"],
                          loader_workers=loader_workers, lease=lease,
                          expected={"parts": native["blocks"], "recipe": native["recipe"]})
        source = {"stream": native}
    else:
        if lease is not None or loader_workers is not None:
            raise ValueError("a staged pack is read in one lease, without loader workers")
        stage = warm_dir / "native"
        require_file(stage / "manifest.json", native["staged"])
        queries = dict(donors.queries.select("qid", "spectra").iter_rows())
        if done:
            host = predict._staged_header(stage, donors.candidates, queries)["host"]
        else:
            run = partial(predict.forward_scores_with_peaks, ckpt, donors.candidates, queries, None, workers,
                          peaks=path, staged=stage)
        source = native["staged"]
    if done:
        raw = predict._reuse(path, predict._bindings(ckpt, host, torch.bfloat16))
    else:
        use_expandable_segments()
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("guarded donor forward export requires native CUDA BF16")
        if (raw := run()) is None:
            return None
    if not raw.select(*KEYS).equals(donors.candidates.select(*KEYS)):
        raise ValueError("forward peaks altered or reordered the physical roster")
    return provenance | {"native_export": receipt.file_digest(path / "complete.json"),
                         "native_input": source, "precision": "native CUDA BF16",
                         "scored": raw["fwd_ll"].is_not_null().sum()}


def final_outputs(donors: Donors, cache: PeakCache, raw: pl.DataFrame, labels: pl.DataFrame,
                  weights: pl.DataFrame, out: Path, device: torch.device) -> dict:
    if not raw.select(*KEYS).equals(donors.candidates.select(*KEYS)):
        raise ValueError("forward scores must follow the exact physical shortlist")
    expected_folds = rank.folds_of(raw["qid"].to_numpy(), donors.folds, 5).astype(np.int8)
    if (not labels.select(*KEYS).equals(raw.select(*KEYS))
            or not labels["fold"].equals(pl.Series("fold", expected_folds))):
        raise ValueError("forward readout labels lost their physical order or assigned fold")
    values, model, members = fit_oof(cache, labels, donors.folds, weights, device)
    participation = members.join(donors.folds, on="qid", validate="m:1")
    if participation.height != members.height or (participation["fold"] == participation["head"]).any():
        raise ValueError("one readout fit consumed its own held-out donor")
    physical = donors.candidates.select(*DRAWINGS)
    physical.hstack(raw.select("fwd_ll", "fwd_explained")).write_parquet(out / "forward.parquet")
    physical.with_columns(labels["fold"], pl.Series("fwd_readout", values, nan_to_null=True)).write_parquet(
        out / "readout.parquet")
    participation.write_parquet(out / "readout-fit.parquet")
    save_atomic(model, out / "readout-model.pt")
    return {"readout_oof": True, "readout_recipe": model["config"], "readout_precision": "FP32",
            "readout_labels": donors.ranked_receipt["outputs"]["ranked.parquet"],
            "readout_training_counts": participation.group_by("head").len().sort("head").to_dicts(),
            "forward_rows": raw["fwd_ll"].is_not_null().sum(), "readout_rows": int(np.isfinite(values).sum())}


def readout(donors: Donors, source: Path, warm_dir: Path, out: Path) -> dict:
    signed = read_manifest(source / "manifest.json")
    if any(signed[k] != v for k, v in donors.binding.items()):
        raise ValueError("the native forward peak export used a different shortlist")
    path = source / "peaks"
    complete = require_file(path / "complete.json", signed["native_export"])
    native = json.loads(complete.read_text())
    if native["complete"] is not True or native["bindings"]["checkpoint"] != signed["checkpoint"]["sha256"]:
        raise ValueError("the native peak export lacks a bound guarded checkpoint")
    for name, sha in native["outputs"].items():
        if receipt.file_digest(path / name)["sha256"] != sha:
            raise ValueError(f"the completed native peak payload changed: {name}")
    raw = pl.read_parquet(path / "scores.parquet")
    preparation = require_warm(donors, warm_dir)
    labels, weights = (pl.read_parquet(require_file(warm_dir / name, preparation["outputs"][name]))
                       for name in ("labels.parquet", "query-weights.parquet"))
    if not torch.cuda.is_available():
        raise RuntimeError("donor readout fitting requires a CUDA lease")
    provenance = final_outputs(donors, PeakCache(path, raw), raw, labels, weights, out, torch.device("cuda"))
    return {"provenance": provenance | {"checkpoint": signed["checkpoint"], "guarded_fit": signed["guarded_fit"],
                                       "peak_export": signed["native_export"],
                                       "readout_inputs": receipt.file_digest(warm_dir / "manifest.json")},
            "outputs": {name: receipt.file_digest(out / name) for name in SCORE_FILES}}


def lease_of(text: str) -> tuple[int, int]:
    k, n = map(int, text.split("/"))
    if not 0 <= k < n:
        raise argparse.ArgumentTypeError(f"lease {text}: expected K/N with 0 <= K < N")
    return k, n


def main() -> None:
    exit_on_sigterm()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("warm", "pack", "peaks", "readout"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--model-run", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage", action="store_true", help="warm: stage the packed batches on disk for peaks to read "
                        "(about 100 GB for the donor roster) instead of streaming them from the live collation")
    parser.add_argument("--max-pack-gib", type=int, default=96, help="warm --stage: the pack's scratch budget")
    parser.add_argument("--min-free-gb", type=int, default=MIN_FREE // 10**9,
                        help="warm --stage: disk the pack must leave free")
    parser.add_argument("--loader-workers", type=int, help="streamed peaks (and warm's probe of them): the live "
                        "collation's workers")
    parser.add_argument("--lease", type=lease_of, help="streamed peaks (or its pack): export slice K of N (K/N, from 0)")
    parser.add_argument("--packed", action="store_true", help="peaks: read the slice `pack` collated ahead")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or args.max_pack_gib < 1:
        parser.error("expected 1–8 workers and a positive pack budget")
    if args.loader_workers is not None and not 0 <= args.loader_workers <= 8:
        parser.error("expected 0–8 loader workers")
    if (args.phase in ("warm", "pack", "peaks") and args.prepared is None
            or args.phase == "peaks" and args.model_run is None):
        parser.error("warm and peaks require --prepared; peaks also requires --model-run")
    work, data = args.work.resolve(), args.data.resolve()
    if args.phase == "pack" and args.lease is None:
        parser.error("pack requires --lease")
    folder = {"warm": "forward-warm", "peaks": "forward-peaks", "readout": "forward-scores",
              "pack": f"forward-pack-{args.lease[0] if args.lease else 0}"}[args.phase]
    out = work / folder
    with locked(work / f".{folder}.lock"):
        persistent = args.phase == "peaks"
        if args.phase == "pack" and (out / "manifest.json").exists():
            print(out / "manifest.json")  # packed already, by a job a stopped driver left running: the driver checks it
            return
        if (out / "manifest.json").exists() or (out.exists() and not persistent):
            raise FileExistsError(out)
        if persistent:
            out.mkdir(exist_ok=True)
        location = nullcontext(out) if persistent else tempfile.TemporaryDirectory(prefix=f".{folder}.", dir=work)
        with location as name:
            stage = Path(name)
            with usage.Scope(whole=True) as scope:
                donors = Donors.open(work)
                if args.phase == "warm":
                    report = warm(data, donors, args.prepared.resolve(), stage, args.workers, args.stage,
                                  args.max_pack_gib << 30, args.min_free_gb * 10**9, args.loader_workers)
                elif args.phase == "pack":
                    report = pack(data, donors, work / "forward-warm", args.prepared.resolve(), stage, args.workers,
                                  args.lease, args.max_pack_gib << 30, args.min_free_gb * 10**9)
                elif args.phase == "peaks":
                    report = peaks(data, donors, work / "forward-warm", args.prepared.resolve(),
                                   args.model_run.resolve(), stage, args.workers, args.loader_workers, args.lease,
                                   args.packed)
                    if report is None:
                        print(f"lease {args.lease[0]} of {args.lease[1]} exported; the export completes on the last")
                        return
                else:
                    report = readout(donors, work / "forward-peaks", work / "forward-warm", stage)
            receipt.write(stage / "manifest.json", {"format": 1, **donors.binding, **report,
                                                   "scope": scope.report(), "source": receipt.source_digests()})
            if stage != out:
                stage.rename(out)
    print(out / "manifest.json")


if __name__ == "__main__":
    main()
