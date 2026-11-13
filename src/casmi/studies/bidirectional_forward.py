"""Zero-training, gate-free physical-ion diagnostics of unchanged forward parents.

The parent network, learned gate, top-128 likelihood and acquisition conditioning
are untouched. A versioned shared collator integrates its ungated item law into
.01-Da Gaussian mass bins against all retained SpectrumStore support. Features
are ranking surrogates on processed support, not censored-spectrum likelihoods.

GPU and multicore inventory commands must run through mlq. Score complete-query
shards and merge only their exhaustive key union; never rank-truncate a shard.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.data import ITEMS, BatchShape, MoleculeSource, item_costs
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.reductions import require_native_bf16
from casmi.forward.score import PackedItems, candidate_store, load_model
from casmi.forward.train import TrainConfig, collate_fitting
from casmi.forward.v4 import V4Config, bin_objectives, major_hurdle
from casmi.forward.v4_data import GRID_GEOMETRY_RULE
from casmi.forward.v4_readout import GridReadoutCollator, grid_shape
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.studies.refactor_eval import BASE, ROUTE_DROP, validate_extra
from casmi.studies.set_forward import atomic_json, file_hash, formula_rr

ROOT = Path(__file__).resolve().parents[3]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
OUT = ROOT / "data/tmp/refactor_iter2_20261107/bidirectional_v3"
NOVELTY = ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet"
MEMO = ROOT / "data/tmp/directions_20261025/scratch/memo_pairs.parquet"
KEYS = ["qid", "ik14"]
PARENTS = {"v2": ROOT / "runs/forward/v2/best.pt", "v3_set": ROOT / "runs/forward/v3_set/best.pt"}
PREFIX = {"v2": "biv2", "v3_set": "biv3"}
PRIMARY = ("neg_unobs_total", "neg_unobs_l2", "neg_unobs_max", "neg_unobs_hurdle", "neg_js", "neg_reverse_kl")
RAW128 = ("raw128_neg_total", "raw128_neg_l2", "raw128_neg_max", "raw128_neg_hurdle")
RAW_ALL = ("raw_all_gaussian_neg_total", "raw_all_gaussian_neg_l2", "raw_all_gaussian_neg_max",
           "raw_all_gaussian_neg_hurdle")
SCORES = (*PRIMARY, *RAW128, *RAW_ALL, "observed_mass")
AUDIT = ("parent_ll", "parent_explained", "noise_share", "n_signal_items", "n_formula_rows", "n_fragments",
         "mass_error", "signal_spectra", "raw_support_spectra", "uncapped_spectra", "requested_spectra",
         "stored_peak_count", "raw_peak_count")
COMPACT_SHA256 = "9b457ebde323dc1b1be424f1ad3984054a417cb20d98724112d22a5652d603c4"
MATH_SOURCES = ("forward/v4.py", "forward/v4_data.py", "forward/v4_readout.py", "forward/model.py", "forward/data.py")


def policy() -> V4Config:
    """Only bin-objective constants are used; no v4 model or gate migration occurs."""
    if GRID_GEOMETRY_RULE != "positive_width_intersection_v3":
        raise RuntimeError("readout requires the reviewed positive-width P/Q grid geometry")
    return V4Config(arm="A", lib_dropout=0.0, background_eta=0.02, detection_threshold=0.01,
                    hurdle_softness=0.5, grid_width=0.01, tail_sigma=8.0, target_rule="gaussian_observed_v2")


def ungate(log_item: torch.Tensor, gate: torch.Tensor, row_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert the parent's finite bounded keep-gate; leave invalid items at -inf."""
    row_spec = row_spec.long()
    signal = log_item - F.logsigmoid(-gate)[row_spec, None]
    finite_rows = torch.isfinite(signal).any(-1).to(torch.int32)
    has_signal = torch.zeros_like(gate, dtype=torch.int32).index_add(0, row_spec, finite_rows) > 0
    return signal, has_signal


def raw_top128(batch: dict, log_signal: torch.Tensor, has_signal: torch.Tensor,
               cfg: V4Config) -> dict[str, torch.Tensor]:
    """Literal latent-item reach mask of parent e_item edges; explicitly alias-sensitive.

    This diagnostic deliberately sees only the parent's retained top128 matching
    edges, including capped acquisitions. It is an alias/censor diagnostic,
    separate from the primary Gaussian bins and all-support absence masks.
    """
    probability = torch.exp(log_signal).reshape(-1)
    item = batch["e_item"].long()
    reached = torch.zeros_like(probability, dtype=torch.int32).scatter_reduce(
        0, item, (batch["peak_w"][batch["e_peak"].long()] > 0).to(torch.int32), reduce="amax", include_self=True) > 0
    unmatched = torch.where(reached, 0.0, probability)
    spec = batch["row_spec"].long().repeat_interleave(ITEMS)
    zeros = probability.new_zeros(has_signal.shape[0])
    return {
        "total": zeros.index_add(0, spec, unmatched),
        "l2": zeros.index_add(0, spec, unmatched.square()),
        "max": zeros.scatter_reduce(0, spec, unmatched, reduce="amax", include_self=True),
        "hurdle": zeros.index_add(0, spec, major_hurdle(unmatched, cfg.detection_threshold, cfg.hurdle_softness)),
    }


def reduce_parent(batch: dict, parent_output: dict, cfg: V4Config) -> dict[str, torch.Tensor]:
    """Reduce all item/bin tensors to per-spectrum values before returning from GPU."""
    row_spec = batch["row_spec"].long()
    signal, has_signal = ungate(parent_output["log_item"], parent_output["noise_gate"], row_spec)
    integrated = bin_objectives(batch, signal, has_signal, cfg)
    literal = raw_top128(batch, signal, has_signal, cfg)
    usable = batch["spec_valid"] & batch["v4_support_valid"] & has_signal
    absence = usable & batch["readout_uncapped"]
    values = torch.stack([
        -integrated["fp_unmatched_total"], -integrated["fp_unmatched_l2"], -integrated["fp_unmatched_max"],
        -integrated["fp_unobserved_hurdle"], -integrated["fp_js"], -integrated["fp_reverse_kl"],
        *[-literal[name] for name in ("total", "l2", "max", "hurdle")],
        *[-integrated[f"raw_unmatched_{name}"] for name in ("total", "l2", "max", "hurdle")],
        integrated["fp_observed_mass"],
    ], -1)
    masks = torch.stack([absence] * 4 + [usable] * 6 + [absence] * 4 + [usable], -1)
    values = torch.where(masks, values, 0.0)
    size = has_signal.shape[0]
    zero = signal.new_zeros(size)
    n_items = zero.index_add(0, row_spec, torch.isfinite(signal).sum(-1).float())
    n_rows = zero.index_add(0, row_spec, torch.isfinite(signal).any(-1).float())
    pair_spec = row_spec[batch["pair_row"].long()]
    n_fragments = zero.index_add(0, pair_spec, torch.ones_like(pair_spec, dtype=torch.float32))
    audit = torch.stack([
        parent_output["spec_ll"], parent_output["explained"], torch.sigmoid(parent_output["noise_gate"]),
        n_items, n_rows, n_fragments, integrated["fp_mass_error"], has_signal.float(),
        batch["v4_support_valid"].float(), batch["readout_uncapped"].float(), torch.ones_like(zero),
        batch["readout_stored_count"].float(), batch["readout_raw_count"].float(),
    ], -1)
    audit = torch.where(batch["spec_valid"][:, None], audit, 0.0)
    return {"features": values, "feature_valid": masks, "audit": audit}


class ParentReadout(nn.Module):
    """One unchanged parent execution, followed only by versioned probability reductions."""
    def __init__(self, parent: ForwardModel):
        super().__init__()
        if type(parent) is not ForwardModel:
            raise TypeError("zero-shot study requires an unchanged graph ForwardModel, not a migrated v4 model")
        if parent.per_peak_noise:  # `ungate` inverts one keep-gate per spectrum; per-peak gates are per peak
            raise ValueError("zero-shot study requires a per-spectrum noise gate (noise_gate='molecule')")
        self.parent = parent.eval()
        self.policy = policy()

    def _validate(self, batch, *, amp_dtype=None):
        if batch["row_spec"].device.type != "cuda":
            raise RuntimeError("parent neural readout requires CUDA; no CPU fallback")
        require_native_bf16()
        if amp_dtype is None:
            if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
                raise RuntimeError("parent readout requires actual native BF16 autocast")
        elif amp_dtype != torch.bfloat16:
            raise RuntimeError("parent readout requires declared BF16 graph AMP")
        return self.parent._validate_forward(batch, amp_dtype=amp_dtype)

    def _static_forward(self):
        return self._forward_tensor, self._validate

    def _forward_tensor(self, batch):
        return reduce_parent(batch, self.parent._forward_tensor(batch), self.policy)

    def forward(self, batch):
        self._validate(batch)
        return self._forward_tensor(batch)


def protocol(compact: Path) -> dict:
    """Frozen mathematics and fitting policy, independent of operational batch capacity."""
    if file_hash(compact) != COMPACT_SHA256:
        raise ValueError("compact4 input differs from the root-selected premeasurement artifact")
    return {
        "version": 3, "parents": {name: {"path": str(path), "sha256": file_hash(path)}
                                   for name, path in PARENTS.items()},
        "conditioning": "native parent lib/domain/adduct/CE and learned glob+condition gate; no training/migration",
        "measurement": "each parent's own fixed checkpoint offsets/sigma; .01Da finite-range normalized bins; 8sigma",
        "background_eta": 0.02, "detection_threshold": 0.01, "hurdle_softness": 0.5,
        "target_rule": "gaussian_observed_v2",
        "grid_geometry_rule": GRID_GEOMETRY_RULE,
        "grid_endpoint_policy": "exclude empty hi<=lo kernel/bin intersections before CDF; never clamp a positive-mass edge",
        "target": "W=sum normalized retained sqrt-intensity weights times finite-range8sigma Gaussian bin mass; "
                  "Q centers=observed mz, no second offset; Q sigma uses the same fixed parent measurement widths; "
                  "W_eta=(1-eta)*W+eta*normalized uniform range mass",
        "retired_v1": "hard point-to-bin target failed pure-math boundary-sign diagnostic before any feature-quality measurement",
        "retired_v2_execution": "zero-measure endpoint cell could be removed before sparse lookup; no feature-quality run occurred",
        "js": "JS(Psignal,W_eta), analytic unrepresented zero-signal target mass included",
        "reverse_kl": "KL(Psignal||W_eta), analytic unrepresented mass included; neither argument is a point density",
        "primary": list(PRIMARY), "literal_raw_arm": list(RAW128), "audit_only_scores": [*RAW_ALL, "observed_mass"],
        "support": "finite parent signal + real spectrum + positive raw retained support; no-item auxiliary unsupported",
        "absence_aggregation": "physical-bin and all-support Gaussian raw absence stats: eligible stored-count<512 spectra only",
        "literal_raw_aggregation": "mean all eligible spectra, including capped512; explicitly top128/censor/alias-sensitive diagnostic",
        "other_aggregation": "mean over all eligible spectra; all stored top512 support, not parent top128",
        "raw128": "ungated latent mass not reached by a positive-weight parent top128 e_item edge; alias-sensitive",
        "unsupported": "center finite candidate feature values by query mean, fill only unsupported rows with0",
        "ridge": 0.001, "smooth": 0.03, "dual_protocols": {"full": [], "route_free": ROUTE_DROP},
        "compact": {"path": str(compact.resolve()), "sha256": file_hash(compact), "label": "compact, not orthogonal"},
        "matched_reference_tags": ["compact_full_r0.001", "compact_route_free_r0.001"],
        "mandatory_references": {name: {"path": str(BASE / file), "sha256": file_hash(BASE / file)} for name, file in (
            ("full", "poe_v2_oof_0.03.npy"), ("route_free", "abl_gen_oof_0.03.npy"))},
        "uncertainty": "paired2000 query-stratified draws/90% intervals; conditional on fixed shortlist/checkpoint/program",
        "prediction": "physical-bin concentration may add evidence beyond total coverage; raw128 wins alone can be alias/censor artifacts",
    }


def bindings(args) -> dict:
    paths = [args.shortlist, args.queries, args.ckpt, args.manifest, Path(__file__).resolve(),
             NOVELTY, ROOT / "src/casmi/studies/set_forward.py"]
    paths += [ROOT / "src/casmi" / name for name in (
        "forward/model.py", "forward/data.py", "forward/score.py", "forward/v4.py", "forward/v4_data.py",
        "forward/v4_readout.py", "forward/train.py", "forward/reductions.py", "cuda_graph.py", "molstore.py", "fragments.py",
    )]
    paths += [args.spectra / name for name in ("adducts.txt", "meta.parquet")]
    result = {str(p.resolve()): file_hash(p) for p in paths}
    for name in ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy"):
        path = args.spectra / name
        stat = path.stat()
        result[f"size_mtime_ns:{path.resolve()}"] = f"{stat.st_size}:{stat.st_mtime_ns}"
    return result


def verify_manifest(args) -> dict:
    manifest = json.loads(args.manifest.read_text())
    frozen = manifest["protocol"]["parents"][args.parent]
    if frozen["sha256"] != file_hash(args.ckpt) or Path(frozen["path"]).resolve() != args.ckpt.resolve():
        raise ValueError("parent checkpoint differs from the premeasurement manifest")
    if manifest["shortlist_sha256"] != file_hash(args.shortlist):
        raise ValueError("shortlist differs from premeasurement manifest")
    if manifest["study_source_sha256"] != file_hash(Path(__file__)):
        raise ValueError("study source changed after the feature/fitting policy was frozen")
    for path, expected in manifest["math_source_hashes"].items():
        if file_hash(Path(path)) != expected:
            raise ValueError(f"integration or parent source changed after protocol freeze: {path}")
    return manifest


def components(args, cfg, reference):
    cands = (pl.scan_parquet(args.shortlist).filter(pl.col("qid") % args.n_shards == args.shard)
             .select(*KEYS, "smiles").collect())
    if cands.is_empty():
        raise ValueError("empty query shard")
    store, mol_index = candidate_store(cands["smiles"].to_list(), args.workers)
    queries = read_queries(args.queries)
    qspec = dict(queries.select("qid", "spectra").iter_rows())
    usable = store.status[mol_index] != 2
    items = [(int(m), list(qspec[q])) for m, q, good in zip(mol_index, cands["qid"], usable, strict=True) if good]
    spectra = SpectrumStore(args.spectra)
    units = [(i, m, specs[j:j + cfg.spectra_per_mol]) for i, (m, specs) in enumerate(items)
             for j in range(0, len(specs), cfg.spectra_per_mol)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(m, s) for _, m, s in units], cfg.max_peaks)
    base = BatchShape.fit(costs, args.pair_budget, cfg.shape_quantile, cfg.row_len, cfg.chunk_len, cfg.edges_per_peak)
    shape = grid_shape(base, grid_edges=args.grid_edges, grid_bins=args.grid_bins)
    collator = GridReadoutCollator(spectra, shape, reference, max_peaks=cfg.max_peaks,
                                  intensity_power=cfg.intensity_power, pair_codes=True)
    dataset = PackedItems(store, collator, units, costs)
    return cands, usable, items, shape, collator, dataset


def parent_metadata(path: Path):
    """Checkpoint I/O only; never constructs or executes a neural model on CPU."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig()
    apply_overrides(cfg, state["config"], ignore_unknown=True)
    cfg.model = ForwardConfig(**state["config"]["model"])
    reference = {name: state["model"][name].numpy().copy()
                 for name in ("offset_ppm", "log_sigma_ppm", "log_sigma_abs")}
    return cfg, reference


def inventory(args):
    started = time.monotonic()
    verify_manifest(args)
    cfg, reference = parent_metadata(args.ckpt)
    cands, usable, items, shape, collator, dataset = components(args, cfg, reference)
    records = []
    for logical, units in enumerate(dataset.batches[:args.profile_batches]):
        t0 = time.monotonic()
        parts = collate_fitting(collator, [(MoleculeSource(dataset.store, m), specs) for _, m, specs in units])
        records.append({"logical_batch": logical, "seconds": time.monotonic() - t0,
                        "physical_parts": len(parts), "spectra": sum(p[1]["n_spectra"] for p in parts),
                        "grid_edges": [p[1]["grid_edges"] for p in parts], "grid_bins": [p[1]["grid_bins"] for p in parts]})
        del parts
    _, nbytes = shape.layout()
    result = {"parent": args.parent, "shard": args.shard, "n_shards": args.n_shards,
              "rows": cands.height, "queries": cands["qid"].n_unique(), "usable_molecules_rows": int(usable.sum()),
              "requested_usable_spectra": sum(len(s) for _, s in items), "logical_batches": len(dataset),
              "shape": asdict(shape), "host_buffer_bytes": nbytes,
              "profile_scope": "first declared logical batches only; CPU layout timing, no neural execution or quality evidence",
              "profile": records, "seconds": time.monotonic() - started, "bindings": bindings(args)}
    dest = args.out / f"{args.parent}_inventory_{args.shard:03d}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(dest, result)
    print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def score_shard(args):
    started = time.monotonic()
    verify_manifest(args)
    cache = args.out / "compiler_cache"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str((cache / "inductor").resolve()))
    os.environ.setdefault("TRITON_CACHE_DIR", str((cache / "triton").resolve()))
    use_expandable_segments()
    require_native_bf16()
    parent, cfg = load_model(args.ckpt, torch.device("cuda"), pair_lse_backend="scatter")
    reference = {name: getattr(parent, name).detach().cpu().numpy().copy()
                 for name in ("offset_ppm", "log_sigma_ppm", "log_sigma_abs")}
    cands, usable, items, shape, _, dataset = components(args, cfg, reference)
    source = bindings(args)
    dest = args.out / "shards" / f"{args.parent}_{args.shard:03d}_of_{args.n_shards:03d}.parquet"
    if dest.exists():
        raise FileExistsError(f"completed shard already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = {"state": "running", "parent": args.parent, "shard": args.shard, "n_shards": args.n_shards,
              "rows": cands.height, "queries": cands["qid"].unique().sort().to_list(), "bindings": source,
              "shape": asdict(shape), "pair_budget": args.pair_budget, "completed_rows": 0}
    atomic_json(dest.with_suffix(".json"), record)
    print(f"{args.parent} shard{args.shard}/{args.n_shards}: {cands.height} rows; {len(dataset)} logical batches", flush=True)
    model = ParentReadout(parent).eval()
    device = torch.device("cuda")
    forward = GraphedForward(model, compile_static(model, cfg.compile_mode, fullgraph=True),
                             StaticBatch(shape, device), torch.bfloat16)
    loader = DataLoader(dataset, batch_size=None, num_workers=args.workers, pin_memory=True,
                        prefetch_factor=1 if args.workers else None)
    totals = torch.zeros((len(items), len(SCORES)), dtype=torch.float64, device=device)
    counts = torch.zeros_like(totals)
    audit = torch.zeros((len(items), len(AUDIT)), dtype=torch.float64, device=device)
    for b, batch in enumerate(loader):
        out = forward(batch["buf"])
        n = batch["n_spectra"]
        owner = batch["owner"].to(device, non_blocking=True)
        totals.index_add_(0, owner, out["features"][:n].double())
        counts.index_add_(0, owner, out["feature_valid"][:n].double())
        audit.index_add_(0, owner, out["audit"][:n].double())
        if b % 10 == 0:
            print(f"physical batch{b} elapsed{time.monotonic()-started:.1f}s", flush=True)
    total, count, raw_audit = totals.cpu().numpy(), counts.cpu().numpy(), audit.cpu().numpy()
    if not np.isfinite(total).all() or not np.isfinite(raw_audit).all():
        raise FloatingPointError("nonfinite parent or integrated readout on model-supported rows")
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    requested = np.array([len(s) for _, s in items])
    if not np.array_equal(raw_audit[:, AUDIT.index("requested_spectra")], requested):
        raise ValueError("scorer lost or repeated an acquisition")
    if source != bindings(args):
        raise RuntimeError("frozen inputs or source changed during scoring")
    cols = {}
    tag = PREFIX[args.parent]
    for j, name in enumerate(SCORES):
        value = np.full(cands.height, np.nan)
        value[usable] = mean[:, j]
        cols[f"{tag}_{name}"] = pl.Series(value, nan_to_null=True)
        nvalid = np.zeros(cands.height, np.uint32)
        nvalid[usable] = count[:, j].astype(np.uint32)
        cols[f"{tag}_{name}_n_spectra"] = pl.Series(nvalid)
    for j, name in enumerate(AUDIT):
        value = np.full(cands.height, np.nan)
        data = raw_audit[:, j] if name.endswith("spectra") or name == "parent_ll" else raw_audit[:, j] / requested
        value[usable] = data
        cols[f"{tag}_{name}"] = pl.Series(value, nan_to_null=True)
    raw = cands.select(KEYS).with_columns(*[series.alias(name) for name, series in cols.items()],
                                        pl.Series(f"{tag}_molecule_usable", usable))
    tmp = dest.with_suffix(".partial.parquet")
    raw.write_parquet(tmp)
    tmp.replace(dest)
    record.update(state="completed", completed_rows=raw.height, seconds=time.monotonic()-started,
                  parquet_sha256=file_hash(dest))
    atomic_json(dest.with_suffix(".json"), record)
    print(json.dumps({k: record[k] for k in ("parent", "shard", "rows", "state", "seconds")}), flush=True)


def prepare_features(short: pl.DataFrame, raw: pl.DataFrame, parent: str) -> tuple[dict[str, pl.DataFrame], dict]:
    if raw.select(KEYS).is_duplicated().any() or raw.height != short.height:
        raise ValueError("raw scores are incomplete or repeat a key")
    if raw.select(KEYS).join(short.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("raw scores contain keys outside the shortlist")
    tag = PREFIX[parent]
    frames, audit = {}, {}
    for arm, names in (("primary", PRIMARY), ("raw128", RAW128)):
        cols = [f"{tag}_{name}" for name in names]
        clean = {c: pl.when(pl.col(c).is_finite()).then(pl.col(c)) for c in cols}
        frames[arm] = raw.select(*KEYS, *[(clean[c] - clean[c].mean().over("qid")).fill_null(0.0).alias(c) for c in cols])
        audit[arm] = {"invalid_rows": {c: raw.select((~pl.col(c).is_finite().fill_null(False)).sum()).item() for c in cols},
                      "orientation": "all higher=better; centered by finite query mean; unsupported rows at zero"}
    audit["audit_only"] = {"invalid_rows": {
        f"{tag}_{name}": raw.select((~pl.col(f"{tag}_{name}").is_finite().fill_null(False)).sum()).item()
        for name in (*RAW_ALL, "observed_mass")}}
    return frames, audit


def standalone(short, raw, names):
    q = pl.read_parquet(NOVELTY).join(short.select("qid").unique(), on="qid", how="inner").sort("qid")
    t = short.join(raw, on=KEYS, how="left", validate="1:1")
    truth_q = short.group_by("qid").agg(pl.col("is_true").any().alias("truth_present"))
    q = q.join(truth_q, on="qid", validate="1:1")
    result = {"definition": "unweighted expected-tie within-formula RR25/top1; unsupported negatives at finite query mean; absent/unsupported truths zero",
              "scores": {}}
    for name in names:
        r = q.join(formula_rr(t, name, q["qid"]), on="qid", validate="1:1")
        result["scores"][name] = {}
        for scope, frame in (("all", r), ("truth_present", r.filter("truth_present"))):
            result["scores"][name][scope] = {
                "n": frame.height, "rr25": frame["rr25"].mean(), "top1": frame["top1"].mean(),
                "cells": frame.group_by("pool", "cls").agg(pl.len().alias("n"), pl.col("rr25").mean(),
                                                              pl.col("top1").mean()).sort("pool", "cls").to_dicts()}
    return result


def correlations(short, raw, parent):
    tag = PREFIX[parent]
    scores = [f"{tag}_{name}" for name in SCORES]
    frame = short.select(*KEYS, "formula").join(raw, on=KEYS, how="left", validate="1:1")
    result = []
    for count in ("n_signal_items", "n_formula_rows", "n_fragments"):
        name = f"{tag}_{count}"
        for score in scores:
            valid = (pl.col(score).is_finite() & pl.col(name).is_finite()).fill_null(False)
            z = frame.group_by("qid", "formula").agg(valid.sum().alias("n"),
                pl.corr(pl.col(score).filter(valid), pl.col(name).filter(valid), method="spearman").alias("rho"))
            z = z.filter((pl.col("n") >= 3) & pl.col("rho").is_finite())
            result.append({"score": score, "count": count, "n_groups": z.height,
                           "mean_spearman": z["rho"].mean(), "median_spearman": z["rho"].median()})
    memo = []
    if MEMO.exists():
        m = pl.read_parquet(MEMO, columns=[*KEYS, "r_maxsim", "grp"]).join(raw, on=KEYS, how="inner")
        for score in scores:
            valid = (pl.col(score).is_finite() & pl.col("r_maxsim").is_finite()).fill_null(False)
            z = m.group_by("qid", "grp").agg(valid.sum().alias("n"),
                pl.corr(pl.col(score).filter(valid), pl.col("r_maxsim").filter(valid), method="spearman").alias("rho"))
            z = z.filter((pl.col("n") >= 10) & pl.col("rho").is_finite())
            memo.append({"score": score, "n_groups": z.height, "mean_spearman": z["rho"].mean(),
                         "median_spearman": z["rho"].median()})
    return {"fragment_counts": result, "training_similarity": memo,
            "training_similarity_scope": "frozen memo_pairs selected rival subset, not all shortlist candidates"}


def merge(args):
    started = time.monotonic()
    verify_manifest(args)
    short = pl.read_parquet(args.shortlist, columns=[*KEYS, "formula", "is_true"])
    parts, common, seconds = [], None, []
    for i in range(args.n_shards):
        path = args.out / "shards" / f"{args.parent}_{i:03d}_of_{args.n_shards:03d}.parquet"
        receipt = json.loads(path.with_suffix(".json").read_text())
        if receipt["state"] != "completed" or receipt["shard"] != i or receipt["n_shards"] != args.n_shards:
            raise ValueError("incomplete or wrong-index shard receipt")
        if file_hash(path) != receipt["parquet_sha256"] or (common is not None and common != receipt["bindings"]):
            raise ValueError("corrupted or mixed-source shard")
        common = receipt["bindings"]
        part = pl.read_parquet(path)
        if (part.height != receipt["rows"] or part.height != receipt["completed_rows"]
                or part["qid"].unique().sort().to_list() != receipt["queries"]
                or part.filter(pl.col("qid") % args.n_shards != i).height):
            raise ValueError("shard query partition mismatch")
        parts.append(part)
        seconds.append(receipt["seconds"])
    if common != bindings(args):
        raise ValueError("frozen source/input binding differs at merge")
    raw = pl.concat(parts, how="vertical")
    frames, coverage = prepare_features(short, raw, args.parent)
    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / f"{args.parent}_raw_audit.parquet"
    raw.write_parquet(raw_path)
    for arm, frame in frames.items():
        path = args.out / f"{args.parent}_{arm}_extra.parquet"
        frame.write_parquet(path)
        validate_extra(path, short.select(KEYS))
    tag = PREFIX[args.parent]
    result = {"parent": args.parent, "rows": raw.height, "queries": raw["qid"].n_unique(),
              "coverage": coverage, "standalone": standalone(short, raw, [f"{tag}_parent_ll", *[f"{tag}_{n}" for n in SCORES]]),
              "correlations": correlations(short, raw, args.parent), "shard_wrapper_seconds": seconds,
              "protocol": json.loads(args.manifest.read_text())["protocol"], "bindings": common,
              "seconds_before_report_write": time.monotonic()-started}
    atomic_json(args.out / f"{args.parent}_report.json", result)
    print(json.dumps({k: result[k] for k in ("parent", "rows", "queries", "shard_wrapper_seconds", "seconds_before_report_write")}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--inventory", action="store_true")
    action.add_argument("--score", action="store_true")
    action.add_argument("--merge", action="store_true")
    ap.add_argument("--parent", choices=PARENTS, default="v2")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--compact", type=Path, default=ROOT / "data/tmp/refactor_20261106/compact_ortho_extra.parquet")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pair-budget", type=int, default=250_000)
    ap.add_argument("--grid-edges", type=int, default=4_000_000)
    ap.add_argument("--grid-bins", type=int, default=1_000_000)
    ap.add_argument("--profile-batches", type=int, default=3)
    args = ap.parse_args()
    args.ckpt = args.ckpt or PARENTS[args.parent]
    args.manifest = args.manifest or args.out / "frozen_protocol.json"
    if args.n_shards < 1 or not 0 <= args.shard < args.n_shards or args.workers < 0:
        ap.error("invalid shard/worker configuration")
    if args.freeze:
        if args.manifest.exists():
            raise FileExistsError("premeasurement manifest already exists")
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.manifest, {"protocol": protocol(args.compact), "shortlist_sha256": file_hash(args.shortlist),
                                    "study_source_sha256": file_hash(Path(__file__)),
                                    "math_source_hashes": {str((ROOT / "src/casmi" / name).resolve()):
                                                           file_hash(ROOT / "src/casmi" / name) for name in MATH_SOURCES}})
    elif args.inventory:
        inventory(args)
    elif args.score:
        score_shard(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
