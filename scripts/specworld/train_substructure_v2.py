"""Graph-captured training and signed null calibration for SpecWorld substructure v2."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from casmi import receipt
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import StaticBatch, use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, acquisition_features, unpack_bits
from casmi.specworld.training import BucketStep, FitThroughput, OwnerRows, compile_objective
from casmi.training import EMA, lr_at, param_groups
from scripts.neuralms.fitdata import SEED
from scripts.specworld.pack_substructure_v2 import ANALOG_PEAKS, ARRAYS, CAL_FIT, PEAKS, SCANS

FORMAT = "casmi-specworld-substructure-v2"


def load_bank(path):
    meta = json.loads((path / "pack.json").read_text())
    if meta["format"] != 1 or meta["owners"] != 240400 or set(meta["files"]) != set(ARRAYS):
        raise ValueError("unsupported signed resident pack")
    bank = {}
    for key in ARRAYS:
        file = path / f"{key}.npy"
        if file.stat().st_size != meta["files"][key]["bytes"]:
            raise ValueError(f"resident array size changed: {key}")
        bank[key] = torch.from_numpy(np.load(file, mmap_mode="c", allow_pickle=False)).cuda()
    return meta, bank


def resident_inputs(bank, view, donors):
    mz = bank["mz"][view].flatten(1)
    weight = bank["weight"][view].float()
    weight = (weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)).flatten(1)
    lane = torch.arange(SCANS, device=mz.device).repeat_interleave(PEAKS).expand_as(mz)
    analog_mz = bank["mz"][donors][..., :ANALOG_PEAKS].contiguous()
    analog_weight = bank["weight"][donors][..., :ANALOG_PEAKS].float()
    adduct = bank["adduct"][donors].long()
    valid = (donors > 0) & (adduct >= 0) & (analog_weight > 0).any(-1)
    spec = SpecAnalogBatch(
        mz, weight, lane, weight > 0, bank["adduct"][view].long(), bank["ce"][view],
        bank["pmz"][view], bank["polarity"][view].long(),
        analog_mz, analog_weight, bank["pmz"][donors], valid, analog_adduct=adduct,
    )
    owner = bank["owner"][donors].clamp_min(0)
    return spec, unpack_bits(bank["target"][owner])


def score_logits(model, bank, owners, views, donors):
    spec, bits = resident_inputs(bank, views, donors)
    formula = bank["formula"][owners]
    _, prior, residual = model(spec, formula, bits)
    return prior, residual, acquisition_features(formula, spec, model.n_adducts)


def train_objective(model, bank, visits):
    length = bank["target"].size(0)
    idx = torch.where(visits >= 0, visits, bank["pad_owner"]) if "pad_owner" in bank else visits.clamp_min(0)
    owners = idx % length
    view = bank["views"].flatten(0, 1)[idx]
    donor = bank["donors"].flatten(0, 1)[idx]
    spec, bits = resident_inputs(bank, view, donor)
    _, prior, residual = model(spec, bank["formula"][owners], bits)
    target = unpack_bits(bank["target"][owners]).float()
    active = visits >= 0
    count = active.sum().clamp_min(1)
    prior_bce = F.binary_cross_entropy_with_logits(prior, target, reduction="none").mean(-1)
    post_bce = F.binary_cross_entropy_with_logits(prior.detach() + residual, target, reduction="none").mean(-1)
    return (prior_bce * active).sum() / count, (post_bce * active).sum() / count


def visit_order(owners, passes, batch_size, *, active=None):
    rng = np.random.default_rng(SEED)
    batches = []
    active = np.arange(owners) if active is None else active
    count = len(active)
    width = math.ceil(count / batch_size) * batch_size
    for epoch in range(passes):
        visits = np.full(width, -1, np.int32)
        visits[:count] = rng.permutation(active) + epoch * owners
        batches.append(visits.reshape(-1, batch_size))
    return np.concatenate(batches)


@torch.inference_mode()
def freeze_calibration(model, bank):
    model.eval()
    owners, views, donors = (bank["cal_" + k] for k in ("owner", "views", "donors"))
    # Split by signed owner first. Fit the nuisance model and shared directions on
    # controls from one split, then score independently paired audit owners.
    train_count = CAL_FIT
    if len(owners) != 24576:
        raise ValueError("unexpected calibration owner tape")
    pmz = bank["pmz"][views[:, 0]].cpu().numpy()
    matched = bank["cal_swap"].cpu().numpy()
    device = owners.device
    model_call = torch.compile(lambda o, v, d: score_logits(model, bank, o, v, d), fullgraph=True)
    measured, swapped, nuisance = [], [], []
    selected = np.flatnonzero(matched >= 0)
    # Keep shape fixed and discard the padded tail from the calibration sample.
    for start in range(0, len(selected), 192):
        indices = selected[start:start + 192]
        padded = np.pad(indices, (0, 192 - len(indices)), mode="edge")
        i = torch.as_tensor(padded, device=device)
        j = torch.as_tensor(matched[padded], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, r, rx = model_call(owners[i], views[i], donors[i])
            _, w, wx = model_call(owners[i], views[j], donors[j])
        measured.append(r[:len(indices)])
        swapped.append(w[:len(indices)])
        nuisance.append((rx[:len(indices)], wx[:len(indices)]))
    right, wrong = torch.cat(measured), torch.cat(swapped)
    rx, wx = (torch.cat(x) for x in zip(*nuisance, strict=True))
    fit = int(np.searchsorted(selected, train_count))
    if fit < 15000 or len(selected) - fit < 7500:
        raise ValueError("matched fit controls lost required coverage")
    x, y = wx[:fit].double(), wrong[:fit].double()
    gram = x.T @ x
    diag = torch.eye(gram.size(0), dtype=gram.dtype, device=device) * 2
    diag[0, 0] = 0
    coef = torch.linalg.solve(gram + diag, x.T @ y).float()
    real, null = right - rx @ coef, wrong - wx @ coef
    a, b = real[:fit], null[:fit]
    cross = (a.T @ b) / fit
    # Keep a deliberately small shared subspace. The full posterior is still
    # available for the raw and geometry-only paired controls.
    _, vectors = torch.linalg.eigh(((cross + cross.T) * .5).cpu())
    basis = vectors[:, -16:].contiguous().cuda()

    def signed_cosine(a, b):
        return (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).square().mean()

    def project(z):
        return z - (z @ basis) @ basis.T

    audit = {
        "fit_pairs": fit, "audit_pairs": len(selected) - fit,
        "paired_median_pmz_gap": float(np.median(abs(pmz[selected] - pmz[matched[selected]]))),
        "raw_audit_logit_cosine2": float(signed_cosine(right[fit:], wrong[fit:])),
        "centered_audit_logit_cosine2": float(signed_cosine(real[fit:], null[fit:])),
        "projected_audit_logit_cosine2": float(signed_cosine(project(real[fit:]), project(null[fit:]))),
    }
    return coef.cpu(), basis.cpu(), audit


def fit(args):
    with FitThroughput() as throughput:
        return _fit(args, throughput)


def _fit(args, throughput):
    started = time.perf_counter()
    torch.manual_seed(SEED)
    meta, bank = load_bank(args.pack)
    format_id = FORMAT
    extra_proof = None
    if args.extra_targets is not None:
        from scripts.specworld.substructure_families import BITS, EXTRA_BITS
        from scripts.specworld.substructure_families import FORMAT as FAMILY_FORMAT

        extra_proof = json.loads((args.extra_targets / "extra.json").read_text())
        source = args.extra_targets / "extra-targets.npy"
        if (extra_proof["format"] != FAMILY_FORMAT or extra_proof["scan_corpus"] != meta["binding"]["corpus"]
                or extra_proof["file"] != receipt.file_digest(source)):
            raise ValueError("extra fingerprint targets differ from signed resident owners")
        extra = np.load(source, mmap_mode="c", allow_pickle=False)
        if extra.shape != (meta["owners"], EXTRA_BITS // 8) or extra.dtype != np.uint8:
            raise ValueError("unexpected extra fingerprint target array shape or dtype")
        bank["target"] = torch.cat((bank["target"], torch.from_numpy(extra).cuda()), dim=-1)
        if bank["target"].size(1) * 8 != BITS:
            raise ValueError("expanded fingerprint dimension mismatch")
        format_id = FAMILY_FORMAT
    fold_scope, active = None, None
    if getattr(args, "fold_roles", None) is not None:
        from scripts.specworld.substructure_fold_roles import upload_fold

        if extra_proof is None:
            raise ValueError("fold complements require the signed expanded fingerprint targets")
        fold_scope, active, roles, _ = upload_fold(
            args.fold_roles, args.hold_fold, args.pack, meta, extra_proof,
        )
        bank.update(roles)
    fitted = meta["owners"] if active is None else len(active)
    order = visit_order(meta["owners"], meta["passes"], args.batch_size, active=active)
    plan = torch.from_numpy(order).cuda()
    budget = args.profile_steps or len(order)
    if not 1 <= budget <= len(order):
        raise ValueError("profile steps exceed the signed resident visit plan")
    bit_count = bank["target"].size(1) * 8
    cfg = SpecWorldConfig()
    model = SubstructureTrunk(cfg, n_adducts=len(meta["vocab"]), bits=bit_count, aligned_donors=True).cuda()
    params = list(model.parameters())
    lr = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(param_groups(params, model, .02), lr=lr, capturable=True, fused=True)
    ema = EMA(params, .996, fused=True)
    batch = StaticBatch(OwnerRows(args.batch_size), plan.device)
    visits = batch.views["visits"]
    telemetry = torch.zeros(2, device=plan.device)
    schedule = SimpleNamespace(lr=.0005, min_lr_frac=.1)

    def loss_on_visits(inputs):
        prior, post = train_objective(model, bank, inputs["visits"])
        return prior + post, torch.stack((prior.detach(), post.detach()))

    train_step = BucketStep(batch, compile_objective(loss_on_visits, buckets=1), opt, telemetry, clip=None, ema=ema)

    def update(step):
        visits.copy_(plan[step])
        lr.fill_(lr_at(step, len(order), 100, schedule))
        train_step(None)

    warm = min(budget, train_step.warmup + 1)
    for step in range(warm):
        update(step)
    torch.cuda.synchronize()
    prepared = time.perf_counter()
    start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    sample_start, sample_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    print(json.dumps({"startup_s": prepared - started, "steps": budget, "batch_size": args.batch_size,
                      "allocated_bytes": torch.cuda.memory_allocated(), "pack": receipt.file_digest(args.pack / "pack.json")}),
          flush=True)
    replay_started = time.perf_counter()
    start_event.record()
    metrics = []
    for step in range(warm, budget):
        watch = (step + 1) % (8 if args.profile_steps else 250) == 0 or step + 1 == budget
        started_step = time.perf_counter()
        if watch:
            sample_start.record()
        update(step)
        if watch:
            sample_end.record()
            sample_end.synchronize()
            prior, posterior = telemetry.tolist()
            row = {"step": step + 1, "prior_bce": prior, "posterior_bce": posterior,
                   "device_ms": sample_start.elapsed_time(sample_end),
                   "wall_ms": (time.perf_counter() - started_step) * 1000}
            metrics.append(row)
            print(json.dumps(row), flush=True)
    end_event.record()
    end_event.synchronize()
    replay_wall = time.perf_counter() - replay_started
    throughput.record_interval(replay_started, start_event, end_event, budget - warm)
    report = {"format": format_id, "config": asdict(cfg), "adduct_vocab": meta["vocab"], "fit_binding": meta["binding"],
              "bits": bit_count, "extra_families": extra_proof,
              "max_peaks": PEAKS, "max_scans": SCANS, "analog_peaks": ANALOG_PEAKS, "steps": budget,
              "owner_visits": int(np.count_nonzero(order[:budget] >= 0)),
              "epochs_completed": budget // math.ceil(fitted / args.batch_size),
              "startup_s": prepared - started, "replay_wall_s": replay_wall,
              "replay_cuda_s": start_event.elapsed_time(end_event) / 1000, "metrics": metrics}
    if fold_scope is not None:
        report["fold_scope"] = fold_scope
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.profile_steps:
        del train_step
        with ema.applied():
            payload = {**report, "model": model.state_dict()}
            if extra_proof is None:
                coef, basis, audit = freeze_calibration(model, bank)
                report["calibration"] = audit
                payload.update(calibration=audit, calibration_coef=coef, swap_basis=basis)
                print(json.dumps({"calibration": audit}), flush=True)
            save_atomic(payload, args.out / "ema.pt")
    report["throughput"] = throughput.report(
        report["owner_visits"], fitted, profile=bool(args.profile_steps), completed_v4_epoch=report["epochs_completed"] >= 1,
    )
    print(json.dumps({"throughput": report["throughput"]}), flush=True)
    (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--profile-steps", type=int, default=0)
    parser.add_argument("--extra-targets", type=Path)
    parser.add_argument("--fold-roles", type=Path)
    parser.add_argument("--hold-fold", type=int, choices=range(4))
    args = parser.parse_args()
    args.pack, args.out = check_unsealed(args.pack), check_unsealed(args.out)
    if args.extra_targets is not None:
        args.extra_targets = check_unsealed(args.extra_targets)
    if (args.fold_roles is None) != (args.hold_fold is None):
        parser.error("--fold-roles and --hold-fold are required together")
    if args.fold_roles is not None:
        args.fold_roles = check_unsealed(args.fold_roles)
    use_expandable_segments()
    use_blocking_sync()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("requires native BF16 GPU admission")
    fit(args)
