"""Fit and freeze the V4 copy-clean spectrum-only substructure posterior."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from casmi import receipt
from casmi.checkpoint import save_atomic, to_cpu
from casmi.chem import MORGAN_BITS
from casmi.cuda_graph import capture, eager, use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import FrozenSubstructure, unpack_bits
from casmi.specworld.trunk import SpecAnalogTrunk
from casmi.training import EMA, param_groups
from scripts.specworld.flow_data import SEED, FlowData, _copy_roots, _digest
from scripts.specworld.substructure_families import BITS, EXTRA_BITS
from scripts.specworld.substructure_families import FORMAT as FINGERPRINT_FORMAT

FORMAT = "casmi-specworld-gen-v3-posterior-v1"
PACK = Path("data/tmp/specworld_substructure_v2_20261127/resident")
EXTRA = Path("data/tmp/specworld_substructure_v3_20261127/families/targets")
SCANS, PEAKS = 3, 48
CAL_KEYS, AUDIT_KEYS = 3072, 1024
WEIGHTS, FIT_RECEIPT = "ema.pt", "posterior-receipt.json"


def _guard(flow):
    if (flow.max_scans, flow.max_peaks) != (SCANS, PEAKS):
        raise ValueError("posterior requires the signed three-scan, 48-peak acquisition view")
    fields = ("corpus", "raw_peak_receipt", "raw_ce", "adduct_vocab", "packed_rows", "copy_components",
              "gate_partition", "flow_gradient_owners", "flow_gradient_owners_sha256", "flow_held_keys_sha256",
              "held_copy_roots_sha256", "held_root_cross_fit_scans", "removed_cross_root_fit_owners")
    return {k: flow.binding[k] for k in fields} | {
        "max_scans": SCANS, "max_peaks": PEAKS,
        "owner_row_order_sha256": _digest(flow.owners),
        "acquisition_order_sha256": _digest(flow.scans),
        "graph_row_order_sha256": _digest(flow.rows),
    }


def _roles(flow):
    """Reserve complete keys whose acquisitions do not connect to any other key."""
    raw_roots, _ = _copy_roots(flow)
    scans = flow.scans
    scan_keys = flow.key_ids[flow.scan_member[scans]]
    _, roots = np.unique(raw_roots[scans], return_inverse=True)
    shape = int(roots.max()) + 1
    low, high = np.full(shape, scan_keys.max(), np.int32), np.full(shape, -1, np.int32)
    np.minimum.at(low, roots, scan_keys)
    np.maximum.at(high, roots, scan_keys)
    shared = np.unique(scan_keys[(low != high)[roots]])
    eligible = np.setdiff1d(np.unique(flow.key_ids[flow.fit]), shared)
    if len(eligible) < CAL_KEYS + AUDIT_KEYS:
        raise ValueError("insufficient copy-isolated keys for posterior calibration")
    heldout = np.random.default_rng(SEED + 321).permutation(eligible)[:CAL_KEYS + AUDIT_KEYS]
    cal = np.isin(flow.key_ids[flow.fit], heldout[:CAL_KEYS])
    audit = np.isin(flow.key_ids[flow.fit], heldout[CAL_KEYS:])
    return flow.fit[~(cal | audit)], flow.fit[cal], flow.fit[audit]


def _role_proof(flow, indices):
    starts = flow.scan_starts[indices]
    mask = np.arange(SCANS) < flow.scan_counts[indices, None]
    physical = flow.scans[(starts[:, None] + np.arange(SCANS))[mask]]
    return {"owners": len(indices), "keys": len(np.unique(flow.key_ids[indices])),
            "scan_count": len(physical), "owners_sha256": _digest(flow.owners[indices]),
            "acquisitions_sha256": _digest(physical)}


def _checkpoint(root, flow):
    root = check_unsealed(Path(root))
    manifest = json.loads((root / FIT_RECEIPT).read_text())
    if (manifest["format"] != FORMAT or manifest["bits"] != BITS or manifest["guard"] != _guard(flow)
            or manifest["adduct_vocab"] != flow.vocab or not manifest["calibration"]["audit"]["owners"]
            or manifest["outputs"]["posterior_checkpoint"] != receipt.file_digest(root / WEIGHTS)):
        raise ValueError("posterior checkpoint differs from its signed V4 flow receipt")
    gives = _roles(flow)
    expected = {name: _role_proof(flow, rows) for name, rows in
                zip(("gradient", "calibration", "audit"), gives, strict=True)}
    if manifest["roles"] != expected:
        raise ValueError("posterior checkpoint role proof differs from the signed partition")
    return root / WEIGHTS, manifest


def _model(path, manifest):
    model = FrozenSubstructure(SpecWorldConfig(**manifest["config"]), len(manifest["adduct_vocab"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def open_posterior(path, flow):
    """Open verified frozen weights for spectrum-only live inference."""
    return _model(*_checkpoint(path, flow))


def _resident(flow, owner_indices, pack, extra):
    meta = json.loads((pack / "pack.json").read_text())
    source = flow.graph_data.source.binding
    if (meta["format"] != 1 or meta["owners"] != len(flow.owners) or meta["vocab"] != flow.vocab
            or any(meta["binding"][name] != source[name]
                   for name in ("corpus", "raw_peak_receipt", "raw_ce", "packed_rows", "adduct_vocab"))):
        raise ValueError("resident acquisition pack differs from the signed flow source")

    def read(name):
        path = pack / f"{name}.npy"
        if receipt.file_digest(path) != meta["files"][name]:
            raise ValueError(f"resident acquisition digest changed for {name}")
        return np.load(path, mmap_mode="c", allow_pickle=False)

    physical = read("scan_ids")
    if physical[0] != -1 or not np.array_equal(physical[1:], np.sort(flow.scans)):
        raise ValueError("resident raw scan positions differ from the signed acquisitions")
    starts = flow.scan_starts[owner_indices]
    offsets = starts[:, None] + np.arange(SCANS)
    mask = np.arange(SCANS) < flow.scan_counts[owner_indices, None]
    views = np.zeros(offsets.shape, np.int32)
    views[mask] = np.searchsorted(physical, flow.scans[offsets[mask]])
    if not np.array_equal(read("owner")[views[mask]], np.broadcast_to(owner_indices[:, None], mask.shape)[mask]):
        raise ValueError("resident acquisitions do not map to the signed owner rows")

    def cuda(values):
        return torch.from_numpy(np.ascontiguousarray(values)).cuda()

    # Upload only the first capped signed acquisitions and remap compact view indices.
    scans = np.unique(views)
    if scans[0] != 0:
        scans = np.r_[0, scans]
    bank = {"views": cuda(np.searchsorted(scans, views).astype(np.int32)),
            "formulas": cuda(flow.graph_data.counts[owner_indices])}
    for field in ("mz", "weight", "pmz", "adduct", "ce", "polarity"):
        values = read(field)
        bank[field] = cuda(values[scans, :PEAKS] if values.ndim == 2 and field != "ce" else values[scans])
    ext = json.loads((extra / "extra.json").read_text())
    path = extra / "extra-targets.npy"
    expanded = np.load(path, mmap_mode="c", allow_pickle=False)
    morgan = read("target")
    if (ext["format"] != FINGERPRINT_FORMAT or ext["scan_corpus"] != source["corpus"]
            or ext["file"] != receipt.file_digest(path) or expanded.dtype != np.uint8
            or expanded.shape != (len(flow.owners), EXTRA_BITS // 8)
            or morgan.shape != (len(flow.owners), MORGAN_BITS // 8) or morgan.dtype != np.uint8):
        raise ValueError("resident fingerprint files differ from the signed graph owners")
    targets = torch.empty((len(owner_indices), BITS // 8), device="cuda", dtype=torch.uint8)
    for ix in range(0, len(owner_indices), 8192):
        selected = owner_indices[ix:ix + 8192]
        targets[ix:ix + len(selected)] = cuda(np.concatenate((morgan[selected], expanded[selected]), axis=1))
    bank["target"] = targets
    return bank, {"resident_pack": receipt.file_digest(pack / "pack.json"), "extra_targets": ext["file"]}


def _batch(bank, local):
    view = bank["views"][local]
    mz = bank["mz"][view].flatten(1)
    weight = bank["weight"][view].float()
    weight = (weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)).flatten(1)
    lane = torch.arange(SCANS, device=mz.device).repeat_interleave(PEAKS).expand_as(mz)
    spec = SpecAnalogBatch(mz, weight, lane, weight > 0, bank["adduct"][view].long(), bank["ce"][view],
                           bank["pmz"][view], bank["polarity"][view].long())
    return spec, bank["formulas"][local]


def _packed_labels(bank, local):
    return unpack_bits(bank["target"][local]).float()


@torch.no_grad()
def _evaluate(model, bank, row_range, *, collect=False):
    splits = row_range.split(192)
    total = torch.zeros((), device="cuda")
    saved = []
    for idx in splits:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.logits(*_batch(bank, idx))
        labels = _packed_labels(bank, idx)
        total += F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        if collect:
            saved.append(logits)
    if collect:
        return torch.cat(saved), _packed_labels(bank, row_range)
    return total.item() / (len(row_range) * BITS)


def _calibrate(logits, labels):
    """Fit a positive affine logit map on the calibration keys only."""
    coef = torch.tensor([1., 0.], device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([coef], max_iter=30, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits * coef[0] + coef[1], labels)
        loss.backward()
        return loss

    opt.step(objective)
    if not (torch.isfinite(coef).all() & (coef[0] > 0)).item():
        raise RuntimeError("posterior calibration failed to learn a positive finite temperature")
    return coef.detach()


def _metrics(logits, labels, coef):
    adjusted = logits * coef[0] + coef[1]
    return {"owners": len(labels), "raw_bce": F.binary_cross_entropy_with_logits(logits, labels).item(),
            "calibrated_bce": F.binary_cross_entropy_with_logits(adjusted, labels).item(),
            "raw_brier": (logits.sigmoid() - labels).square().mean().item(),
            "calibrated_brier": (adjusted.sigmoid() - labels).square().mean().item()}


def fit(flow, args):
    torch.manual_seed(SEED)
    started = time.perf_counter()
    run = {"seed": SEED, "batch_size": args.batch_size, "learning_rate": .0005, "torch": str(torch.__version__),
           "training_source": receipt.file_digest(Path(__file__)),
           "model_source": receipt.file_digest(Path(inspect.getfile(FrozenSubstructure))),
           "trunk_source": receipt.file_digest(Path(inspect.getfile(SpecAnalogTrunk)))}
    gradient, cal, audit = roles = _roles(flow)
    proof = {name: _role_proof(flow, rows) for name, rows in
             zip(("gradient", "calibration", "audit"), roles, strict=True)}
    print(json.dumps({"roles": proof, "guard": _guard(flow)}), flush=True)
    bank, inputs = _resident(flow, np.concatenate(roles), args.pack, args.extra)
    cal_local = torch.arange(len(gradient), len(gradient) + len(cal), device="cuda")
    audit_local = torch.arange(len(gradient) + len(cal), len(gradient) + len(cal) + len(audit), device="cuda")
    cfg = SpecWorldConfig()
    model = FrozenSubstructure(cfg, len(flow.vocab)).cuda()
    params = list(model.parameters())
    ema = EMA(params, .996, fused=True)
    rate = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(param_groups(params, model, .02), lr=rate, capturable=True, fused=True)
    steps_per_epoch = math.ceil(len(gradient) / args.batch_size)
    rng = np.random.default_rng(SEED)
    local = torch.empty(args.batch_size, device="cuda", dtype=torch.int32)
    telemetry = torch.zeros((), device="cuda")

    def order():
        visits = np.full(steps_per_epoch * args.batch_size, -1, np.int32)
        visits[:len(gradient)] = rng.permutation(len(gradient))
        return torch.from_numpy(visits.reshape(steps_per_epoch, args.batch_size)).cuda()

    @torch.compile(fullgraph=True)
    def objective(visits):
        rows = visits.clamp_min(0)
        logits = model.logits(*_batch(bank, rows))
        losses = F.binary_cross_entropy_with_logits(logits, _packed_labels(bank, rows), reduction="none").mean(-1)
        active = visits >= 0
        return (losses * active).sum() / active.sum().clamp_min(1)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(local)
        torch._assert_async(torch.isfinite(loss), "nonfinite posterior BCE")
        loss.backward()
        opt.step()
        ema.update()
        telemetry.copy_(loss.detach())

    def load(ids, step):
        local.copy_(ids)
        rate.fill_(.0005 * min(1., (step + 1) / 100))

    plan = order()
    side = torch.cuda.Stream()
    for step in range(3):
        load(plan[step], step)
        eager(update, side)
    torch.cuda.synchronize()
    graph = capture(update)
    torch.cuda.synchronize()
    prepared = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    log = {"startup_s": prepared - started, "batch_size": args.batch_size, "steps_per_epoch": steps_per_epoch,
           "fixed_profile_steps": args.profile_steps, "roles": proof}
    print(json.dumps(log), flush=True)
    best, best_bce, reference, stale, rows = None, math.inf, math.inf, 0, []
    for epoch in range(args.max_epochs):
        if epoch:
            plan = order()
        first = 0 if epoch else 3
        end = args.profile_steps or steps_per_epoch
        start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        started_epoch = time.perf_counter()
        start_event.record()
        for step in range(first, end):
            load(plan[step], epoch * steps_per_epoch + step)
            graph.replay()
        end_event.record()
        end_event.synchronize()
        wall = time.perf_counter() - started_epoch
        stats = {"epoch": epoch + 1, "updates": end - first, "train_last_bce": telemetry.item(),
                 "wall_ms_per_step": wall * 1000 / (end - first),
                 "cuda_ms_per_step": start_event.elapsed_time(end_event) / (end - first),
                 "vram_allocated_peak": torch.cuda.max_memory_allocated(),
                 "vram_reserved_peak": torch.cuda.max_memory_reserved()}
        if not args.profile_steps:
            model.eval()
            with ema.applied():
                held = _evaluate(model, bank, cal_local)
                if held < best_bce:
                    best_bce, best = held, to_cpu(model.state_dict())
            model.train()
            stats["calibration_role_bce"] = held
            if held <= reference - args.min_delta:
                reference, stale = held, 0
            else:
                stale += 1
        rows.append(stats)
        print(json.dumps(stats), flush=True)
        if args.profile_steps:
            receipt.write(args.out / "profile.json", log | {"profile": rows})
            return
        if epoch + 1 >= args.min_epochs and stale >= args.patience:
            break

    del graph
    model.load_state_dict(best)
    model.eval()
    logits, labels = _evaluate(model, bank, cal_local, collect=True)
    coef = _calibrate(logits, labels)
    calibration = {"method": "positive affine logit rescaling", "scale": coef[0].item(), "bias": coef[1].item(),
                   "fit": _metrics(logits, labels, coef)}
    del logits, labels
    logits, labels = _evaluate(model, bank, audit_local, collect=True)
    calibration["audit"] = _metrics(logits, labels, coef)
    model.calibration.copy_(coef)
    save_atomic(to_cpu(model.state_dict()), args.out / WEIGHTS)
    binding = {"format": FORMAT, "bits": BITS, "config": asdict(cfg), "adduct_vocab": flow.vocab,
               "guard": _guard(flow), "roles": proof, "inputs": inputs,
               "outputs": {"posterior_checkpoint": receipt.file_digest(args.out / WEIGHTS)},
               "run": run,
               "epochs": rows, "steps": len(rows) * steps_per_epoch,
               "plateau": stale >= args.patience, "minimum_bce_delta": args.min_delta,
               "minimum_epochs": args.min_epochs, "patience": args.patience, "epoch_cap": args.max_epochs,
               "calibration": calibration}
    receipt.write(args.out / FIT_RECEIPT, binding)
    print(json.dumps({"calibration": calibration, "epochs": len(rows), "plateau": binding["plateau"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--pack", type=Path, default=PACK)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--batch-size", type=int, default=192)
    train.add_argument("--extra", type=Path, default=EXTRA)
    train.add_argument("--profile-steps", type=int, default=0)
    train.add_argument("--min-epochs", type=int, default=8)
    train.add_argument("--max-epochs", type=int, default=24)
    train.add_argument("--patience", type=int, default=3)
    train.add_argument("--min-delta", type=float, default=.00015)
    args = parser.parse_args()
    for name in ("pack", "extra", "out"):
        setattr(args, name, check_unsealed(getattr(args, name)))
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if (not 1 <= args.min_epochs <= args.max_epochs or args.patience < 1 or args.min_delta <= 0
            or args.profile_steps and not 4 <= args.profile_steps < 512):
        parser.error("invalid fit or profile limits")
    use_expandable_segments()
    use_blocking_sync()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("requires native BF16 GPU admission")
    flow = FlowData(analogs=False)
    fit(flow, args)


if __name__ == "__main__":
    main()
