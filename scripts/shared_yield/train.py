"""Tune Forward-v3.1 emission heads on sealed measured same-formula quartets."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.gpumatch import RaggedModel, expand
from casmi.e2s.kpack import _copy_rows
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, ForwardConfig, ForwardModel
from casmi.kernels.match_lik import match_likelihood
from casmi.training import EMA
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path
from scripts.forward_v3.score import checked_endpoint, physical_slots
from scripts.forward_v3.train import verify_update_counts
from scripts.path_ion_fit.inputs import open_staged
from scripts.shared_yield.replay import CHECKPOINT

FORMAT = "shared-yield-quartet-v1"
STAGE_FORMAT = "shared-yield-train-stage-v1"
PARENT = Path("runs/forward/v31-peak-long")
AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
FEATURES = Path("data/tmp/forward_v3_20261126/fit-peak-features")
EPOCHS, LR, SEED, WARM, WINDOW = 16, 6e-5, 2603, 2, 32
HEADS = ("frag_proj.", "frag_set.", "film.", "item_hidden.", "item_out.")
DOSES = dict(native=1., conditional=.4, pair=.5, swap=.25)
STATS = ("loss", "native", "conditional", "pair", "swap", "quartets", "positives", "shared_sides", "shared_quartets",
         "right_correct", "swap_correct", "edges", "edge_overflow", "hit_overflow", "nonfinite_gradient")


def shared_scores(signal: Tensor, linear: Tensor, product: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """Expected normalized log-yields with one strictly common support per acquisition.

    `signal` has axes quartet, acquisition, own/rival, peak. `linear` and
    `product` have the same axes except the endpoint axis. Unsupported or
    single-ion sides abstain before normalization and have zero gradient.
    """
    common = product & (linear > 0) & torch.isfinite(signal).all(dim=-2)
    valid = observed & (common.sum(-1) >= 2)
    common = common & valid[..., None]
    target = torch.where(common, linear, 0.)
    total = target.sum(-1, keepdim=True)
    target = target / torch.where(valid[..., None], total, 1.)
    mask = common.unsqueeze(-2)
    normalizer_input = torch.where(mask, signal, -torch.inf)
    normalizer_input = torch.where(valid[..., None, None], normalizer_input, 0.)
    log_z = torch.logsumexp(normalizer_input, dim=-1, keepdim=True)
    log_probability = torch.where(mask, torch.where(mask, signal, 0.) - log_z, 0.)
    return (log_probability * target.unsqueeze(-2)).sum(-1), valid


def quotient(value: Tensor, mask: Tensor) -> Tensor:
    return torch.where(mask, value, 0.).sum() / mask.sum().clamp_min(1)


def quartet_objective(score: Tensor, valid: Tensor, native_ll: Tensor, live: Tensor) -> tuple[Tensor, Tensor]:
    own, rival = score.unbind(-1)
    right = own - rival
    swap = right.mean(-1)
    both = valid.all(-1)
    anchor = -quotient(native_ll, live[:, None].expand_as(native_ll))
    conditional = -quotient(own, valid)
    pair = quotient(F.softplus(-right), valid)
    symmetric = quotient(F.softplus(-swap), both)
    # Interchanging the two molecule labels flips the double difference.
    # Positive and swapped-negative logistic terms are therefore identical.
    loss = sum(DOSES[name] * value for name, value in zip(DOSES, (anchor, conditional, pair, symmetric), strict=True))
    side_count = valid.sum()
    quartet_count = both.sum()
    positives = live.sum() * 2
    metrics = torch.stack((loss * live.sum(), anchor * positives, conditional * side_count, pair * side_count,
                           symmetric * quartet_count, live.sum(), positives, side_count, quartet_count,
                           ((right > 0) & valid).sum(), ((swap > 0) & both).sum()))
    return loss, metrics


class QuartetTile(RaggedModel):
    def __init__(self, model, shape, hits, max_peaks):
        super().__init__(model, shape, hits)
        self.max_peaks = max_peaks

    def _forward_tensor(self, v):
        base, fields = expand(v, self.shape)
        batch = base | fields
        model = self.model
        indexed = {name: t.long() if name in INDEX_FIELDS else t for name, t in base.items()}
        logits, glob, cond, _ = model._ion_logits(indexed)
        with torch.no_grad():
            gate = model.noise_logits(indexed, glob, cond)
        output = match_likelihood(batch, logits, gate, model.offset_ppm, model.log_sigma_ppm, model.log_sigma_abs,
                                  edges=self.shape.edges, hits=self.hits, per_peak=True, peak_signal=True)
        slots = v["quartets"].reshape(-1, 2, 2)
        live = slots[:, 0, 0] != self.shape.spectra - 1
        spec_lengths = torch.where(base["spec_valid"], v["s_peaks"][fields["inst_spec"]], 0).long()
        spec_end = spec_lengths.cumsum(0)
        offset = (spec_end - spec_lengths)[slots][..., None]
        peak = torch.arange(self.max_peaks, device=offset.device)
        peak_idx = (offset + peak).clamp(max=self.shape.peaks - 1)
        signal = output["peak_signal"][peak_idx]
        own = peak_idx[:, :, 0]
        mz = fields["peak_mz"][own]
        precursor = fields["spec_pmz"][slots[:, :, 0]][..., None]
        product = ((mz > 1.) & (mz < precursor - (precursor * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS))
                   & (peak < spec_lengths[slots[:, :, 0]][..., None]))
        linear = base["peak_w"][own].float().square()
        score, valid = shared_scores(signal, linear, product, live[:, None].expand_as(slots[:, :, 0]))
        loss, metrics = quartet_objective(score, valid, output["spec_ll"][slots[:, :, 0]], live)
        abuse = (spec_lengths > self.max_peaks).sum()
        return loss, torch.cat((metrics, torch.stack((output["edges"], output["edge_overflow"],
                                                     output["hit_overflow"] + abuse))))


class Update(GraphedStep):
    def __init__(self, kernel, optimizer, ema, batch, shape, pool):
        super().__init__(batch, WARM, pool)
        self.kernel, self.optimizer, self.ema = kernel, optimizer, ema
        self.inputs = batch.views | {
            "p_feat": torch.empty((shape.upeaks, N_PEAK_FEATURES), device=batch.buf.device, dtype=torch.float32),
            "quartets": torch.empty(((shape.spectra - 1) // 4, 4), device=batch.buf.device, dtype=torch.int64),
        }
        self.totals = torch.zeros(len(STATS), device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        self.optimizer.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, stats = self.kernel(self.inputs)
        loss.backward()
        with torch.no_grad():
            norm = torch.nn.utils.clip_grad_norm_(self.ema.params, 1., foreach=True)
            self.optimizer.step()
            self.ema.update()
            self.totals.add_(torch.cat((stats, (~torch.isfinite(norm)).float().reshape(1))).double())

    def load_and_step(self, flat, p_feat, quartets):
        self.inputs["p_feat"].copy_(p_feat, non_blocking=True)
        self.inputs["quartets"].copy_(quartets, non_blocking=True)
        self(flat)


def arrange_roles(mapped: np.ndarray, scans: np.ndarray, mols: np.ndarray, capacity: int) -> np.ndarray:
    ids, inverse, count = np.unique(mapped[:, 0], return_inverse=True, return_counts=True)
    role = mapped[:, 1]
    if (len(ids) > capacity or not np.all(count == 4) or np.any((role < 0) | (role >= 4))
            or np.unique(inverse * 4 + role).size != len(mapped)):
        raise ValueError("training tile split or duplicated a signed quartet")
    order = np.empty((len(ids), 4), dtype=np.int64)
    order[inverse, role] = np.arange(len(mapped))
    s0, s1, s2, s3 = scans[order].T
    m0, m1, m2, m3 = mols[order].T
    if not ((s0 == s1) & (s2 == s3) & (s0 != s2) & (m0 == m3) & (m1 == m2) & (m0 != m1)).all():
        raise ValueError("quartet roles disagree with packed candidate and physical spectrum identities")
    return order


def open_treatment(path, features, parent, audit):
    saved, finish = checked_endpoint(parent, audit)
    if finish["checkpoint"]["sha256"] != CHECKPOINT or saved["config"]["model"]["noise_gate"] != "peak":
        raise ValueError("treatment requires the frozen guarded native peak parent")
    meta = json.loads((path / "receipt.json").read_text())
    stage_path = path / "packed"
    if (meta["format"] != STAGE_FORMAT or meta["checkpoint"] != finish["checkpoint"]
            or meta["epoch"] != saved["config"]["epoch_tape"]
            or meta["packed"] != receipt.file_digest(stage_path / "manifest.json")
            or meta["quartets"] != receipt.file_digest(path / "quartets.parquet")
            or meta["instance_map"] != receipt.file_digest(path / "instance_map.npy")):
        raise ValueError("treatment stage or its frozen parent binding changed")
    sidecar = PeakFeatureSidecar.open(features, packed_eval_path(stage_path))
    if sidecar.digest != meta["peak_sidecar"] or sidecar.digest != saved["config"]["fit_peak_features"]:
        raise ValueError("treatment peak features differ from the audited fitted sidecar")
    stage = open_staged(stage_path)
    if tuple(saved["config"]["adducts"]) != tuple(stage.adducts):
        raise ValueError("treatment changed the checkpoint's audited adduct vocabulary")
    mapped = np.load(path / "instance_map.npy", mmap_mode="r", allow_pickle=False)
    if mapped.dtype != np.int64 or mapped.shape != (len(stage.i_spec), 2):
        raise ValueError("missing physical quartet mapping")
    ids, counts = np.unique(mapped[:, 0], return_counts=True)
    if ids.size == 0 or np.any(counts != 4):
        raise ValueError("signed physical inventory lost a quartet")
    roles = []
    for i, (a, b) in enumerate(zip(stage.inst_off[:-1], stage.inst_off[1:], strict=True)):
        shape = stage.shapes[stage.bucket[i]]
        roles.append(arrange_roles(mapped[a:b], stage.i_spec[a:b], stage.i_mol[a:b], (shape.spectra - 1) // 4))
    return saved, finish, stage, sidecar, roles


def schedule_for(stage, epochs):
    rng = np.random.default_rng(SEED)
    steps = np.arange(len(stage))
    schedule = np.stack([rng.permutation(steps) for _ in range(epochs)])
    first = schedule[0]
    warm = [first[stage.bucket[first] == shape][:WARM] for shape in range(len(stage.shapes))]
    if any(len(window) != WARM for window in warm):
        raise ValueError("each sealed bucket needs distinct native warm-up tiles")
    prefix = np.concatenate(warm)
    schedule[0] = np.r_[prefix, first[~np.isin(first, prefix)]]
    return schedule


def load_batch(stage, sidecar, roles, i):
    tile = stage.batch(i)
    v = tile.shape.views(tile.buf)
    slot = physical_slots(v["i_spec"][:len(tile.i_spec)].numpy(), tile.i_spec)
    counts = sidecar.off[slot + 1] - sidecar.off[slot]
    if (not np.array_equal(counts, v["s_peaks"][:len(slot)].numpy()) or counts.sum() > tile.shape.upeaks
            or np.count_nonzero(v["s_peaks"].numpy()) != len(slot)):
        raise ValueError("treatment peak-noise features lost physical alignment")
    peak = torch.empty((tile.shape.upeaks, N_PEAK_FEATURES), dtype=torch.float32, pin_memory=True)
    _copy_rows(peak.numpy().reshape(-1), sidecar.features.reshape(-1), sidecar.off, slot, N_PEAK_FEATURES)
    peak[int(counts.sum()):].zero_()
    quartet = torch.full(((tile.shape.spectra - 1) // 4, 4), tile.shape.spectra - 1, dtype=torch.int64, pin_memory=True)
    quartet[:len(roles[i])].copy_(torch.from_numpy(roles[i]))
    return tile.buf.pin_memory(), peak, quartet


def verify_frozen(weights, source):
    frozen = (name for name in weights if not name.startswith(HEADS))
    if set(weights) != set(source) or any(not torch.equal(weights[name], source[name]) for name in frozen):
        raise ValueError("treatment changed parameters outside the emission heads")


def checked_yield_endpoint(run: Path, audit: Path = AUDIT) -> tuple[dict, dict]:
    finish = json.loads((run / "result.json").read_text())
    weights_path = run / "ema_fixed.pt"
    if (finish["format"] != FORMAT or finish["guard"] != receipt.file_digest(audit)
            or finish["checkpoint"] != receipt.file_digest(weights_path)
            or finish["schedule"] != receipt.file_digest(run / "schedule.npy")):
        raise ValueError("treatment endpoint or audited lineage changed")
    saved = torch.load(weights_path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    stage = Path(cfg["stage"])
    parent, reference, _, _, roles = open_treatment(stage, Path(cfg["features"]), Path(cfg["initializer"]["run"]), audit)
    steps = len(roles) * cfg["epochs"]
    if (cfg["format"] != FORMAT or cfg["guard"] != finish["guard"] or cfg["model"] != parent["config"]["model"]
            or cfg["adducts"] != parent["config"]["adducts"] or cfg["initializer"]["checkpoint"] != reference["checkpoint"]
            or cfg["initializer"]["result"] != receipt.file_digest(Path(cfg["initializer"]["run"]) / "result.json")
            or cfg["quartet_stage"] != receipt.file_digest(stage / "receipt.json")
            or cfg["quartet_stage"] != finish["quartet_stage"]
            or not cfg["fixed_steps"] == saved["step"] == finish["step"] == steps
            or finish["epoch_draws"] != [sum(len(tile) for tile in roles)] * cfg["epochs"]
            or not finish["updates"]["adamw"] == finish["updates"]["ema"] == steps):
        raise ValueError("treatment endpoint does not cover the signed physical curriculum")
    verify_frozen(saved["weights"], parent["weights"])
    return saved, finish


def run(path, features, parent, audit, out, epochs, lr_value):
    saved, reference, stage, sidecar, roles = open_treatment(path, features, parent, audit)
    max_peaks = int((sidecar.off[stage.i_spec + 1] - sidecar.off[stage.i_spec]).max())
    max_peaks = 1 << (max_peaks - 1).bit_length()
    per_epoch = sum(len(r) for r in roles)
    n_steps = epochs * len(stage)
    config = {"format": FORMAT, "model": saved["config"]["model"], "adducts": saved["config"]["adducts"],
              "guard": reference["guard"], "endpoint_admission": saved["config"]["endpoint_admission"],
              "initializer": {"run": str(parent.resolve()), "checkpoint": reference["checkpoint"],
                              "result": receipt.file_digest(parent / "result.json")},
              "quartet_stage": receipt.file_digest(path / "receipt.json"), "stage": str(path.resolve()),
              "features": str(features.resolve()), "fit_peak_features": sidecar.digest,
              "head_prefixes": HEADS, "epochs": epochs, "fixed_steps": n_steps, "lr": lr_value, "doses": DOSES,
              "max_peaks": max_peaks, "quartets": per_epoch, "peak_features": "native14", "seed": SEED}
    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "config.json", config)
    schedule = schedule_for(stage, epochs)
    np.save(out / "schedule.npy", schedule, allow_pickle=False)
    use_expandable_segments()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native GPU BF16 is required")
    # Frozen-branch activations retain the parent's evaluation behavior.
    model = ForwardModel(ForwardConfig(**config["model"])).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    params = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(HEADS))
        if parameter.requires_grad:
            params.append(parameter)
    lr = torch.tensor(lr_value, device=device)
    optimizer = torch.optim.AdamW(params, lr=lr, fused=True, capturable=True, weight_decay=.01)
    ema = EMA(params, .99, fused=True)
    pool = torch.cuda.graph_pool_handle()
    updates = []
    for base in stage.shapes:
        shape = replace(base, peak_feats=N_PEAK_FEATURES)
        kernel = compile_static(QuartetTile(model, shape, stage.hits, max_peaks), variants=len(stage.shapes), fullgraph=True)
        updates.append(Update(kernel, optimizer, ema, StaticBatch(base, device), shape, lambda: pool))
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    step, epoch_draws, warmed, combined = 0, [], [], np.zeros(len(STATS), dtype=np.float64)
    started = time.monotonic()
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log, ThreadPoolExecutor(max_workers=1) as loader:
        for epoch, order in enumerate(schedule, 1):
            pending = loader.submit(load_batch, stage, sidecar, roles, order[0])
            count = expected = 0
            captured = []
            for j, idx in enumerate(order):
                payload = pending.result()
                if j + 1 < len(order):
                    pending = loader.submit(load_batch, stage, sidecar, roles, order[j + 1])
                current = updates[stage.bucket[idx]]
                cosine = .25 + .75 * (1 + math.cos(math.pi * step / n_steps)) / 2
                lr.fill_(lr_value * min(1., (step + 1) / 24) * cosine)
                if not current.calls:
                    print(f"compile bucket {stage.bucket[idx]} at update {step}", flush=True)
                start, end = events[len(captured)]
                captured.append(current.graph is not None)
                start.record()
                current.load_and_step(*payload)
                end.record()
                if current.calls == WARM and all(update.graph is None for update in updates):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                step += 1
                expected += len(roles[idx])
                if len(captured) < WINDOW and j + 1 < len(order):
                    continue
                raw = np.asarray(sum((u.totals for u in updates[1:]), updates[0].totals).tolist())
                stats = dict(zip(STATS, raw, strict=True))
                if (not np.isfinite(raw).all() or stats["edge_overflow"] or stats["hit_overflow"]
                        or stats["nonfinite_gradient"] or stats["quartets"] != expected or stats["positives"] != expected * 2):
                    raise ValueError(f"conditional training lost valid geometry, gradients, or coverage at {step}: {stats}")
                warmed.extend(a.elapsed_time(b) for (a, b), mark in zip(events, captured, strict=False) if mark)
                msg = {"epoch": epoch, "step": step, "wall_s": time.monotonic() - started, **stats,
                       "reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
                print(json.dumps(msg), flush=True)
                log.write(json.dumps(msg) + "\n")
                log.flush()
                combined += raw
                count += expected
                expected, captured = 0, []
                for update in updates:
                    update.totals.zero_()
            if count != per_epoch:
                raise ValueError("conditional training lost a signed quartet pass")
            epoch_draws.append(count)
            optimizer_updates = verify_update_counts(optimizer, ema, params, step)
        if step != n_steps or not warmed or any(update.graph is None for update in updates):
            raise ValueError("the completed optimizer schedule did not capture every physical shape")
        totals = dict(zip(STATS, combined.tolist(), strict=True))
        if not totals["shared_quartets"]:
            raise ValueError("the signed training tape did not support the swap term")
        with ema.applied():
            weights = to_cpu(model.state_dict())
            verify_frozen(weights, saved["weights"])
            save_atomic({"config": config, "step": step, "weights": weights}, out / "ema_fixed.pt")
    finish = {"format": FORMAT, "step": step, "guard": config["guard"], "quartet_stage": config["quartet_stage"],
              "epoch_draws": epoch_draws, "updates": optimizer_updates, "usage": scope.report(),
              "schedule": receipt.file_digest(out / "schedule.npy"), "checkpoint": receipt.file_digest(out / "ema_fixed.pt"),
              "wall_s": time.monotonic() - started, "cuda_p50_ms": float(np.median(warmed)),
              "cuda_p90_ms": float(np.quantile(warmed, .9)), "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
              "training_totals": totals}
    receipt.write(out / "result.json", finish)
    print(json.dumps(finish), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parent", type=Path, default=PARENT)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.lr <= LR:
        parser.error("use a positive epoch count and a fixed LR at most 6e-5")
    if args.check:
        _, _, stage, _, roles = open_treatment(args.stage, args.features, args.parent, args.audit)
        print(json.dumps({"quartets": sum(len(x) for x in roles), "steps": len(stage), "shapes": len(stage.shapes)}))
    elif args.out is None:
        parser.error("--out is required for GPU training")
    else:
        run(args.stage, args.features, args.parent, args.audit, args.out, args.epochs, args.lr)


if __name__ == "__main__":
    main()
