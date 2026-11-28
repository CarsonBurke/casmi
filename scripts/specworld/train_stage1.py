"""Fit/profile SpecWorld retrieval against the signed V4 measured training roles.

    python -m scripts.specworld.train_stage1 profile --out PATH
    python -m scripts.specworld.train_stage1 train --steps N --out PATH
    python -m scripts.specworld.train_stage1 eval --checkpoint PATH --out PATH
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from casmi import usage
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import use_expandable_segments
from casmi.forward.data import N_BOND_CODES
from casmi.neuralms.data import collate_graphs
from casmi.specworld.contracts import MolBatch, SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.retrieve import peak_weights, retrieval_loss, score_slots
from casmi.specworld.trunk import MolTrunk, SpecAnalogTrunk
from casmi.specworld.training import FitThroughput
from casmi.training import EMA, lr_at, param_groups
from scripts.neuralms.fitdata import SEED, FitData
from scripts.neuralms.train import batches_with_prefetch, encoder_flops

FORMAT = "casmi-specworld-stage1-v1"


def spectrum_arrays(store, scans, vocab, *, max_scans, max_peaks):
    """Build one row per multi-scan view from frozen raw acquisitions."""
    scans = [list(ids)[:max_scans] for ids in scans]
    b = len(scans)
    width = max(1, max(map(len, scans)))
    counts = [
        sum(min(int(store.peak_off[s + 1] - store.peak_off[s]), max_peaks) for s in ids)
        for ids in scans
    ]
    p = max(16, ((max(counts) + 15) // 16) * 16)
    mz = np.zeros((b, p), np.float64)
    weight = np.zeros((b, p), np.float32)
    scan_id = np.zeros((b, p), np.int64)
    valid = np.zeros((b, p), bool)
    adduct = np.full((b, width), -1, np.int64)
    ce = np.full((b, width, 3), np.nan, np.float32)
    pmz = np.zeros((b, width), np.float64)
    polarity = np.zeros((b, width), np.int64)
    mapping = np.asarray([vocab.get(name, -1) for name in store.adducts.names])
    if len(mapping) == 0:
        raise ValueError("raw store requires an adduct vocabulary")
    for i, ids in enumerate(scans):
        pos = 0
        for j, sid in enumerate(ids):
            if not 0 <= sid < len(store):
                raise ValueError(f"unknown raw scan {sid}")
            mass, intensity = store.peaks(sid)
            good = np.isfinite(mass) & np.isfinite(intensity) & (mass > 0) & (intensity > 0)
            mass, intensity = mass[good], intensity[good]
            if len(mass) > max_peaks:
                take = np.argpartition(intensity, -max_peaks)[-max_peaks:]
                mass, intensity = mass[take], intensity[take]
            stop = pos + len(mass)
            w = np.sqrt(intensity)
            if len(w):
                mz[i, pos:stop] = mass
                weight[i, pos:stop] = w / w.sum()
                scan_id[i, pos:stop] = j
                valid[i, pos:stop] = True
            aid = store.adduct_id[sid]
            if aid >= 0:
                adduct[i, j] = mapping[aid]
                polarity[i, j] = np.sign(store.adducts.charge[aid])
            ce[i, j] = store.ce[sid, :3]
            raw_pmz = store.precursor_mz[sid]
            pmz[i, j] = raw_pmz if np.isfinite(raw_pmz) else 0.
            pos = stop
    return mz, weight, scan_id, valid, adduct, ce, pmz, polarity


def to_cuda(arrays):
    return tuple(torch.from_numpy(x).pin_memory().to("cuda", non_blocking=True) for x in arrays)


def molecule_batch(atom, bond, valid, cfg):
    count, a, _ = atom.shape
    any_atom = valid.any(-1)[None, :]
    return MolBatch(
        atom.float().unsqueeze(0), valid.unsqueeze(0), bond.long().unsqueeze(0),
        torch.zeros((1, count, a, cfg.wl_radii), dtype=torch.long, device=atom.device),
        any_atom, torch.where(any_atom, 0, -1),
    )


class Stage1Data(FitData):
    """Reuse the V4 role audit and size-aware graph scheduling, with multi-scan views."""

    def __init__(self, max_scans, max_peaks):
        super().__init__()
        self.vocab = {name: i for i, name in enumerate(self.raw.adducts.names)}
        self.max_scans, self.max_peaks = max_scans, max_peaks

    def _owner_scans(self, sid):
        owner = self.scan_member[sid]
        start, count = int(self.scan_starts[owner]), int(self.scan_counts[owner])
        # The matched primary belongs first. Remaining scans are from that
        # same signed owner, so the swap never imports another identity.
        others = self.scans[start:start + count]
        return [sid, *others[others != sid][:self.max_scans - 1].tolist()]

    def _collate(self, rows, scans, rank_valid, wrong_valid):
        graph_rows, inverse = np.unique(rows, return_inverse=True)
        atoms, bond, atom_mask = collate_graphs([self.graphs.graph(row) for row in graph_rows], align=16)
        # The catalogue's shared graph store carries direct bond arrays. Read the
        # same column of the signed packed roles so train and serve agree exactly.
        bond %= N_BOND_CODES
        wrong_bag = np.flatnonzero(wrong_valid.sum(-1) >= 2)
        active_wrong = np.concatenate((scans[:, 0], scans[wrong_bag, 1]))
        views = [self._owner_scans(sid) for sid in active_wrong]
        spectra = spectrum_arrays(
            self.raw, views, self.vocab, max_scans=self.max_scans, max_peaks=self.max_peaks,
        )
        return (atoms, bond, atom_mask, inverse.reshape(rows.shape), rank_valid, wrong_valid, wrong_bag, *spectra)


class Stage1(nn.Module):
    def __init__(self, cfg, n_adducts, perm_weight):
        super().__init__()
        self.cfg = cfg
        self.mol = MolTrunk(cfg)
        self.spec = SpecAnalogTrunk(cfg, n_adducts=n_adducts)
        self.perm_weight = perm_weight

    def forward(self, atom, bond, atom_mask, graph_index, rank_valid, wrong_valid, wrong_bag, *spectra):
        molecules = self.mol(molecule_batch(atom, bond, atom_mask, self.cfg))
        views = self.spec(SpecAnalogBatch(*spectra))
        b = graph_index.size(0)
        truth = torch.zeros(b, dtype=torch.long, device=atom.device)
        candidates = torch.cat((graph_index, graph_index[wrong_bag]), dim=0)
        slots = molecules.psi_slots[0, candidates]
        scored = score_slots(views.phi_query, peak_weights(views), slots)
        right = scored[:b]
        wrong = torch.zeros_like(right).index_copy(0, wrong_bag, scored[b:])
        safe = wrong_valid & (wrong_valid.sum(-1, keepdim=True) >= 2)
        return retrieval_loss(right.masked_fill(~rank_valid, -torch.inf), truth, wrong, safe,
                              perm_weight=self.perm_weight)


def query_reference(objective, stream, buffer, batches):
    """Freeze a fit-only reference from the current spectral weights."""
    total = torch.zeros_like(buffer)
    count = torch.zeros((), device=buffer.device, dtype=torch.long)
    for batch in islice(stream, batches):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            *_, query_sum, n_valid = objective(*to_cuda(batch))
        total.add_(query_sum)
        count.add_(n_valid)
    torch._assert_async(count > 0, "reference calibration has no valid spectra")
    buffer.copy_(total / count)
    return int(count)


def centered_initial_audit(objective, stream, reference):
    """Use disjoint fit visits for reference calibration and the step-zero audit."""
    fit_count = query_reference(objective, stream, reference, 32)
    stats = []
    for batch in islice(stream, 32):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, rank, anti, details, _, count = objective(*to_cuda(batch))
        stats.append(torch.stack((rank, anti, details[3], details[1], count)).detach())
    log = torch.stack(stats)
    return {"reference_queries": fit_count, "audit_queries": int(log[:, 4].sum()),
            **dict(zip(("rank", "r2", "uncentered_r2", "right_score_sd"),
                       log[:, :4].quantile(.5, dim=0).tolist(), strict=True))}


def fit(args):
    with FitThroughput() as throughput:
        return _fit(args, throughput)


def _fit(args, throughput):
    data_type, model_type = Stage1Data, Stage1
    centered = args.arm == "centered"
    if args.arm != "v1":
        from scripts.specworld.core_v2 import (
            CenteredCompetitiveStage1,
            CompetitiveData,
            CompetitiveStage1,
            CosineCompetitiveStage1,
        )

        data_type = CompetitiveData
        model_type = {"v2b": CosineCompetitiveStage1, "v2c": CosineCompetitiveStage1,
                      "centered": CenteredCompetitiveStage1}.get(args.arm, CompetitiveStage1)
    data = data_type(args.max_scans, args.max_peaks)
    cfg = SpecWorldConfig()
    print(json.dumps({"fit_binding": data.binding, "config": asdict(cfg),
                      "arm": args.arm, "rivals": args.rivals, "perm_weight": args.perm_weight}), flush=True)
    torch.manual_seed(SEED)
    model_kwargs = {"covariance_only": True} if args.arm == "v2c" else {}
    model = model_type(cfg, len(data.vocab), args.perm_weight, **model_kwargs).cuda()
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups(params, model, .02), lr=args.lr, fused=True)
    ema = EMA(params, .996) if args.mode == "train" and not args.probe else None
    objective = torch.compile(model, dynamic=True, fullgraph=True)
    budget = args.steps if args.mode == "train" else args.warm + args.measure
    horizon = (args.schedule_steps or budget) if args.mode == "train" else budget
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(horizon * .04))
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=.1)
    stream = batches_with_prefetch(iter(data.batches(args.batch_size, args.rivals, budget)))
    rows = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    interval = 10 if args.mode == "train" and args.probe else 50
    initial = None
    if centered:
        audit = batches_with_prefetch(iter(data.batches(args.batch_size, args.rivals, 64)))
        initial = centered_initial_audit(objective, audit, model.cosine.reference)
        audit.close()
        print(json.dumps({"initial": initial}), flush=True)
    owner_visits = 0
    tick = time.perf_counter()
    for step, batch in enumerate(stream, start=1):
        owner_visits += len(batch[3])
        wait = time.perf_counter()
        tensors = to_cuda(batch)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1, horizon, warmup, schedule)
        optimizer.zero_grad(set_to_none=True)
        log = args.mode == "profile" or step == 1 or step % interval == 0 or step == budget
        if log:
            graphs_before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            begin.record()
        if centered:
            model.cov_weight.fill_(model.perm_weight * min(1., max(0., (step - 100) / 200)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, rank, anti, *details = objective(*tensors)
        torch._assert_async(torch.isfinite(loss), "nonfinite Stage 1 retrieval loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 4., foreach=True)
        optimizer.step()
        if centered:
            query_sum, n_valid = details[1:]
            reference = model.cosine.reference
            reference.lerp_(query_sum / n_valid.clamp_min(1), n_valid.gt(0).float() * .125)
        if ema is not None:
            ema.update()
        if log:
            end.record()
            end.synchronize()
            graphs_after = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            warm = args.warm if args.mode == "profile" else 5
            if step > warm and graphs_after == graphs_before:
                throughput.record(tick, begin, end)
            atom_counts = batch[2].sum(-1)
            peak_counts = batch[10].sum(-1)
            flops = encoder_flops(atom_counts.sum(), (atom_counts ** 2).sum(), cfg.d_model, cfg.mol_layers)
            flops += encoder_flops(peak_counts.sum(), (peak_counts ** 2).sum(), cfg.d_model, cfg.spec_layers)
            slot_reads = 1 if args.arm == "v1" else 2
            flops += slot_reads * 6 * cfg.d_slot * cfg.k_slots * batch[3].shape[1] * peak_counts.sum()
            if args.arm != "v1":
                analog_atoms = atom_counts[batch[4]] * batch[-2]
                flops += 6 * peak_counts @ analog_atoms.sum(-1) * (cfg.d_slot + cfg.d_model)
                flops += 6 * cfg.d_model * (cfg.d_slot * peak_counts.sum()
                                            + (cfg.d_slot + cfg.d_model) * analog_atoms.sum())
            metrics = dict(zip(("loss", "rank", "anti", "grad_norm"),
                               torch.stack((loss, rank, anti, grad)).detach().tolist(), strict=True))
            if details:
                names = (("tau", "right_score_sd", "null_score_sd", "uncentered_r2",
                          "cov_weight", "reference_norm") if centered else
                         ("tau", "right_score_sd", "null_score_sd", "raw_phi_norm", "raw_psi_norm"))
                metrics.update(zip(names, details[0].tolist(), strict=True))
            row = {"step": step, "elapsed_s": time.perf_counter() - started,
                   "device_span_ms": begin.elapsed_time(end), "step_wall_ms": 1e3 * (time.perf_counter() - wait),
                   "measured_owner_graph_peak_flops": int(flops), **metrics}
            rows.append(row)
            print(json.dumps(row), flush=True)
        tick = time.perf_counter()
    report = {"format": FORMAT, "arm": args.arm, "steps": budget, "fit_binding": data.binding, "config": asdict(cfg),
              "adduct_vocab": data.vocab, "max_scans": args.max_scans, "max_peaks": args.max_peaks,
              "schedule_steps": horizon, "warmup_steps": warmup, "wall_s": time.perf_counter() - started, "torch_peak_bytes": torch.cuda.max_memory_allocated(),
              "metrics": rows}
    args.out.mkdir(parents=True, exist_ok=True)
    if centered:
        report["initial"] = initial
    if ema is not None:
        with ema.applied():
            if centered:
                calibration = iter(data.batches(args.batch_size, args.rivals, 256))
                report["ema_reference_queries"] = query_reference(objective, calibration, model.cosine.reference, 256)
            save_atomic({**report, "model": model.state_dict()}, args.out / "ema.pt")
    roster = len(data.owners)
    report["throughput"] = throughput.report(owner_visits, roster, profile=args.mode == "profile",
                                              completed_v4_epoch=owner_visits >= roster)
    print(json.dumps({"throughput": report["throughput"]}), flush=True)
    (args.out / f"{args.mode}.json").write_text(json.dumps(report, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train", "profile"):
        run = sub.add_parser(mode)
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--batch-size", type=int, default=12)
        run.add_argument("--arm", choices=("v1", "v2", "v2b", "v2c", "centered"), default="v1")
        run.add_argument("--rivals", type=int)
        run.add_argument("--max-scans", type=int, default=4)
        run.add_argument("--max-peaks", type=int, default=96)
        run.add_argument("--lr", type=float, default=.0003)
        run.add_argument("--perm-weight", type=float)
        run.add_argument("--warmup-steps", type=int)
        if mode == "train":
            run.add_argument("--steps", type=int, required=True)
            run.add_argument("--probe", action="store_true", help="record learning measurements without saving an EMA")
            run.add_argument("--schedule-steps", type=int, help="full fit horizon for a prefix diagnostic")
        else:
            run.add_argument("--warm", type=int, default=8)
            run.add_argument("--measure", type=int, default=24)
    run = sub.add_parser("eval")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--max-scans", type=int)
    run.add_argument("--max-peaks-per-scan", type=int)
    run.add_argument("--analog-peaks", type=int)
    run.add_argument("--joint-analogs", choices=("auto", "on", "off"), default="auto",
                     help="held analog override for older joint checkpoints without input metadata")
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    use_expandable_segments()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("SpecWorld Stage 1 requires native BF16 GPU admission through mlq")
    if args.mode == "eval":
        if any(x is not None and x < 1 for x in (args.max_scans, args.max_peaks_per_scan, args.analog_peaks)):
            parser.error("joint evaluation scan and peak limits must be positive")
        from scripts.specworld.evaluate_stage1 import evaluate

        evaluate(args)
        return
    if args.rivals is None:
        args.rivals = 15 if args.arm == "v1" else 16
    if args.perm_weight is None:
        args.perm_weight = .25 if args.arm == "v1" else .50
    if args.arm != "v1" and args.rivals < 16:
        parser.error("competitive arms require at least 16 rivals per owner")
    if args.arm in {"v2b", "v2c", "centered"} and args.warmup_steps is None:
        args.warmup_steps = 50
    if args.warmup_steps is not None and args.warmup_steps < 1:
        parser.error("--warmup-steps must be positive")
    if (args.mode == "train" and args.schedule_steps is not None
            and (not args.probe or args.schedule_steps < args.steps)):
        parser.error("--schedule-steps applies to a probe and must cover its full prefix")
    if args.mode == "train" and args.steps < 1:
        parser.error("--steps must be positive")
    if args.mode == "profile" and min(args.warm, args.measure) < 1:
        parser.error("profile warmup and measurement counts must be positive")
    if min(args.batch_size, args.rivals, args.max_scans, args.max_peaks) < 1:
        parser.error("batch size, rival count, and scan/peak limits must be positive")
    with usage.Scope():
        fit(args)


if __name__ == "__main__":
    main()
