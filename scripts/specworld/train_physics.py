"""Fit the SpecWorld trunks and hybrid physics on the signed V4 corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi import compile_cache, receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.fragment_geometry import FRAGMENT_GEOMETRY_FIELDS
from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry, physics_loss
from casmi.specworld.training import FitThroughput
from casmi.specworld.trunk import MolTrunk, SpecAnalogTrunk
from casmi.training import EMA, lr_at
from scripts.forward_v3.report import within_query_spearman
from scripts.frag_physics.roster import Inputs
from scripts.iso_unified.evaluate import expected_rr, paired

# Kept for callers that pin the historical protocol.
FORMAT = "casmi-specworld-physics-v3"
V4_FORMAT = "casmi-specworld-physics-v4"
HEAD_VERSION = {FORMAT: 3, V4_FORMAT: 4}
RESUME_FORMAT = "casmi-specworld-physics-resume-1"
ENCODERS = "shared-MolTrunk-and-SpecAnalogTrunk"
PANELS = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
FORWARD_COLUMN = "forward_v3_ll"
METRICS = ("l_gen", "l_contrast", "l_swap", "loss")
PROFILE_STEPS = 20
WARM_STEPS = 5


class PhysicsComponent(nn.Module):
    def __init__(self, cfg, width, *, head_version=3):
        super().__init__()
        self.mol_trunk = MolTrunk(cfg)
        self.spec_trunk = SpecAnalogTrunk(cfg)
        self.physics = HybridFragPhysics(cfg, width=width, head_version=head_version)

    def emit(self, state, batch, rows=None, *, query=None, atom_map=False, fragments=None):
        mol, spec = batch.mol, batch.spec
        if query is None:
            query = self.spec_trunk(spec)
        counts = batch.frag_counts
        frag_mass, frag_mask, frag_valid = mol.frag_mass, mol.frag_mask, mol.frag_valid
        if rows is not None:
            counts = counts.index_select(0, rows)
            frag_mass = frag_mass.index_select(0, rows)
            frag_mask = frag_mask.index_select(0, rows)
            frag_valid = frag_valid.index_select(0, rows)
            state = replace(
                state, h_atom=state.h_atom.index_select(0, rows), h_mol=state.h_mol.index_select(0, rows),
                psi_slots=state.psi_slots.index_select(0, rows), wl_hash=state.wl_hash.index_select(0, rows),
                atom_mask=state.atom_mask.index_select(0, rows), cand_valid=state.cand_valid.index_select(0, rows),
                formula_id=state.formula_id.index_select(0, rows),
                h_frag=state.h_frag.index_select(0, rows), frag_valid=frag_valid,
            )
            if fragments is None:
                mol = replace(mol, **{
                    name: values.index_select(0, rows)
                    for name in FRAGMENT_GEOMETRY_FIELDS if (values := getattr(mol, name)) is not None
                })
            else:
                fragments = fragments.select(rows)
        chemistry = PhysicsChemistry(
            frag_counts=counts,
            peak_scan_id=spec.peak_scan_id,
            scan_charge=batch.scan_charge,
            scan_pmz=spec.scan_pmz,
            scan_delta=batch.scan_delta,
            scan_ce=batch.native_ce,
            peak_features=batch.peak_features,
            scan_domain=batch.scan_domain,
        )
        return self.physics(
            state, query, frag_mass, frag_mask, frag_valid, chemistry=chemistry, atom_map=atom_map,
            geometry=mol if fragments is None else None, fragments=fragments,
        )

    def forward(self, batch):
        return self.emit(self.mol_trunk(batch.mol), batch)


class Objective(nn.Module):
    def __init__(self, model, swap_weight):
        super().__init__()
        self.model = model
        self.swap_weight = swap_weight

    def forward(self, batch):
        mol = replace(batch.real.mol, cand_valid=batch.rank_valid)
        state = self.model.mol_trunk(mol)
        fragments = self.model.physics.encode_fragments(
            state, mol.frag_mass, mol.frag_mask, mol.frag_valid, batch.real.frag_counts, mol,
        )
        real = self.model.emit(state, batch.real, fragments=fragments)
        wrong = self.model.emit(state, batch.wrong, batch.wrong_rows, fragments=fragments)
        target = torch.zeros_like(batch.rank_valid[:, 0], dtype=torch.long)
        values = physics_loss(real, wrong, batch.rank_valid, target,
                              wrong_valid=batch.wrong_valid, wrong_rows=batch.wrong_rows,
                              swap_weight=self.swap_weight)
        return values["loss"], torch.stack(tuple(values[name].detach() for name in METRICS))


def prefetch(stream):
    with ThreadPoolExecutor(max_workers=1) as pool:
        it = iter(stream)
        pending = pool.submit(next, it, None)
        while (value := pending.result()) is not None:
            pending = pool.submit(next, it, None)
            yield value


def witness_summary(query):
    arms = ("physics", "forward_v4", "exact_only")

    def score(slate):
        result = {"queries": len(slate), "truth_reached": int(slate["reached_truth"].sum()),
                  "mrr_at_25": {arm: slate[arm].mean() for arm in arms}}
        if len(slate):
            delta = (slate["physics"] - slate["forward_v4"]).to_numpy()
            result["delta_formula_ci95"] = paired(delta, slate["truth_formula"].to_numpy())
        return result

    return {"all": score(query)} | {
        name: score(query.filter(pl.col(name)))
        for name in ("sodium", "chloride", "heavy", "halogen", "ramped_ce", "missing_ce", "heavy_np", "multi_acquisition")
        if name in query.columns
    }


def swap_report(swaps, scores, *, perm_threshold=.095):
    names = ("np500-table", "np500-table_perm")
    guards = {}
    for arm in ("physics", "forward_v4", "exact_only"):
        right, wrong = (swaps[name].select("qid", "ik14", pl.col(arm).alias(FORWARD_COLUMN)) for name in names)
        stats = within_query_spearman(right, wrong)
        mrr = scores[names[1]]["all"]["mrr_at_25"][arm]
        rho = stats["median_rho"]
        rho_pass = rho is not None and rho <= .15
        perm_pass = mrr <= perm_threshold
        guards[arm] = {"table_perm_mrr_at_25": mrr, **stats, "table_perm_threshold": perm_threshold,
                       "table_perm_pass": perm_pass, "joint_system_rho_pass": rho_pass, "pass": perm_pass and rho_pass}
    return guards


def caps_from(args):
    from scripts.specworld.physics_data import Caps

    return Caps(atoms=args.atoms, fragments=args.fragments, peaks=args.peaks)


def compiled_graphs():
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def mark_geometry(batch, *, shared_molecules=False, rows_vary=False):
    # An initial tile can coincidentally have equal atom, fragment and peak
    # capacities. They are independent shape variables across later tiles.
    def mark(tensor, *widths):
        axes = (0, *widths) if rows_vary and tensor.size(0) > 1 else widths
        if axes:
            torch._dynamo.mark_dynamic(tensor, axes)

    if not shared_molecules:
        mol = batch.mol
        for tensor in (mol.atom_feat, mol.atom_mask, mol.wl_hash, mol.frag_mass, mol.frag_valid, batch.frag_counts):
            mark(tensor, 2)
        for tensor in (mol.frag_cuts, mol.frag_formula, mol.frag_cut_edges, mol.frag_parent, mol.frag_complement):
            if tensor is not None:
                mark(tensor, 2)
        for tensor in (mol.bond_type, mol.frag_mask):
            mark(tensor, 2, 3)
        for tensor in (mol.cand_valid, mol.formula_id):
            mark(tensor)
    spec = batch.spec
    for tensor in (spec.peak_mz, spec.peak_intensity, spec.peak_scan_id, spec.peak_valid, batch.peak_features):
        mark(tensor, 1)
    for tensor in (spec.scan_ce, spec.scan_adduct, spec.scan_pmz, spec.scan_polarity,
                   batch.native_ce, batch.scan_delta, batch.scan_charge, batch.scan_domain):
        if tensor is not None:
            mark(tensor)


def report_sizes(batch):
    mol, spec = batch.mol, batch.spec
    return {
        "shape": [*mol.atom_mask.shape, mol.frag_valid.shape[-1], spec.peak_valid.shape[-1]],
        "atoms": int(mol.atom_mask.sum()),
        "fragments": int(mol.frag_valid.sum()),
        "peaks": int(spec.peak_valid.sum()),
    }


def encoder_cost(batch, cfg, width):
    """Major v4 projection FLOPs including backward, excluding the unused spectrum trunk."""
    mol = batch.real.mol
    real, wrong = batch.real.spec, batch.wrong.spec
    d = cfg.d_model
    atom_lengths = mol.atom_mask.sum(-1).numpy()
    atom_capacity = np.full(atom_lengths.size, mol.atom_mask.size(-1))

    def molecule(lengths):
        return 3 * cfg.mol_layers * (24 * d * d * lengths.sum() + 4 * d * np.square(lengths).sum())

    pooling = 6 * d * mol.frag_mask.numel()
    fragment_slots = mol.frag_valid.numel()
    live_fragments = int(mol.frag_valid.sum())
    active = batch.wrong_valid.sum(-1) >= 2
    wrong_fragments = int(mol.frag_valid[batch.wrong_rows[active]].sum())
    wrong_slots = batch.wrong_rows.numel() * mol.frag_valid[0].numel()
    live_peaks = int(real.peak_valid.sum() + wrong.peak_valid.sum())
    peak_slots = real.peak_valid.numel() + wrong.peak_valid.numel()
    # Two cascade blocks, initial fragment projections, and one item MLP per scan.
    fragment_cost = 6 * (22 * width * width + (d + min(width, 32) + 32) * width)
    item_cost = 6 * width * (width + 42)
    noise_cost = 6 * 2 * (3 * 128 * 4 * 128 + 4 * 128 * 128)
    live_physics = fragment_cost * live_fragments + item_cost * (live_fragments + wrong_fragments) + noise_cost * live_peaks
    padded_physics = fragment_cost * fragment_slots + item_cost * (fragment_slots + wrong_slots) + noise_cost * peak_slots
    return {
        "encoder_live_gflops": float(molecule(atom_lengths)) / 1e9,
        "encoder_padded_gflops": float(molecule(atom_capacity) + pooling) / 1e9,
        "physics_live_gflops": live_physics / 1e9, "physics_padded_gflops": padded_physics / 1e9,
        "wrong_peaks": int(wrong.peak_valid.sum()), "wrong_active": int(active.sum()),
        "wrong_shape": list(wrong.peak_valid.shape),
    }


def owner_partition(data, probe_owners):
    """Reserve whole formulas so neither positives, same-formula rivals nor matched donors cross the split."""
    size = len(data.owners)
    if probe_owners == 0:
        return None, np.empty(0, dtype=np.int64), {"train_owners": size, "probe_owners": 0}
    if not 0 < probe_owners < size:
        raise ValueError("the signed convergence probe must be smaller than the owner roster")
    _, inverse, counts = np.unique(data.formulas, return_inverse=True, return_counts=True)
    order = np.random.default_rng(2663).permutation(np.flatnonzero(counts <= probe_owners))
    cumulative = counts[order].cumsum()
    groups = order[cumulative <= probe_owners]
    reserved = np.isin(inverse, groups)
    train, probe = np.flatnonzero(~reserved), np.flatnonzero(reserved)
    if not len(probe):
        raise ValueError("the owner budget could not reserve a whole signed formula")
    return train, probe, {
        "train_owners": len(train), "probe_owners": len(probe), "probe_formulas": len(groups),
        "probe_owner_sha256": hashlib.sha256(data.owners[probe].astype("<i8").tobytes()).hexdigest(),
    }


def make_train_plan(data, args):
    train_rows, probe_rows, partition = owner_partition(data, args.probe_owners)
    owner_visits = partition["train_owners"]
    epoch_steps = math.ceil(owner_visits / args.batch_size)
    budget = epoch_steps * args.epochs
    plan = {
        "schedule": "cosine", "batch_size": args.batch_size, "candidates": args.candidates,
        "head_version": args.head_version, "physics_width": args.physics_width, "max_cuts": args.max_cuts,
        "epochs": args.epochs, "min_epochs": args.min_epochs, "epoch_steps": epoch_steps,
        "probe_patience": args.probe_patience, "probe_min_delta": args.probe_min_delta,
        "lr": args.lr, "swap_weight": args.swap_weight, "caps": asdict(caps_from(args)),
        "static_compile": args.static, "fragment_bucketing": args.head_version == 4, "partition": partition,
    }
    return train_rows, probe_rows, epoch_steps, budget, plan


@torch.inference_mode()
def score_probe(scorer, data, owner_rows, args, workers):
    """Score the same measured acquisition per reserved owner at every epoch boundary."""
    count = math.ceil(len(owner_rows) / args.batch_size)
    batches = data.batches(args.batch_size, args.candidates - 1, count, caps=caps_from(args), workers=workers,
                           owner_indices=owner_rows, bucket_fragments=args.head_version == 4)
    total = torch.zeros(3, device="cuda", dtype=torch.float64)
    visited = 0
    try:
        for batch in batches:
            inputs = batch.real.to("cuda")
            if not args.static:
                mark_geometry(inputs, rows_vary=len(owner_rows) % args.batch_size != 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = scorer(inputs)
            score = out.ll_total.masked_fill(~inputs.mol.cand_valid, -torch.inf)
            truth = score[:, :1]
            beat = (score > truth).sum(-1)
            ties = (score == truth).sum(-1)
            positions = torch.arange(score.shape[1], device=score.device)[None]
            rr = ((positions < ties[:, None]) / (1 + beat[:, None] + positions)).sum(-1) / ties
            total += torch.stack((-out.ll_2cut[:, 0].double().sum(), rr.double().sum(),
                                  ((beat == 0) / ties).double().sum()))
            visited += score.shape[0]
    finally:
        batches.close()
    nll, mrr, hit1 = (total / visited).tolist()
    if visited != len(owner_rows) or not all(math.isfinite(x) for x in (nll, mrr, hit1)):
        raise ValueError("signed convergence probe was incomplete or nonfinite")
    return {"owners": visited, "nll": nll, "mrr": mrr, "hit1": hit1}


def load_fit_checkpoint(path):
    """Verify a final signed physics checkpoint and recover the exact fitted head protocol."""
    digest = receipt.file_digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    fit = json.loads(path.with_name("fit.json").read_text())
    version = HEAD_VERSION.get(saved.get("format"))
    if (version is None or saved["format"] != fit.get("format") or saved["encoders"] != ENCODERS
            or fit["encoders"] != ENCODERS or fit["checkpoint"] != digest or "profile" in fit
            or any(saved[k] != fit[k] for k in ("fit_binding", "config", "max_cuts", "physics_width"))
            or saved["max_cuts"] != saved["fit_binding"]["max_cuts"]):
        raise ValueError("physics checkpoint disagrees with its signed fit")
    if version == 3:
        valid = (saved["steps"] == fit["steps"]
                 and saved["primary_acquisitions"] == fit["primary_acquisitions"] == fit["epoch_owner_visits"])
    else:
        selected, completed = fit["selected_epoch"], fit["completed_epochs"]
        planned = fit["train_plan"]["epochs"]
        valid = (fit["stop_reason"] in {"budget", "probe_plateau"}
                 and (completed == planned or fit["stop_reason"] == "probe_plateau")
                 and 1 <= selected <= completed <= planned and saved["selected_epoch"] == selected
                 and saved["steps"] == selected * fit["train_plan"]["epoch_steps"]
                 and fit["steps"] == completed * fit["train_plan"]["epoch_steps"]
                 and saved["primary_acquisitions"] == selected * fit["epoch_owner_visits"]
                 and fit["primary_acquisitions"] == completed * fit["epoch_owner_visits"])
    if not valid:
        raise ValueError("evaluation requires a completed signed owner-epoch fit")
    return saved, fit, digest, version


def train(args, scope):
    with FitThroughput() as throughput:
        return _train(args, scope, throughput)


def _train(args, scope, throughput):
    from scripts.specworld.physics_data import FitData

    setup_start = time.perf_counter()
    data = FitData(max_cuts=args.max_cuts)
    train_rows, probe_rows, epoch_steps, budget, plan = make_train_plan(data, args)
    owner_visits = plan["partition"]["train_owners"]
    steps = min(PROFILE_STEPS + WARM_STEPS, epoch_steps) if args.profile else budget
    cfg = SpecWorldConfig()
    model = PhysicsComponent(cfg, args.physics_width, head_version=args.head_version).cuda()
    objective = torch.compile(Objective(model, args.swap_weight), dynamic=not args.static, fullgraph=True)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.02, fused=True)
    ema = EMA(parameters, decay=.996)
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=.1)
    warmup = max(1, round(.05 * epoch_steps))
    workers = max(1, min(3, compile_cache.grant() - 1))
    if not args.resume:
        args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "last.pt"
    start_step, consumed, prior_elapsed, stale = 0, 0, 0., 0
    intervals, epochs = [], []
    best = None
    stop_reason = None
    if args.resume:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if (saved["format"] != RESUME_FORMAT or saved["plan"] != plan or saved["fit_binding"] != data.binding
                or saved["config"] != asdict(cfg)):
            raise ValueError("resume state belongs to a different signed fit plan")
        start_step, consumed = saved["steps"], saved["primary_acquisitions"]
        if start_step % epoch_steps or consumed != (start_step // epoch_steps) * owner_visits:
            raise ValueError("resume state is not a completed owner epoch")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        prior_elapsed, stale, best = saved["elapsed_s"], saved["stale"], saved["best"]
        intervals, epochs, stop_reason = saved["intervals"], saved["epochs"], saved["stop_reason"]
        del saved

    resumed_visits = consumed
    run_steps = 0 if stop_reason else steps - start_step
    # The prefetched loader does not pack any skipped owner batches on resume.
    stream = data.batches(args.batch_size, args.candidates - 1, run_steps, caps=caps_from(args), workers=workers,
                          owner_indices=train_rows, start_step=start_step, bucket_fragments=plan["fragment_bucketing"])
    probe_scorer = torch.compile(model, dynamic=not args.static, fullgraph=True) if len(probe_rows) else None
    print(json.dumps({"setup_s": time.perf_counter() - setup_start, "binding": data.binding,
                      "train_parameters": sum(x.numel() for x in parameters), "train_plan": plan,
                      "resume_step": start_step, "loader_workers": workers}), flush=True)
    profile = []
    train_started = time.perf_counter()
    completed_steps = start_step
    start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    try:
        for step in range(start_step, start_step + run_steps):
            begin = time.perf_counter()
            batch = next(stream)
            consumed += batch.rank_valid.size(0)
            wait_ms = 1000 * (time.perf_counter() - begin)
            inputs = batch.to("cuda")
            if not args.static:
                mark_geometry(inputs.real, rows_vary=owner_visits % args.batch_size != 0)
                mark_geometry(inputs.wrong, shared_molecules=True, rows_vary=True)
                if inputs.wrong_rows.size(0) > 1:
                    torch._dynamo.mark_dynamic(inputs.wrong_rows, 0)
                    torch._dynamo.mark_dynamic(inputs.wrong_valid, 0)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, budget, warmup, schedule)
            epoch_end = (step + 1) % epoch_steps == 0
            log = (step == start_step or (step + 1) % (5 if args.profile else 100) == 0
                   or epoch_end or step + 1 == steps)
            timed = step >= start_step + WARM_STEPS and (args.profile or log)
            if timed:
                graphs_before = compiled_graphs()
                start.record()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, values = objective(inputs)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(parameters, 5., foreach=True)
            optimizer.step()
            ema.update()
            completed_steps = step + 1
            if timed:
                finish.record()
                finish.synchronize()
                recompiled = compiled_graphs() != graphs_before
                throughput.record(completed_steps, start, finish, warmup=start_step + WARM_STEPS,
                                  graphs=compiled_graphs())
                if args.profile:
                    profile.append(report_sizes(batch.real) | encoder_cost(batch, cfg, args.physics_width) | {
                        "cuda_ms": start.elapsed_time(finish), "wall_ms": 1000 * (time.perf_counter() - begin),
                        "loader_ms": wait_ms, "unique_compiled_graphs": compiled_graphs(),
                        "compiled_during_step": recompiled,
                    })
            if log:
                losses = torch.cat((values, grad.detach().reshape(1))).tolist()
                if not all(math.isfinite(x) for x in losses):
                    raise ValueError(f"nonfinite loss or gradient at update {completed_steps}")
                interval = dict(zip((*METRICS, "grad"), losses, strict=True)) | {
                    "step": completed_steps, "wall_s": prior_elapsed + time.perf_counter() - train_started,
                    "unique_compiled_graphs": compiled_graphs(), "shape": report_sizes(batch.real)["shape"],
                }
                intervals.append(interval)
                print(json.dumps(interval), flush=True)
            if args.profile or not epoch_end:
                continue
            epoch = completed_steps // epoch_steps
            if consumed != owner_visits * epoch:
                raise RuntimeError(f"fit consumed {consumed} primary acquisitions after {epoch} owner epochs")
            with ema.applied():
                if probe_scorer is not None:
                    model.eval()
                    try:
                        probe = score_probe(probe_scorer, data, probe_rows, args, workers)
                    finally:
                        model.train()
                else:
                    probe = None
                improved = (probe is None or best is None or probe["nll"] < best["probe"]["nll"] - args.probe_min_delta)
                if improved:
                    best = {"epoch": epoch, "probe": probe, "model": to_cpu(model.state_dict())}
                stale = 0 if improved else stale + 1
            stop_reason = ("budget" if epoch == args.epochs else
                           "probe_plateau" if probe is not None and epoch >= args.min_epochs
                           and stale >= args.probe_patience else None)
            summary = {"epoch": epoch, "steps": completed_steps, "primary_acquisitions": consumed,
                       "probe": probe, "selected_epoch": best["epoch"], "stop_reason": stop_reason}
            epochs.append(summary)
            print(json.dumps(summary), flush=True)
            save_atomic(to_cpu({
                "format": RESUME_FORMAT, "plan": plan, "fit_binding": data.binding, "config": asdict(cfg),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict(),
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "steps": completed_steps, "primary_acquisitions": consumed, "intervals": intervals, "epochs": epochs,
                "elapsed_s": prior_elapsed + time.perf_counter() - train_started, "stale": stale, "best": best,
                "stop_reason": stop_reason,
            }), path)
            if stop_reason:
                break
    finally:
        stream.close()
    end = time.perf_counter()
    info = {
        "format": V4_FORMAT, "encoders": ENCODERS, "fit_binding": data.binding,
        "config": asdict(cfg), "physics_width": args.physics_width, "swap_weight": args.swap_weight,
        "max_cuts": args.max_cuts,
        "static_compile": args.static, "caps": asdict(caps_from(args)), "steps": completed_steps,
        "batch_size": args.batch_size, "candidates": args.candidates, "loader_workers": workers,
        "primary_acquisitions": consumed, "epoch_owner_visits": owner_visits, "train_plan": plan,
        "wall_s": end - setup_start, "train_elapsed_s": prior_elapsed + end - train_started,
        "resume_step": start_step, "unique_compiled_graphs": compiled_graphs(),
        "intervals": intervals, "scope": scope.report(),
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "source": receipt.source_digests(),
    }
    if args.profile:
        info["profile"] = profile
        stable = [row for row in profile if not row["compiled_during_step"]]
        if not stable:
            raise ValueError("no profile updates reused a compiled graph")
        info["median_stable_updates"] = len(stable)
        info["medians"] = {key: statistics.median(p[key] for p in stable)
                           for key in ("cuda_ms", "wall_ms", "loader_ms", "atoms", "fragments", "peaks",
                                       "wrong_peaks", "wrong_active", "encoder_live_gflops", "encoder_padded_gflops",
                                       "physics_live_gflops", "physics_padded_gflops")}
        info["throughput"] = throughput.report(consumed - resumed_visits, owner_visits, profile=True)
        print(json.dumps({"throughput": info["throughput"]}), flush=True)
        receipt.write(args.out / "profile.json", info)
        print(json.dumps(info["medians"]), flush=True)
        return

    if not stop_reason or best is None:
        raise RuntimeError("the signed fit did not finish a complete owner epoch")
    selected = best["epoch"]
    save_atomic({"format": V4_FORMAT, "model": best["model"], "config": asdict(cfg),
                 "physics_width": args.physics_width, "fit_binding": data.binding, "max_cuts": args.max_cuts,
                 "steps": selected * epoch_steps, "primary_acquisitions": selected * owner_visits,
                 "selected_epoch": selected, "encoders": ENCODERS}, args.out / "ema.pt")
    info.update(epoch_reports=epochs, completed_epochs=completed_steps // epoch_steps, selected_epoch=selected,
                stop_reason=stop_reason, checkpoint=receipt.file_digest(args.out / "ema.pt"))
    completed_this_lease = consumed - resumed_visits
    info["throughput"] = throughput.report(
        completed_this_lease, owner_visits,
        completed_v4_epoch=completed_this_lease >= owner_visits == len(data.owners),
    )
    print(json.dumps({"throughput": info["throughput"]}), flush=True)
    receipt.write(args.out / "fit.json", info)


@torch.inference_mode()
def score_panel(scorer, panel, args):
    started = time.perf_counter()
    counts = np.zeros(len(panel.rows), np.int64)
    scores = torch.zeros((len(counts), 2), device="cuda", dtype=torch.float64)
    stream = prefetch(panel.batches(args.batch_size, args.candidates, caps=caps_from(args)))
    for index, (batch, cell) in enumerate(stream, start=1):
        cell = torch.as_tensor(cell)
        physical = cell[cell >= 0].numpy()
        np.add.at(counts, physical, 1)
        at = cell.flatten().to("cuda", non_blocking=True)
        inputs = batch.to("cuda")
        if not args.static:
            mark_geometry(inputs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = scorer(inputs)
        pair = torch.stack((output.ll_total, output.ll_2cut), -1).flatten(0, 1).double()
        scores.index_add_(0, at.clamp_min(0), pair.masked_fill(at[:, None] < 0, 0.))
        if index % 2048 == 0:
            print(json.dumps({"panel": panel.name, "tiles": index, "elapsed_s": time.perf_counter() - started}),
                  flush=True)
    scores = scores.cpu().numpy()
    if len(counts) and not np.array_equal(counts, panel.rows["scan_count"].to_numpy()):
        raise ValueError(f"{panel.name}: evaluated different physical acquisitions from Forward-v4.0")
    if not np.isfinite(scores).all():
        raise ValueError(f"{panel.name}: nonfinite evaluated physics evidence")
    return panel.rows.with_columns(pl.Series("physics", scores[:, 0]), pl.Series("exact_only", scores[:, 1]))


def eval_report(panel, rows):
    labels = panel.bags.select("bag_id", "qid", "truth_key")
    labelled = rows.join(labels, on=["bag_id", "qid"], validate="m:1", how="left", maintain_order="left")
    if labelled["truth_key"].null_count():
        raise ValueError(f"{panel.name}: candidate rows lack signed bag truth keys")
    labelled = labelled.with_columns(is_true=pl.col("truth_key") == pl.col("key"))
    reach = labelled.group_by("bag_id").agg(reached_truth=pl.col("is_true").any())
    query = (panel.bags.join(reach, on="bag_id", validate="1:1", how="left")
             .with_columns(pl.col("reached_truth").fill_null(False)))
    result = expected_rr(query, labelled, ("physics", "forward_v4", "exact_only"))
    return witness_summary(result), result


def chemistry_gates(panels, *, head_version=3):
    gates = {}
    targets = [("w1", .310), ("np500-table", .600), ("h1-k128", .220 if head_version == 4 else .215)]
    if head_version == 4:
        targets.append(("np500-k128", .600))
    for panel, target in targets:
        slice_name = "all"
        value = panels[panel][slice_name]["mrr_at_25"]["physics"]
        gates[panel] = {"slice": slice_name, "mrr_at_25": value, "threshold": target,
                        "pass": value is not None and value >= target}
    return gates


def evaluate(args, scope):
    from scripts.specworld.physics_data import AUDIT, open_panel

    saved, fit, checkpoint, version = load_fit_checkpoint(args.checkpoint)
    fit_path = args.checkpoint.with_name("fit.json")
    max_cuts = saved["max_cuts"]
    model = PhysicsComponent(SpecWorldConfig(**saved["config"]), saved["physics_width"], head_version=version).cuda()
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    del saved
    scorer = torch.compile(model, dynamic=not args.static, fullgraph=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = Inputs()
    inputs.bind(fit_path)
    inputs.bind(AUDIT, fit["fit_binding"]["audit"])
    slots = {}
    summaries = {}
    paths = []
    for name in PANELS:
        panel = open_panel(name, inputs, max_cuts=max_cuts)
        rows = score_panel(scorer, panel, args)
        summary, query = eval_report(panel, rows)
        summaries[name] = summary
        if name in ("np500-table", "np500-table_perm"):
            slots[name] = rows.select("qid", "ik14", "physics", "forward_v4", "exact_only")
        path = out / f"{name}.parquet"
        rows.write_parquet(path)
        query_path = out / f"{name}-rr.parquet"
        query.write_parquet(query_path)
        paths.extend((path, query_path))
        print(json.dumps({name: summary}), flush=True)
    swap = swap_report(slots, summaries, perm_threshold=.090 if version == 4 else .095)
    gates = chemistry_gates(summaries, head_version=version)
    report = {
        "format": fit["format"], "encoders": ENCODERS, "checkpoint": checkpoint, "panels": summaries, "swap_guard": swap,
        "chemistry_gates": gates, "max_cuts": max_cuts,
        "pass": swap["physics"]["table_perm_pass"] and all(x["pass"] for x in gates.values()),
        "unique_compiled_graphs": compiled_graphs(), "scope": scope.report(),
        "exact_only": "ll_2cut readout of the joint fit", "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "inputs": inputs.digests, "outputs": {path.name: receipt.file_digest(path) for path in paths},
        "source": receipt.source_digests(),
    }
    receipt.write(out / "report.json", report)
    print(json.dumps({"swap_guard": swap}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path, help="score the frozen final fit on all five panels")
    mode.add_argument("--profile", action="store_true", help="measure 20 updates after five startup updates")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--candidates", type=int, default=4, help="rows per bag or per evaluation tile")
    p.add_argument("--atoms", type=int, default=0, help="fixed atom capacity (0 for bounded power-of-two lanes)")
    p.add_argument("--fragments", type=int, default=0, help="fixed fragment capacity (0 for bounded power-of-two lanes)")
    p.add_argument("--peaks", type=int, default=0, help="fixed peak capacity (0 for bounded power-of-two lanes)")
    p.add_argument("--static", action="store_true", help="require fixed atom, fragment and peak capacities")
    p.add_argument("--physics-width", type=int, default=128)
    p.add_argument("--max-cuts", type=int, choices=(2, 3), default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--swap-weight", type=float, default=1.5)
    p.add_argument("--epochs", type=int, default=4, help="maximum complete signed owner epochs")
    p.add_argument("--min-epochs", type=int, default=2, help="earliest signed-probe plateau stop")
    p.add_argument("--probe-owners", type=int, default=2048, help="budget of fitted-corpus owners reserved by formula")
    p.add_argument("--probe-patience", type=int, default=1, help="complete epochs without a sufficient probe-NLL gain")
    p.add_argument("--probe-min-delta", type=float, default=.01, help="required gain in signed-probe NLL per owner")
    p.add_argument("--resume", action="store_true", help="continue the same signed fit from its durable last.pt")
    args = p.parse_args()
    args.head_version = 4
    if min(args.batch_size, args.candidates, args.physics_width) < 1:
        p.error("batch size, candidate count and latent widths must be positive")
    if not math.isfinite(args.swap_weight) or args.swap_weight < 1.5:
        p.error("--swap-weight must be finite and at least 1.5")
    if args.static and min(args.atoms, args.fragments, args.peaks) <= 0:
        p.error("--static requires positive --atoms, --fragments, and --peaks")
    if not 1 <= args.min_epochs <= args.epochs or args.probe_owners < 0 or args.probe_patience < 1:
        p.error("invalid owner epoch or convergence probe budget")
    if not math.isfinite(args.probe_min_delta) or args.probe_min_delta < 0:
        p.error("--probe-min-delta must be finite and nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        p.error("--lr must be finite and positive")
    if args.resume:
        if args.profile or args.checkpoint or (args.out / "fit.json").exists() or not (args.out / "last.pt").is_file():
            p.error("--resume requires an unfinished fit with a durable last.pt in --out")
    elif args.out.exists():
        raise FileExistsError(args.out)
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("SpecWorld CUDA work requires mlq and gpuscope")
    use_expandable_segments()
    use_blocking_sync()
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("SpecWorld physics requires a native BF16 GPU")
    torch.manual_seed(2603)
    with usage.Scope() as scope:
        if args.checkpoint:
            evaluate(args, scope)
        else:
            train(args, scope)


if __name__ == "__main__":
    main()
