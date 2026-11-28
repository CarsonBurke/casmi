"""Fit the SpecWorld trunks and hybrid physics on the signed V4 corpus."""

from __future__ import annotations

import argparse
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
from casmi.specworld.trunk import MolTrunk, SpecAnalogTrunk
from casmi.training import EMA, lr_at
from scripts.forward_v3.report import within_query_spearman
from scripts.frag_physics.roster import Inputs
from scripts.iso_unified.evaluate import expected_rr, paired

FORMAT = "casmi-specworld-physics-v3"
ENCODERS = "shared-MolTrunk-and-SpecAnalogTrunk"
PANELS = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
FORWARD_COLUMN = "forward_v3_ll"
METRICS = ("l_gen", "l_contrast", "l_swap", "loss")
PROFILE_STEPS = 20
WARM_STEPS = 5


class PhysicsComponent(nn.Module):
    def __init__(self, cfg, width):
        super().__init__()
        self.mol_trunk = MolTrunk(cfg)
        self.spec_trunk = SpecAnalogTrunk(cfg)
        self.physics = HybridFragPhysics(cfg, width=width)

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


def swap_report(swaps, scores):
    names = ("np500-table", "np500-table_perm")
    guards = {}
    for arm in ("physics", "forward_v4", "exact_only"):
        right, wrong = (swaps[name].select("qid", "ik14", pl.col(arm).alias(FORWARD_COLUMN)) for name in names)
        stats = within_query_spearman(right, wrong)
        mrr = scores[names[1]]["all"]["mrr_at_25"][arm]
        rho = stats["median_rho"]
        rho_pass = rho is not None and rho <= .15
        guards[arm] = {"table_perm_mrr_at_25": mrr, **stats, "table_perm_pass": mrr <= .095,
                       "joint_system_rho_pass": rho_pass, "pass": mrr <= .095 and rho_pass}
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


def encoder_cost(batch, cfg):
    """Major train-step FLOPs for the shared attention blocks, including backward."""
    mol = batch.real.mol
    real, wrong = batch.real.spec, batch.wrong.spec
    d = cfg.d_model

    def cost(lengths, layers):
        return 3 * layers * (24 * d * d * lengths.sum() + 4 * d * np.square(lengths).sum())

    atom_lengths = mol.atom_mask.sum(-1).numpy()
    peak_lengths = np.r_[real.peak_valid.sum(-1).numpy(), wrong.peak_valid.sum(-1).numpy()]
    live = cost(atom_lengths, cfg.mol_layers) + cost(peak_lengths, cfg.spec_layers)
    atom_capacity = np.full(atom_lengths.size, mol.atom_mask.size(-1))
    peak_capacity = np.repeat(
        [real.peak_valid.size(-1), wrong.peak_valid.size(-1)],
        [real.peak_valid.size(0), wrong.peak_valid.size(0)],
    )
    padded = cost(atom_capacity, cfg.mol_layers) + cost(peak_capacity, cfg.spec_layers)
    pooling = 6 * d * mol.frag_mask.numel()
    return {"encoder_live_gflops": float(live) / 1e9, "encoder_padded_gflops": float(padded + pooling) / 1e9,
            "wrong_peaks": int(wrong.peak_valid.sum()), "wrong_active": int((batch.wrong_valid.sum(-1) >= 2).sum()),
            "wrong_shape": list(wrong.peak_valid.shape)}


def train(args, scope):
    from scripts.specworld.physics_data import FitData

    setup_start = time.perf_counter()
    data = FitData(max_cuts=args.max_cuts)
    cfg = SpecWorldConfig()
    model = PhysicsComponent(cfg, args.physics_width).cuda()
    objective = torch.compile(Objective(model, args.swap_weight), dynamic=not args.static, fullgraph=True)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.02, fused=True)
    ema = EMA(parameters, decay=.996)
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=.1)
    limits = caps_from(args)
    owner_visits = len(data.owners)
    epoch_steps = math.ceil(owner_visits / args.batch_size)
    steps = min(PROFILE_STEPS + WARM_STEPS, epoch_steps) if args.profile else epoch_steps
    warmup = max(1, round(.05 * epoch_steps))
    workers = max(1, min(3, compile_cache.grant() - 1))
    stream = data.batches(args.batch_size, args.candidates - 1, steps, caps=limits, workers=workers)
    print(json.dumps({"setup_s": time.perf_counter() - setup_start, "binding": data.binding,
                      "train_parameters": sum(x.numel() for x in parameters), "caps": asdict(limits),
                      "epoch_steps": epoch_steps, "epoch_owner_visits": owner_visits,
                      "loader_workers": workers}), flush=True)
    profile = []
    train_started = time.perf_counter()
    intervals = []
    consumed = 0
    for step in range(steps):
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
            group["lr"] = lr_at(step, epoch_steps, warmup, schedule)
        timed = args.profile and step >= WARM_STEPS
        if timed:
            graphs_before = compiled_graphs()
            start = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            start.record()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, values = objective(inputs)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(parameters, 5., foreach=True)
        optimizer.step()
        ema.update()
        if timed:
            finish.record()
            finish.synchronize()
            profile.append(report_sizes(batch.real) | encoder_cost(batch, cfg) | {
                "cuda_ms": start.elapsed_time(finish), "wall_ms": 1000 * (time.perf_counter() - begin),
                "loader_ms": wait_ms, "unique_compiled_graphs": compiled_graphs(),
                "compiled_during_step": compiled_graphs() != graphs_before,
            })
        if step == 0 or (step + 1) % (5 if args.profile else 100) == 0 or step + 1 == steps:
            losses = torch.cat((values, grad.detach().reshape(1))).tolist()
            if not all(math.isfinite(x) for x in losses):
                raise ValueError(f"nonfinite loss or gradient at update {step + 1}")
            interval = dict(zip((*METRICS, "grad"), losses, strict=True)) | {
                "step": step + 1, "wall_s": time.perf_counter() - train_started,
                "unique_compiled_graphs": compiled_graphs(), "shape": report_sizes(batch.real)["shape"],
            }
            intervals.append(interval)
            print(json.dumps(interval), flush=True)
    stream.close()
    if not args.profile and consumed != owner_visits:
        raise RuntimeError(f"fit consumed {consumed} primary acquisitions for {owner_visits} signed owners")
    end = time.perf_counter()
    info = {
        "format": FORMAT, "encoders": ENCODERS, "fit_binding": data.binding,
        "config": asdict(cfg), "physics_width": args.physics_width, "swap_weight": args.swap_weight,
        "max_cuts": args.max_cuts,
        "static_compile": args.static, "caps": asdict(limits), "steps": steps, "batch_size": args.batch_size,
        "candidates": args.candidates, "loader_workers": workers, "primary_acquisitions": consumed,
        "epoch_owner_visits": owner_visits,
        "wall_s": end - setup_start, "train_elapsed_s": end - train_started,
        "unique_compiled_graphs": compiled_graphs(), "intervals": intervals, "scope": scope.report(),
        "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "source": receipt.source_digests(),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    if args.profile:
        info["profile"] = profile
        stable = [row for row in profile if not row["compiled_during_step"]]
        if not stable:
            raise ValueError("no profile updates reused a compiled graph")
        info["median_stable_updates"] = len(stable)
        info["medians"] = {key: statistics.median(p[key] for p in stable)
                           for key in ("cuda_ms", "wall_ms", "loader_ms", "atoms", "fragments", "peaks",
                                       "wrong_peaks", "wrong_active", "encoder_live_gflops", "encoder_padded_gflops")}
        receipt.write(args.out / "profile.json", info)
        print(json.dumps(info["medians"]), flush=True)
    else:
        with ema.applied():
            save_atomic({"format": FORMAT, "model": to_cpu(model.state_dict()),
                         "config": asdict(cfg), "physics_width": args.physics_width, "fit_binding": data.binding,
                         "steps": steps, "primary_acquisitions": consumed, "max_cuts": args.max_cuts,
                         "encoders": ENCODERS}, args.out / "ema.pt")
        info["checkpoint"] = receipt.file_digest(args.out / "ema.pt")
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


def chemistry_gates(panels):
    gates = {}
    for panel, slice_name, target in (
        ("w1", "all", .310), ("np500-table", "all", .600), ("h1-k128", "all", .215),
    ):
        value = panels[panel][slice_name]["mrr_at_25"]["physics"]
        gates[panel] = {"slice": slice_name, "mrr_at_25": value, "threshold": target,
                        "pass": value is not None and value >= target}
    return gates


def evaluate(args, scope):
    from scripts.specworld.physics_data import AUDIT, open_panel

    checkpoint = receipt.file_digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fit_path = args.checkpoint.with_name("fit.json")
    fit = json.loads(fit_path.read_text())
    if (saved["format"] != FORMAT or saved["encoders"] != ENCODERS or fit["encoders"] != ENCODERS
            or fit["checkpoint"] != checkpoint or saved["fit_binding"] != fit["fit_binding"]
            or saved["steps"] != fit["steps"] or "profile" in fit or saved["max_cuts"] != fit["max_cuts"]
            or not saved["primary_acquisitions"] == fit["primary_acquisitions"] == fit["epoch_owner_visits"]):
        raise ValueError("evaluation requires the completed signed full-owner fit")
    max_cuts = saved["max_cuts"]
    model = PhysicsComponent(SpecWorldConfig(**saved["config"]), saved["physics_width"]).cuda().eval()
    model.load_state_dict(saved["model"], strict=True)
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
    swap = swap_report(slots, summaries)
    gates = chemistry_gates(summaries)
    report = {
        "format": FORMAT, "encoders": ENCODERS, "checkpoint": checkpoint, "panels": summaries, "swap_guard": swap,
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
    args = p.parse_args()
    if min(args.batch_size, args.candidates, args.physics_width) < 1:
        p.error("batch size, candidate count and latent widths must be positive")
    if not math.isfinite(args.swap_weight) or args.swap_weight < 1.5:
        p.error("--swap-weight must be finite and at least 1.5")
    if args.static and min(args.atoms, args.fragments, args.peaks) <= 0:
        p.error("--static requires positive --atoms, --fragments, and --peaks")
    if args.out.exists():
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
