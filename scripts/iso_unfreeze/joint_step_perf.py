"""Matched replay of signed Stage 2 and Stage 3 training updates."""

from __future__ import annotations

import argparse
import ast
import json
import statistics
import subprocess
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from casmi import receipt, usage
from casmi.batchbuf import views
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import use_expandable_segments
from casmi.device import require_fp32_matmul
from casmi.e2s.ktrain import CostTables
from casmi.forward import kinetics
from casmi.isoformer import intensity as iphys
from casmi.isoformer import model as imod
from casmi.isoformer.backbone import extract_backbone
from casmi.isoformer.data import (
    adduct_carrier_array,
    load_kmine2_splits,
    transfer_precomputed,
)
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.isoformer.library_data import LibrarySidecar
from casmi.isoformer.stage3_data import Stage3BagDataset, load_stage3_splits, transfer_s3_meta
from casmi.isoformer.train import UnitBatchDataset, _epoch_batch_order, _load_or_pack_plan, _update
from casmi.isoformer.train_s3 import (
    Stage3TrainConfig,
    _build_stage3_model,
    _compiled_stage2_objective,
    _joint_fit_parts,
    _make_s2_train_cfg,
    _s2_edge_limits,
    _slice_forward,
    _stage2_objective,
    _stage3_objective,
)
from casmi.kernels import kinetic_rows
from casmi.omni.contracts import OmniShape
from casmi.training import EMA, GraphedUpdate, ema_decay, lr_at

PACED_STEPS = 6
PATHS = ("backbone_ckpt", "groups", "lists_s2_path", "edges_s2_path", "plan_s2_cache", "donor_plan_receipt",
         "s3_dir", "fit_exclusions", "library_sidecar", "fp_sidecar", "init_qbag", "init_stage2")


def load_config(root, config):
    values = json.loads(config.read_text())["train"]
    for name in PATHS:
        if values.get(name):
            values[name] = str(root / values[name])
    values["sel"] = str(root / "data/e2s/ksel")
    return Stage3TrainConfig(**values)


def prepare(root, config, out, steps):
    """Use the v7 production collation; preserve candidate permutation and every acquisition."""
    if steps < PACED_STEPS:
        raise ValueError("the replay needs distinct step-0 and step-5 draws")
    cfg = load_config(root, config)
    with usage.Scope() as scope:
        model, mcfg, bb_path, backbone = _build_stage3_model(cfg, torch.device("cpu"))
        carrier = adduct_carrier_array(backbone)
        del model, backbone
        splits = load_kmine2_splits(
            Path(cfg.groups), Path(cfg.sel), n_val_groups=cfg.n_val_groups, seed=cfg.seed,
            lists_path=Path(cfg.lists_s2_path), edges_path=Path(cfg.edges_s2_path),
            raw_spectra_store=root / "data/corpus/spectra_store",
        )
        s2_cfg = _make_s2_train_cfg(cfg, mcfg, bb_path)
        (_, _, _), epochs = _load_or_pack_plan(splits, s2_cfg, require_cached=True)
        plan_path = Path(cfg.donor_plan_receipt).with_name("s3-plan.pt")
        expected = json.loads(Path(cfg.donor_plan_receipt).read_text())["inputs"]["s3_plan"]
        if receipt.file_digest(plan_path) != expected:
            raise ValueError("the replay requires the exact signed Stage 3 plan")
        bag_dir = Path(cfg.s3_dir)
        excluded = pl.read_parquet(cfg.fit_exclusions, columns=["bag_id"])["bag_id"]
        s3, _, store, spectra, raw = load_stage3_splits(
            bag_dir, splits.val_groups, cands=64, max_units=cfg.s3_max_units, n_ev_channels=cfg.n_ev_channels,
            seed=cfg.seed, require_sealed_edges=True, require_inherited_val=True, blocked_bags=excluded, plan=plan_path, raw_spectra_store=root / "data/corpus/spectra_store",
        )
        origins = json.loads((bag_dir / "manifest.json").read_text())["stores"]
        library = LibrarySidecar.open(
            Path(cfg.library_sidecar), bag_dir, Path(origins["spectra"]), Path(origins["packed"]),
            donor_readout=mcfg.library_donor_readout, flash_analog=mcfg.library_flash_analog,
            topology=mcfg.library_topology, topology_fit=True,
        )
        costs = CostTables(store, spectra, bag_dir / "edges.npz")
        counted = costs.instance_edges(s3.rs.i_mol, s3.rs.i_spec)
        del costs
        us, s2_shapes, buckets = epochs[0]
        s2_order = _epoch_batch_order(splits.g_train, splits.ct, us, rebalance=cfg.rebalance_s2, seed=cfg.seed)
        s3_order = np.random.default_rng(cfg.seed + 13).permutation(len(s3.rs.ends))
        fp = FpSidecar(Path(cfg.fp_sidecar))
        fields = dict(
            p_max=cfg.p_max, s_max=cfg.s_max, peak_dropout=cfg.peak_dropout, compute_ann=mcfg.use_subformula_ann,
            adduct_carrier=carrier, fp_sidecar=fp, precompute_cell_slots=True,
        )
        s2_ds = UnitBatchDataset(
            splits.store, splits.spectra, s2_shapes, buckets, splits.g_train, splits.lists_train, us, splits.raw_peaks,
            cfg.seed, batch_order=s2_order, edge_limits=_s2_edge_limits(splits, us), **fields,
        )
        s3_ds = Stage3BagDataset(
            store, spectra, s3, raw, batch_order=s3_order, library_sidecar=library, seed=cfg.seed,
            native_library_routes=mcfg.library_route_events != "none", instance_edges=counted, **fields,
        )
        # Keep the signed progression. Append one first-epoch update with signed route activity
        # if the initial timing cohort does not already include it.
        batches = [(s2_ds[i], s3_ds[i]) for i in range(steps)]
        if not any(s3[2].route_plan.active_count for _, s3 in batches):
            for i in range(steps, min(len(s3_ds), 80)):
                layout = s3_ds[i]
                if layout[2].route_plan.active_count:
                    batches.append((s2_ds[i], layout))
                    break
        save_atomic(dict(batches=batches, shapes=(s2_shapes, s3.shapes), config=cfg, epoch_steps=len(s3.rs.ends)), out)
        result = {
            "artifact": receipt.file_digest(out), "config": receipt.file_digest(config),
            "sidecar": receipt.file_digest(Path(cfg.library_sidecar) / "manifest.json"),
            "signed_steps": steps, "ordered_s2": s2_order[:steps].tolist(), "ordered_s3": s3_order[:steps].tolist(),
            "route_bearing_batches": sum(bool(s3[2].route_plan.active_count) for _, s3 in batches),
            "usage": scope.report(),
        }
        receipt.write(out.with_suffix(".json"), result)
        print(json.dumps(result), flush=True)


class NativeStructureCounts(NamedTuple):
    rows: int
    chunks: int
    atoms: int
    bonds: int
    formulas: int
    frags: int
    codes: int


def native_structure_counts(v: dict[str, torch.Tensor], shape: OmniShape) -> NativeStructureCounts:
    """Physical prefix lengths inside the packed CPU drawing buffer."""
    n_mols = int(v["n"][0])
    atoms = v["m_atoms"][:n_mols].numpy().astype(np.int64)
    frags = v["m_frags"][:n_mols].numpy()
    return NativeStructureCounts(
        rows=int(v["m_tok0"][:n_mols].numpy().max(initial=0)) // shape.row_len + 1,
        chunks=max(1, -(-int((v["m_slot0"][:n_mols].numpy() + frags).max(initial=0)) // shape.chunk_len)),
        atoms=int(atoms.sum()),
        bonds=int(v["m_bonds"][:n_mols].numpy().sum(dtype=np.int64)),
        formulas=int(v["m_formulas"][:n_mols].numpy().sum(dtype=np.int64)),
        frags=int(frags.sum(dtype=np.int64)),
        codes=int(atoms @ atoms),
    )


def _tight_structure(v, shape, counts, axes=NativeStructureCounts._fields):
    """Trim only complete trailing padding in the packed native drawing axes."""
    if counts is None or shape.lattice or shape.edits:
        return v, shape
    limits = {}
    for name in axes:
        live = getattr(counts, name)
        cap = getattr(shape, name)
        if live > cap:
            raise ValueError(f"live {name} count exceeds its signed capacity")
        floor = {"rows": 4, "chunks": 32}.get(name, 64)
        quantum = max(floor, 1 << max(0, live.bit_length() - 4))
        limits[name] = min(cap, max(1, -(-live // quantum)) * quantum)
    tight = replace(shape, **limits)
    # Shape changes affect graph-side packed fields only. Physical live
    # indices into these buffers and all acquisition and cell fields stay put.
    cut = {name: t[:dims[0]] for name, (_, dims) in tight.fields().items()
           if (t := v[name]).shape[0] != dims[0]}
    return v | cut, tight


class Replay:
    def __init__(self, cfg, device, epoch_steps, *, compact_cell=False, tight_expansion=False,
                 schedule_only=False, compile_loss=False, tight_structure=False,
                 structure_axes=NativeStructureCounts._fields):
        self.cfg, self.device = cfg, device
        self.compact_cell = compact_cell
        self.tight_expansion = tight_expansion
        self.tight_structure = tight_structure
        self.structure_axes = structure_axes
        self.schedule_only = schedule_only
        self.s2_objective = _compiled_stage2_objective() if compile_loss else _stage2_objective
        torch.manual_seed(cfg.seed)
        self.model, self.mcfg, _, self.backbone = _build_stage3_model(cfg, device)
        self.model.compile_hot_blocks()
        self.parts = _joint_fit_parts(cfg, self.model, self.backbone, cfg.backbone_sha256)
        total = cfg.fixed_steps
        self.ema = EMA(self.parts.params, decay=ema_decay(cfg, epoch_steps))
        self.graphed = GraphedUpdate(self.parts.params, self.parts.opts, self.ema, cfg.max_grad_norm)
        self.rng = torch.cuda.get_rng_state(device)
        self.warmup = max(10, int(total * cfg.warmup_frac))

    @torch.no_grad()
    def copy_trajectory(self, source):
        """Copy identical state into the same buffers the optimizer graph captured."""
        self.model.load_state_dict(source.model.state_dict())
        self.backbone.load_state_dict(source.backbone.state_dict())
        for opt, ref in zip(self.parts.opts, source.parts.opts, strict=True):
            dst_state, src_state = opt.state_dict()["state"], ref.state_dict()["state"]
            if dst_state.keys() != src_state.keys():
                raise ValueError("step-5 optimizer states cover different parameter groups")
            for i, tensors in dst_state.items():
                origin = src_state[i]
                if tensors.keys() != origin.keys():
                    raise ValueError("step-5 optimizer states have different buffers")
                for name, tensor in tensors.items():
                    if isinstance(tensor, torch.Tensor):
                        tensor.copy_(origin[name])
                    elif tensor != origin[name]:
                        raise ValueError("step-5 optimizer counters differ")
        torch._foreach_copy_(self.ema.avg, source.ema.avg)
        self.ema.n.copy_(source.ema.n)
        self.rng = source.rng.clone()

    def step(self, i, batch, *, baseline=False, observe=False):
        torch.cuda.set_rng_state(self.rng, self.device)
        cfg = self.cfg
        raw_2, raw_3 = batch
        if baseline:
            raw_2 = (raw_2[0], raw_2[1]._replace(active_rows=None, cell_slot_inst=None, edge_limit=None))
            raw_3 = (raw_3[0], raw_3[1]._replace(active_rows=None, cell_slot_inst=None, edge_limit=None), raw_3[2])
        v2, pre2 = raw_2
        v3, pre3, meta3 = raw_3
        m = self.model
        v2, sh2, counts2 = v2
        v3, sh3, counts3 = v3
        if self.tight_structure and not baseline:
            v2, sh2 = _tight_structure(v2, sh2, counts2, self.structure_axes)
            v3, sh3 = _tight_structure(v3, sh3, counts3, self.structure_axes)
        with record_function("replay/s2"):
            out2, bag2, units = _slice_forward(
                m, self.backbone, v2, sh2, pre2, cfg, self.mcfg, self.device, require_edges=True,
                compact_cell=self.compact_cell and not baseline, tight_expansion=self.tight_expansion and not baseline,
            )
            _, loss2 = self.s2_objective(m, out2, bag2, units, sh2, cfg)
            (0.5 * cfg.s2_loss_weight * loss2).backward()
            if observe:
                score2 = out2.score.detach()
                channels2 = {name: getattr(out2, name).detach() for name in ("ll_weighted", "r_iso")}
            del out2, bag2, units
        with record_function("replay/s3"):
            out3, bag3, _ = _slice_forward(
                m, self.backbone, v3, sh3, pre3, cfg, self.mcfg, self.device, meta=meta3, require_edges=True,
                compact_cell=self.compact_cell and not baseline, tight_expansion=self.tight_expansion and not baseline,
            )
            _, loss3 = _stage3_objective(m, out3, bag3, meta3, self.parts, cfg, self.mcfg, fast_anchor=not baseline and not self.schedule_only)
            loss3.backward()
            if observe:
                score3 = out3.score.detach()
                channels3 = {name: getattr(out3, name).detach() for name in ("ll_weighted", "r_iso", "z_absent")}
            del out3, bag3
        captured = None
        if observe:
            named = {**{f"iso/{n}": p for n, p in m.named_parameters()},
                     **{f"omni/{n}": p for n, p in self.parts.selected.items()}}
            captured = {"loss": torch.stack((loss2.detach(), loss3.detach())).cpu(),
                        "scores": (score2.cpu(), score3.cpu()),
                        "channels": {f"s{stage}/{name}": value.cpu()
                                     for stage, channels in ((2, channels2), (3, channels3))
                                     for name, value in channels.items()},
                        "grads": {n: p.grad.detach().cpu() for n, p in named.items() if p.grad is not None}}
        scale = lr_at(i, cfg.fixed_steps, self.warmup, cfg) / cfg.lr
        with record_function("replay/update"):
            _update(self.parts, self.ema, cfg, scale, diagnostics=False, graphed=None if baseline else self.graphed)
        if observe:
            captured["weights"] = {n: named[n].detach().cpu() for n in captured["grads"]}
        self.rng = torch.cuda.get_rng_state(self.device)
        return captured


    @torch.no_grad()
    def eval_channels(self, batch):
        """Read fixed-weight eval channels on the same counted physical inputs."""
        self.model.eval()
        try:
            result = {}
            for i, ((v, shape, _), pre, *meta) in enumerate(batch, start=2):
                out, _, _ = _slice_forward(
                    self.model, self.backbone, v, shape, pre, self.cfg, self.mcfg, self.device,
                    meta=meta[0] if meta else None, require_edges=True,
                )
                for name in ("score", "ll_weighted", "r_iso", "z_absent"):
                    if (channel := getattr(out, name)) is not None:
                        result[f"s{i}/{name}"] = channel.cpu()
            return result
        finally:
            self.model.train()


def on_device(batches, shapes, device):
    def move(sample, axis):
        bucket, buf, pre, *rest = sample
        shape = shapes[axis][bucket]
        layout = shape.layout()[0]
        host = views(buf, layout)
        structure = native_structure_counts(host, shape)
        if pre.native_peak_count is None:
            counts = host["s_peaks"].numpy()
            slots = host["i_spec"][:pre.n_inst].numpy()
            mol = host["i_mol"][:pre.n_inst].numpy()
            pre = pre._replace(
                native_peak_count=int(counts[slots].sum(dtype=np.int64)),
                native_row_count=int(host["m_formulas"].numpy()[mol].sum(dtype=np.int64)),
                native_pair_count=int(host["m_frags"].numpy()[mol].sum(dtype=np.int64)),
            )
        v = views(buf.to(device, non_blocking=True), layout)
        out = ((v, shape, structure), transfer_precomputed(pre, device))
        return (*out, transfer_s3_meta(rest[0], device)) if rest else out
    return [(move(a, 0), move(b, 1)) for a, b in batches]


def compare(a, b):
    def stats(x, y):
        if x.shape != y.shape or not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("parity requires aligned finite values")
        if torch.equal(x, y):
            return 0.0, 0.0
        lhs, rhs = x.float(), y.float()
        residual = lhs - rhs
        return float(residual.abs().max()), float(residual.norm() / lhs.norm().clamp_min(1e-12))

    score_pairs = tuple(zip(a["scores"], b["scores"], strict=True))
    results = {
        "loss": stats(a["loss"], b["loss"]),
        "scores": [stats(x, y) for x, y in score_pairs],
        "channels": {name: stats(x, b["channels"][name]) for name, x in a["channels"].items()},
        "top1_changes": [int((x.argmax(-1) != y.argmax(-1)).sum()) for x, y in score_pairs],
        "order_changes": [int((x.argsort(stable=True) != y.argsort(stable=True)).any(-1).sum()) for x, y in score_pairs],
    }
    for name in ("grads", "weights"):
        left, right = a[name], b[name]
        if left.keys() != right.keys():
            raise ValueError(f"active {name} differ: {left.keys() ^ right.keys()}")
        rows = [(n, *stats(left[n], right[n])) for n in left]
        squared_err = sum(float((left[n].float() - right[n].float()).square().sum()) for n, _, _ in rows)
        squared_ref = sum(float(left[n].float().square().sum()) for n, _, _ in rows)
        results[name] = {"tensors": len(rows), "changed": sum(r[1] != 0 for r in rows),
                         "worst_abs": max(rows, key=lambda r: r[1]),
                         "worst_rel": max(rows, key=lambda r: r[2]),
                         "relative_l2": (squared_err / max(squared_ref, 1e-24)) ** 0.5}
    return results


def power_samples(out):
    """Collect whole-device power while the warm replay windows run."""
    with out.open("w") as f:
        return subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,power.draw", "--format=csv,noheader,nounits", "-lms", "125"],
            stdout=f, stderr=subprocess.DEVNULL,
        )


def baseline_functions(module, path, names, owner=None, revision="949651c9"):
    source = subprocess.check_output(["git", "show", f"{revision}:{path}"], text=True)
    parsed = ast.parse(source)
    scope = parsed if owner is None else next(
        node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == owner
    )
    body = [node for node in scope.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = vars(module).copy()
    exec(compile(ast.Module(body=body, type_ignores=[]), "<baseline " + path + ">", "exec"), namespace)
    return {name: namespace[name] for name in names}


def baseline_patches():
    iso_model = baseline_functions(imod, "src/casmi/isoformer/model.py", ("_compiled_flex_atom_masked",))
    physics = baseline_functions(iphys, "src/casmi/isoformer/intensity.py",
                                 ("compute_inst_peak_arrays", "compute_scan_distribution_stats",
                                  "compute_peak_physics_features"))
    iso_model["compute_inst_peak_arrays"] = physics["compute_inst_peak_arrays"]
    stream_a = baseline_functions(imod, "src/casmi/isoformer/model.py", ("_stream_a_edges",), owner="IsoFormer")
    return {imod: iso_model, iphys: physics, imod.IsoFormer: stream_a}


def round1_patches():
    model = "src/casmi/isoformer/model.py"
    intensity = "src/casmi/isoformer/intensity.py"

    def load(module, path, method, owner=None):
        return baseline_functions(module, path, (method,), owner=owner, revision="6a4a9150")

    return {
        imod.AxialLayer: load(imod, model, "forward", "AxialLayer"),
        imod.IsoFormer: load(imod, model, "_forward_active", "IsoFormer"),
        iphys: load(iphys, intensity, "compute_scan_distribution_stats"),
        iphys.IntensityPhysics: load(iphys, intensity, "absent_delta", "IntensityPhysics"),
        kinetics.Emission: load(kinetics, "src/casmi/forward/kinetics.py", "_fused_row_logits", "Emission"),
        kinetic_rows._KineticRows: load(kinetic_rows, "src/casmi/kernels/kinetic_rows.py", "forward", "_KineticRows"),
    }


@contextmanager
def use_patches(overrides):
    with ExitStack() as stack:
        for module, options in overrides.items():
            stack.enter_context(patch.multiple(module, **options))
        yield


def profile_counts(replay, batch, baseline, overrides, out):
    with use_patches(overrides):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            replay.step(8, batch, baseline=baseline)
        top = {}
        for e in p.key_averages():
            if any(s in e.key for s in ("LaunchKernel", "cudaGraphLaunch", "Synchronize", "Command Buffer", "_index_put", "Muon",
                                        "aten::_to_copy", "aten::copy_", "aten::fill_", "flex_attention_backward")):
                top[e.key] = {"calls": e.count, "cpu_us": e.self_cpu_time_total, "device_us": e.self_device_time_total}
        receipt.write(out, top)
        return top


def run(artifact, expected, out, windows, compact_cell=False, tight_expansion=False, schedule_only=False,
        common_state=False, round2=False, compile_loss=False, tight_structure=False, cumulative=False,
        structure_axes=NativeStructureCounts._fields):
    import gc

    if receipt.file_digest(artifact)["sha256"] != expected:
        raise ValueError("the CPU geometry artifact differs from its signed digest")
    cfg_dir = out.parent
    config = torch.load(artifact, map_location="cpu", weights_only=False, mmap=True)
    cfg = config["config"]
    use_expandable_segments()
    dev = torch.device("cuda")
    require_fp32_matmul(dev)
    torch._dynamo.config.recompile_limit = 32
    if compile_loss and not round2:
        raise ValueError("loss compilation needs the Round 2 arithmetic in both arms")
    isolate_loss = compile_loss and not (tight_structure or cumulative)
    baseline = {} if isolate_loss else (round1_patches() if round2 else baseline_patches())
    optimized = baseline if schedule_only else {}
    base_legacy = not round2

    def staged(index):
        return on_device(config["batches"][index:index + 1], config["shapes"], dev)[0]

    with usage.Scope() as scope:
        n_batches = len(config["batches"])
        for name, is_base, flex in (("baseline", base_legacy, baseline), ("optimized", False, optimized)):
            warm = Replay(cfg, dev, config["epoch_steps"], compact_cell=compact_cell and not is_base,
                          tight_expansion=tight_expansion and (isolate_loss or name == "optimized"),
                          schedule_only=schedule_only, compile_loss=compile_loss and name == "optimized",
                          tight_structure=tight_structure and name == "optimized", structure_axes=structure_axes)
            with use_patches(flex):
                for i in range(n_batches):
                    warm.step(i, staged(i), baseline=is_base)
            torch.cuda.synchronize()
            print(f"warmed {name} on {n_batches} fixed physical batches", flush=True)
            del warm
            gc.collect()
        torch.cuda.reset_peak_memory_stats()
        a = Replay(cfg, dev, config["epoch_steps"], compact_cell=round2 and compact_cell,
                   tight_expansion=isolate_loss and tight_expansion)
        b = Replay(cfg, dev, config["epoch_steps"], compact_cell=compact_cell, tight_expansion=tight_expansion,
                   schedule_only=schedule_only, compile_loss=compile_loss, tight_structure=tight_structure,
                   structure_axes=structure_axes)
        control = Replay(cfg, dev, config["epoch_steps"]) if schedule_only else None
        parity, reference_repeat, fixed_weight_eval = {}, {}, {}
        for i in range(PACED_STEPS):
            if i == 5 and common_state:
                b.copy_trajectory(a)
            resident = staged(i)
            if cumulative and i in (0, 5):
                with use_patches(baseline):
                    eval_a = a.eval_channels(resident)
                eval_b = b.eval_channels(resident)
                fixed_weight_eval[i] = {key: float((value - eval_b[key]).abs().max()) for key, value in eval_a.items()}
            readings = []
            for arm, is_base, flex in ((a, base_legacy, baseline), (b, False, optimized)):
                with use_patches(flex):
                    readings.append(arm.step(i, resident, baseline=is_base, observe=i in (0, 5)))
            if control is not None:
                with use_patches(baseline):
                    replicate = control.step(i, resident, baseline=True, observe=i in (0, 5))
                if replicate is not None:
                    reference_repeat[i] = compare(readings[0], replicate)
            if i in (0, 5):
                parity[i] = compare(*readings)
                print(f"parity step {i}: {json.dumps(parity[i])}", flush=True)

        del control
        windows_ms = []
        power_windows = {"baseline": [], "optimized": []}
        watts_path = cfg_dir / f"{out.stem}-watts.csv"
        watts = power_samples(watts_path)
        try:
            for j in range(windows):
                for i in range(n_batches):
                    i_step = PACED_STEPS + j * n_batches + i
                    resident = staged(i)
                    order = ((a, base_legacy, baseline), (b, False, optimized))
                    if (j * n_batches + i) % 2:
                        order = order[::-1]
                    row = {}
                    for arm, is_base, flex in order:
                        with use_patches(flex):
                            torch.cuda.synchronize()
                            begin_epoch = time.time()
                            begin = time.perf_counter()
                            arm.step(i_step, resident, baseline=is_base)
                            torch.cuda.synchronize()
                            name = "baseline" if arm is a else "optimized"
                            row[name] = (time.perf_counter() - begin) * 1000
                            power_windows[name].append((begin_epoch, time.time()))
                    windows_ms.append(row)
        finally:
            watts.terminate()
            watts.wait()
        samples = {"baseline": [], "optimized": []}
        for line in watts_path.read_text().splitlines():
            try:
                stamp, watts = line.rsplit(",", 1)
                now = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            for arm, intervals in power_windows.items():
                if any(start <= now <= end for start, end in intervals):
                    samples[arm].append(float(watts))
        counted = {}
        for name, arm, is_base, flex in (("baseline", a, base_legacy, baseline), ("optimized", b, False, optimized)):
            counted[name] = profile_counts(arm, staged(5), is_base, flex, cfg_dir / f"{out.stem}-{name}-ops.json")
        result = {
            "artifact": receipt.file_digest(artifact), "model_sources": receipt.source_digests(),
            "compact_cell": compact_cell,
            "tight_expansion": tight_expansion,
            "schedule_only": schedule_only,
            "common_state": common_state,
            "round2": round2,
            "compile_loss": compile_loss,
            "fixed_weight_eval_max_abs": fixed_weight_eval,
            "tight_structure": tight_structure,
            "structure_axes": structure_axes if tight_structure else (),
            "reference_repeat": reference_repeat,
            "windows_ms": windows_ms, "median_ms": {k: statistics.median(x[k] for x in windows_ms)
                                                   for k in ("baseline", "optimized")},
            "step_parity": parity,
            "near_exact_gate": all(
                row["loss"][0] <= 1e-4 and row["grads"]["relative_l2"] <= 1e-3
                and row["weights"]["relative_l2"] <= 1e-5 and all(score[0] <= 5e-4 for score in row["scores"])
                and not any(row["order_changes"] if round2 else row["top1_changes"])
                and (not round2 or all(err[0] <= 5e-4 for err in row["channels"].values()))
                for row in parity.values()
            ),
            "ops": counted, "power_samples": {k: len(v) for k, v in samples.items()},
            "whole_gpu_watts": {k: statistics.mean(v) if v else None for k, v in samples.items()},
            "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "usage": scope.report(),
        }
        receipt.write(out, result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("ops", "model_sources", "windows_ms")}), flush=True)


def trace(artifact, expected, out):
    if receipt.file_digest(artifact)["sha256"] != expected:
        raise ValueError("the CPU geometry artifact differs from its signed digest")
    config = torch.load(artifact, map_location="cpu", weights_only=False, mmap=True)
    use_expandable_segments()
    dev = torch.device("cuda")
    require_fp32_matmul(dev)
    torch._dynamo.config.recompile_limit = 32
    arm = Replay(config["config"], dev, config["epoch_steps"], compact_cell=True)
    for i, pair in enumerate(config["batches"][:6]):
        batch = on_device([pair], config["shapes"], dev)[0]
        arm.step(i, batch)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True, with_stack=True) as profiler:
        arm.step(8, batch)
    profiler.export_chrome_trace(str(out))


def structure_diagnosis(artifact, expected, out):
    if receipt.file_digest(artifact)["sha256"] != expected:
        raise ValueError("the CPU geometry artifact differs from its signed digest")
    config = torch.load(artifact, map_location="cpu", weights_only=False, mmap=True)
    use_expandable_segments()
    dev = torch.device("cuda")
    require_fp32_matmul(dev)
    # One native forward is resident. Reserve allocator headroom for CUDA
    # libraries and the context before admitting beside another trainer.
    cap = 3.8 * (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / torch.cuda.get_device_properties(dev).total_memory))
    cfg = config["config"]
    _, _, _, backbone = _build_stage3_model(cfg, dev)
    arms = {
        "token_rows": {"rows"},
        "fragment_chunks": {"chunks"},
        "formula_rows": {"formulas"},
        "compact_input_tapes": {"atoms", "bonds", "frags", "codes"},
    }

    def refuse_backward(_):
        raise RuntimeError("the forward diagnosis does not retain backward activations")

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def observe(v, sh, pre):
        # Keep training's grad-mode dispatch while releasing activations that
        # would only survive for a backward pass we never run in this assay.
        with torch.autograd.graph.saved_tensors_hooks(lambda _: None, refuse_backward):
            bb = extract_backbone(backbone, v, sh, cfg.hits, intensity_physics=True)
        index = bb.tok_kind > 0
        return {
            "atom": bb.tok_h.detach()[index],
            "row": bb.row_state.detach()[bb.formula_valid],
            "ll": bb.spec_ll.detach()[:pre.n_inst],
            "log_share": bb.table.log_share.detach()[:pre.edge_limit],
        }, bb.table.n.item()

    rows = []
    for draw in (0, 5):
        pair = on_device([config["batches"][draw]], config["shapes"], dev)[0]
        for axis, ((v, sh, structure), pre, *_meta) in enumerate(pair, start=2):
            ref, n = observe(v, sh, pre)
            if n != pre.edge_limit:
                raise ValueError("reference edge count differs from the signed draw")
            result = {"draw": draw, "s": axis, "errors": {}}
            for arm, fields in arms.items():
                v_live, live = _tight_structure(v, sh, structure, fields)
                pred, n_new = observe(v_live, live, pre)
                if n_new != n:
                    raise ValueError(f"{arm} changed the signed edge count")
                result["errors"][arm] = {
                    k: float((a.float() - pred[k].float()).abs().max()) for k, a in ref.items()
                }
            rows.append(result)
            print(json.dumps(result), flush=True)
    receipt.write(out, rows)


def fixed_eval_repeat(artifact, expected, out):
    if receipt.file_digest(artifact)["sha256"] != expected:
        raise ValueError("the CPU geometry artifact differs from its signed digest")
    config = torch.load(artifact, map_location="cpu", weights_only=False, mmap=True)
    use_expandable_segments()
    dev = torch.device("cuda")
    require_fp32_matmul(dev)
    cap = 4.0 * (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / torch.cuda.get_device_properties(dev).total_memory))
    arm = Replay(config["config"], dev, config["epoch_steps"], compact_cell=True)
    old = round1_patches()
    batch = on_device(config["batches"][:1], config["shapes"], dev)[0]

    def read(patches):
        with use_patches(patches):
            return arm.eval_channels(batch)

    ref = read(old)
    rows = []
    for _ in range(3):
        for label, patch_set in (("A/A", old), ("A/B", {})):
            pred = read(patch_set)
            rows.append({
                "arm": label,
                "max_abs": {key: float((value - pred[key]).abs().max()) for key, value in ref.items()},
                "rank_changes": {
                    key: int((value.argsort(stable=True) != pred[key].argsort(stable=True)).any(-1).sum())
                    for key, value in ref.items() if key.endswith("/score")
                },
            })
    receipt.write(out, rows)
    print(json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=8)
    p = sub.add_parser("run")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--compact-cell", action="store_true")
    p.add_argument("--tight-expansion", action="store_true")
    p.add_argument("--schedule-only", action="store_true")
    p.add_argument("--common-state", action="store_true")
    p.add_argument("--round2", action="store_true")
    p.add_argument("--compile-loss", action="store_true")
    p.add_argument("--tight-structure", action="store_true")
    p.add_argument("--cumulative", action="store_true")
    p.add_argument("--structure-axes", nargs="+", choices=NativeStructureCounts._fields,
                   default=NativeStructureCounts._fields)
    for name in ("trace", "structure-diagnosis", "fixed-eval-repeat"):
        p = sub.add_parser(name)
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--sha256", required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args.repo, args.config, args.out, args.steps)
    elif args.cmd == "trace":
        trace(args.input, args.sha256, args.out)
    elif args.cmd == "structure-diagnosis":
        structure_diagnosis(args.input, args.sha256, args.out)
    elif args.cmd == "fixed-eval-repeat":
        fixed_eval_repeat(args.input, args.sha256, args.out)
    else:
        run(args.input, args.sha256, args.out, args.windows, compact_cell=args.compact_cell,
            tight_expansion=args.tight_expansion, schedule_only=args.schedule_only, common_state=args.common_state,
            round2=args.round2, compile_loss=args.compile_loss, tight_structure=args.tight_structure,
            cumulative=args.cumulative, structure_axes=args.structure_axes)


if __name__ == "__main__":
    main()
