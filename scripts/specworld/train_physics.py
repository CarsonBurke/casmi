"""Profile and fit the isolated SpecWorld physics component on the signed V4 corpus."""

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

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.chem import ELEMENTS
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.forward.data import N_BOND_CODES
from casmi.specworld.contracts import MolState, SpecAnalogState, SpecWorldConfig
from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry, physics_loss
from casmi.training import EMA, lr_at
from scripts.forward_v3.report import within_query_spearman
from scripts.frag_physics.roster import Inputs
from scripts.iso_unified.evaluate import expected_rr, paired

FORMAT = "casmi-specworld-physics-component-v1"
ADAPTER = "isolated-bond-message-and-peak-token-adapter"
PANELS = ("w1", "np500-table", "np500-table_perm", "np500-k128", "h1-k128")
FORWARD_COLUMN = "forward_v3_ll"
METRICS = ("l_gen", "l_contrast", "l_swap", "loss")
PROFILE_STEPS = 20
WARM_STEPS = 5
ATOM_VOCAB = (len(ELEMENTS), 7, 5, 5, 2, 4, 10, 5, 7)


def mean_valid(values, valid, dim):
    return (values * valid.unsqueeze(-1)).sum(dim) / valid.sum(dim).clamp_min(1).unsqueeze(-1)


class BondLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.message = nn.Linear(dim, dim, bias=False)
        self.update = nn.Sequential(nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.bond = nn.Embedding(N_BOND_CODES, 1)
        nn.init.zeros_(self.bond.weight)

    def forward(self, state, bond, atom_mask):
        norm = self.norm(state)
        usable = (bond > 0) & (bond < N_BOND_CODES - 1) & atom_mask[..., None, :]
        w = self.bond(bond).squeeze(-1).float().exp().masked_fill(~usable, 0.)
        w = w / w.sum(-1, keepdim=True).clamp_min(1.)
        message = w.to(norm.dtype) @ self.message(norm)
        return state + self.update(torch.cat((norm, message), -1))


class ComponentInputs(nn.Module):
    """Small randomly initialized encoders for a standalone Module 2 read."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.atom = nn.ModuleList(nn.Embedding(v, d) for v in ATOM_VOCAB)
        self.bonds = nn.ModuleList(BondLayer(d) for _ in range(2))
        self.atom_norm = nn.LayerNorm(d)
        self.peak = nn.Sequential(nn.Linear(25 + len(ELEMENTS), d), nn.SiLU(),
                                  nn.Linear(d, d), nn.LayerNorm(d))
        self.register_buffer("frequency", 2. ** torch.arange(4), persistent=False)

    def molecules(self, batch):
        x = sum(emb(batch.atom_feat[..., i].long()) for i, emb in enumerate(self.atom))
        x = x / math.sqrt(len(self.atom))
        bond = batch.bond_type.long() % N_BOND_CODES
        for layer in self.bonds:
            x = layer(x, bond, batch.atom_mask)
        atoms = self.atom_norm(x) * batch.atom_mask[..., None]
        pooling = mean_valid(atoms, batch.atom_mask, 2)
        slots = pooling.new_zeros((*pooling.shape[:2], self.cfg.k_slots, self.cfg.d_slot))
        return MolState(atoms, pooling, slots, batch.atom_mask, batch.cand_valid,
                        batch.formula_id, batch.wl_hash)

    def spectra(self, batch, charge, delta, native_ce):
        index = batch.peak_scan_id.long()
        primary = batch.scan_pmz.gather(1, index).float()
        mz = batch.peak_mz.float().masked_fill(~batch.peak_valid, 0.)
        nl = (primary - mz).clamp_min(0.)
        finite = native_ce.isfinite()
        values = native_ce.masked_fill(~finite, 0.)
        n = finite.sum(-1)
        ce = (values.sum(-1) / n.clamp_min(1)).gather(1, index) * .01
        nce = n.gather(1, index).float()
        z = charge.gather(1, index).float()
        carrier = delta.gather(1, index[..., None].expand(-1, -1, len(ELEMENTS))).float()
        angles = torch.stack((mz, nl), -1)[..., None] * self.frequency * .01
        auxiliary = torch.stack((mz * .002, nl * .002, primary * .002, mz / primary.clamp_min(1.),
                                 batch.peak_intensity.float(), ce, (nce == 0).float(), nce * .25, z), -1)
        peak = self.peak(torch.cat((auxiliary, angles.sin().flatten(-2), angles.cos().flatten(-2), carrier), -1))
        peak = peak * batch.peak_valid[..., None]
        pooled = mean_valid(peak, batch.peak_valid, 1)
        return SpecAnalogState(peak, pooled, peak.new_zeros((*peak.shape[:2], self.cfg.d_slot)),
                               peak.new_zeros((*peak.shape[:2], 4)), batch.peak_valid,
                               batch.peak_mz, batch.peak_intensity, batch.scan_pmz[:, 0])


class PhysicsComponent(nn.Module):
    def __init__(self, cfg, width):
        super().__init__()
        self.adapter = ComponentInputs(cfg)
        self.physics = HybridFragPhysics(cfg, width=width)

    def emit(self, state, batch):
        mol, spec = batch.mol, batch.spec
        query = self.adapter.spectra(spec, batch.scan_charge, batch.scan_delta, batch.native_ce)
        chemistry = PhysicsChemistry(
            frag_counts=batch.frag_counts,
            peak_scan_id=spec.peak_scan_id,
            scan_charge=batch.scan_charge,
            scan_pmz=spec.scan_pmz,
            scan_delta=batch.scan_delta,
        )
        return self.physics(state, query, mol.frag_mass, mol.frag_mask, mol.frag_valid, chemistry=chemistry)

    def forward(self, batch):
        return self.emit(self.adapter.molecules(batch.mol), batch)


class Objective(nn.Module):
    def __init__(self, model, swap_weight):
        super().__init__()
        self.model = model
        self.swap_weight = swap_weight

    def forward(self, batch):
        mol = replace(batch.real.mol, cand_valid=batch.rank_valid)
        state = self.model.adapter.molecules(mol)
        real = self.model.emit(state, batch.real)
        wrong = self.model.emit(state, batch.wrong)
        target = torch.zeros_like(batch.rank_valid[:, 0], dtype=torch.long)
        values = physics_loss(real, wrong, batch.rank_valid, target,
                              wrong_valid=batch.wrong_valid, swap_weight=self.swap_weight)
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
        guards[arm] = {"table_perm_mrr_at_25": mrr, **stats, "pass": mrr <= .095,
                       "joint_system_rho_pass": rho is not None and rho <= .15}
    return guards


def caps_from(args):
    from scripts.specworld.physics_data import Caps

    return Caps(atoms=args.atoms, fragments=args.fragments, peaks=args.peaks)


def compiled_graphs():
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def report_sizes(batch):
    mol, spec = batch.mol, batch.spec
    return {
        "shape": [*mol.atom_mask.shape, mol.frag_valid.shape[-1], spec.peak_valid.shape[-1]],
        "atoms": int(mol.atom_mask.sum()),
        "fragments": int(mol.frag_valid.sum()),
        "peaks": int(spec.peak_valid.sum()),
    }


def train(args, scope):
    from scripts.specworld.physics_data import FitData

    setup_start = time.perf_counter()
    data = FitData()
    cfg = SpecWorldConfig(d_model=args.dim)
    model = PhysicsComponent(cfg, args.physics_width).cuda()
    objective = torch.compile(Objective(model, args.swap_weight), dynamic=not args.static, fullgraph=True)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.02, fused=True)
    ema = EMA(parameters, decay=.996)
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=.1)
    limits = caps_from(args)
    steps = PROFILE_STEPS + WARM_STEPS if args.profile else args.steps
    stream = prefetch(data.batches(args.batch_size, args.candidates - 1, steps, caps=limits))
    print(json.dumps({"setup_s": time.perf_counter() - setup_start, "binding": data.binding,
                      "train_parameters": sum(x.numel() for x in parameters), "caps": asdict(limits)}), flush=True)
    profile = []
    train_started = time.perf_counter()
    intervals = []
    for step in range(steps):
        begin = time.perf_counter()
        batch = next(stream)
        wait_ms = 1000 * (time.perf_counter() - begin)
        inputs = batch.to("cuda")
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args.steps, max(1, round(.05 * args.steps)), schedule)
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
            profile.append(report_sizes(batch.real) | {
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
    end = time.perf_counter()
    info = {
        "format": FORMAT, "adapter": ADAPTER, "fit_binding": data.binding,
        "config": asdict(cfg), "physics_width": args.physics_width, "swap_weight": args.swap_weight,
        "static_compile": args.static, "caps": asdict(limits), "steps": steps, "batch_size": args.batch_size,
        "candidates": args.candidates, "wall_s": end - setup_start, "train_elapsed_s": end - train_started,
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
                           for key in ("cuda_ms", "wall_ms", "loader_ms", "atoms", "fragments", "peaks")}
        receipt.write(args.out / "profile.json", info)
        print(json.dumps(info["medians"]), flush=True)
    else:
        with ema.applied():
            save_atomic({"format": FORMAT, "model": to_cpu(model.state_dict()),
                         "config": asdict(cfg), "physics_width": args.physics_width, "fit_binding": data.binding,
                         "steps": steps, "adapter": ADAPTER}, args.out / "ema.pt")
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = scorer(batch.to("cuda"))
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


def evaluate(args, scope):
    from scripts.specworld.physics_data import AUDIT, open_panel

    checkpoint = receipt.file_digest(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    fit_path = args.checkpoint.with_name("fit.json")
    fit = json.loads(fit_path.read_text())
    if (saved["format"] != FORMAT or saved["adapter"] != ADAPTER or fit["adapter"] != ADAPTER
            or fit["checkpoint"] != checkpoint or saved["fit_binding"] != fit["fit_binding"]
            or saved["steps"] != fit["steps"] or "profile" in fit):
        raise ValueError("evaluation requires the completed signed isolated component fit")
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
        panel = open_panel(name, inputs)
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
    report = {
        "format": FORMAT, "adapter": ADAPTER, "checkpoint": checkpoint, "panels": summaries, "swap_guard": swap,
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
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--candidates", type=int, default=4, help="rows per bag or per evaluation tile")
    p.add_argument("--atoms", type=int, default=0, help="fixed atom capacity (0 for bounded power-of-two lanes)")
    p.add_argument("--fragments", type=int, default=0, help="fixed fragment capacity (0 for bounded power-of-two lanes)")
    p.add_argument("--peaks", type=int, default=0, help="fixed peak capacity (0 for bounded power-of-two lanes)")
    p.add_argument("--static", action="store_true", help="require fixed atom, fragment and peak capacities")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--physics-width", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--swap-weight", type=float, default=.5)
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.candidates, args.dim, args.physics_width) < 1:
        p.error("steps, batch size, candidate count and latent widths must be positive")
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
