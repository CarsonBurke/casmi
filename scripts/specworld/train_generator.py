"""Fit the whole-graph SpecWorld generator using only signed V4 measured owners."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from rdkit import Chem
from torch import nn

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward.data import N_BOND_CODES
from casmi.inverse.annotate import formula_counts
from casmi.spectra import LIBS
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.generator import SpecWorldGenerator
from casmi.specworld.trunk import SpecAnalogTrunk
from casmi.specworld.training import FitThroughput
from casmi.training import EMA, param_groups
from scripts.neuralms.train import batches_with_prefetch, encoder_flops
from scripts.specworld.physics_data import open_signed_fit
from scripts.specworld.train_stage1 import spectrum_arrays, to_cuda

FORMAT = "casmi-specworld-generator-v1"
SEED = 2603
HOLD_MODULUS = 64
MAX_ATOMS = 96
ATOM_WIDTH_MULTIPLE = 8
HYDROGEN = ELEMENT_INDEX["H"]
ATOMIC_NUMBERS = np.asarray([Chem.GetPeriodicTable().GetAtomicNumber(e) for e in ELEMENTS], dtype=np.int64)


def calibration_key(key: str) -> bool:
    digest = hashlib.blake2s(key.encode("ascii"), digest_size=4, person=b"specgen1").digest()
    return int.from_bytes(digest, "little") % HOLD_MODULUS == 0


@njit(cache=True, nogil=True)
def _atom_orders(rows, formula, atom_offsets, atom, atomic_numbers, order_offsets, permutation):
    supported = np.ones(len(rows), np.bool_)
    for i, row in enumerate(rows):
        lo, hi = atom_offsets[row], atom_offsets[row + 1]
        counts = np.zeros(formula.shape[1], np.int16)
        for j in range(lo, hi):
            counts[atom[j, 0]] += 1
        for e in range(len(counts)):
            if e != HYDROGEN and counts[e] != formula[i, e]:
                supported[i] = False
        if counts[HYDROGEN] or not supported[i] or hi == lo or hi - lo > MAX_ATOMS:
            supported[i] = False
            continue
        # Every tied element retains the stable original store order.
        start = order_offsets[i]
        for j in range(hi - lo):
            z = atomic_numbers[atom[lo + j, 0]]
            k = j
            while k and atomic_numbers[atom[lo + permutation[start + k - 1], 0]] > z:
                permutation[start + k] = permutation[start + k - 1]
                k -= 1
            permutation[start + k] = j
    return supported


@njit(cache=True, nogil=True)
def _graph_batch(indices, rows, atom_offsets, atom, code_offsets, code, order_offsets, permutation, width):
    elements = np.zeros((len(indices), width), np.int64)
    charges = np.zeros(elements.shape, np.uint8)
    hydrogens = np.zeros_like(charges)
    bonds = np.zeros((len(indices), width, width), np.uint8)
    for i, j in enumerate(indices):
        row = rows[j]
        start = order_offsets[j]
        lo, hi = atom_offsets[row], atom_offsets[row + 1]
        n = hi - lo
        code_lo = code_offsets[row]
        for a in range(n):
            u = permutation[start + a]
            elements[i, a] = ATOMIC_NUMBERS[atom[lo + u, 0]]
            hydrogens[i, a] = atom[lo + u, 2]
            charges[i, a] = atom[lo + u, 3]
            for b in range(a):
                v = permutation[start + b]
                bond = code[code_lo + n * u + v] % N_BOND_CODES
                bonds[i, a, b] = bonds[i, b, a] = bond
    return elements, charges, hydrogens, bonds


def _mmap(path: Path, name: str) -> np.ndarray:
    return np.asarray(np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False))


class GeneratorData:
    """View signed targets in packed graph order and preserve physical scan ownership."""

    def __init__(self):
        self.source = source = open_signed_fit()
        members = source.members
        self.rows = members["row"].to_numpy().astype(np.int64)
        self.counts = formula_counts(members["formula"].to_list())
        self.atom_offsets = _mmap(source.packed, "atom_off")
        self.atom = _mmap(source.packed, "atom_feat")
        self.code_offsets = _mmap(source.packed, "code_off")
        self.code = _mmap(source.packed, "code")
        if (self.rows.min() < 0 or self.rows.max() >= len(self.atom_offsets) - 1
                or self.rows.max() >= len(self.code_offsets) - 1):
            raise ValueError("V4 truth row is outside the signed graph pack")
        self.atom_counts = self.atom_offsets[self.rows + 1] - self.atom_offsets[self.rows]
        if not np.array_equal(self.code_offsets[self.rows + 1] - self.code_offsets[self.rows],
                              self.atom_counts.astype(np.int64) ** 2):
            raise ValueError("V4 truth pair codes differ from graph size")
        count = np.where(self.atom_counts <= MAX_ATOMS, self.atom_counts, 0)
        self.permutation_offsets = np.r_[0, np.cumsum(count)]
        self.permutation = np.empty(self.permutation_offsets[-1], np.int8)
        supported = _atom_orders(self.rows, self.counts, self.atom_offsets, self.atom, ATOMIC_NUMBERS,
                                 self.permutation_offsets, self.permutation)
        scans = members["spectra"]
        self.scan_counts = scans.list.len().to_numpy().astype(np.int64)
        self.scan_offsets = np.r_[0, np.cumsum(self.scan_counts)]
        self.scan_positions = scans.explode(empty_as_null=False).to_numpy()
        lib_ids = np.unique(source.raw.lib_id[self.scan_positions])
        if any(not 0 <= i < len(LIBS) or LIBS[i] == "unknown" for i in lib_ids):
            raise ValueError("V4 generator support contains an unregistered library source")
        names = source.raw.adducts.names
        self.vocab = {name: i for i, name in enumerate(names)}
        if len(self.vocab) != len(names):
            raise ValueError("V4 signed adduct vocabulary is ambiguous")
        keys, inverse = np.unique(members["key"].to_numpy(), return_inverse=True)
        hold = np.array([calibration_key(key) for key in keys])[inverse]
        self.fit = np.flatnonzero(supported & ~hold)
        self.held = np.flatnonzero(supported & hold)
        if not self.fit.size or not self.held.size:
            raise ValueError("V4 graph support must include fit and held owners")
        self.roles = members.select(
            qid=pl.col("mol_id").cast(pl.Int64), owner=pl.col("mol_id").cast(pl.Int64),
            scans=pl.col("spectra").cast(pl.List(pl.Int64)), formula="formula", key="key",
            split=pl.Series(np.where(hold, "source-calibration", "fit")),
        ).filter(supported)
        self.binding = source.binding | {
            "zero_exposure": True, "split": "blake2s metric-key modulo 64", "atom_limit": MAX_ATOMS,
            "graph_exclusions": int((~supported).sum()), "fit_owners": len(self.fit),
            "held_owners": len(self.held), "fit_scans": int(self.scan_counts[self.fit].sum()),
            "held_scans": int(self.scan_counts[self.held].sum()), "libraries": [LIBS[i] for i in lib_ids],
        }

    def _collate(self, indices, scans, scan_counts, max_scans, max_peaks):
        width = ATOM_WIDTH_MULTIPLE * ((int(self.atom_counts[indices].max()) + ATOM_WIDTH_MULTIPLE - 1)
                                       // ATOM_WIDTH_MULTIPLE)
        graph = _graph_batch(indices, self.rows, self.atom_offsets, self.atom, self.code_offsets, self.code,
                             self.permutation_offsets, self.permutation, width)
        acquisitions = [views[:count] for views, count in zip(scans, scan_counts, strict=True)]
        spectra = spectrum_arrays(self.source.raw, acquisitions, self.vocab, max_scans=max_scans, max_peaks=max_peaks)
        return (*graph, self.counts[indices], *spectra)

    def batches(self, batch_size, max_scans, max_peaks, *, held=False, seed=SEED):
        rng = np.random.default_rng(seed)
        population = self.held if held else self.fit
        atom_band = (self.atom_counts[population] - 1) // ATOM_WIDTH_MULTIPLE
        available = self.scan_counts[population]
        scan_count = np.minimum(available, max_scans)
        scan_slots = np.arange(max_scans)
        while True:
            # Rotate the slice each epoch to expose the owner's other measured scans.
            begin = np.zeros_like(available) if held else rng.integers(0, np.where(available > max_scans, available, 1))
            positions = (begin[:, None] + scan_slots) % available[:, None] + self.scan_offsets[population, None]
            scans = self.scan_positions[positions]
            offsets = self.source.raw.peak_off
            counts = np.minimum(offsets[scans + 1] - offsets[scans], max_peaks)
            peak_count = (counts * (scan_slots < scan_count[:, None])).sum(1)
            real_order = np.arange(len(population)) if held else rng.permutation(len(population))
            ordered = real_order[np.lexsort((peak_count[real_order], atom_band[real_order]))]
            cuts = np.flatnonzero(np.diff(atom_band[ordered])) + 1
            groups = []
            for rows in np.split(ordered, cuts):
                groups.extend(rows[i:i + batch_size] for i in range(0, len(rows), batch_size))
            if not held:
                rng.shuffle(groups)
            for batch in groups:
                yield self._collate(population[batch], scans[batch], scan_count[batch], max_scans, max_peaks)
            if held:
                break


def open_data() -> GeneratorData:
    return GeneratorData()


class GeneratorFit(nn.Module):
    def __init__(self, config, n_adducts):
        super().__init__()
        self.spec = SpecAnalogTrunk(config, n_adducts=n_adducts)
        self.generator = SpecWorldGenerator(config)

    def forward(self, elements, charges, hydrogens, bonds, formulas, *spectra):
        spec = self.spec(SpecAnalogBatch(*spectra))
        return self.generator.objective(spec, elements, formulas, charges, bonds, hydrogens=hydrogens)


def _checkpoint_payload(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT or payload.get("fit_binding", {}).get("zero_exposure") is not True:
        raise ValueError("not a signed V4 SpecWorld generator checkpoint")
    return payload


def open_checkpoint(path: Path):
    payload = _checkpoint_payload(path)
    model = GeneratorFit(SpecWorldConfig(**payload["config"]), len(payload["adduct_vocab"]))
    model.load_state_dict(payload["model"])
    model.eval().cuda()
    return model.generator, model.spec, payload


def open_continuation(path: Path, expected: dict):
    """Read the selected EMA of a completed, compatible signed V4 fit."""
    path = check_unsealed(path)
    checkpoint = check_unsealed(path.with_name("generator.pt"))
    fit = json.loads(path.read_text())
    digest = receipt.file_digest(checkpoint)
    if fit.get("outputs", {}).get("generator_checkpoint") != digest:
        raise ValueError("generator continuation checkpoint differs from the prior fit receipt")
    payload = _checkpoint_payload(checkpoint)
    for field in ("format", "config", "fit_binding", "adduct_vocab", "max_scans", "max_peaks", "batch_size"):
        if not (fit.get(field) == payload.get(field) == expected[field]):
            raise ValueError(f"generator continuation changed {field}")
    for name in ("casmi.specworld.generator", "casmi.specworld.trunk"):
        if not (fit["code"].get(name) == payload["code"].get(name) == expected["code"][name]):
            raise ValueError(f"generator continuation changed {name}")
    scored = [(item["held_loss"], item["step"]) for item in fit["held"]]
    if parent := fit.get("initializer"):
        scored.append((parent["held_loss"], parent["checkpoint_step"]))
    if (not scored or not np.isfinite([loss for loss, _ in scored]).all()
            or min(scored) != (payload["held_loss"], payload["step"])
            or not 0 < payload["step"] == fit["best_step"] <= fit["steps"]):
        raise ValueError("generator continuation checkpoint was not selected by prior held loss")
    return payload, {
        "training_report": receipt.file_digest(path), "generator_checkpoint": digest,
        "steps": fit["steps"], "checkpoint_step": payload["step"], "held_loss": payload["held_loss"],
        "optimizer": "fresh AdamW",
    }


@torch.no_grad()
def held_loss(model, data, args):
    """Every look uses the entire fixed roster and identical posterior noise draws."""
    model.eval()
    total = torch.zeros((), device="cuda")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(SEED + 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in batches_with_prefetch(data.batches(args.batch_size, args.max_scans, args.max_peaks, held=True)):
                total += model(*to_cuda(batch)).detach().float() * len(batch[0])
    model.train()
    value = float(total) / len(data.held)
    if not np.isfinite(value):
        raise ValueError("nonfinite held generator loss")
    return value


def _cost(batch, cfg, generator):
    atoms = (batch[0] > 0).sum(-1)
    peaks = batch[8].sum(-1)
    width = generator.atom.embedding_dim
    layers = len(generator.blocks) + 1  # Includes the graph posterior.
    atom_outputs, bond_outputs = generator.atom_out.out_features, generator.bond_out.out_features

    def flops(a, p):
        trunk = encoder_flops(p.sum(), (p ** 2).sum(), cfg.d_model, cfg.spec_layers)
        graph = encoder_flops(a.sum(), (a ** 2).sum(), width, layers)
        # Condition, posterior and output projection matmuls outside the attention blocks.
        extra = 6 * (
            (2 * width * (cfg.d_model + 5)) * p.sum()
            + (2 * width * width + width * (5 * width + 10 + atom_outputs + bond_outputs)) * a.sum()
            + 2 * width * (a * p).sum()
            + (5 * width + bond_outputs // 2) * (a ** 2).sum()
            + len(a) * width * (len(ELEMENTS) + cfg.d_model + 3 * generator.latent_dim)
        )
        return int(trunk + graph + extra)

    return {
        "atoms": int(atoms.sum()), "peaks": int(peaks.sum()), "atom_width": batch[0].shape[1],
        "peak_width": batch[8].shape[1], "min_matmul_flops": flops(atoms, peaks),
        "padded_matmul_flops": flops(np.full_like(atoms, batch[0].shape[1]),
                                    np.full_like(peaks, batch[8].shape[1])),
        "input_bytes": sum(x.nbytes for x in batch),
    }


def run(args, scope):
    with FitThroughput() as throughput:
        return _run(args, scope, throughput)


def _run(args, scope, throughput):
    data = open_data()
    config = SpecWorldConfig()
    header = {
        "format": FORMAT, "config": asdict(config), "fit_binding": data.binding,
        "code": receipt.source_digests(), "adduct_vocab": data.vocab,
        "max_scans": args.max_scans, "max_peaks": args.max_peaks, "batch_size": args.batch_size,
        "compiled": args.compile, "learning_rate": args.lr, "analog_context": "none", "initializer": None,
    }
    best, significant, stale, best_step = float("inf"), float("inf"), 0, 0
    previous_steps, seed = 0, SEED
    if args.continue_fit is not None:
        if args.out.resolve() == args.continue_fit.parent.resolve():
            raise ValueError("generator continuation needs a separate output directory")
        parent, binding = open_continuation(args.continue_fit, header)
        header["initializer"] = binding
        best_step, best = parent["step"], parent["held_loss"]
        previous_steps, significant = binding["steps"], best
        seed += previous_steps
    torch.manual_seed(seed)
    model = GeneratorFit(config, len(data.vocab))
    if args.continue_fit is not None:
        model.load_state_dict(parent["model"])
        del parent
    model.cuda()
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(param_groups(parameters, model, .02), lr=args.lr, fused=True)
    ema = EMA(parameters, .995, fused=args.compile)
    objective = torch.compile(model, dynamic=True, fullgraph=True) if args.compile else model
    parameter_count = sum(p.numel() for p in parameters)
    header.update(seed=seed, parameters=parameter_count, parameter_gradient_optimizer_ema_bytes=20 * parameter_count)
    if args.mode == "train":
        header["plateau_rule"] = {"min_steps": args.min_steps, "initial_steps": args.steps,
                                   "max_steps": max(args.steps, args.extend_to),
                                   "eval_every": args.eval_every, "relative_delta": args.plateau_delta,
                                   "patience": args.patience}
    print(json.dumps({key: value for key, value in header.items() if key != "code"}), flush=True)
    args.out.mkdir(parents=True)
    checkpoint_path = args.out / "generator.pt"
    if args.continue_fit is not None:
        save_atomic({**header, "step": best_step, "held_loss": best, "model": to_cpu(model.state_dict())},
                    checkpoint_path)
    budget = max(args.steps, args.extend_to) if args.mode == "train" else args.warm + args.measure
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    metrics, held = [], []
    plateau = False
    started = time.perf_counter()
    seen = 0
    with (args.out / "log.jsonl").open("w") as log:
        stream = batches_with_prefetch(data.batches(args.batch_size, args.max_scans, args.max_peaks, seed=seed))
        with closing(stream):
            for step in range(1, budget + 1):
                global_step = previous_steps + step
                wall = time.perf_counter()
                batch = next(stream)
                wait = time.perf_counter()
                tensors = to_cuda(batch)
                if args.compile:
                    # Keep batch size independent of atom and peak widths. Equal observed
                    # sizes otherwise share a symbol, which can break fused bond reductions.
                    for tensor in tensors:
                        torch._dynamo.maybe_mark_dynamic(tensor, 0)
                seen += len(batch[0])
                elapsed = time.perf_counter()
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * min(1.0, step / args.lr_warmup)
                optimizer.zero_grad(set_to_none=True)
                measure = args.mode == "profile" or step % 200 == 0 or step == budget
                if measure:
                    graphs_before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                    start.record()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = objective(*tensors)
                torch._assert_async(torch.isfinite(loss), "nonfinite generator train loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 4., foreach=True)
                optimizer.step()
                ema.update()
                if measure:
                    stop.record()
                    stop.synchronize()
                    graphs_after = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                    warm = args.warm if args.mode == "profile" else 5
                    if step > warm and graphs_after == graphs_before:
                        throughput.record(wall, start, stop)
                    row = {
                        "step": global_step, "device_ms": start.elapsed_time(stop),
                        "wall_ms": 1e3 * (time.perf_counter() - wall),
                        "loader_wait_ms": 1e3 * (wait - wall), "upload_submit_ms": 1e3 * (elapsed - wait),
                        "fit_loss": float(loss.detach()), "grad_norm": float(norm),
                        **_cost(batch, config, model.generator),
                    }
                    if args.mode == "train" or step > args.warm:
                        metrics.append(row)
                    print(json.dumps(row), flush=True)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                if args.mode == "train" and (step % args.eval_every == 0 or step in (args.steps, budget)):
                    with ema.applied():
                        current = held_loss(model, data, args)
                        if current < best:
                            best, best_step = current, global_step
                            save_atomic({**header, "step": global_step, "held_loss": current,
                                         "model": to_cpu(model.state_dict())}, checkpoint_path)
                    if current < significant * (1 - args.plateau_delta):
                        significant, stale = current, 0
                    else:
                        stale += 1
                    plateau = step >= args.min_steps and stale >= args.patience
                    entry = {"step": global_step, "held_loss": current, "best_step": best_step, "stale": stale,
                             "continues_past_initial_budget": step == args.steps < budget and not plateau}
                    held.append(entry)
                    print(json.dumps(entry), flush=True)
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    if plateau:
                        break
    measurements = throughput.report(seen, len(data.fit), profile=args.mode == "profile")
    with (args.out / "log.jsonl").open("a") as log:
        log.write(json.dumps({"throughput": measurements}) + "\n")
    summary = {
        "throughput": measurements,
        **header, "steps": global_step, "phase_steps": step, "seen_fit_owners": seen, "best_step": best_step,
        "best_held_loss": best if held else None, "plateau_reached": plateau,
        "held": held, "metrics": metrics, "wall_s": time.perf_counter() - started,
        "warm_median_device_ms": statistics.median(x["device_ms"] for x in metrics),
        "warm_median_wall_ms": statistics.median(x["wall_ms"] for x in metrics),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "scope": scope.report(),
        "outputs": {"generator_checkpoint": receipt.file_digest(checkpoint_path)} if held else {},
    }
    (args.out / f"{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"metrics", "code"}}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--continue-fit", type=Path, help="start a fresh optimizer from a previous signed train.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-scans", type=int, default=3)
    parser.add_argument("--max-peaks", type=int, default=48)
    parser.add_argument("--lr", type=float, default=.0003)
    parser.add_argument("--lr-warmup", type=int, default=400)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--extend-to", type=int, default=48000,
                        help="hard budget when the registered initial budget ends before the held-loss plateau")
    parser.add_argument("--min-steps", type=int, default=8000)
    parser.add_argument("--eval-every", type=int, default=800)
    parser.add_argument("--plateau-delta", type=float, default=.002)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--warm", type=int, default=12)
    parser.add_argument("--measure", type=int, default=20)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.max_scans, args.max_peaks, args.steps, args.lr_warmup,
            args.eval_every, args.patience, args.measure) < 1 or args.warm < 0
            or args.min_steps < args.eval_every or args.steps < args.min_steps or args.extend_to < 0
            or not 0 < args.plateau_delta < 1 or args.lr <= 0
            or (args.continue_fit is not None and args.mode != "train")):
        parser.error("invalid generator training or profile budget")
    with usage.Scope(whole=True) as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
