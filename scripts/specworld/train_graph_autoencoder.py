"""Profile, fit, and evaluate the signed V4 oracle graph autoencoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import rdBase
from torch import nn

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.chem import ELEMENTS
from casmi.specworld.data import check_unsealed
from casmi.specworld.generator import _drawing
from casmi.training import EMA, param_groups
from scripts.neuralms.train import batches_with_prefetch, encoder_flops
from scripts.specworld.train_generator import ATOM_WIDTH_MULTIPLE, SEED, GeneratorData, _graph_batch
from scripts.specworld.train_stage1 import to_cuda

FORMAT = "casmi-specworld-gen-v2-autoencoder"
CORE_MODULE = "casmi.specworld.graph_autoencoder"
EXACT_GATE = .98
VALID_GATE = .995


class OracleGraphData(GeneratorData):
    """Reuse signed packed V4 graph views without opening a spectrum batch."""

    def __init__(self):
        super().__init__()
        keys = self.source.members["key"].to_numpy()[self.held]
        use_for_selection = np.asarray([_selection_key(key) for key in keys])
        self.selection = self.held[use_for_selection]
        self.locked = self.held[~use_for_selection]
        if not len(self.selection) or not len(self.locked):
            raise ValueError("Gate 1 needs both selection and locked held keys")
        self.partition = {
            "selector": "blake2s of metric key, person specgat1, little endian digest modulo 4 equals 0",
            "selection_owners": len(self.selection), "locked_owners": len(self.locked),
            "selection_keys": len(set(keys[use_for_selection])), "locked_keys": len(set(keys[~use_for_selection])),
        }
        self.binding = self.binding | {"gate_partition": self.partition}

    def graph_batches(self, batch_size, *, split="fit"):
        rng = np.random.default_rng(SEED)
        population = {"fit": self.fit, "selection": self.selection, "held": self.held}[split]
        held = split != "fit"
        bands = (self.atom_counts[population] - 1) // ATOM_WIDTH_MULTIPLE
        order = np.argsort(bands, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(bands[order])) + 1)
        while True:
            batches = []
            for group in groups:
                if not held:
                    group = rng.permutation(group)
                batches.extend(population[group[pos:pos + batch_size]] for pos in range(0, len(group), batch_size))
            if not held:
                rng.shuffle(batches)
            for indices in batches:
                width = ATOM_WIDTH_MULTIPLE * (
                    (int(self.atom_counts[indices].max()) + ATOM_WIDTH_MULTIPLE - 1) // ATOM_WIDTH_MULTIPLE
                )
                atoms, charges, hydrogens, bonds = _graph_batch(
                    indices, self.rows, self.atom_offsets, self.atom, self.code_offsets, self.code,
                    self.permutation_offsets, self.permutation, width,
                )
                yield indices, (atoms, self.counts[indices], charges, hydrogens, bonds)
            if held:
                return


class Objective(nn.Module):
    def __init__(self, autoencoder):
        super().__init__()
        self.autoencoder = autoencoder

    def forward(self, elements, formulas, charges, hydrogens, bonds):
        return self.autoencoder.objective(elements, formulas, charges, hydrogens, bonds)


def _selection_key(key):
    digest = hashlib.blake2s(key.encode("ascii"), digest_size=4, person=b"specgat1").digest()
    return int.from_bytes(digest, "little") % 4 == 0


def _gpu_graph(arrays):
    elements, formulas, charges, hydrogens, bonds = to_cuda(arrays)
    return elements, formulas, charges.long(), hydrogens.long(), bonds.long()


def _source_header(data):
    return {
        "format": FORMAT, "fit_binding": data.binding, "code": receipt.source_digests(),
        "seed": SEED, "condition": "encoded held target graph and formula",
    }


def _labels(logits):
    charge, hydrogen, bonds = logits
    edge_orders = bonds[..., 1:].argmax(dim=-1).add(1)
    edge_orders = edge_orders.masked_fill(bonds[..., 0] <= 0, 0)
    return charge.argmax(dim=-1), hydrogen.argmax(dim=-1), edge_orders


@torch.no_grad()
def _held_fit(autoencoder, data, args):
    """Select by strict packed adjacency equality, with held loss as tie breaker."""
    autoencoder.eval()
    count = torch.zeros((), device="cuda", dtype=torch.long)
    total = torch.zeros((), device="cuda")
    stream = batches_with_prefetch(data.graph_batches(args.batch_size, split="selection"))
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        for _, arrays in stream:
            elements, formulas, charges, hydrogens, bonds = batch = _gpu_graph(arrays)
            latent = autoencoder.encode(*batch)
            logits = autoencoder.decode(latent, elements, formulas)
            c, h, e = _labels(logits)
            alive = elements != 0
            strict_atoms = ((c == charges) & (h == hydrogens) | ~alive).all(dim=1)
            pair = alive.unsqueeze(1) & alive.unsqueeze(2)
            diagonal = torch.eye(elements.shape[-1], dtype=torch.bool, device=elements.device)
            strict_edges = ((e == bonds) | ~pair | diagonal).flatten(1).all(dim=1)
            count += (strict_atoms & strict_edges).sum()
            total += autoencoder.reconstruction_loss(elements, charges, hydrogens, bonds, logits) * len(arrays[0])
    autoencoder.train()
    held_loss = float(total) / len(data.selection)
    if not np.isfinite(held_loss):
        raise ValueError("nonfinite held oracle loss")
    return int(count), held_loss


def _cost(batch, model):
    atoms = (batch[0] != 0).sum(-1)
    width = model.atom.embedding_dim
    blocks = len(model.encoder) + len(model.decoder)

    def block_flops(n):
        tokens, pairs = n.sum(), (n ** 2).sum()
        extras = 6 * ((4 * width + 5 * model.bond_rank) * pairs
                      + tokens * width * (4 * width + 2 * model.latent_dim + 10 + model.bond_out.out_features)
                      + len(n) * 2 * len(ELEMENTS) * width)
        return int(encoder_flops(tokens, pairs, width, blocks) + extras)

    return {
        "owners": len(atoms), "atoms": int(atoms.sum()), "atom_width": batch[0].shape[1],
        "matrix_floor_flops": block_flops(atoms),
        "padded_matrix_flops": block_flops(np.full_like(atoms, batch[0].shape[1])),
        "input_bytes": sum(x.nbytes for x in batch),
    }


def _timing_summary(metrics):
    return {
        "warm_median_device_ms": statistics.median(x["device_ms"] for x in metrics),
        "warm_median_wall_ms": statistics.median(x["wall_ms"] for x in metrics),
        "warm_median_loader_ms": statistics.median(x["loader_ms"] for x in metrics),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def fit(args, scope, data, autoencoder, header):
    training = args.mode == "train"
    parameters = list(autoencoder.parameters())
    optimizer = torch.optim.AdamW(param_groups(parameters, autoencoder, .02), lr=args.lr, fused=True)
    ema = EMA(parameters, .995)
    fit_objective = Objective(autoencoder)
    objective = torch.compile(fit_objective, dynamic=True, fullgraph=True)
    parameter_count = sum(p.numel() for p in parameters)
    header |= {
        "code": receipt.source_digests(),
        "parameter_count": parameter_count, "parameter_state_floor_bytes": 20 * parameter_count,
        "batch_size": args.batch_size, "lr": args.lr,
        "plateau_rule": {"min_steps": args.min_steps, "max_steps": args.steps, "hold_every": args.eval_every,
                         "relative_loss_delta": args.plateau_delta, "patience": args.patience,
                         "selection": "strict packed exact count first, held loss second"},
    }
    metrics, held = [], []
    best, significant = (-1, float("-inf")), (-1, float("-inf"))
    stale = best_step = seen = 0
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    checkpoint = args.out / "autoencoder.pt"
    budget = args.steps if training else args.warm + args.measure
    ended_at_plateau = False
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    stream = batches_with_prefetch(data.graph_batches(args.batch_size))
    with closing(stream), (args.out / "log.jsonl").open("w") as log:
        for step in range(1, budget + 1):
            wall = time.perf_counter()
            _, arrays = next(stream)
            loaded = time.perf_counter()
            batch = _gpu_graph(arrays)
            for tensor, dims in zip(batch, ((0, 1), (0,), (0, 1), (0, 1), (0, 1, 2)), strict=True):
                for dim in dims:
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
            seen += len(arrays[0])
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1., step / args.lr_warmup)
            optimizer.zero_grad(set_to_none=True)
            measure = not training or step % 200 == 0 or step == budget
            if measure:
                start.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(*batch)
            torch._assert_async(torch.isfinite(loss), "nonfinite graph autoencoder loss")
            loss.backward()
            optimizer.step()
            ema.update()
            if measure:
                stop.record()
                stop.synchronize()
                row = {
                    "step": step, "wall_ms": (time.perf_counter() - wall) * 1000,
                    "device_ms": start.elapsed_time(stop), "loader_ms": (loaded - wall) * 1000,
                    "fit_loss": float(loss.detach()), **_cost(arrays, autoencoder),
                }
                if training or step > args.warm:
                    metrics.append(row)
                _log(log, row)
            if training and (step % args.eval_every == 0 or step == budget):
                with ema.applied():
                    strict_exact, held_loss = _held_fit(autoencoder, data, args)
                    current = (strict_exact, -held_loss)
                    if current > best:
                        best, best_step = current, step
                        save_atomic({
                            **header, "model": to_cpu(autoencoder.state_dict()), "step": step,
                            "held_loss": held_loss, "held_strict_exact": strict_exact,
                        }, checkpoint)
                previous_exact, previous_negative_loss = significant
                if (strict_exact > previous_exact
                        or (strict_exact == previous_exact
                            and held_loss < -previous_negative_loss * (1 - args.plateau_delta))):
                    significant, stale = current, 0
                else:
                    stale += 1
                row = {"step": step, "held_strict_exact": strict_exact, "selection_owners": len(data.selection),
                       "held_loss": held_loss, "best_step": best_step, "stale": stale}
                held.append(row)
                _log(log, row)
                if step >= args.min_steps and stale >= args.patience:
                    ended_at_plateau = True
                    break
    summary = {
        **header, "steps": step, "owner_visits": seen, "best_step": best_step,
        "plateau_reached": ended_at_plateau, "held": held, "metrics": metrics,
        "wall_s": time.perf_counter() - began, "scope": scope.report(), **_timing_summary(metrics),
    }
    if training:
        summary["outputs"] = {"autoencoder_checkpoint": receipt.file_digest(checkpoint)}
    receipt.write(args.out / f"{args.mode}.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"code", "metrics", "held"}}), flush=True)


def _log(log, row):
    encoded = json.dumps(row)
    print(encoded, flush=True)
    log.write(encoded + "\n")
    log.flush()


def _verified_checkpoint(path, header):
    path = check_unsealed(path)
    train_path = check_unsealed(path.with_name("train.json"))
    report = json.loads(train_path.read_text())
    digest = receipt.file_digest(path)
    if digest != report["outputs"]["autoencoder_checkpoint"]:
        raise ValueError("autoencoder checkpoint differs from its signed training report")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    for key in ("format", "fit_binding", "condition"):
        if not (payload[key] == report[key] == header[key]):
            raise ValueError(f"incompatible graph autoencoder {key}")
    if not payload["code"][CORE_MODULE] == report["code"][CORE_MODULE] == header["code"][CORE_MODULE]:
        raise ValueError("held oracle read changed the trained graph autoencoder source")
    rows = report["held"]
    selected = max(rows, key=lambda row: (row["held_strict_exact"], -row["held_loss"]))
    if not (payload["step"] == report["best_step"] == selected["step"]):
        raise ValueError("oracle checkpoint differs from the registered held selection")
    return payload, digest, receipt.file_digest(train_path)


class Reconstruction(nn.Module):
    def __init__(self, autoencoder):
        super().__init__()
        self.autoencoder = autoencoder

    def forward(self, elements, formulas, charges, hydrogens, bonds):
        latent = self.autoencoder.encode(elements, formulas, charges, hydrogens, bonds)
        return self.autoencoder.decode(latent, elements, formulas)


@torch.inference_mode()
def decode(args, scope, data, autoencoder, header):
    """Time the warm neural path, then write compact real-slot logits for the CPU read."""
    payload, digest, train_receipt = _verified_checkpoint(args.checkpoint, header)
    autoencoder.load_state_dict(payload["model"])
    autoencoder.eval()
    rebuild = torch.compile(Reconstruction(autoencoder), dynamic=True, fullgraph=True)
    counts = data.atom_counts[data.held].astype(np.int64)
    # Every row retains its real atom/pair axes in native float32 precision.
    length = int((5 * counts**2 + 10 * counts).sum())
    logit_path = args.out / "logits.npy"
    rows_path = args.out / "decode-rows.parquet"
    tape = np.lib.format.open_memmap(logit_path, mode="w+", dtype=np.float32, shape=(length,))
    owners = data.source.members["mol_id"].to_numpy()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    warm_shapes, rows, compute = set(), [], []
    position = 0
    torch.cuda.reset_peak_memory_stats()
    stream = batches_with_prefetch(data.graph_batches(args.batch_size, split="held"))
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch_id, (indices, arrays) in enumerate(stream):
            shape = arrays[0].shape
            if shape not in warm_shapes:
                warm_batch = _gpu_graph(arrays)
                _mark_dynamic_graph(warm_batch)
                rebuild(*warm_batch)
                torch.cuda.synchronize()
                warm_shapes.add(shape)

            began = time.perf_counter()
            inputs = _gpu_graph(arrays)
            _mark_dynamic_graph(inputs)
            start.record()
            charge, hydrogen, edges = rebuild(*inputs)
            stop.record()
            # The first D2H synchronizes the completed work, including upload.
            charge, hydrogen, edges = (value.float().cpu().numpy() for value in (charge, hydrogen, edges))
            neural_ms = (time.perf_counter() - began) * 1000
            cuda_ms = start.elapsed_time(stop)
            compute.append({"batch": batch_id, "rows": len(indices), "neural_ms": neural_ms,
                            "cuda_ms": cuda_ms})
            for i, idx in enumerate(indices):
                n = int(data.atom_counts[idx])
                rows.append({"owner": int(owners[idx]), "batch": batch_id, "heavy_atoms": n, "offset": position})
                for values in (charge[i, :n], hydrogen[i, :n], edges[i, :n, :n]):
                    size = values.size
                    tape[position:position + size] = values.ravel()
                    position += size
    if position != length or len(rows) != len(data.held):
        raise ValueError("decoded logits failed to cover the full signed held roster")
    tape.flush()
    pl.DataFrame(rows).write_parquet(rows_path)
    summary = {
        **header, "selected_step": payload["step"], "selected_held_loss": payload["held_loss"],
        "inputs": {"autoencoder_checkpoint": digest, "autoencoder_train_receipt": train_receipt},
        "outputs": {"oracle_logits": receipt.file_digest(logit_path),
                    "oracle_decode_rows": receipt.file_digest(rows_path)},
        "batch_size": args.batch_size, "timed_batches": compute,
        "timing": {
            "gpu": torch.cuda.get_device_name(), "warm_shapes": len(warm_shapes),
            "warm_mean_ms_per_query": sum(b["neural_ms"] for b in compute) / len(data.held),
            "cuda_ms_per_query": sum(b["cuda_ms"] for b in compute) / len(data.held),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "scope": "warm CUDA upload, oracle encode/decode and logits download, excluding storage",
        },
        "scope": scope.report(),
    }
    receipt.write(args.out / "decode.json", summary)
    print(json.dumps(summary["timing"]), flush=True)


def _mark_dynamic_graph(tensors):
    for tensor, dims in zip(tensors, ((0, 1), (0,), (0, 1), (0, 1), (0, 1, 2)), strict=True):
        for dim in dims:
            torch._dynamo.maybe_mark_dynamic(tensor, dim)


def _strata(rows):
    counts = [
        pl.len().alias("owners"), pl.col("key").n_unique().alias("keys"),
        pl.col("eligible").sum(), pl.col("target_valid").sum(),
        pl.col("target_exact").sum(), pl.col("direct_exact").sum(),
        (pl.col("status") == "direct").sum().alias("direct_valid"),
        pl.col("valid").sum(), pl.col("exact").sum(),
        ((pl.col("status") == "projected") & pl.col("exact")).sum().alias("rescued_exact"),
        (pl.col("status") == "projected").sum().alias("projected"),
        (pl.col("status") == "timeout").sum().alias("timeouts"),
    ]
    by_key = rows.group_by("key").agg(pl.col("exact").mean(), pl.col("valid").mean())
    return {
        "full": rows.select(counts).row(0, named=True),
        "key_macro_rates": by_key.select(pl.col("exact").mean(), pl.col("valid").mean()).row(0, named=True),
        "heavy_atoms": rows.group_by("heavy_atom_band").agg(counts).sort("heavy_atom_band").to_dicts(),
        "rings": rows.group_by("ring_band").agg(counts).sort("ring_band").to_dicts(),
        "joint": rows.group_by("heavy_atom_band", "ring_band").agg(counts).sort(
            "heavy_atom_band", "ring_band",
        ).to_dicts(),
        "charge_aromatic": rows.group_by("charged", "aromatic").agg(counts).sort("charged", "aromatic").to_dicts(),
        "statuses": rows.group_by("status").len().sort("status").to_dicts(),
        "timing": {
            column: {f"p{p}_ms": rows[column].quantile(p / 100) for p in (50, 95, 99)}
            for column in ("projection_ms", "serial_warm_ms")
        },
    }


def _bands(heavy_atoms, cycle_rank):
    size = "01–15" if heavy_atoms <= 15 else "16–25" if heavy_atoms <= 25 else (
        "26–40" if heavy_atoms <= 40 else "41+"
    )
    rings = str(cycle_rank) if cycle_rank < 5 else "5+"
    return size, rings


def _cycle_rank(bonds, connected):
    """Euler cycle rank. A certified packed target is already known connected."""
    n = len(bonds)
    edges = np.count_nonzero(np.triu(bonds, k=1))
    if connected:
        return int(edges - n + 1)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    components = connected_components(csr_matrix(bonds != 0), directed=False, return_labels=False)
    return int(edges - n + components)


def _read_decode(path, header):
    manifest_path = check_unsealed(path / "decode.json")
    manifest = json.loads(manifest_path.read_text())
    for key in ("format", "fit_binding", "condition"):
        if manifest[key] != header[key]:
            raise ValueError(f"held decode bundle changed {key}")
    if manifest["code"][CORE_MODULE] != header["code"][CORE_MODULE]:
        raise ValueError("held oracle read changed the graph autoencoder source")
    logits = check_unsealed(path / "logits.npy")
    rows = check_unsealed(path / "decode-rows.parquet")
    for name, value in (("oracle_logits", logits), ("oracle_decode_rows", rows)):
        if receipt.file_digest(value) != manifest["outputs"][name]:
            raise ValueError(f"held decode {name} differs from receipt")
    values = np.load(logits, mmap_mode="r", allow_pickle=False)
    if values.ndim != 1 or values.dtype != np.float32:
        raise ValueError("held oracle logits must be compact native float32")
    return manifest, receipt.file_digest(manifest_path), values, pl.read_parquet(rows)


def evaluate(args, scope, data, header):
    from casmi.specworld.graph_projection import project_graph_result

    header["code"] = receipt.source_digests()
    manifest, digest, logits, decode_rows = _read_decode(args.decode_run, header)
    roster = data.source.members.select("mol_id", "key")
    owner = roster["mol_id"].to_numpy()
    truth = roster["key"].to_numpy()
    selection = set(data.selection)
    decoded = iter(decode_rows.iter_rows(named=True))
    per_row = []
    timing = manifest["timed_batches"]
    offset, batch_count = 0, 0
    with rdBase.BlockLogs():
        for batch_id, (indices, arrays) in enumerate(data.graph_batches(manifest["batch_size"], split="held")):
            batch = timing[batch_id]
            if batch["batch"] != batch_id or batch["rows"] != len(indices):
                raise ValueError("neural timing batches differ from signed held order")
            batch_count += 1
            neural_ms = batch["neural_ms"] / batch["rows"]
            for i, row in enumerate(indices):
                reference = next(decoded)
                target_key = truth[row]
                n = int(data.atom_counts[row])
                if (reference["owner"] != int(owner[row]) or reference["offset"] != offset
                        or reference["heavy_atoms"] != n or reference["batch"] != batch_id):
                    raise ValueError("decoded logits detached from signed held owner order")
                width = 5 * n
                charge = logits[offset:offset + width].reshape(n, 5)
                hydrogen = logits[offset + width:offset + 2 * width].reshape(n, 5)
                edges = logits[offset + 2 * width:offset + (n + 2) * width].reshape(n, n, 5)
                offset += (n + 2) * width
                began = time.perf_counter()
                atoms = tuple(map(int, arrays[0][i, :n]))
                formula = tuple(map(int, arrays[1][i]))
                result = project_graph_result(atoms, formula, charge, hydrogen, edges,
                                              budget_s=args.projection_budget_ms / 1000)
                project_ms = (time.perf_counter() - began) * 1000
                target_bonds = arrays[4][i, :n, :n]
                target = _drawing(atoms, arrays[2][i, :n], arrays[3][i, :n], target_bonds, formula)
                rank = _cycle_rank(target_bonds, bool(target[2]))
                size, rings = _bands(n, rank)
                key = result.drawing[2]
                per_row.append({
                    "owner": int(owner[row]), "key": target_key, "decoded_key": key,
                    "gate_split": "selection" if row in selection else "locked",
                    "heavy_atoms": n, "cycle_rank": rank, "heavy_atom_band": size, "ring_band": rings,
                    "charged": bool((arrays[2][i, :n] != 2).any()), "aromatic": bool((target_bonds == 4).any()),
                    "eligible": result.status != "unsupported", "status": result.status,
                    "target_valid": bool(target[2]), "target_exact": target[2] == target_key,
                    "valid": bool(key), "exact": key == target_key,
                    "direct_exact": result.status == "direct" and key == target_key,
                    "neural_amortized_ms": neural_ms, "projection_ms": project_ms,
                    "serial_warm_ms": neural_ms + project_ms,
                })
    rows = pl.DataFrame(per_row).sort("owner")
    if (rows.height != len(data.held) or rows["owner"].n_unique() != rows.height or next(decoded, None) is not None
            or offset != logits.size or batch_count != len(timing)):
        raise ValueError("oracle evaluation must account for every signed held owner exactly once")
    strata = {split: _strata(rows.filter(pl.col("gate_split") == split)) for split in ("selection", "locked")}
    strata["all_held"] = _strata(rows)
    count = strata["locked"]["full"]
    exact_rate = count["exact"] / count["owners"]
    valid_rate = count["valid"] / count["owners"]
    held_rows = args.out / "held.parquet"
    rows.write_parquet(held_rows)
    summary = {
        **header, "selected_step": manifest["selected_step"], "selected_held_loss": manifest["selected_held_loss"],
        "selection": "strict packed exact count, then held objective",
        "inputs": {**manifest["inputs"], "held_decode_receipt": digest, **manifest["outputs"]},
        "outputs": {"held_ledger": receipt.file_digest(held_rows)},
        "strata": strata, "ring_count_definition": "Euler cycle rank, edges - atoms + connected components",
        "gate": {
            "passed": exact_rate >= EXACT_GATE and valid_rate >= VALID_GATE,
            "exact_rate": exact_rate, "valid_rate": valid_rate, "exact_min": EXACT_GATE, "valid_min": VALID_GATE,
            "projection_budget_ms": args.projection_budget_ms, "coverage": count["eligible"] / count["owners"],
        },
        "timing": {
            **manifest["timing"], "mean_serial_ms_per_query": rows["serial_warm_ms"].mean(),
            "mean_projection_ms_per_query": rows["projection_ms"].mean(),
            "full_latency_scope": "aligned neural upload/encode/decode/download elapsed plus CPU projection; storage and ground-truth audit excluded",
        },
        "scope": scope.report(),
    }
    receipt.write(args.out / "gate.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key not in {"code", "fit_binding"}}), flush=True)


def main(argv=None):
    from casmi.specworld.graph_autoencoder import GraphAutoencoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train", "decode", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--decode-run", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--min-steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=600)
    parser.add_argument("--plateau-delta", type=float, default=.002)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--lr", type=float, default=.0004)
    parser.add_argument("--lr-warmup", type=int, default=400)
    parser.add_argument("--warm", type=int, default=16)
    parser.add_argument("--measure", type=int, default=24)
    parser.add_argument("--projection-budget-ms", type=float, default=10.)
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 16 if args.mode == "decode" else 128
    if (min(args.batch_size, args.steps, args.min_steps, args.eval_every, args.lr_warmup, args.patience,
            args.measure) < 1 or args.min_steps > args.steps or args.warm < 0 or args.lr <= 0
            or not 0. < args.plateau_delta < 1. or args.projection_budget_ms < 0
            or (args.mode == "decode") != (args.checkpoint is not None)
            or (args.mode == "evaluate") != (args.decode_run is not None)):
        parser.error("invalid gate budget or missing evaluation checkpoint")
    if not os.getenv("MLQ_JOB_ID") or (
        args.mode != "evaluate" and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("graph autoencoder requires a native BF16 GPU admitted under mlq and gpuscope")
    args.out = check_unsealed(args.out)
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        data = OracleGraphData()
        header = _source_header(data)
        if args.mode == "evaluate":
            evaluate(args, scope, data, header)
            return
        torch.manual_seed(SEED)
        autoencoder = GraphAutoencoder().cuda()
        if args.mode == "decode":
            decode(args, scope, data, autoencoder, header)
        else:
            fit(args, scope, data, autoencoder, header)


if __name__ == "__main__":
    main()
