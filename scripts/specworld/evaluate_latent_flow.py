"""Compare frozen latent flow conditions on a same-noise, signed locked V4 development panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import rdBase
from torch import nn

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.graph_autoencoder import GraphAutoencoder
from casmi.specworld.graph_projection import project_graph_result
from casmi.specworld.latent_flow import FlowCondition
from scripts.neuralms.train import batches_with_prefetch
from scripts.specworld.flow_data import FlowData
from scripts.specworld.flow_latent_cache import LatentStore, open_passed_gate
from scripts.specworld.train_graph_autoencoder import OracleGraphData
from scripts.specworld.train_stage1 import to_cuda

FORMAT = "casmi-specworld-gen-v2-locked-flow-development"
SEED = 2613
PANEL_SIZE = 768
DRAWS = 16
ARMS = ("oracle", "formula", "spectrum", "spectrum_analog")
TEACHER_ARM = "teacher_spectrum_analog"
GATE_STRATA = ("heavy_atom_band", "ring_band")
_WORKER = {}


def _key_order(key: str) -> bytes:
    return hashlib.blake2s(key.encode("ascii"), digest_size=8, person=b"spflowev").digest()


def _panel_digest(panel: pl.DataFrame) -> str:
    return hashlib.sha256(panel.rechunk().write_ipc(None).getbuffer()).hexdigest()


def _select_panel(locked, count=PANEL_SIZE):
    """Reserve one per observed stratum and allocate remaining slots proportionally."""
    if locked["owner"].n_unique() != locked.height or locked["key"].n_unique() != locked.height:
        raise ValueError("the registered flow panel requires one signed owner per metric key")
    strata = locked.sort(*GATE_STRATA).partition_by(GATE_STRATA)
    if len(strata) > count or count > locked.height:
        raise ValueError("the locked panel cannot meet its stratified quota")
    remaining = np.array([frame.height - 1 for frame in strata], dtype=np.int64)
    ideal = remaining * ((count - len(strata)) / max(int(remaining.sum()), 1))
    quota = 1 + ideal.astype(np.int64)
    # The stable descending remainder order uses the sorted strata as its tie-break.
    extra = np.argsort(-(ideal % 1), kind="stable")[:count - int(quota.sum())]
    quota[extra] += 1
    rows = []
    for frame, n in zip(strata, quota, strict=True):
        chosen = sorted(enumerate(frame["key"]), key=lambda item: (_key_order(item[1]), item[1]))[:n]
        rows.append(frame[[i for i, _ in chosen]].with_columns(
            stratum_owners=pl.lit(frame.height), stratum_sample=pl.lit(int(n)),
        ))
    return pl.concat(rows).sort("owner")


def _same_gate_graph_binding(original, current):
    if original == current:
        return True
    # The packed physics reader now receipts native sparse bond files. Gate 1
    # consumed the dense pair codes and already bound those files exactly.
    expanded = current.get("packed_physics", {})
    added = {"bond_feat.npy", "bond_off.npy", "bonds.npy"} - original.get("packed_physics", {}).keys()
    return original == (current | {"packed_physics": {name: sig for name, sig in expanded.items()
                                                      if name not in added}})


def _gate_panel(path, graph):
    path = check_unsealed(path)
    gate = json.loads(path.read_text())
    ledger = check_unsealed(path.with_name("held.parquet"))
    digest = receipt.file_digest(ledger)
    if (gate.get("gate", {}).get("passed") is not True or not _same_gate_graph_binding(gate["fit_binding"], graph.binding)
            or digest != gate["outputs"]["held_ledger"]):
        raise ValueError("development panel requires a passed, digest-bound Gate 1")
    locked = pl.read_parquet(ledger).filter(pl.col("gate_split") == "locked")
    members = graph.source.members[graph.locked].select(pl.col("mol_id").alias("owner"), "key")
    observed = locked.select("owner", "key").cast(members.schema)
    if not observed.sort("owner").equals(members.sort("owner")):
        raise ValueError("Gate 1 locked ledger disagrees with the current signed owners and keys")
    cols = ("owner", "key", "heavy_atoms", "cycle_rank", *GATE_STRATA, "charged", "aromatic")
    panel = _select_panel(locked.select(cols))
    return panel, {"gate": receipt.file_digest(path), "gate_held_ledger": digest}


class _Oracle(nn.Module):
    def __init__(self, autoencoder):
        super().__init__()
        self.autoencoder = autoencoder

    def forward(self, elements, formulas, latent):
        return self.autoencoder.decode(latent, elements, formulas)


class _Generated(nn.Module):
    def __init__(self, autoencoder, flow, trunk, arm, steps):
        super().__init__()
        self.autoencoder, self.flow, self.trunk = autoencoder, flow, trunk
        self.arm, self.steps = arm, steps

    def forward(self, elements, formulas, noise, *spectra):
        state = None
        if self.arm == "spectrum":
            state = self.trunk(SpecAnalogBatch(*spectra))
        elif self.arm in ("spectrum_analog", TEACHER_ARM):
            state = self.trunk(SpecAnalogBatch(*spectra[:-1], analog_adduct=spectra[-1]))
        condition = self.flow.condition(elements, formulas, state)
        repeated = FlowCondition(
            condition.slots.repeat_interleave(DRAWS, dim=0),
            condition.atom_valid.repeat_interleave(DRAWS, dim=0),
        )
        latent = self.flow.integrate(noise, repeated, steps=self.steps)
        return self.autoencoder.decode(latent, elements.repeat_interleave(DRAWS, dim=0),
                                       formulas.repeat_interleave(DRAWS, dim=0))


def _gpu_inputs(arm, elements, formulas, paired, batch):
    atom, formula = to_cuda((elements, formulas))
    if arm == "oracle":
        latent = to_cuda((paired,))[0]
        return atom.long(), formula, latent
    base = (atom.long(), formula, paired)
    if arm == "formula":
        return base
    spectra = batch.spectra[:8] if arm == "spectrum" else (*batch.spectra, batch.analog_adduct)
    return (*base, *to_cuda(spectra))


def _dynamic(arm, inputs):
    for tensor in inputs[:2]:
        torch._dynamo.maybe_mark_dynamic(tensor, 0)
    torch._dynamo.maybe_mark_dynamic(inputs[0], 1)
    torch._dynamo.maybe_mark_dynamic(inputs[2], 0)
    torch._dynamo.maybe_mark_dynamic(inputs[2], 1)
    for tensor in inputs[3:]:
        torch._dynamo.maybe_mark_dynamic(tensor, 0)
    for tensor in inputs[3:11]:
        torch._dynamo.maybe_mark_dynamic(tensor, 1)


def _bind_roles(panel, graph):
    """Map a narrow held-key panel back to the canonical V4 array indexing."""
    owners = graph.source.members["mol_id"].to_numpy()
    order = np.argsort(owners)
    found = np.searchsorted(owners[order], panel["owner"].to_numpy())
    if (found >= len(owners)).any():
        raise ValueError("development panel contains an unknown signed owner")
    positions = order[found]
    if (not np.array_equal(owners[positions], panel["owner"].to_numpy())
            or not np.array_equal(graph.atom_counts[positions], panel["heavy_atoms"].to_numpy())
            or not np.isin(positions, graph.locked).all()):
        raise ValueError("development panel was detached from its signed graph slots")
    return positions


def _load_models(args, data, store):
    from scripts.specworld.train_latent_flow import open_flow_checkpoint

    graph = data.graph_data
    payload, bindings = open_passed_gate(args.gate, args.autoencoder, graph)
    if store.manifest["inputs"] != bindings:
        raise ValueError("flow cache uses a different frozen decoder")
    autoencoder = GraphAutoencoder().cuda().eval().requires_grad_(False)
    autoencoder.load_state_dict(payload["model"])
    student, info = open_flow_checkpoint(args.student, data, store)
    if info.get("distilled") is not True:
        raise ValueError("the primary comparison needs a distilled one-field student checkpoint")
    student.eval()
    bindings |= {"student_checkpoint": receipt.file_digest(check_unsealed(args.student)),
                 "student_fit": receipt.file_digest(check_unsealed(args.student.with_name("train.json"))),
                 "latent_store": receipt.file_digest(store.receipt_path)}
    arms = {"oracle": (_Oracle(autoencoder), 1, 0)}
    for arm in ARMS[1:]:
        arms[arm] = (_Generated(autoencoder, student.flow, student.trunk, arm, 1), DRAWS, 1)
    if args.teacher is not None:
        teacher, info = open_flow_checkpoint(args.teacher, data, store)
        if info.get("distilled") is not False:
            raise ValueError("the diagnostic teacher arm needs a rectified-flow teacher")
        teacher.eval()
        arms[TEACHER_ARM] = (_Generated(autoencoder, teacher.flow, teacher.trunk, TEACHER_ARM, 4), DRAWS, 4)
        bindings["teacher_checkpoint"] = receipt.file_digest(check_unsealed(args.teacher))
        bindings["teacher_fit"] = receipt.file_digest(check_unsealed(args.teacher.with_name("train.json")))
    return arms, bindings


def _tape_len(atoms: int) -> int:
    return 5 * atoms * (atoms + 2)


@torch.inference_mode()
def decode(args, scope):
    graph = OracleGraphData()
    data = FlowData(graph_data=graph)
    store = LatentStore(args.latents, graph.binding)
    panel, gate_binding = _gate_panel(args.gate, graph)
    panel_digest = _panel_digest(panel)
    positions = _bind_roles(panel, graph)
    arms, inputs = _load_models(args, data, store)
    inputs |= gate_binding
    # Only the selected signed spectra/donor roles are materialized.
    stream = batches_with_prefetch(data.batches(args.batch_size, split="locked", owner_indices=positions))
    row_count = panel.height
    size = sum(map(_tape_len, panel["heavy_atoms"]))
    files = {arm: args.out / f"{arm}-logits.npy" for arm in arms}
    tapes = {arm: np.lib.format.open_memmap(files[arm], mode="w+", dtype=np.float32,
                                         shape=(size * draws,)) for arm, (_, draws, _) in arms.items()}
    compiled = {arm: torch.compile(module, dynamic=True, fullgraph=True) for arm, (module, _, _) in arms.items()}
    panel_rows = {r["owner"]: r for r in panel.iter_rows(named=True)}
    noise_rng = torch.Generator(device="cuda").manual_seed(SEED)
    warm_shapes = {arm: set() for arm in arms}
    roles, batch_timings = [], []
    cursor = 0
    rng_start = torch.cuda.Event(enable_timing=True)
    rng_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        while True:
            pack_start = time.perf_counter()
            batch = next(stream, None)
            if batch is None:
                break
            batch_id = len(batch_timings)
            spectrum_pack_ms = (time.perf_counter() - pack_start) * 1000
            elements, target = store.collate(batch.indices)
            b, width = elements.shape
            counts = np.count_nonzero(elements, axis=1)
            rng_start.record()
            noise = torch.randn(b * DRAWS, width, store.manifest["latent_dim"], device="cuda", generator=noise_rng)
            rng_end.record()
            rng_end.synchronize()
            costs = {}
            local_positions = np.r_[0, np.cumsum([_tape_len(n) for n in counts])]
            for arm, (_, draws, _) in arms.items():
                paired = target if arm == "oracle" else noise
                shape = (elements.shape, *(value.shape for value in batch.spectra)) if "spectrum" in arm else (
                    elements.shape,
                )
                run = compiled[arm]
                if shape not in warm_shapes[arm]:
                    inputs_gpu = _gpu_inputs(arm, elements, batch.formulas, paired, batch)
                    _dynamic(arm, inputs_gpu)
                    run(*inputs_gpu)
                    torch.cuda.synchronize()
                    warm_shapes[arm].add(shape)
                clock = time.perf_counter()
                inputs_gpu = _gpu_inputs(arm, elements, batch.formulas, paired, batch)
                _dynamic(arm, inputs_gpu)
                c, h, edge = (value.float().cpu().numpy() for value in run(*inputs_gpu))
                costs[arm] = (time.perf_counter() - clock) * 1000
                for i, n in enumerate(counts):
                    offset = (cursor + int(local_positions[i])) * draws
                    for d in range(draws):
                        lane = i * draws + d
                        for part in (c[lane, :n], h[lane, :n], edge[lane, :n, :n]):
                            tapes[arm][offset:offset + part.size] = part.ravel()
                            offset += part.size
            noise_ms = rng_start.elapsed_time(rng_end)
            donor_count = (batch.donor_scans >= 0).sum(axis=1)
            for i, idx in enumerate(batch.indices):
                owner = int(data.owners[idx])
                role = panel_rows.pop(owner)
                roles.append(role | {
                    "batch": batch_id, "offset": cursor + int(local_positions[i]),
                    "atoms": elements[i, :counts[i]].tolist(), "formula": batch.formulas[i].tolist(),
                    "query_scans": batch.query_scans[i].tolist(), "donor_scans": batch.donor_scans[i].tolist(),
                    "donors": int(donor_count[i]),
                })
            cursor += int(local_positions[-1])
            batch_timings.append({"batch": batch_id, "owners": b, "spectrum_pack_wait_ms": spectrum_pack_ms,
                                  "noise_ms": noise_ms, "neural_ms": costs})
    if panel_rows or len(roles) != row_count or cursor != size:
        raise ValueError("development draw tape omitted locked queries or gave a mismatched shape")
    for tape in tapes.values():
        tape.flush()
    role_path = args.out / "roles.parquet"
    pl.DataFrame(roles).write_parquet(role_path)
    ledger = {
        "format": FORMAT, "fit_binding": data.binding, "graph_binding": graph.binding,
        "source": receipt.source_digests(), "inputs": inputs, "seed": SEED,
        "arms": {arm: {"draws": draws, "field_evaluations": steps, "decoder_evaluations": 1}
                 for arm, (_, draws, steps) in arms.items()},
        "panel_digest": panel_digest, "owners": row_count,
        "projection_budget_ms": args.projection_budget_ms,
        "outputs": {"roles": receipt.file_digest(role_path),
                    **{arm: receipt.file_digest(path) for arm, path in files.items()}},
        "timing": {"batches": batch_timings, "gpu": torch.cuda.get_device_name(),
                   "wall_s_including_warmup_and_io": time.perf_counter() - began,
                   "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()},
        "scope": scope.report(),
    }
    receipt.write(args.out / "decode.json", ledger)
    print(json.dumps({"owners": row_count, "arms": ledger["arms"], "outputs": ledger["outputs"],
                      "wall_s": ledger["timing"]["wall_s_including_warmup_and_io"]}), flush=True)


def _worker_init(paths, draws, budget):
    _WORKER.update(tape={name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in paths.items()},
                   draws=draws, budget=budget, quiet=rdBase.BlockLogs())


def _project(role):
    result = {}
    atoms, formula = tuple(role["atoms"]), tuple(role["formula"])
    n, width = len(atoms), 5 * len(atoms)
    size = _tape_len(n)
    for arm, draws in _WORKER["draws"].items():
        start = role["offset"] * draws
        packed = _WORKER["tape"][arm][start:start + size * draws].reshape(draws, size)
        keys, status = [], []
        began = time.perf_counter()
        for lane in packed:
            charge, hydrogen = lane[:width].reshape(n, 5), lane[width:2 * width].reshape(n, 5)
            bond = lane[2 * width:].reshape(n, n, 5)
            projection = project_graph_result(atoms, formula, charge, hydrogen, bond, budget_s=_WORKER["budget"])
            keys.append(projection.drawing[2])
            status.append(projection.status)
        result[arm] = (keys, status, (time.perf_counter() - began) * 1000)
    return role["owner"], result, usage.process()


def _bounded_map(executor, rows, depth):
    """Retain only a small window of dynamically dispatched chemistry tasks."""
    pending = set()
    iterator = iter(rows)
    for _ in range(depth):
        if (row := next(iterator, None)) is not None:
            pending.add(executor.submit(_project, row))
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            yield future.result()
            if (row := next(iterator, None)) is not None:
                pending.add(executor.submit(_project, row))


def _read_bundle(args, graph, panel, gate_binding):
    root = check_unsealed(args.decode_run)
    path = check_unsealed(root / "decode.json")
    manifest = json.loads(path.read_text())
    if (manifest["format"] != FORMAT or manifest["graph_binding"] != graph.binding
            or manifest["panel_digest"] != _panel_digest(panel) or manifest["owners"] != panel.height
            or any(manifest["inputs"][key] != value for key, value in gate_binding.items())):
        raise ValueError("decode receipt references a different passed gate or locked panel")
    arms = list(ARMS)
    if TEACHER_ARM in manifest["arms"]:
        arms.append(TEACHER_ARM)
    if set(manifest["arms"]) != set(arms):
        raise ValueError("unexpected role in latent development dump")
    draws = {arm: (1 if arm == "oracle" else DRAWS) for arm in arms}
    files = {arm: check_unsealed(root / f"{arm}-logits.npy") for arm in arms}
    role_file = check_unsealed(root / "roles.parquet")
    for name, file in {"roles": role_file, **files}.items():
        if receipt.file_digest(file) != manifest["outputs"][name]:
            raise ValueError(f"latent development {name} changed after decode")
    roles = pl.read_parquet(role_file).sort("offset")
    if not roles.select(panel.columns).cast(panel.schema).sort("owner").equals(panel):
        raise ValueError("the latent development rows differ from the sealed locked panel")
    positions = _bind_roles(roles, graph)
    total = 0
    for record, index in zip(roles.iter_rows(named=True), positions, strict=True):
        atoms, formula = record["atoms"], record["formula"]
        n = record["heavy_atoms"]
        query_start = graph.scan_offsets[index]
        query_stop = min(graph.scan_offsets[index + 1], query_start + manifest["fit_binding"]["max_scans"])
        if (record["offset"] != total or len(atoms) != n
                or formula != graph.counts[index].tolist()
                or record["query_scans"] != graph.scan_positions[query_start:query_stop].tolist()):
            raise ValueError("latent decode rows have inconsistent slot offsets or V4 formulas")
        total += _tape_len(n)
    for arm, file in files.items():
        values = np.load(file, mmap_mode="r", allow_pickle=False)
        if values.dtype != np.float32 or values.shape != (total * draws[arm],):
            raise ValueError(f"{arm} compact logit extent differs from signed development roles")
        steps = 0 if arm == "oracle" else 4 if arm == TEACHER_ARM else 1
        if manifest["arms"][arm] != {"draws": draws[arm], "field_evaluations": steps, "decoder_evaluations": 1}:
            raise ValueError(f"{arm} evaluation budget changed")
    return manifest, receipt.file_digest(path), roles, draws, files


def _summarize(query):
    valid = query["valid_unique"].to_numpy() > 0
    hit = query["hit"].to_numpy()
    weight = query["stratum_owners"].to_numpy() / query["stratum_sample"].to_numpy()
    valid_draws, attempted = int(query["valid_draws"].sum()), int(query["draws"].sum())
    return {
        "owners": query.height, "hits": int(hit.sum()), "recall": float(hit.mean()),
        "stratum_weighted_recall": float(np.average(hit, weights=weight)),
        "valid_draws": valid_draws, "attempted_draws": attempted, "formula_valid_fraction": valid_draws / attempted,
        "valid_unique_mean": float(query["valid_unique"].mean()), "owners_with_any_valid": int(valid.sum()),
        "timeouts": int(query["timeouts"].sum()), "unsupported": int(query["unsupported"].sum()),
        "owners_with_nominated_donor": int((query["donors"] > 0).sum()),
        "serial_latency_mean_ms": float(query["serial_ms"].mean()),
        "serial_latency_p95_ms": float(query["serial_ms"].quantile(.95)),
    }


def _paired_hits(query, base, treatment, *, covered=False):
    if covered:
        query = query.filter(pl.col("donors") > 0)
    a, b = (query.filter(pl.col("arm") == arm)["hit"].to_numpy() for arm in (base, treatment))
    return {"owners": len(a), "baseline_hits": int(a.sum()), "treatment_hits": int(b.sum()),
            "rescued": int((b & ~a).sum()), "lost": int((a & ~b).sum()),
            "paired_recall_delta": float(b.mean() - a.mean()) if len(a) else None}


def evaluate(args, scope):
    graph = OracleGraphData()
    panel, gate_binding = _gate_panel(args.gate, graph)
    manifest, digest, roles, draws, tapes = _read_bundle(args, graph, panel, gate_binding)
    if args.projection_budget_ms != manifest["projection_budget_ms"]:
        raise ValueError("projection budget differs from the frozen decode recipe")
    worker_count = min(args.workers, grant())
    worker_stats = usage.Workers()
    per_owner = {row["owner"]: row for row in roles.iter_rows(named=True)}
    timings = manifest["timing"]["batches"]
    ensure_counts = {row["batch"]: row["len"] for row in roles.group_by("batch").len().iter_rows(named=True)}
    if (len(timings) != len(ensure_counts) or any(
        item["batch"] != i or item["owners"] != ensure_counts.get(i)
        or set(item["neural_ms"]) != set(draws) for i, item in enumerate(timings)
    )):
        raise ValueError("development timing batches differ from the signed row mapping")
    query_rows, draw_rows = [], []
    if worker_count == 1:
        stack = ExitStack()
        _worker_init(tapes, draws, args.projection_budget_ms / 1000)
        stack.callback(_WORKER.clear)
        computed = map(_project, per_owner.values())
    else:
        stack = ExitStack()
        executor = stack.enter_context(ProcessPoolExecutor(
            max_workers=worker_count, mp_context=mp.get_context("forkserver"), initializer=_worker_init,
            initargs=(tapes, draws, args.projection_budget_ms / 1000),
        ))
        computed = _bounded_map(executor, per_owner.values(), 2 * worker_count)
    with stack:
        for owner, outputs, measured in computed:
            worker_stats.add(measured)
            role = per_owner[owner]
            batch = timings[role["batch"]]
            for arm, (keys, status, project_ms) in outputs.items():
                unique = {key for key in keys if key}
                neural_ms = (batch["neural_ms"][arm] + (batch["noise_ms"] if arm != "oracle" else 0)) / batch["owners"]
                query_rows.append({
                    **{column: role[column] for column in panel.columns if column != "key"},
                    "arm": arm, "draws": draws[arm], "donors": role["donors"],
                    "valid_draws": sum(bool(key) for key in keys), "valid_unique": len(unique),
                    "hit": role["key"] in unique, "timeouts": status.count("timeout"),
                    "unsupported": status.count("unsupported"), "neural_ms": neural_ms,
                    "projection_ms": project_ms, "serial_ms": neural_ms + project_ms,
                })
                draw_rows.extend({"owner": owner, "arm": arm, "draw": i, "key": key, "status": state}
                                 for i, (key, state) in enumerate(zip(keys, status, strict=True)))
    query = pl.DataFrame(query_rows).sort("arm", "owner")
    sample = pl.DataFrame(draw_rows).sort("arm", "owner", "draw")
    if query.height != roles.height * len(draws) or sample.height != roles.height * sum(draws.values()):
        raise ValueError("chemistry read did not account for every locked query and attempted draw")
    summaries = {}
    for arm in draws:
        selected = query.filter(pl.col("arm") == arm)
        by_stratum = [
            {key: subset[key][0] for key in GATE_STRATA} | _summarize(subset)
            for subset in selected.partition_by(GATE_STRATA)
        ]
        charged_aromatic = [
            {"charged": subset["charged"][0], "aromatic": subset["aromatic"][0]} | _summarize(subset)
            for subset in selected.partition_by(["charged", "aromatic"])
        ]
        summaries[arm] = _summarize(selected) | {"strata": by_stratum, "charged_aromatic": charged_aromatic}
    paired = {
        "formula_to_spectrum": _paired_hits(query, "formula", "spectrum"),
        "spectrum_to_spectrum_analog": _paired_hits(query, "spectrum", "spectrum_analog"),
        "spectrum_to_spectrum_analog_donor_covered": _paired_hits(query, "spectrum", "spectrum_analog", covered=True),
    }
    paths = {"queries": args.out / "queries.parquet", "draws": args.out / "draws.parquet"}
    query.write_parquet(paths["queries"])
    sample.write_parquet(paths["draws"])
    report = {
        "format": FORMAT, "inputs": manifest["inputs"] | {"decode_receipt": digest},
        "outputs": {name: receipt.file_digest(path) for name, path in paths.items()},
        "panel_digest": manifest["panel_digest"], "arms": manifest["arms"], "development_only": True,
        "summary": summaries, "paired": paired, "projection_budget_ms": args.projection_budget_ms,
        "timing_scope": "per-query upload, trunk, flow and frozen decoder with paired RNG and logits download, plus CPU chemistry for every draw. Cold compilation, disk I/O and shared acquisition prep excluded.",
        "shared_spectrum_and_donor_pack_wait_ms_per_query": sum(b["spectrum_pack_wait_ms"] for b in timings) / roles.height,
        "scope": scope.report(), "workers": worker_stats.report(), "source": receipt.source_digests(),
    }
    receipt.write(args.out / "development.json", report)
    print(json.dumps({arm: {k: v for k, v in values.items() if k not in ("strata", "charged_aromatic")}
                      for arm, values in summaries.items()}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("decode", "evaluate"))
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latents", type=Path)
    parser.add_argument("--autoencoder", type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--decode-run", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--projection-budget-ms", type=float, default=10.)
    args = parser.parse_args(argv)
    if (min(args.batch_size, args.workers) < 1 or not np.isfinite(args.projection_budget_ms)
            or args.projection_budget_ms < 0):
        parser.error("expected a positive batch/worker count and finite nonnegative projection budget")
    if args.mode == "decode":
        if not (args.latents and args.autoencoder and args.student) or args.decode_run is not None:
            parser.error("decode needs --latents, --autoencoder and --student")
    elif args.decode_run is None or any((args.latents, args.autoencoder, args.student, args.teacher)):
        parser.error("evaluate needs --decode-run")
    if not os.getenv("MLQ_JOB_ID") or (args.mode == "decode" and not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("admit the decode through gpuscope and the chemistry read through cpujob")
    args.out = check_unsealed(args.out)
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        (decode if args.mode == "decode" else evaluate)(args, scope)


if __name__ == "__main__":
    main()
