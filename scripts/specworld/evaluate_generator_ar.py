"""Run the locked V4 conditioning ladder, then freeze and compare blind AR samples."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.specrefine.eval import paired_difference, resolve_draws, round_robin
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.forward.refit import signed
from casmi.inverse.annotate import formula_counts
from casmi.spectra import SpectrumStore
from casmi.specworld.contracts import MolState, SpecAnalogBatch, SpecAnalogState
from casmi.specworld.data import check_unsealed
from casmi.specworld.generator import GeneratorRollout
from casmi.specworld.generator_ar_decode import sampler_scope
from scripts.aligned.stage1_guided_decode import NP500_SPECTRA
from scripts.specworld.analog_stage1 import BANK, V4_CORPUS
from scripts.specworld.evaluate_generator import EDITOR_PREPARATION, LEDGER, Query, _storage_inputs
from scripts.specworld.evaluate_latent_flow import _bind_roles, _gate_panel, _panel_digest
from scripts.specworld.rollouts_ar import DRAWS, SEED, parquet_writer, read_run, write_draws
from scripts.specworld.train_editor import PANELS, PREFIXES, blind_panel, blind_truth
from scripts.specworld.train_stage1 import spectrum_arrays, to_cuda

LOCKED_GATE = Path("data/tmp/specworld_gen_v2_20261127/gate/gate.json")
DEV_FORMAT = "casmi-specworld-gen-ar-locked-development-v1"
BLIND_FORMAT = "casmi-specworld-gen-ar-blind-v1"
DEV_STAMP = "locked-report.json"
BLIND_STAMP = "blind-draw-receipt.json"
SHORT_LEDGER = "timed-16-draws.parquet"
BUDGET_FORMAT = "casmi-specworld-gen-ar-supplementary-budget-v1"
BUDGET_STAMP = "budget-report.json"
EXTRA_DRAW_BUDGETS = (8, 32)
V5_TIMING_FORMAT = "casmi-specworld-gen-ar-v5-timing-v1"
ARMS = ("formula", "spectrum", "spectrum_substructure", "full")
DRAW_STATUS = ("completed", "parse_valid", "formula_valid")
DONORS = 3
T4_ESTIMATE_MULTIPLIER = 12
ARCHIVE = {"w1": "eval", "np500": "np500", "z_np": "clean_z"}


@dataclass(frozen=True)
class ServingRole:
    qid: int
    scans: tuple[int, ...]
    formulas: tuple[str, ...]
    donor_rows: tuple[int, ...]
    donor_scans: tuple[int, ...]


def _blank(rows, draws):
    return GeneratorRollout(
        [[""] * draws for _ in range(rows)], [[""] * draws for _ in range(rows)],
        [[""] * draws for _ in range(rows)], np.full((rows, draws), -1, dtype=np.int64),
        **{name: np.zeros((rows, draws), dtype=np.bool_) for name in DRAW_STATUS},
    )


def _place(out, rollout, rows, destinations, rank):
    for j, i in enumerate(rows):
        for source, sink in ((rollout.keys, out.keys), (rollout.ik14, out.ik14), (rollout.smiles, out.smiles)):
            for position, value in zip(destinations, source[j], strict=True):
                sink[i][position] = value
        out.formula_ids[i, destinations] = rank
    for name in DRAW_STATUS:
        status = getattr(rollout, name)
        if status is None:
            raise ValueError(f"AR decoder omitted the {name} diagnostic")
        getattr(out, name)[np.ix_(rows, destinations)] = status


def _scan_roles(data, indices, queries):
    """Use the same held-key and copy-closed donor projection as fit."""
    if not len(indices):
        return []
    flow = data.flow
    from scripts.specworld.flow_data import _pick_donors

    primary = np.asarray([q.scans[0] for q in queries], dtype=np.int64)
    donor_scans = _pick_donors(
        indices, flow.raw.adduct_id[primary], flow.bank.to_pack, flow.to_fit, flow.bank.neighbors,
        flow.bank.similarity[:, :, 0], flow.bank.by_adduct, flow.key_ids, flow.root_offsets,
        flow.key_copy_roots, DONORS,
    )
    donor_positions = flow.scan_member[np.maximum(donor_scans, 0)]
    donor_positions[donor_scans < 0] = -1
    donor_rows = np.where(donor_positions >= 0, flow.rows[np.maximum(donor_positions, 0)], -1)
    return [
        ServingRole(q.qid, q.scans, q.formulas, tuple(rows), tuple(scans))
        for q, rows, scans in zip(queries, donor_rows.tolist(), donor_scans.tolist(), strict=True)
    ]


def training_contexts(provider, rows):
    data = provider.data
    members = data.source.members
    owner_to_idx = {owner: i for i, owner in enumerate(members["mol_id"])}
    indices = []
    for owner, split, scans, formula, key in rows.select("owner", "split", "scans", "formula", "key").iter_rows():
        idx = owner_to_idx[owner]
        signed_member = members.row(idx, named=True)
        if (not scans or signed_member["key"] != key or signed_member["formula"] != formula
                or set(scans) - set(signed_member["spectra"])):
            raise ValueError(f"{split}/{owner}: rollout acquisition differs from signed V4 roles")
        indices.append(idx)
    queries = [Query(q, tuple(s), (f,)) for q, s, f in rows.select("qid", "scans", "formula").iter_rows()]
    return _scan_roles(data, np.asarray(indices), queries)


def _locked_roles(provider, gate):
    data = provider.data
    graph = data.graph
    recorded = json.loads(gate.read_text())["fit_binding"]
    live = graph.binding
    additions = set(live["packed_physics"]) - set(recorded["packed_physics"])
    # The earlier oracle receipt omits the three explicit bonds arrays. The
    # current graph source verifies those arrays independently at open.
    if additions == {"bonds.npy", "bond_off.npy", "bond_feat.npy"}:
        graph = copy(graph)
        graph.binding = live | {"packed_physics": {
            k: v for k, v in live["packed_physics"].items() if k not in additions
        }}
    panel, binding = _gate_panel(gate, graph)
    indices = _bind_roles(panel, data.graph)
    source = data.source.members
    queries = [
        Query(r["mol_id"], tuple(r["spectra"][:provider.max_scans]), (r["formula"],))
        for r in source[indices].iter_rows(named=True)
    ]
    if [q.qid for q in queries] != panel["owner"].to_list():
        raise ValueError("locked AR inputs disagree with the development gate")
    roles = _scan_roles(data, indices, queries)
    fit_view = provider.conditioning.scan_ids[data.host["views"][0, indices]]
    fit_donors = provider.conditioning.scan_ids[data.host["donors"][0, indices]]
    for view, dons, role in zip(fit_view, fit_donors, roles, strict=True):
        if tuple(view[view >= 0]) != role.scans or tuple(dons) != role.donor_scans:
            raise ValueError(f"locked query {role.qid} differs from the resident signed acquisition or K3 donor tape")
    return roles, panel, binding


def _query_archive_ids(name, queries, input_paths):
    if name != "w1":
        return {q.qid: q.qid for q in queries}
    from casmi.queries import read_queries

    owners = read_queries(check_unsealed(input_paths["query_roster"])).select("qid", "mol_id")
    owners = owners.filter(pl.col("qid").is_in([q.qid for q in queries]))
    writer = pl.read_parquet(check_unsealed(input_paths["sft_pack_queries"]), columns=["qid", "mol_id", "set"])
    writer = writer.filter(set="eval").select("mol_id", writer_qid="qid").cast({"mol_id": owners.schema["mol_id"]})
    joined = owners.join(writer, on="mol_id", validate="1:1")
    if joined.height != len(queries):
        raise ValueError("W1 analog archive does not cover the frozen query owner crosswalk")
    return dict(joined.select("qid", "writer_qid").iter_rows())


def _held_analog_slots(flow, store, query, nominations):
    rows, scans = [-1] * DONORS, [-1] * DONORS
    if not query.scans:
        return tuple(rows), tuple(scans)
    primary = query.scans[0]
    primary_adduct = store.adduct_id[primary]
    if primary_adduct < 0:
        return tuple(rows), tuple(scans)
    adduct = flow.vocab.get(store.adducts.names[primary_adduct], -1)
    if adduct < 0:
        return tuple(rows), tuple(scans)
    local = store.path.resolve() == flow.raw.path.resolve()
    query_groups = set(flow.bank.roots[list(query.scans)]) - {-1} if local else set()
    query_owners = set(store.mol_id[list(query.scans)]) if local else set()
    positions = set()
    target = 0
    for writer in nominations:
        if not 0 <= writer < len(flow.to_fit):
            continue
        owner = flow.to_fit[writer]
        if owner < 0 or flow.owners[owner] in query_owners:
            continue
        key = flow.key_ids[owner]
        if key in positions:
            continue
        start, end = flow.root_offsets[key:key + 2]
        if query_groups.intersection(flow.key_copy_roots[start:end]):
            continue
        scan = flow.bank.by_adduct[owner, adduct]
        if scan < 0:
            continue
        positions.add(key)
        rows[target], scans[target] = int(flow.rows[owner]), int(scan)
        target += 1
        if target == DONORS:
            break
    return tuple(rows), tuple(scans)


def _blind_roles(provider, name):
    queries, _, _, paths = blind_panel(name)
    store = provider.np500 if name == "np500" else provider.data.source.raw
    flow = provider.data.flow
    archive = check_unsealed(BANK / f"eval_analogs/{ARCHIVE[name]}.parquet")
    ids = _query_archive_ids(name, queries, paths)
    matched = pl.scan_parquet(archive).filter(pl.col("qid").is_in(list(ids.values()))).select("qid", "nb_mol").collect()
    if matched["qid"].n_unique() != matched.height:
        raise ValueError(f"{name}: a query occurs twice in the frozen analog nominations")
    nominations = dict(matched.iter_rows())
    roles = [
        ServingRole(q.qid, q.scans[:provider.max_scans], q.formulas,
                    *_held_analog_slots(flow, store, q, nominations.get(ids[q.qid], ())))
        for q in queries
    ]
    return roles, store, {f"{name}_{k}": v for k, v in (paths | {"analog_nominations": archive}).items()}


class _ServingConditioner:
    def __init__(self, data, model, scan_ids):
        self.data, self.model, self.scan_ids = data, model, scan_ids

    def _resident_scan(self, physical):
        i = np.searchsorted(self.scan_ids, physical).clip(max=len(self.scan_ids) - 1)
        return np.where(self.scan_ids[i] == physical, i, 0).astype(np.int32)

    def inputs(self, store, roles, *, analogs):
        from scripts.specworld.generator_ar_data import packed_analog_features
        from scripts.specworld.pack_substructure_v2 import PEAKS, SCANS

        data, flow = self.data, self.data.flow
        scan_rows = np.asarray([q.donor_scans for q in roles], dtype=np.int64)
        if not analogs:
            scan_rows.fill(-1)
        donor_scan = self._resident_scan(scan_rows)
        if np.any((scan_rows >= 0) & (donor_scan == 0)):
            raise ValueError("analog acquisition is absent from the signed resident bank")
        physical = np.full((len(roles), SCANS), -1, np.int64)
        for i, role in enumerate(roles):
            physical[i, :len(role.scans)] = role.scans
        local_store = store.path.resolve() == flow.raw.path.resolve()
        views = self._resident_scan(physical) if local_store else np.zeros_like(physical, dtype=np.int32)
        spec, bits = data.resident_query(*to_cuda((views, donor_scan)))
        if not local_store or np.any((physical >= 0) & (views == 0)):
            # Held blind spectra are outside the signed fit bank. Use only their registered acquisition rows.
            query = spectrum_arrays(store, [q.scans for q in roles], data.vocab, max_scans=SCANS, max_peaks=PEAKS)
            spec = SpecAnalogBatch(
                *to_cuda(query), spec.analog_peak_mz, spec.analog_peak_int, spec.analog_pmz, spec.analog_valid,
                analog_adduct=spec.analog_adduct,
            )
        if not analogs:
            return spec, bits, None

        positions = flow.scan_member[np.maximum(scan_rows, 0)]
        graph = data.graph
        rows = np.asarray([q.donor_rows for q in roles], dtype=np.int64)
        valid = scan_rows >= 0
        if np.any(valid & ((positions < 0) | (rows != flow.rows[np.maximum(positions, 0)]))):
            raise ValueError("analog drawing and physical acquisition disagree")
        slots = rows[valid]
        offsets = graph.atom_offsets
        lengths = offsets[slots + 1] - offsets[slots]
        width = max(1, int(lengths.max(initial=0)))
        dims = (*scan_rows.shape, width)
        atom = np.zeros((*dims, graph.atom.shape[-1]), dtype=graph.atom.dtype)
        pair = np.zeros((*dims, width), dtype=graph.code.dtype)
        mask = np.zeros(dims, dtype=np.bool_)
        for (i, j), row, size in zip(np.argwhere(valid), slots, lengths, strict=True):
            a, z = offsets[row:row + 2]
            u, v = graph.code_offsets[row:row + 2]
            atom[i, j, :size] = graph.atom[a:z]
            pair[i, j, :size, :size] = graph.code[u:v].reshape(size, size)
            mask[i, j, :size] = True
        features, code, atom_mask = to_cuda((atom, pair, mask))
        features = packed_analog_features(features, code, atom_mask)
        # The generator only consumes native atom memory and both support masks.
        b, k = scan_rows.shape
        h_mol = features.sum(-2) / atom_mask.sum(-1, keepdim=True).clamp_min(1)
        molecule = MolState(features, h_mol, features.new_empty(b, k, 0, 0), atom_mask, spec.analog_valid,
                            torch.full((b, k), -1, device=data.device, dtype=torch.long),
                            torch.empty((*dims, 0), device=data.device, dtype=torch.long))
        return spec, bits, molecule

    def encode_spectrum(self, spec):
        return self.model(spec)

    def posterior(self, state, spec, counts, bits):
        from scripts.specworld.generator_ar_data import condition_posterior

        return condition_posterior(self.model, state, spec, counts, bits)


    def no_spectrum(self, queries):
        cfg = self.model.cfg
        query = torch.zeros((queries, cfg.d_model), device=self.data.device)
        peak = query[:, None, :]
        mass = query[:, :1]
        valid = torch.zeros_like(mass, dtype=torch.bool)
        return SpecAnalogState(peak, query, peak[..., :cfg.d_slot], peak[..., :4], valid, mass, mass, mass[:, 0])


def _open_conditioner(metadata, device):
    from scripts.specworld.generator_ar_data import FIT_BANK, GeneratorARData, _mmap, load_conditioner

    roles = check_unsealed(Path(metadata["roles"]))
    manifest = signed(check_unsealed(roles / "roles.json"), metadata["roles_digest"])
    path = signed(check_unsealed(Path(metadata["path"])), metadata["digest"])
    data = GeneratorARData(roles, atoms=False, tokens=False, device=device)
    scan_ids = _mmap(FIT_BANK, "scan_ids", data.bank_meta)
    return data, _ServingConditioner(data, load_conditioner(path, data, device), scan_ids), {
        "ar_roles": manifest, "ar_conditioner": path,
    }


class ARServing:
    """Common serving adapter for signed development, training rollouts and blind queries."""

    def __init__(self, data, model, conditioning, *, device, dtype, inputs, fit_binding, max_scans, blocked_keys):
        self.data, self.model, self.conditioning = data, model, conditioning
        self.device, self.dtype, self.inputs = device, dtype, inputs
        self.fit_binding, self.max_scans, self.blocked_keys = fit_binding, max_scans, blocked_keys
        self.np500 = None

    @classmethod
    def open(cls, checkpoint, *, dtype):
        from casmi.specworld.generator_ar import AutoregressiveGenerator

        checkpoint = check_unsealed(checkpoint)
        fit_path = check_unsealed(checkpoint.with_name("train.json"))
        proof = json.loads(fit_path.read_text())
        signed(checkpoint, proof["outputs"]["generator_checkpoint"])
        if proof.get("plateau_reached") is not True:
            raise ValueError("AR evaluation requires the preregistered held-loss plateau")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        device = torch.device("cuda")
        data, conditioner, artifacts = _open_conditioner(payload["conditioner"], device)
        if payload["fit_binding"] != data.binding or proof["fit_binding"] != data.binding:
            raise ValueError("AR checkpoint does not match the live signed fit and donor roles")
        model = AutoregressiveGenerator(**payload["decoder"]).to(device=device, dtype=dtype).eval().requires_grad_(False)
        model.load_state_dict(payload["model"])
        corpus = signed(check_unsealed(V4_CORPUS / "manifest.json"), data.source.binding["corpus"])
        manifest = json.loads(corpus.read_text())
        blocked = signed(check_unsealed(corpus.with_name("blocked-keys.parquet")),
                         manifest["outputs"]["blocked-keys.parquet"])
        keys = frozenset(pl.read_parquet(blocked, columns=["metric_key"])["metric_key"])
        inputs = {
            "generator_checkpoint": checkpoint, "generator_fit": fit_path, "v4_corpus": corpus,
            "blocked_keys": blocked, "corpus_peaks": _storage_inputs(data.source.raw),
            **artifacts,
        }
        return cls(data, model, conditioner, device=device, dtype=dtype, inputs=inputs,
                   fit_binding=data.binding, max_scans=payload["max_scans"], blocked_keys=keys)

    def sample(self, roles, draws, generator, *, arm="full", store=None):
        if arm not in ARMS or draws <= 0 or not roles:
            raise ValueError("invalid AR serving arm, draw count or query list")
        store = self.data.source.raw if store is None else store
        outputs = _blank(len(roles), draws)
        groups = {}
        for i, role in enumerate(roles):
            if role.scans and role.formulas:
                groups.setdefault(len(role.formulas), []).append(i)
        with torch.autocast("cuda", dtype=self.dtype):
            for count, rows in groups.items():
                group = [roles[i] for i in rows]
                if arm == "formula":
                    state = self.conditioning.no_spectrum(len(group))
                    spectra = donor_bits = analog = None
                else:
                    spectra, donor_bits, analog = self.conditioning.inputs(store, group, analogs=arm == "full")
                    state = self.conditioning.encode_spectrum(spectra)
                for rank in range(min(count, draws)):
                    formulas = [role.formulas[rank] for role in group]
                    counts = torch.as_tensor(formula_counts(formulas), device=self.device)
                    if arm in ("spectrum_substructure", "full"):
                        posterior = self.conditioning.posterior(state, spectra, counts, donor_bits)
                    else:
                        posterior = torch.zeros((len(group), 8192), device=self.device)
                    places = np.arange(rank, draws, count)
                    rollout = self.model.sample(state, posterior, analog, [(f,) for f in formulas],
                                                draws=len(places), generator=generator, dtype=self.dtype)
                    _place(outputs, rollout, rows, places, rank)
        return outputs


def _sample_split(provider, writer, roles, *, name, draws, arm, store, batch_size, seed):
    rng = torch.Generator(device=provider.device).manual_seed(seed)
    start_cuda = torch.cuda.Event(enable_timing=True)
    end_cuda = torch.cuda.Event(enable_timing=True)
    count = wall = cuda = output_ms = warm_count = warm_ms = capture_count = capture_ms = 0
    began = time.perf_counter()
    status = dict.fromkeys(DRAW_STATUS, 0)
    with sampler_scope(provider.model):
        for part in batched(roles, batch_size):
            before = {id(value) for value in getattr(provider.model, "_samplers", {}).values()}
            start = time.perf_counter()
            start_cuda.record()
            try:
                rollout = provider.sample(part, draws, rng, arm=arm, store=store)
                end_cuda.record()
                end_cuda.synchronize()
            except torch.AcceleratorError as error:
                error.add_note(f"{name}/{arm}, {draws} draws, queries {[role.qid for role in part]}")
                raise
            elapsed = (time.perf_counter() - start) * 1000
            wall += elapsed
            cuda += start_cuda.elapsed_time(end_cuda)
            count += len(part)
            after = {id(value) for value in getattr(provider.model, "_samplers", {}).values()}
            if after - before:
                capture_count += len(part)
                capture_ms += elapsed
            else:
                warm_count += len(part)
                warm_ms += elapsed
            for flag in status:
                status[flag] += int(getattr(rollout, flag).sum())
            if writer is not None:
                writing = time.perf_counter()
                write_draws(writer, name, [Query(q.qid, q.scans, q.formulas) for q in part], rollout, draws=draws)
                output_ms += (time.perf_counter() - writing) * 1000
    setup_and_run = (time.perf_counter() - began) * 1000 - output_ms
    return {
        "queries": count, "wall_mean_ms": wall / count, "cuda_stream_span_mean_ms": cuda / count,
        "panel_wall_mean_ms": setup_and_run / count, "wall_total_ms": wall,
        "warm_queries": warm_count, "capture_queries": capture_count,
        "warm_wall_mean_ms": warm_ms / warm_count if warm_count else None,
        "capture_wall_mean_ms": capture_ms / capture_count if capture_count else None,
        **{f"{flag}_rate": n / (count * draws) for flag, n in status.items()},
    }


def _matrix(frame, name, qids, draws):
    frame = frame.filter(pl.col("split") == name).sort("qid", "draw")
    if not np.array_equal(frame["qid"], np.repeat(qids, draws)) or not np.array_equal(
        frame["draw"], np.tile(np.arange(draws), len(qids)),
    ):
        raise ValueError(f"{name}: draw tape differs from the signed query roster")
    return np.asarray(frame["key"].fill_null("").to_list(), dtype="U14").reshape(len(qids), draws)


def unique_prefix(keys, cap):
    """First cap metric keys in order, ignoring invalid and repeated draws."""
    return [tuple(dict.fromkeys(row[row != ""]))[:cap] for row in keys]


def _validity(keys):
    return {
        "keyed_valid_rate": float((keys != "").mean()),
        "mean_unique_valid": float(np.mean([len(set(row) - {""}) for row in keys])),
    }


@torch.inference_mode()
def development(args, out, scope):
    provider = ARServing.open(args.checkpoint, dtype=torch.bfloat16)
    gate = check_unsealed(args.gate)
    roles, panel, binding = _locked_roles(provider, gate)
    ledger = out / LEDGER
    timing = {}
    with parquet_writer(ledger) as writer:
        for arm in ARMS:
            timing[arm] = _sample_split(provider, writer, roles, name=arm, draws=16, arm=arm, store=None,
                                        batch_size=args.batch_size, seed=SEED)
    tape = pl.read_parquet(ledger)
    truth = np.asarray(panel["key"].to_list(), dtype="U14")
    metrics = {}
    for arm in ARMS:
        keys = _matrix(tape, arm, panel["owner"].to_numpy(), 16)
        metrics[arm] = _validity(keys) | {f"{flag}_rate": timing[arm][f"{flag}_rate"] for flag in DRAW_STATUS} | {
            "exact_hits_at_16": int((keys == truth[:, None]).any(-1).sum()),
        }
    proof = receipt.receipt(provider.inputs | {"locked_gate": gate, "locked_gate_ledger": gate.with_name("held.parquet")},
                            {"format": DEV_FORMAT, "draws": 16, "arms": ARMS, "fit_binding": provider.fit_binding})
    proof.update(locked_binding=binding, panel_digest=_panel_digest(panel), metrics=metrics, timing=timing,
                 outputs={"locked_draws": receipt.file_digest(ledger)}, scope=scope.report())
    receipt.write(out / DEV_STAMP, proof)
    print(json.dumps(metrics, indent=2), flush=True)


@torch.inference_mode()
def fp16(args, out, scope):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    provider = ARServing.open(args.checkpoint, dtype=torch.float16)
    gate = check_unsealed(args.gate)
    roles, panel, _ = _locked_roles(provider, gate)
    # Spread the accepted fixed sample over the full locked owner order.
    take = np.linspace(0, len(roles) - 1, 128, dtype=np.int64)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        timing = _sample_split(
            provider, None, [roles[i] for i in take], name="locked-fp16", draws=DRAWS, arm="full",
            store=None, batch_size=args.batch_size, seed=SEED,
        )
    proof = receipt.receipt(provider.inputs | {"locked_gate": gate, "locked_gate_ledger": gate.with_name("held.parquet")},
                            {"draws": DRAWS, "seed": SEED, "precision": "fp16", "batch_size": args.batch_size,
                             "scale": T4_ESTIMATE_MULTIPLIER, "rows": take.tolist()})
    proof.update(
        gpu=torch.cuda.get_device_name(), panel_digest=_panel_digest(panel), timing=timing,
        fp16_estimated_t4_400_query_seconds=400 * timing["wall_mean_ms"] * T4_ESTIMATE_MULTIPLIER / 1000,
        peak_vram_bytes=torch.cuda.max_memory_reserved(), scope=scope.report(),
    )
    receipt.write(out / "fp16-report.json", proof)
    print(json.dumps(timing, indent=2), flush=True)


@torch.inference_mode()
def blind(args, out, scope):
    dev_path, _, dev = read_run(args.dev_run, DEV_STAMP, "locked_draws")
    provider = ARServing.open(args.checkpoint, dtype=torch.bfloat16)
    if (dev["config"]["format"] != DEV_FORMAT or tuple(dev["config"]["arms"]) != ARMS
            or dev["config"]["fit_binding"] != provider.fit_binding
            or dev["inputs"]["generator_checkpoint"] != receipt.file_digest(provider.inputs["generator_checkpoint"])):
        raise ValueError("blind sampling requires the completed locked V4 ladder on the exact same checkpoint")
    provider.np500 = SpectrumStore(check_unsealed(NP500_SPECTRA))
    inputs = provider.inputs | {"locked_result": dev_path, "np500_peaks": _storage_inputs(provider.np500)}
    timings = {}
    ledger, short = out / LEDGER, out / SHORT_LEDGER
    with ExitStack() as stack:
        writers = {budget: stack.enter_context(parquet_writer(path))
                   for budget, path in zip(PREFIXES, (short, ledger), strict=True)}
        for panel in PANELS:
            start = time.perf_counter()
            roles, store, bound = _blind_roles(provider, panel)
            acquisition_ms = (time.perf_counter() - start) * 1000 / len(roles)
            inputs |= bound
            timings[panel] = {}
            for budget in PREFIXES:
                timing = _sample_split(provider, writers[budget], roles, name=panel, draws=budget, arm="full",
                                       store=store, batch_size=args.batch_size, seed=SEED)
                timing["panel_wall_mean_ms"] += acquisition_ms
                timing["prompt_setup_ms"] = acquisition_ms
                timings[panel][budget] = timing
    proof = receipt.receipt(inputs, {
        "format": BLIND_FORMAT, "draws": DRAWS, "seed": SEED, "fit_binding": provider.fit_binding,
        "precision": "bf16", "analog_limit": DONORS, "batch_size": args.batch_size,
    })
    proof.update(timing=timings, gpu=torch.cuda.get_device_name(), peak_vram_bytes=torch.cuda.max_memory_reserved(),
                 outputs={"blind_draws": receipt.file_digest(ledger), "timed_16_draws": receipt.file_digest(short)},
                 scope=scope.report())
    receipt.write(out / BLIND_STAMP, proof)
    print(json.dumps(timings, indent=2), flush=True)


@torch.inference_mode()
def budget(args, out, scope):
    blind_stamp, blind_tape, proof = read_run(args.blind_run, BLIND_STAMP, "blind_draws")
    provider = ARServing.open(args.checkpoint, dtype=torch.bfloat16)
    if (proof["config"]["format"] != BLIND_FORMAT or proof["config"]["fit_binding"] != provider.fit_binding
            or proof["inputs"]["generator_checkpoint"] != receipt.file_digest(args.checkpoint)
            or proof["config"]["batch_size"] != args.batch_size):
        raise ValueError("budget replay must match the frozen blind checkpoint and query width")
    provider.np500 = SpectrumStore(check_unsealed(NP500_SPECTRA))
    paths = {count: out / f"budget-{count}.parquet" for count in EXTRA_DRAW_BUDGETS}
    timing = {}
    with ExitStack() as stack:
        writers = {count: stack.enter_context(parquet_writer(path)) for count, path in paths.items()}
        for name in PANELS:
            start = time.perf_counter()
            roles, store, bound = _blind_roles(provider, name)
            if any(receipt.file_digest(path) != proof["inputs"][role] for role, path in bound.items()):
                raise ValueError(f"{name}: the supplementary draw budget has different query roles")
            prompt_ms = (time.perf_counter() - start) * 1000 / len(roles)
            timing[name] = {}
            for count, writer in writers.items():
                sample = _sample_split(provider, writer, roles, name=name, draws=count, arm="full",
                                       store=store, batch_size=args.batch_size, seed=SEED)
                sample["prompt_setup_ms"] = prompt_ms
                sample["panel_wall_mean_ms"] += prompt_ms
                timing[name][count] = sample
            print(json.dumps({name: timing[name]}), flush=True)
    stamp = receipt.receipt(provider.inputs | {"ar_blind_receipt": blind_stamp, "ar_blind_tape": blind_tape},
                            {"format": BUDGET_FORMAT, "draws": EXTRA_DRAW_BUDGETS})
    stamp.update(timing=timing, gpu=torch.cuda.get_device_name(), scope=scope.report(),
                 outputs={str(count): receipt.file_digest(path) for count, path in paths.items()})
    receipt.write(out / BUDGET_STAMP, stamp)


def _v5_keys(name, qids, tape_path):
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.specrefine.admission import PACK
    from scripts.aligned.w1_c3_rescue import TOP3_SLICES

    pack = WriterPack(PACK)
    w1 = name == "w1"
    with np.load(check_unsealed(tape_path), allow_pickle=w1) as tape:
        identifiers = {int(q): i for i, q in enumerate(tape["qids"])}
        take = [identifiers[q] for q in qids]
        order = round_robin(TOP3_SLICES, int(tape["draws_per_slice"]), DRAWS) if w1 else np.arange(DRAWS)
        ids = tape["ids"][np.ix_(take, order)]
        done = tape["done"][np.ix_(take, order)]
        ids[~done] = pack.vocab.pad
        routes = order // int(tape["draws_per_slice"]) if w1 else tape["routes"][order]
        formulas = tape["slice_formula_strs" if w1 else "formulas"].astype(str)[np.ix_(routes, take)].T
    idx, records = resolve_draws(pack.vocab, ids, grant())
    parsed = np.asarray([bool(row[2]) for row in records])[idx] & done
    actual = formula_counts([row[2] for row in records])[idx]
    expected = formula_counts(formulas.ravel().tolist()).reshape(actual.shape)
    formula_ok = (actual == expected).all(-1) & parsed
    keys = np.asarray([row[0] for row in records], dtype="U14")[idx]
    keys[~formula_ok] = ""
    return keys, parsed


def _comparison(v5, ar, truth, rng):
    def exact(rows):
        return np.array([t in keys for t, keys in zip(truth, rows, strict=True)])

    report = {}
    for cap in PREFIXES:
        report[f"equal_unique_k_{cap}"] = paired_difference(
            exact(unique_prefix(v5, cap)), exact(unique_prefix(ar, cap)), rng,
        )
        report[f"equal_draws_{cap}"] = paired_difference(
            (v5[:, :cap] == truth[:, None]).any(-1), (ar[:, :cap] == truth[:, None]).any(-1), rng,
        )
    return report


def _off_menu(name, queries, ar, truth, editor):
    menus = editor.filter(pl.col("panel") == name)
    expected = {q.qid: (list(q.scans), list(q.formulas)) for q in queries}
    observed = {q: (scans, formulas) for q, scans, formulas in menus.select("qid", "scans", "formulas").iter_rows()}
    if observed != expected or len(observed) != menus.height:
        raise ValueError(f"{name}: the graft menu addresses different blind prompts")
    lookup = {q: set(seed) | set(actions) for q, seed, actions in menus.select(
        "qid", "seed_keys", "action_keys",
    ).iter_rows()}
    outside = [{k for k in row if k and k not in lookup[q.qid]} for row, q in zip(ar, queries, strict=True)]
    exact = {}
    for cap in PREFIXES:
        exact[str(cap)] = sum(
            t in keys and t not in lookup[q.qid]
            for t, keys, q in zip(truth, unique_prefix(ar, cap), queries, strict=True)
        )
    return {
        "queries_with_off_menu_candidate": sum(bool(keys) for keys in outside),
        "mean_unique_off_menu_keys": float(np.mean([len(keys) for keys in outside])),
        "exact_hits_outside_menu": exact,
    }


def _latency_comparison(v5, ar, truth, rng, v5_timing, ar_timing):
    result = {}
    for cap in PREFIXES:
        budget = v5_timing.get(str(cap))
        if budget is None:
            continue
        eligible = [p for p in ar if ar_timing[str(p)]["panel_wall_mean_ms"] <= budget]
        if not eligible:
            result[str(cap)] = {"budget_ms": budget, "v5_raw_draws": cap, "ar_raw_draws": None}
            continue
        matched = max(eligible)
        result[str(cap)] = {
            "budget_ms": budget, "v5_raw_draws": cap, "ar_raw_draws": matched,
            "ar_ms": ar_timing[str(matched)]["panel_wall_mean_ms"],
            "comparison": paired_difference((v5[cap] == truth[:, None]).any(-1),
                                            (ar[matched] == truth[:, None]).any(-1), rng),
        }
    return result


def read(args, out, scope):
    stamp, ledger, proof = read_run(args.blind_run, BLIND_STAMP, "blind_draws")
    if proof["config"]["format"] != BLIND_FORMAT:
        raise ValueError("expected a frozen AR blind draw receipt")
    editor_path = check_unsealed(args.editor_menu)
    prepared = json.loads(editor_path.read_text())
    if prepared["fit_binding"]["corpus"] != proof["inputs"]["v4_corpus"]:
        raise ValueError("the graft comparator is from another V4 corpus")
    menu_file = prepared["outputs"]["menus"]
    menu = signed(check_unsealed(Path(menu_file["path"])), menu_file["digest"])
    editor = pl.scan_parquet(menu).filter(pl.col("panel").is_in(list(PANELS))).select(
        "panel", "qid", "scans", "formulas", "seed_keys",
        action_keys=pl.col("actions").list.eval(pl.element().struct.field("key")),
    ).collect()
    inputs = {"ar_receipt": stamp, "ar_ledger": ledger, "editor_menu_receipt": editor_path, "editor_menu": menu}
    v5_timing, v5_timed_keys = {}, None
    if args.v5_timing is not None:
        timing_path = check_unsealed(args.v5_timing)
        timing = json.loads(timing_path.read_text())
        if (timing["gpu"] != proof["gpu"] or timing["config"]["format"] != V5_TIMING_FORMAT
                or timing["inputs"]["ar_locked_receipt"] != proof["inputs"]["locked_result"]):
            raise ValueError("equal-time comparison requires the same GPU model and locked AR receipt")
        v5_timing = timing["full_query_mean_ms"]
        timed_keys = signed(check_unsealed(timing_path.with_name("v5-timing-keys.parquet")),
                            timing["outputs"]["timed_keys"])
        v5_timed_keys = pl.read_parquet(timed_keys)
        inputs |= {"v5_timing": timing_path, "v5_timed_keys": timed_keys}
    raw = pl.read_parquet(ledger)
    short_path = signed(check_unsealed(stamp.with_name(SHORT_LEDGER)), proof["outputs"]["timed_16_draws"])
    short = pl.read_parquet(short_path)
    inputs["timed_16_draws"] = short_path
    extra_keys, extra_timing = {}, {}
    if args.budget_run is not None:
        root = check_unsealed(args.budget_run)
        combined = check_unsealed(root / BUDGET_STAMP)
        extra = json.loads(combined.read_text())
        if (extra["config"]["format"] != BUDGET_FORMAT or extra["gpu"] != proof["gpu"]
                or extra["inputs"]["ar_blind_receipt"] != receipt.file_digest(stamp)):
            raise ValueError("supplementary budgets differ from the signed blind run")
        inputs["supplementary_budget_report"] = combined
        extra_timing = extra["timing"]
        for count in EXTRA_DRAW_BUDGETS:
            path = signed(check_unsealed(root / f"budget-{count}.parquet"), extra["outputs"][str(count)])
            inputs[f"supplementary_{count}_draws"] = path
            extra_keys[count] = pl.read_parquet(path)
    rng = np.random.default_rng(SEED)
    metrics = {}
    for name in PANELS:
        queries, prefix, label_path, panel_inputs = blind_panel(name)
        for role, path in panel_inputs.items():
            if receipt.file_digest(check_unsealed(path)) != proof["inputs"][f"{name}_{role}"]:
                raise ValueError(f"{name}/{role}: blind input changed after sampling")
        qids = prefix["qid"].cast(pl.Int64).to_numpy()
        truth = blind_truth(name, check_unsealed(label_path), qids)
        ar = _matrix(raw, name, qids, DRAWS)
        v5, parse = _v5_keys(name, qids, panel_inputs["sft_draws"])
        timed = {}
        if v5_timed_keys is not None:
            checkpoint = json.loads(check_unsealed(panel_inputs["sft_bindings"]).read_text())["inputs"]["checkpoint"]
            if (timing["inputs"]["checkpoint"] != checkpoint
                    or any(timing["inputs"][f"{name}_{role}"] != proof["inputs"][f"{name}_{role}"]
                           for role in panel_inputs)):
                raise ValueError(f"{name}: V5 timing uses a different signed checkpoint or blind cohort")
            for cap in PREFIXES:
                rows = v5_timed_keys.filter((pl.col("split") == name) & (pl.col("budget") == cap)).sort("qid")
                if not np.array_equal(rows["qid"], qids) or (rows["keys"].list.len() != cap).any():
                    raise ValueError(f"{name}: V5 timing tape differs from the signed fixed-budget queries")
                timed[cap] = np.asarray(rows["keys"].to_list(), dtype="U14")
        metrics[name] = {
            "n": len(qids), "ar": _validity(ar) | {
                f"{flag}_rate": proof["timing"][name][str(DRAWS)][f"{flag}_rate"] for flag in DRAW_STATUS
            },
            "v5": _validity(v5) | {"parse_valid_rate": float(parse.mean())},
            "comparison": _comparison(v5, ar, truth, rng),
            "matched_serving_ms": _latency_comparison(
                timed, {16: _matrix(short, name, qids, 16), 48: ar,
                        **{count: _matrix(frame, name, qids, count) for count, frame in extra_keys.items()}}, truth, rng,
                v5_timing.get(name, {}), proof["timing"][name] | extra_timing.get(name, {}),
            ),
            "outside_graft": _off_menu(name, queries, ar, truth, editor),
        }
        inputs[f"{name}_labels"] = label_path
        inputs |= {f"{name}_{k}": v for k, v in panel_inputs.items()}
    receipt.write(out / "blind-report.json", receipt.receipt(inputs, {"seed": SEED}) | {
        "panels": metrics, "timing": proof["timing"], "gpu": proof["gpu"], "scope": scope.report(),
    })
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("dev", "blind", "fp16", "budget", "read"):
        sub = modes.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        if mode != "read":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--batch-size", type=int, default=8)
    for mode in ("dev", "fp16"):
        modes.choices[mode].add_argument("--gate", type=Path, default=LOCKED_GATE)
    modes.choices["blind"].add_argument("--dev-run", type=Path, required=True)
    modes.choices["read"].add_argument("--blind-run", type=Path, required=True)
    modes.choices["read"].add_argument("--editor-menu", type=Path, default=EDITOR_PREPARATION)
    modes.choices["read"].add_argument("--v5-timing", type=Path)
    modes.choices["read"].add_argument("--budget-run", type=Path)
    modes.choices["budget"].add_argument("--blind-run", required=True, type=Path)
    args = parser.parse_args()
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("submit evaluation work through mlq")
    if args.mode != "read":
        use_expandable_segments()
        if not torch.cuda.is_available() or args.batch_size < 1:
            parser.error("sampling requires an admitted CUDA GPU and positive batch width")
        use_blocking_sync()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run = {"dev": development, "blind": blind, "fp16": fp16, "budget": budget, "read": read}[args.mode]
    with usage.Scope() as scope, tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir()
        run(args, result, scope)
        result.rename(out)


if __name__ == "__main__":
    main()
