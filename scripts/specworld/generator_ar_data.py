"""Signed, resident V4 target and conditioning inputs for the autoregressive generator."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from numba import njit
from rdkit import Chem, rdBase
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.cuda_graph import capture, compiled, eager, use_blocking_sync, use_expandable_segments
from casmi.forward.data import N_BOND_CODES
from casmi.specworld.contracts import SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.substructure import SubstructureTrunk, unpack_bits
from casmi.specworld.training import PackedRows
from casmi.training import EMA, param_groups
from scripts.specworld.flow_data import FlowData, _digest, _pick_donors
from scripts.specworld.pack_substructure_v2 import SCANS, view_rows
from scripts.specworld.substructure_families import BITS, append_targets
from scripts.specworld.train_generator import ATOMIC_NUMBERS, SEED
from scripts.specworld.train_substructure_v2 import resident_inputs

FORMAT = "casmi-specworld-gen-ar-resident-v1"
CONDITION_FORMAT = "casmi-specworld-gen-ar-conditioner-v1"
FIT_BANK = Path("data/tmp/specworld_substructure_v2_20261127/resident")
EXTRA_BITS = Path("data/tmp/specworld_substructure_v3_20261127/families/targets")
SCAN_ARRAYS = ("formula", "target", "mz", "weight", "pmz", "adduct", "ce", "polarity", "owner")
ROLE_ARRAYS = ("owner", "views", "donors", "formula", "tokens", "offsets")
ANALOGS = 3
ANALOG_WIDTH = 96
ANALOG_FEATURES = 160
ANALOG_COLUMNS = 128
HYDROGEN = ELEMENT_INDEX["H"]


def condition_posterior(model, state, spec, formula_counts, donor_bits):
    """Read formula-specific logits without running the shared trunk again."""
    bits = unpack_bits(donor_bits) if donor_bits.shape[-1] == BITS // 8 else donor_bits
    prior, residual = model.bit_logits(state, spec, formula_counts.float().log1p(), bits)
    return (prior + residual).sigmoid()


def encode_condition(model, spec, formula_counts, donor_bits):
    """Use the shared spectrum trunk and Bernoulli posterior in both fit and serving."""
    state = model(spec)
    return state, condition_posterior(model, state, spec, formula_counts, donor_bits)


def packed_analog_features(atom, pair, valid):
    """Retain native topology indexed by atom ordinal, plus per-atom chemistry."""
    width = atom.size(-2)
    if width > ANALOG_COLUMNS:
        raise ValueError("analog drawing exceeds the indexed bond feature width")
    element = atom[..., :1] == torch.arange(len(ELEMENTS), device=atom.device)
    dtype = torch.float16
    atom_metadata = atom[..., 1:].to(dtype).div(8)
    phase = (1 + torch.arange(width, device=atom.device, dtype=torch.float32))[:, None]
    scale = 2.0 ** torch.arange(4, device=atom.device, dtype=torch.float32)
    phase = phase * (torch.pi / 8) / scale
    ordinal = torch.cat((phase.sin(), phase.cos()), dim=-1).to(dtype).expand(*atom.shape[:-1], 8)
    topology = (pair % N_BOND_CODES).to(dtype).div(4).masked_fill(~valid[..., None, :], 0)
    topology = F.pad(topology, (0, ANALOG_COLUMNS - width))
    return torch.cat((element.to(dtype), atom_metadata, ordinal, topology), dim=-1).masked_fill(
        ~valid[..., None], 0,
    )


@njit(cache=True)
def _compact_analog_rows(rows, atom_index, pair_index, atoms, pairs, offsets, pair_offsets, dest_atoms, dest_pairs):
    for i, row in enumerate(rows):
        dest_atoms[offsets[i]:offsets[i + 1]] = atoms[atom_index[row]:atom_index[row + 1]]
        dest_pairs[pair_offsets[i]:pair_offsets[i + 1]] = pairs[pair_index[row]:pair_index[row + 1]]


def conditioning_tensors(state, posterior, atoms, atom_mask):
    return state.h_query, state.h_peak, state.peak_valid, posterior, atoms, atom_mask


def load_conditioner(path, data, device="cuda"):
    payload = torch.load(check_unsealed(path), map_location="cpu", weights_only=True)
    if (payload["format"] != CONDITION_FORMAT or payload["bits"] != BITS
            or payload["role_binding"] != data.role_binding or payload["fit_binding"] != data.flow.binding
            or payload["vocab"] != data.vocab):
        raise ValueError("conditioner must be fit from scratch on the matching signed AR gradient roster")
    model = SubstructureTrunk(SpecWorldConfig(**payload["config"]), n_adducts=len(data.vocab),
                              bits=BITS, aligned_donors=True)
    model.load_state_dict(payload["model"])
    return model.to(device).eval().requires_grad_(False)


def _mmap(root, key, meta):
    path = check_unsealed(root / f"{key}.npy")
    if receipt.file_digest(path) != meta["files"][key]:
        raise ValueError(f"signed AR input changed: {path}")
    return np.load(path, mmap_mode="c", allow_pickle=False)


def _existing_meta(path, flow):
    config = json.loads(check_unsealed(path / "pack.json").read_text())
    if (config["format"] != 1 or config["owners"] != len(flow.owners) or config["vocab"] != flow.vocab
            or config["binding"]["corpus"] != flow.binding["corpus"]):
        raise ValueError("resident spectrum/fingerprint bank differs from the signed generator owner view")
    return config


def _load_roles(out, flow):
    meta = json.loads(check_unsealed(out / "roles.json").read_text())
    if meta["format"] != FORMAT or meta["fit_binding"] != flow.binding:
        raise ValueError("AR pack does not bind signed measured corpus, owners, copy groups, and donor archives")
    with_roles = {name: _mmap(out, name, meta) for name in ROLE_ARRAYS}
    return meta, with_roles


def _graph_arrays(graph, member):
    row = graph.rows[member]
    lo, hi = graph.atom_offsets[row:row + 2]
    n = int(hi - lo)
    a = graph.atom[lo:hi]
    c_lo, c_hi = graph.code_offsets[row:row + 2]
    b = graph.code[c_lo:c_hi].reshape(n, n) % N_BOND_CODES
    return ATOMIC_NUMBERS[a[:, 0]], a[:, 3].astype(np.int8) - 2, a[:, 2], b


@njit(cache=True)
def _serialize_variants(elements, charge, hydrogens, bonds, lookup, priorities, bond_start):
    n = len(elements)
    size = n + (np.count_nonzero(bonds) // 2) + 2
    tapes = np.empty((len(priorities), size), np.int16)
    orders = bonds.sum(1)
    order = np.empty(n, np.int32)
    for p in range(len(priorities)):
        priority = priorities[p]
        seen = np.zeros(n, np.bool_)
        stack = np.empty(n, np.int32)
        root = priority[0]
        stack[0] = root
        seen[root] = True
        pending = 1
        visited = 0
        while pending:
            pending -= 1
            atom = stack[pending]
            order[visited] = atom
            visited += 1
            for j in priority:
                if bonds[atom, j] and not seen[j]:
                    stack[pending] = j
                    pending += 1
                    seen[j] = True
        if visited != n:
            return tapes, 1
        tapes[p, 0] = 0
        at = 1
        for i in range(n):
            atom = order[i]
            z, q, h, valence = elements[atom], charge[atom] + 2, hydrogens[atom], orders[atom]
            if not (z < lookup.shape[0] and 0 <= q < lookup.shape[1]
                    and 0 <= h < lookup.shape[2] and valence < lookup.shape[3]):
                return tapes, 2
            token = lookup[z, q, h, valence]
            if token < 0:
                return tapes, 2
            tapes[p, at] = token
            at += 1
            for j in range(i - 1, -1, -1):
                bond = bonds[atom, order[j]]
                if bond:
                    tapes[p, at] = bond_start + 3 * j + bond - 1
                    at += 1
        tapes[p, at] = 1
    return tapes, 0


def _token_file(out, flow, passes):
    from casmi.specworld.generator_ar import ATOM_IDS, BOND_START, kekule_graph

    graph = flow.graph_data
    rng = np.random.default_rng(SEED)
    members = np.sort(np.r_[flow.fit, flow.held])
    shape = (max(ATOMIC_NUMBERS) + 1, 5, 1 + max(s[2] for s in ATOM_IDS), 1 + max(s[3] for s in ATOM_IDS))
    lookup = np.full(shape, -1, np.int16)
    for (e, q, h, valence), idx in ATOM_IDS.items():
        lookup[ATOMIC_NUMBERS[e], q + 2, h, valence] = idx
    width = np.zeros(len(flow.owners), np.int64)
    exclusions = {"fit": {}, "held": {}}
    held = set(flow.held.tolist())
    paths = [out / f"tokens-{i}.raw" for i in range(passes)]
    with ExitStack() as stack, rdBase.BlockLogs():
        files = [stack.enter_context(path.open("wb")) for path in paths]
        for member in members:
            elements, charge, hydrogens, bonds = _graph_arrays(graph, member)
            error = None
            if int(hydrogens.sum()) != int(graph.counts[member, HYDROGEN]):
                error = "packed hydrogen total differs from signed formula"
            else:
                try:
                    bonds = kekule_graph(elements, charge, hydrogens, bonds)
                except (Chem.rdchem.KekulizeException, Chem.rdchem.AtomValenceException):
                    error = "cannot kekulize cached aromatic graph"
            if error is None:
                priorities = np.stack([rng.permutation(len(elements)) for _ in range(passes)])
                tapes, invalid = _serialize_variants(elements, charge, hydrogens, bonds, lookup, priorities,
                                                      BOND_START)
                if invalid:
                    error = ("disconnected packed graph" if invalid == 1 else "unsupported atom valence state")
            if error is not None:
                bucket = exclusions["held" if member in held else "fit"]
                bucket[error] = bucket.get(error, 0) + 1
                continue
            for handle, tokens in zip(files, tapes, strict=True):
                handle.write(tokens.tobytes())
            width[member] = tapes.shape[1]
    cumulative = np.r_[0, width.cumsum()]
    n = int(cumulative[-1])
    offsets = cumulative[None] + n * np.arange(passes, dtype=np.int64)[:, None]
    dest = np.lib.format.open_memmap(out / "tokens.npy", mode="w+", dtype=np.int16, shape=(passes * n,))
    for i, path in enumerate(paths):
        raw = np.memmap(path, dtype=np.int16, shape=(n,), mode="r")
        dest[i * n:(i + 1) * n] = raw
        del raw
        path.unlink()
    dest.flush()
    np.save(out / "offsets.npy", offsets, allow_pickle=False)
    return width > 0, exclusions, passes * n

def _view_roles(flow, scan_ids, passes):
    live = scan_ids > -1
    if not (np.array_equal(scan_ids[live], np.sort(flow.scans)) and int(live.sum()) == len(flow.scans)):
        raise ValueError("resident physical scans differ from signed flow acquisitions")
    local = np.zeros(len(flow.raw), np.int32)
    local[scan_ids[live]] = np.flatnonzero(live).astype(np.int32)
    members = np.sort(np.r_[flow.fit, flow.held])
    views = np.zeros((passes, len(flow.owners), SCANS), np.int32)
    donors = np.zeros((passes, len(flow.owners), ANALOGS), np.int32)
    rng = np.random.default_rng(SEED)
    shifts = np.zeros(len(flow.owners), np.int64)
    shifts[flow.fit] = rng.integers(flow.scan_counts[flow.fit])
    for pass_no in range(passes):
        physical_primary = flow.scans[flow.scan_starts[members] + shifts[members]]
        pv = np.zeros((len(members), SCANS), np.int32)
        view_rows(members, physical_primary, flow.scan_starts, flow.scan_counts, flow.scans, local, pv)
        selected = _pick_donors(members, flow.raw.adduct_id[physical_primary], flow.bank.to_pack, flow.to_fit,
                                flow.bank.neighbors, flow.bank.similarity[:, :, 0], flow.bank.by_adduct,
                                flow.key_ids, flow.root_offsets, flow.key_copy_roots, ANALOGS)
        views[pass_no, members] = pv
        donors[pass_no, members] = np.where(selected >= 0, local[selected.clip(min=0)], 0)
        shifts[flow.fit] = (shifts[flow.fit] + 1) % flow.scan_counts[flow.fit]
    return views, donors


def build(out, bank, passes, scope):
    flow = FlowData(max_analogs=ANALOGS)
    meta = _existing_meta(bank, flow)
    scan_ids = _mmap(bank, "scan_ids", meta)
    scan_owner = _mmap(bank, "owner", meta)
    if not np.array_equal(flow.scan_member[scan_ids[1:]], scan_owner[1:]):
        raise ValueError("resident scan owners differ from signed flow owners")
    out.mkdir(parents=True, exist_ok=False)
    supported, exclusions, count = _token_file(out, flow, passes)
    views, donors = _view_roles(flow, scan_ids, passes)
    fit = flow.fit[supported[flow.fit]]
    owner_arrays = {"owner": flow.owners, "formula": flow.graph_data.counts.astype(np.int16),
                    "views": views, "donors": donors}
    for name, a in owner_arrays.items():
        np.save(out / f"{name}.npy", a, allow_pickle=False)
    binding = {"scan_roster_sha256": _digest(scan_ids), "fit_owners_sha256": _digest(flow.owners[fit]),
               "held_owners_sha256": _digest(flow.owners[flow.held]),
               "guarded_donors_sha256": _digest(donors), "guarded_views_sha256": _digest(views),
               "resident_scan_pack": receipt.file_digest(bank / "pack.json"),
               "conditioner_gradient_owners_sha256": flow.binding["flow_gradient_owners_sha256"]}
    stamp = {"format": FORMAT, "fit_binding": flow.binding, "role_binding": binding,
             "passes": passes, "fit_owners": len(fit), "conditioner_fit_owners": len(flow.fit),
             "selection_owners": len(flow.selection), "locked_owners": len(flow.locked),
             "excluded_target_graphs": exclusions, "tokens": count,
             "files": {name: receipt.file_digest(out / f"{name}.npy") for name in ROLE_ARRAYS},
             "scope": scope.report()}
    receipt.write(out / "roles.json", stamp)
    print(json.dumps({k: stamp[k] for k in ("fit_owners", "tokens", "excluded_target_graphs", "scope")}), flush=True)


@dataclass(frozen=True)
class DeviceVisit:
    owners: torch.Tensor
    views: torch.Tensor
    donors: torch.Tensor
    tokens: torch.Tensor
    offsets: torch.Tensor
    formulas: torch.Tensor


class GeneratorARData:
    """Mmap a digest-bound role tape and gather without host batch materialization."""

    analog_width = ANALOG_FEATURES

    def __init__(self, root, *, bank=FIT_BANK, extra=EXTRA_BITS, atoms=True, device="cuda", tokens=True):
        self.flow = FlowData(max_analogs=ANALOGS)
        self.graph = self.flow.graph_data
        self.source, self.vocab = self.graph.source, self.flow.vocab
        self.binding, self.host = _load_roles(root, self.flow)
        self.role_binding = self.binding["role_binding"]
        if (receipt.file_digest(bank / "pack.json") != self.role_binding["resident_scan_pack"]
                or not np.array_equal(self.host["owner"], self.flow.owners)):
            raise ValueError("AR owner ordinals differ from the signed bank")
        self.bank_meta = _existing_meta(bank, self.flow)
        self.device = torch.device(device)
        self.spectra = {name: self.tensor(_mmap(bank, name, self.bank_meta)) for name in SCAN_ARRAYS}
        self.extra_proof = append_targets(self.spectra, self.bank_meta, check_unsealed(extra))
        self.arrays = {name: self.tensor(self.host[name]) for name in ("views", "donors", "formula")}
        self.packed_tokens = None
        if tokens:
            offsets = self.host["offsets"]
            offsets = np.r_[offsets[:, :-1].ravel(), offsets[-1, -1]]
            self.packed_tokens = PackedRows.upload(offsets, (self.host["tokens"],), self.device)
        self.fit, self.selection, self.locked = self.flow.fit, self.flow.selection, self.flow.locked
        nonempty = np.diff(self.host["offsets"], axis=-1)[0] > 0
        self.targets = self.fit[nonempty[self.fit]]
        self.selection_targets = self.selection[nonempty[self.selection]]
        if _digest(self.flow.owners[self.targets]) != self.role_binding["fit_owners_sha256"]:
            raise ValueError("AR target rows differ from the signed roster")
        allowed = np.isin(self.graph.roles["owner"].to_numpy(), self.flow.owners[np.r_[self.targets, self.flow.held]])
        self.roles = self.graph.roles.filter(pl.Series(allowed))
        self.tape_length = np.diff(self.host["offsets"], axis=-1)
        self.atoms = None
        if atoms:
            scan_owner = _mmap(bank, "owner", self.bank_meta)
            donor_members = np.unique(scan_owner[np.unique(self.host["donors"])])
            donor_members = donor_members[donor_members >= 0]
            if not len(donor_members):
                raise ValueError("missing signed V4 analog atoms")
            rows, ordinal = np.unique(self.graph.rows[donor_members], return_inverse=True)
            self.atom_slot = np.full(len(self.flow.owners), -1, np.int32)
            self.atom_slot[donor_members] = ordinal
            self.atom_slot = self.tensor(self.atom_slot)
            ao, po = self.graph.atom_offsets, self.graph.code_offsets
            count = ao[rows + 1] - ao[rows]
            offsets = np.r_[0, count.cumsum(dtype=np.int64)]
            pair_offsets = np.r_[0, (count * count).cumsum(dtype=np.int64)]
            atom_data = np.empty((offsets[-1], self.graph.atom.shape[-1]), self.graph.atom.dtype)
            pair_data = np.empty(pair_offsets[-1], self.graph.code.dtype)
            _compact_analog_rows(rows, ao, po, self.graph.atom, self.graph.code, offsets, pair_offsets,
                                 atom_data, pair_data)
            self.atoms, self.pairs, self.atom_offsets, self.pair_offsets = (
                self.tensor(a) for a in (atom_data, pair_data, offsets, pair_offsets)
            )

    def tensor(self, array):
        return torch.from_numpy(np.asarray(array)).to(self.device)

    def visit(self, owners, tape, total_tokens):
        if self.packed_tokens is None:
            raise ValueError("signed training tokens were not loaded")
        offsets, (tokens,) = self.packed_tokens.ragged(owners + tape * len(self.flow.owners), total_tokens)
        return DeviceVisit(owners, self.arrays["views"][tape, owners], self.arrays["donors"][tape, owners],
                           tokens.long(), offsets, self.arrays["formula"][owners].long())

    def resident_query(self, views, donors):
        return resident_inputs(self.spectra, views, donors)

    def atom_memory(self, donors, keep, width):
        if self.atoms is None:
            raise ValueError("signed analog atom bank was not loaded")
        owner = self.spectra["owner"][donors].clamp_min(0)
        slot = self.atom_slot[owner]
        live = keep & (slot >= 0)
        safe_slot = slot.clamp_min(0)
        starts = self.atom_offsets[safe_slot]
        counts = self.atom_offsets[safe_slot + 1] - starts
        pos = torch.arange(width, device=donors.device)
        valid = live[..., None] & (pos < counts[..., None])
        safe = torch.where(valid, pos, 0)
        atom = self.atoms[starts[..., None] + safe]
        pair = self.pairs[self.pair_offsets[safe_slot][..., None, None]
                          + safe[..., :, None] * counts[..., None, None] + safe[..., None, :]]
        return packed_analog_features(atom, pair, valid), valid

    def condition_state(self, model, owners, views, donors, *, mode="full", atom_width=ANALOG_WIDTH,
                        masks=None):
        if mode not in ("formula", "spectrum", "posterior", "full"):
            raise ValueError(f"unknown generator conditioning mode {mode}")
        spec, donor_bits = self.resident_query(views, donors)
        if masks is None:
            shape = spec.analog_valid.shape[0]
            masks = tuple(torch.full((shape,), flag, dtype=torch.bool, device=owners.device)
                          for flag in (mode != "formula", mode in ("posterior", "full"), mode == "full"))
        use_spectrum, use_posterior, use_analog = masks
        keep = spec.analog_valid & use_analog[:, None]
        spec = replace(spec, analog_valid=keep, peak_valid=spec.peak_valid & use_spectrum[:, None])
        state, posterior = encode_condition(model, spec, self.arrays["formula"][owners], donor_bits)
        atoms, atom_mask = self.atom_memory(donors, keep, atom_width)
        posterior = posterior.masked_fill(~use_posterior[:, None], 0)
        return state, posterior, atoms, atom_mask

    def condition(self, model, batch, *, modality_dropout=False, atom_width=ANALOG_WIDTH):
        masks = None
        if modality_dropout:
            u = torch.rand(batch.owners.shape, device=self.device)
            masks = u >= .05, u >= .1, u >= .35
        return conditioning_tensors(*self.condition_state(
            model, batch.owners, batch.views, batch.donors, masks=masks, atom_width=atom_width))

    def batches(self, batch_size, *, split="fit", epoch=0, owner_indices=None):
        population = {"fit": self.targets, "selection": self.selection_targets, "locked": self.locked}[split]
        if owner_indices is not None:
            if not np.isin(owner_indices, population).all() or len(np.unique(owner_indices)) != len(owner_indices):
                raise ValueError("requested generator owners are not distinct signed members of the split")
            population = np.asarray(owner_indices, dtype=np.int64)
        tape = epoch % self.binding["passes"] if split == "fit" else 0
        rng = np.random.default_rng(SEED + epoch)
        # Balance memory by target length without adding sequence tokens.
        order = rng.permutation(population) if split == "fit" else population
        width = self.tape_length[tape]
        order = order[np.argsort((width[order] - 1) // 16, kind="stable")]
        groups = [order[at:at + batch_size] for at in range(0, len(order), batch_size)]
        if split == "fit":
            rng.shuffle(groups)
        device_order = self.tensor(np.concatenate(groups)) if groups else self.tensor(order)
        sizes = np.fromiter(map(len, groups), dtype=np.int64, count=len(groups))
        offsets = np.r_[0, sizes.cumsum()]
        totals = np.fromiter((width[group].sum() for group in groups), dtype=np.int64, count=len(groups))
        for start, end, total in zip(offsets[:-1], offsets[1:], totals, strict=True):
            yield device_order[int(start):int(end)], tape, int(total)


def _condition_loss(data, model, visits, view, donor, dropout):
    active = visits >= 0
    owners = visits.clamp_min(0)
    spec, bits = data.resident_query(view, donor)
    drop = torch.rand(owners.shape, device=owners.device) < dropout
    spec = replace(spec, analog_valid=spec.analog_valid & ~drop[:, None])
    _, prior, residual = model(spec, data.spectra["formula"][owners], bits)
    truth = unpack_bits(data.spectra["target"][owners]).float()
    prior_bce = F.binary_cross_entropy_with_logits(prior, truth, reduction="none").mean(-1)
    post_bce = F.binary_cross_entropy_with_logits(prior.detach() + residual, truth, reduction="none").mean(-1)
    return ((prior_bce + post_bce) * active).sum() / active.sum().clamp_min(1)


def fit_conditioner(args, scope):
    data = GeneratorARData(args.roles, bank=args.bank, extra=args.extra, atoms=False, tokens=False)
    cfg = SpecWorldConfig()
    model = SubstructureTrunk(cfg, n_adducts=len(data.vocab), bits=BITS, aligned_donors=True).cuda()
    params = list(model.parameters())
    lr = torch.zeros((), device=data.device)
    optimizer = torch.optim.AdamW(param_groups(params, model, .02), lr=lr, capturable=True, fused=True)
    ema = EMA(params, .996, fused=True)
    batch_size = args.batch_size
    visits = torch.empty(batch_size, dtype=torch.long, device=data.device)
    views = torch.empty((batch_size, SCANS), dtype=torch.int32, device=data.device)
    donors = torch.empty((batch_size, ANALOGS), dtype=torch.int32, device=data.device)
    telemetry = torch.zeros((), device=data.device)
    objective = compiled(lambda: _condition_loss(data, model, visits, views, donors, args.dropout),
                         variants=1, fullgraph=True)
    rng = np.random.default_rng(SEED)
    collated = []
    passes = data.binding["passes"]
    blocks = math.ceil(len(data.fit) / batch_size)
    for _ in range(args.epochs):
        order = np.full(blocks * batch_size, -1, np.int64)
        order[:len(data.fit)] = rng.permutation(data.fit)
        collated.append(data.tensor(order.reshape(blocks, batch_size)))
    total = blocks * args.epochs
    begin = time.perf_counter()

    def load(step):
        epoch, batch = divmod(step, blocks)
        visits.copy_(collated[epoch][batch])
        safe = visits.clamp_min(0)
        views.copy_(data.arrays["views"][epoch % passes, safe])
        donors.copy_(data.arrays["donors"][epoch % passes, safe])
        rate = min(1., (step + 1) / 100) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / total)))
        lr.fill_(args.lr * rate)

    def update():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective()
        torch._assert_async(torch.isfinite(loss), "nonfinite AR substructure loss")
        loss.backward()
        optimizer.step()
        ema.update()
        telemetry.copy_(loss.detach())

    side = torch.cuda.Stream()
    for step in range(3):
        load(step)
        eager(update, side)
    graph = capture(update)
    torch.cuda.synchronize()
    prepared = time.perf_counter()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    updates = []
    start.record()
    for step in range(3, total):
        load(step)
        graph.replay()
        if (step + 1) % blocks == 0:
            end.record()
            end.synchronize()
            item = {"step": step + 1, "loss": float(telemetry), "replay_wall_s": time.perf_counter() - prepared,
                    "cuda_timeline_s": start.elapsed_time(end) / 1000}
            updates.append(item)
            print(json.dumps(item), flush=True)
    del graph
    report = {"format": CONDITION_FORMAT, "role_binding": data.role_binding, "fit_binding": data.flow.binding,
              "vocab": data.vocab, "config": asdict(cfg), "bits": BITS, "dropout": args.dropout,
              "epochs": args.epochs, "fit_owners": len(data.fit), "owner_updates": args.epochs * len(data.fit),
              "batch_size": batch_size, "steps": total, "updates": updates, "startup_s": prepared - begin,
              "scope": scope.report(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}
    args.out.mkdir(parents=True, exist_ok=False)
    with ema.applied():
        save_atomic(report | {"model": to_cpu(model.state_dict())}, args.out / "conditioner.pt")
    receipt.write(args.out / "conditioner.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack", "fit-conditioner"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--bank", type=Path, default=FIT_BANK)
    parser.add_argument("--extra", type=Path, default=EXTRA_BITS)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=.25)
    parser.add_argument("--lr", type=float, default=.0005)
    args = parser.parse_args()
    args.out, args.bank = check_unsealed(args.out), check_unsealed(args.bank)
    if not os.getenv("MLQ_JOB_ID"):
        parser.error("packed preparation and conditioning fit require mlq admission")
    if args.mode == "fit-conditioner":
        if args.roles is None or min(args.batch_size, args.epochs) < 1 or not 0 <= args.dropout < 1:
            parser.error("fit requires packed roles, positive dimensions, and an analog dropout rate below one")
        use_expandable_segments()
        use_blocking_sync()
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("fit requires native BF16")
        torch.manual_seed(SEED)
    elif args.passes < 1:
        parser.error("tape must have at least one pass")
    with usage.Scope() as scope:
        if args.mode == "pack":
            build(args.out, args.bank, args.passes, scope)
        else:
            fit_conditioner(args, scope)


if __name__ == "__main__":
    main()
