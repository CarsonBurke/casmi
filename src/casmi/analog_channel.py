"""The judge's candidate-conditioned input from a bag's measured library analogs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi.aligned.head import Channel
from casmi.analog_conditions import CONDITION_FIELDS
from casmi.analog_evidence import PEAK_FIELDS
from casmi.analogs import TOL_DA
from casmi.molgraph import HEADER, GraphStore, graph_cache
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT
from casmi.receipt import file_digest


@dataclass(frozen=True)
class AnalogBatch:
    atoms: torch.Tensor
    atom_graph: torch.Tensor
    bonds: torch.Tensor
    bond_feat: torch.Tensor
    donor_graph: torch.Tensor
    graph_count: int
    peaks: torch.Tensor
    peak_donor: torch.Tensor
    context: torch.Tensor
    conditions: torch.Tensor
    donor_slots: torch.Tensor
    pair_query: torch.Tensor

    def to(self, device: torch.device | str) -> AnalogBatch:
        # astuple deep-copies tensors, so use the field values directly.
        return AnalogBatch(*(value.to(device) if isinstance(value, torch.Tensor) else value
                             for value in vars(self).values()))


def _segments(off: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = off[rows + 1] - off[rows]
    start = np.cumsum(sizes) - sizes
    segment = np.repeat(np.arange(len(rows), dtype=np.int64), sizes)
    at = np.arange(sizes.sum()) + np.repeat(off[rows] - start, sizes)
    return at, segment, sizes


def _graph_inputs(store: GraphStore, rows: np.ndarray) -> tuple[np.ndarray, ...]:
    data, off = store.gather(rows)
    atoms, bonds, feat = [], [], []
    ns = data[off[:-1]].astype(np.int64)
    base = 0
    for n, a, b in zip(ns, off[:-1], off[1:], strict=True):
        at = a + HEADER + n * N_ATOM_FEAT
        m = int(data[a + 1]) + 256 * int(data[a + 2])
        end = at + 2 * m
        atoms.append(data[a + HEADER:at].reshape(n, N_ATOM_FEAT))
        bonds.append(data[at:end].reshape(m, 2).astype(np.int64) + base)
        feat.append(data[end:b].reshape(m, N_BOND_FEAT))
        base += n
    return (np.concatenate(atoms) if atoms else np.empty((0, N_ATOM_FEAT), np.uint8),
            np.repeat(np.arange(len(rows)), ns),
            np.concatenate(bonds) if bonds else np.empty((0, 2), np.int64),
            np.concatenate(feat) if feat else np.empty((0, N_BOND_FEAT), np.uint8))


class AnalogBank:
    """Read donors in query order and gather each batch's donor graph and scan match only once."""

    def __init__(self, path: Path, query_input: Path, graphs: GraphStore | None = None, *, conditioned: bool = True):
        manifest = json.loads((path / "build.json").read_text())
        if manifest["query_input"] != file_digest(query_input):
            raise ValueError("the analog bank belongs to a different query table")
        cache = graph_cache()
        if manifest["schema"] != 1 or manifest["graph_cache"] != cache.root.name:
            raise ValueError("unsupported analog bank or donor graph schema")
        if manifest["graph_generation"] != cache.generation():
            raise ValueError("the analog bank uses a different donor graph cache generation")
        self.graphs = GraphStore.cached(cache) if graphs is None else graphs
        d = pl.read_parquet(path / "donors.parquet", columns=["qid", "graph_row", "sim", "delta_mz", "shift_usable"])
        self.qids, counts = np.unique(d["qid"].to_numpy(), return_counts=True)
        self.donor_off = np.r_[0, counts.cumsum()]
        if not d["qid"].is_sorted():
            raise ValueError("analog bank donor rows must be grouped by query in ascending order")
        self.rows = d["graph_row"].to_numpy()
        self.context = d.select("sim", pl.col("delta_mz") / 500.0, pl.col("shift_usable").cast(pl.Float32)).to_numpy()
        if conditioned:
            receipt = json.loads((path / "conditions.json").read_text())
            if receipt["donors"] != file_digest(path / "donors.parquet") or tuple(receipt["fields"]) != CONDITION_FIELDS:
                raise ValueError("analog acquisition conditions do not match the donor rows or schema")
            self.conditions = np.load(path / "conditions.npy", mmap_mode="r")
            if self.conditions.shape != (len(d), len(CONDITION_FIELDS)):
                raise ValueError("incorrect analog acquisition condition dimensions")
        else:
            self.conditions = np.zeros((len(d), len(CONDITION_FIELDS)), np.float32)
        self.peaks = np.load(path / "peaks.npy", mmap_mode="r")
        self.peak_off = np.load(path / "peak_off.npy", mmap_mode="r")
        self.k = manifest["k"]

    def batch(self, pair_qids: np.ndarray) -> AnalogBatch:
        qids, pair_query = np.unique(pair_qids, return_inverse=True)
        loc = np.searchsorted(self.qids, qids)
        valid = loc < len(self.qids)
        valid[valid] &= self.qids[loc[valid]] == qids[valid]
        donor, _, count = _segments(self.donor_off, loc[valid])
        slots = np.full((len(qids), self.k), -1, np.int64)
        row, col = np.nonzero(np.arange(self.k)[None, :] < count[:, None])
        slots[np.flatnonzero(valid)[row], col] = np.arange(len(donor))
        graph, donor_graph = np.unique(self.rows[donor], return_inverse=True)
        peak_at, peak_seg, _ = _segments(self.peak_off, donor)
        peaks = self.peaks[peak_at]
        peaks[:, :2] /= 500
        peaks[:, [4, 6]] /= TOL_DA
        inputs = (*_graph_inputs(self.graphs, graph), donor_graph)
        evidence = (peaks, peak_seg, self.context[donor], self.conditions[donor], slots, pair_query)
        return AnalogBatch(*(torch.from_numpy(a) for a in inputs), len(graph),
                           *(torch.from_numpy(a) for a in evidence))


def _mean(x: torch.Tensor, segment: torch.Tensor, size: int) -> torch.Tensor:
    n = x.new_zeros(size).index_add_(0, segment, x.new_ones(len(x))).clamp_min_(1)
    return x.new_zeros(size, x.shape[1]).index_add_(0, segment, x) / n[:, None]


class AnalogChannel(nn.Module):
    """Donor graph and peak-match encoders followed by attention from the judge's candidate state.

    The channel outputs a vector for each PairTable row. All weights learn through the same
    listwise loss as the judge. IDs address physical evidence and are never embedded.
    """

    def __init__(self, candidate_width: int, width: int = 48):
        super().__init__()
        self.width = width
        self.atom = nn.Linear(N_ATOM_FEAT, width)
        self.bond = nn.Linear(N_BOND_FEAT, width)
        self.graph_updates = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(2))
        self.peak = nn.Linear(len(PEAK_FIELDS), width)
        self.condition = nn.Linear(len(CONDITION_FIELDS), width, bias=False)
        self.peak_out = nn.Linear(width, width)
        self.donor = nn.Linear(2 * width + 3, width)
        self.candidate = nn.Linear(candidate_width, width)
        self.value = nn.Linear(width, width)

    def donor_states(self, batch: AnalogBatch) -> torch.Tensor:
        h = nn.functional.silu(self.atom(batch.atoms / 8.0))
        i, j = batch.bonds.T
        src, dst = torch.cat((i, j)), torch.cat((j, i))
        bond = self.bond(batch.bond_feat / 4.0).repeat(2, 1)
        for layer in self.graph_updates:
            neighbors = _mean(h[src] + bond, dst, len(h))
            h = h + nn.functional.silu(layer(torch.cat((h, neighbors), -1)))
        graphs = _mean(h, batch.atom_graph, batch.graph_count)
        peak = self.peak(batch.peaks) + self.condition(batch.conditions)[batch.peak_donor]
        peak = _mean(self.peak_out(nn.functional.silu(peak)), batch.peak_donor, len(batch.donor_graph))
        evidence = torch.cat((graphs[batch.donor_graph], peak, batch.context), -1)
        return nn.functional.silu(self.donor(evidence))

    def forward(self, batch: AnalogBatch, candidate: torch.Tensor) -> torch.Tensor:
        donor = self.donor_states(batch)
        # A zero-valued option lets the judge ignore all donors for a candidate.
        states = torch.cat((self.value(donor), donor.new_zeros(1, self.width)))
        key = torch.cat((donor, donor.new_zeros(1, self.width)))
        slots = batch.donor_slots[batch.pair_query]
        missing = slots < 0
        slots = torch.where(missing, len(donor), slots)
        score = (key[slots] * self.candidate(candidate)[:, None]).sum(-1) / self.width**0.5
        score = score.masked_fill(missing, -torch.inf)
        weights = torch.softmax(torch.cat((score, score.new_zeros(len(score), 1)), 1), 1)[:, :-1]
        return (weights[:, :, None] * states[slots]).sum(1)


class PairAnalogChannel(Channel):
    """Bind a bank to a PairTable's row order and expose it through the shared judge hook."""

    def __init__(self, bank: AnalogBank, pair_qids: np.ndarray, candidate_width: int = 128, width: int = 48):
        super().__init__()
        self.bank = bank
        self.pair_qids = np.asarray(pair_qids)
        self.encoder = AnalogChannel(candidate_width, width)
        self.width = width + 1

    def forward(self, ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        # CPU pair ids let the bank gather its lightweight source arrays without a device sync.
        batch = self.bank.batch(self.pair_qids[ids.detach().cpu().numpy()]).to(hidden.device)
        evidence = self.encoder(batch, hidden)
        present = (batch.donor_slots[batch.pair_query] >= 0).any(1, keepdim=True)
        return torch.cat((evidence, present.to(evidence.dtype)), 1)
