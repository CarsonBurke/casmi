"""Synthesised evidence for the writer's prior rows: the forward model's fragment ions of every structure.

The writer (`casmi.aligned.writer`) learns to read evidence from the ~263k molecules that have spectra; its 8.38M
prior rows are structure-only. The fragment-based forward model (`casmi.forward.model`, fwd-v2) is a distribution over
ion items (fragment formula, hydrogen shift, water losses, carrier) given a structure and its acquisition conditions,
and does not read observed peaks, so it can write ions for every prior row. This store holds, per prior row and per
drawn condition, the `K` most probable ions; the loader samples peaks from them, adds noise and annotates online.

    python -m casmi.aligned.synth build [--out data/aligned/synth2] [--conditions 2] [--top 64] [--sample N]
    python -m casmi.aligned.synth conditions [--out ...]   # a store's conditions drawn again: adds cond_energies.npy
    python -m casmi.aligned.synth real [--n 20000]

`build`. Row j is pack prior row j (`data/aligned/wpack2/prior_*`: the non-`excluded` rows of
`data/denovo/corpus/corpus.parquet`, then the catalogued query truths). Its structure is the database row of its
key (`casmi.aligned.pack.prior_keys`), as drawn there: the drawn
graph `casmi.structure.graph.graph_cache()` holds at the isomer-store row. Fragment records
(`casmi.molstore.record_from_graph`, numba, no RDKit) are made in the loader workers, collated and dropped: they
average 29 KB a structure and are not persisted. A structure is simulated when it has a drawn graph whose formula is
the prior row's and a usable record. Conditions: the (adduct, collision energies) of one real timsTOF spectrum,
drawn jointly: an Enveda-180 training spectrum of the pack (the strata the loader's noise templates come from), or
with probability `--np-share` (default 0) an enveda-np-examples spectrum; redrawn
until the structure can form the adduct (no more water losses than oxygens); the precursor from the formula and the
adduct; the model conditioned as library `enveda-180`, domain `timstof`.

Ions: the model's item distribution over the structure's valid items (gate-free: the noise share is left out), each
spectrum's `TOP_ITEMS` most probable items at their exact m/z, items within max(`MERGE_PPM`, `MERGE_ABS`) of their
neighbour merged (mass summed, m/z the mass-weighted mean), the `K` heaviest kept. The distribution is over
intensity ** `intensity_power` (0.5: the likelihood weighs peaks so), the scale of the pack's `p_w`.

Files (OUT), n rows by C conditions by K ions:
  ion_mz.npy    float32 (n, C, K)  exact ion m/z by descending probability, 0 where absent
  ion_logp.npy  float16 (n, C, K)  log probability mass of the ion, -inf where absent
  cond_adduct.npy int16 (n, C), cond_energies.npy float32 (n, C, `MAX_CE_VALUES`) (collision energies in the
                corpus's order, NaN none or unknown), cond_ce.npy float32 (n, C) (the first), cond_pmz.npy
                float64 (n, C)     the conditions (adduct ids of `casmi.spectra.SpectrumStore().adducts`)
                                   `cond_pmz` is the exact ion m/z: the loader gives it a measured precursor's error
  adduct_line.npy float64 (adducts, 2)  each adduct id's ion m/z as a line in the neutral mass (`adduct_lines`)
  ok.npy        bool (n,)          False: not simulated, its ion rows are absent
  present.npy   bool (n, C)        the row has at least one ion under the condition (False wherever `ok` is)
  c_ion_mz.npy, c_ion_logp.npy (m, K), c_at.npy int64 (n, C)
                                   the present conditions' ions alone, in row order, and each condition's place in
                                   them (-1 absent): what the loader reads (`compact`)
  state.npy     uint8 (n,)         0 pending, `OK`, `TRUNCATED` (simulated from fragments of at most 2 cuts), or why
                                   not (`FAILURES`); the resume record
  rows.npy      int64 (n,)         with `--sample` only: the prior rows held (else row j is prior row j)
  build.json    counts, the model and conditioning, the condition mix, CPU and GPU seconds, memory, distributions

A build runs for `--minutes` (a GPU job stays within the queue's 15 minutes), then closes the store: rows are
simulated in random order, so the rows done are a uniform sample of the prior, usable as they stand (`ok`, `present`).
The same command resumes: rows whose state is 0 are simulated.

`real`. Validation spectra (held out of fwd-v2's training) simulated under their own conditions from the corpus
record store, and the entropy similarity of the kept ions (intensity p ** (1 / `intensity_power`)) to the measured
spectrum, by library: the fidelity of what `build` writes. Also, against the measured spectrum as the pack holds it
(its 64 heaviest peaks, annotated under the molecule's formula): the share of the annotated peaks (count, weight)
within `COVER_PPM` of a kept ion, and the share of the kept ions' mass on a measured peak; the ions present per
spectrum and the cumulative mass by rank.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from casmi import usage
from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, adduct_carrier, parse_adduct
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import (
    COSTS,
    H_SHIFTS,
    ITEMS,
    M_H,
    M_H2O,
    N_CARRIER,
    N_LOSS,
    BatchOverflow,
    BatchShape,
    Collator,
    MoleculeSource,
)
from casmi.molstore import MAX_FRAGMENTS, MolRecord, MolStore, record_from_graph
from casmi.spectra import LIB_INDEX, LIBS, AdductVocab, SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/aligned/synth2"
PACK = ROOT / "data/aligned/wpack2"
DATABASE = ROOT / "data/db/structures.parquet"
DB_TO_ROW = ROOT / "data/e2s/isomers/db_to_row.npy"
CORPUS_RECORDS = ROOT / "data/molstore/corpus"
SPLITS = ROOT / "data/splits"
CKPT = ROOT / "runs/forward/v2/best.pt"
AS_LIB, AS_DOMAIN = "enveda-180", "timstof"
NP_LIB = "enveda-np-examples"
TOP_ITEMS = 512
RANKS = (8, 16, 32, 64, 128, 256, 512)  # merged-ion ranks whose cumulative mass is reported
MERGE_PPM = 10.0
MERGE_ABS = 0.001
CHUNK = 256  # structures a worker reads and fragments at a time
HOLD = 12_000_000  # conditions a run holds in memory before writing them (4.6 GB; an 11-minute run makes ~6M)
ROLE_TRAIN = 1  # `casmi.aligned.pack.ROLE_TRAIN`

# Row states. A failure is at least `NO_ROW`.
PENDING, OK, TRUNCATED, NO_ROW, NO_GRAPH, FORMULA, UNUSABLE, SHAPE = 0, 1, 2, 16, 17, 18, 19, 20
FAILURES = {NO_ROW: "no_database_graph_row", NO_GRAPH: "no_drawn_graph", FORMULA: "graph_formula_differs",
            UNUSABLE: "unusable_record", SHAPE: "exceeds_batch_shape"}
I_H, I_O = ELEMENT_INDEX["H"], ELEMENT_INDEX["O"]


# --- conditions --------------------------------------------------------------------------------------------------

def draw_conditions(pools: list[np.ndarray], share: list[float], water: np.ndarray, n_o: np.ndarray, per: int,
                    rng: np.random.Generator) -> np.ndarray:
    """(len(n_o), per) reference spectra: each draw takes pool i with probability `share[i]` and one of its
    spectra (`pools[i]`: ids) uniformly, redrawn until the structure can form its adduct: `water` (per reference
    spectrum id, the adduct's water losses) at most the structure's oxygens `n_o`."""
    assert all(len(p) and water[p].min() == 0 for p, s in zip(pools, share, strict=True) if s > 0), \
        "every pool drawn from needs an adduct without water loss"
    sizes = np.array([len(p) for p in pools])
    flat = np.concatenate(pools)
    start = np.concatenate([[0], np.cumsum(sizes)])

    def draw(n: int) -> np.ndarray:
        pool = rng.choice(len(pools), n, p=share)
        return flat[start[pool] + (rng.random(n) * sizes[pool]).astype(np.int64)]

    need = np.repeat(n_o.astype(np.int64), per)
    pick = draw(len(need))
    bad = np.flatnonzero(water[pick] > need)
    while len(bad):
        pick[bad] = draw(len(bad))
        bad = bad[water[pick[bad]] > need[bad]]
    return pick.reshape(len(n_o), per)


def adduct_lines(adducts: AdductVocab) -> np.ndarray:
    """(adducts, 2): each adduct id's ion m/z as a line in the neutral monoisotopic mass, (at mass 0, slope)
    (`casmi.chem.Adduct.ion_mz`, which is linear)."""
    parsed = [parse_adduct(n) for n in adducts.names]
    at0 = np.array([a.ion_mz(0.0) for a in parsed])
    return np.stack([at0, np.array([a.ion_mz(1.0) for a in parsed]) - at0], 1)


def precursor_mz(lines: np.ndarray, adduct_id: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Ion m/z of neutral monoisotopic `mass` under each adduct id (`adduct_lines`)."""
    return lines[adduct_id, 0] + lines[adduct_id, 1] * mass


class Gathered:
    """`table[index[i]]` as `self[i]`: a per-spectrum column of the reference spectra's rows, not materialised."""

    def __init__(self, table: np.ndarray, index: np.ndarray):
        self.table, self.index = table, index

    def __getitem__(self, i):
        return self.table[self.index[i]]


class Conditions:
    """Spectra that are conditions only, in the fields `casmi.forward.data.Collator` reads of a `SpectrumStore`.
    Each holds one placeholder peak at its precursor: the item distribution does not depend on the peaks."""

    def __init__(self, adducts: AdductVocab, adduct_id: np.ndarray, precursor: np.ndarray, ce, lib_id: np.ndarray,
                 domain_id: np.ndarray):
        self.adducts, self.adduct_id, self.precursor_mz, self.ce = adducts, adduct_id, precursor, ce
        self.lib_id, self.domain_id = lib_id, domain_id

    def __len__(self) -> int:
        return len(self.adduct_id)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.precursor_mz[i:i + 1], np.ones(1, np.float32)


def carrier_hydrogens(adducts: AdductVocab) -> np.ndarray:
    """Hydrogens of each adduct's own carrier (`Collator.carrier_h`)."""
    carriers = [adduct_carrier(n)[1] for n in adducts.names]
    return np.array([c.get("H", 0) if c else 0 for c in carriers], np.int64)


def item_offsets(adducts: AdductVocab) -> np.ndarray:
    """(adducts, ITEMS) float64: an item's m/z less its fragment formula's neutral mass
    (`casmi.forward.data.item_table`'s arithmetic), NaN for the carrier items of an adduct without a carrier. Which
    items exist for a formula (hydrogens, oxygens, the precursor bound) is the model's `item_valid`."""
    out = np.full((len(adducts), ITEMS), np.nan)
    for a in range(len(adducts)):
        charge = int(adducts.charge[a])
        deltas = (M_H if charge > 0 else -M_H, float(adducts.carrier_mass[a]))
        for hi, h in enumerate(H_SHIFTS.tolist()):
            for loss in range(N_LOSS):
                for k in range(N_CARRIER):
                    out[a, (hi * N_LOSS + loss) * N_CARRIER + k] = h * M_H - loss * M_H2O + deltas[k] - charge * ELECTRON
    return out


# --- ions --------------------------------------------------------------------------------------------------------

def select_ions(logp: torch.Tensor, mz: torch.Tensor, row_spec: torch.Tensor, n_spec: int, top_items: int, k: int,
                ppm: float = MERGE_PPM, tol_abs: float = MERGE_ABS
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each spectrum's `k` heaviest ions from item rows: `logp` (rows, items) item log-weights (-inf: no such item),
    `mz` (rows, items) their m/z, `row_spec` each row's spectrum (rows of spectra >= `n_spec` are padding).

    Per spectrum: the weights normalised over its items; its `top_items` heaviest items sorted by m/z and merged in
    runs whose neighbours lie within max(ppm, tol_abs) (a run's mass the sum, its m/z the mass-weighted mean); the
    `k` heaviest runs. Returns m/z (n_spec, k) float64 (0 absent), log mass (n_spec, k) (-inf absent), both by
    descending mass, the mass of the `top_items` items (n_spec,), and the mass of the heaviest r runs for r in
    `RANKS` (n_spec, len(RANKS)): what a larger `k` would hold."""
    assert k <= top_items
    spec = row_spec[:, None].expand_as(logp)
    keep = torch.isfinite(logp) & (spec < n_spec)
    lp, m, s = logp[keep].double(), mz[keep].double(), spec[keep]
    peak = torch.full((n_spec,), -torch.inf, dtype=lp.dtype, device=lp.device).scatter_reduce(0, s, lp, "amax")
    peak = torch.where(torch.isfinite(peak), peak, 0.0)
    total = torch.zeros_like(peak).index_add_(0, s, torch.exp(lp - peak[s]))
    lp = lp - (peak + torch.log(total))[s]
    # By spectrum, then descending weight, in one sort: normalised log-weights lie in (-4096, 0].
    order = torch.argsort(s.double() * 4096.0 - lp.clamp(min=-4095.0))
    lp, m, s = lp[order], m[order], s[order]
    count = torch.bincount(s, minlength=n_spec)
    rank = torch.arange(len(s), device=s.device) - (torch.cumsum(count, 0) - count)[s]
    top = rank < top_items
    P = torch.zeros((n_spec, top_items), dtype=lp.dtype, device=lp.device)
    M = torch.full_like(P, torch.inf)
    P[s[top], rank[top]] = torch.exp(lp[top])
    M[s[top], rank[top]] = m[top]
    held = P.sum(1)
    M, by_mz = M.sort(1)
    P = P.gather(1, by_mz)
    # Padding (m/z inf, mass 0) sorts last; it joins the last run or forms empty ones, adding no mass either way.
    opens = (M[:, 1:] - M[:, :-1]) > torch.clamp(ppm * 1e-6 * M[:, 1:], min=tol_abs)
    run = torch.cat([torch.zeros_like(opens[:, :1]), opens], 1).long().cumsum(1)
    mass = torch.zeros_like(P).scatter_add_(1, run, P)
    moment = torch.zeros_like(P).scatter_add_(1, run, P * torch.where(P > 0, M, 0.0))
    mass, heaviest = mass.sort(1, descending=True)
    at = torch.tensor([min(r, top_items) - 1 for r in RANKS], device=mass.device)
    cumulative = mass.cumsum(1)[:, at]
    mass, heaviest = mass[:, :k], heaviest[:, :k]
    present = mass > 0
    ion_mz = torch.where(present, moment.gather(1, heaviest) / torch.where(present, mass, 1.0), 0.0)
    return ion_mz, torch.log(mass), held, cumulative


# --- transient records -------------------------------------------------------------------------------------------

class RecordStore:
    """One record as the store of one molecule (index 0): what `Collator` reads of a `MolStore`."""

    def __init__(self, record: MolRecord):
        self.record = record
        self.atom_off = (0, len(record.atom_feat))

    def atoms(self, i: int) -> np.ndarray:
        return self.record.atom_feat

    def bond_arrays(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.record.bonds, self.record.bond_feat

    def fragments(self, i: int):
        r = self.record
        return r.frag_lo, r.frag_hi, r.frag_cuts, r.frag_cut_bonds, r.frag_formula

    def formula_table(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.record.formulas, self.record.formula_mass


def record_cost(record: MolRecord, n_spec: int) -> np.ndarray:
    """`casmi.forward.data.item_costs` of one record with `n_spec` condition-only spectra (one peak each)."""
    frags, formulas = len(record.frag_lo), len(record.formula_mass)
    return np.array([1, len(record.atom_feat) + 1, frags, len(record.bonds), formulas, n_spec, n_spec * formulas,
                     n_spec * frags, n_spec], np.int64)


def graph_formula(atoms: np.ndarray) -> np.ndarray:
    """Element counts (`casmi.chem.ELEMENTS` order) of a drawn graph's atoms (`casmi.structure.graph`)."""
    from casmi.structure.graph import HS

    counts = np.bincount(atoms[:, 0], minlength=len(ELEMENT_MASSES)).astype(np.int64)
    counts[I_H] += int(atoms[:, HS].astype(np.int64).sum())
    return counts


def graph_record(atoms: np.ndarray, bonds: np.ndarray, bond_feat: np.ndarray, formula: np.ndarray
                 ) -> tuple[MolRecord | None, int]:
    """A drawn graph's fragment record and its state (`OK`, `TRUNCATED`), or None and why not: no atoms, a formula
    other than `formula`, or a record that overflows at two cuts."""
    from casmi.structure.graph import HS, clipped

    if not len(atoms):
        return None, NO_GRAPH
    if not np.array_equal(graph_formula(atoms), formula):
        return None, FORMULA
    record = record_from_graph(clipped(atoms), bonds, bond_feat, atoms[:, HS])
    if record.status == 2:
        return None, UNUSABLE
    return record, TRUNCATED if record.status == 1 else OK


class GraphRecords:
    """Unit i's record from the drawn-graph store's row `graph_row[i]`, checked against `formula[formula_row[i]]`.
    The store's columns are opened by the first call (`fit_shape`'s, in the parent: the workers inherit the maps)
    and are never pickled."""

    def __init__(self, root: Path, graph_row: np.ndarray, formula: np.ndarray, formula_row: np.ndarray):
        self.root, self.graph_row, self.formula, self.formula_row = Path(root), graph_row, formula, formula_row
        self._cols = None

    def __getstate__(self) -> dict:
        return self.__dict__ | {"_cols": None}  # the maps are reopened, never pickled

    def __call__(self, units: np.ndarray) -> list[tuple[MolRecord | None, int]]:
        from casmi.cache import CSRCache
        from casmi.structure.graph import GROUPS

        if self._cols is None:
            self._cols = CSRCache(self.root, None, GROUPS).columns()
        c = self._cols
        out: list = [None] * len(units)
        for j in np.argsort(self.graph_row[units], kind="stable").tolist():  # the store's order: reads run forward
            r = int(self.graph_row[units[j]])
            a, b = slice(c["atom_off"][r], c["atom_off"][r + 1]), slice(c["bond_off"][r], c["bond_off"][r + 1])
            out[j] = graph_record(np.asarray(c["atom"][a]), c["bond"][b], c["bond_feat"][b],
                                  self.formula[self.formula_row[units[j]]])
        return out


class StoreRecords:
    """Unit i's record read from a `MolStore` at `mol[i]`."""

    def __init__(self, path: Path, mol: np.ndarray):
        self.path, self.mol = Path(path), mol
        self._store = None

    def __getstate__(self) -> dict:
        return self.__dict__ | {"_store": None}

    def __call__(self, units: np.ndarray) -> list[tuple[MolRecord | None, int]]:
        if self._store is None:
            self._store = MolStore(self.path)
        st, out = self._store, []
        for m in self.mol[units].tolist():
            status = int(st.status[m])
            if status == 2:
                out.append((None, UNUSABLE))
            else:
                out.append((MolRecord(status, st.atoms(m), *st.bond_arrays(m), *st.fragments(m), *st.formula_table(m)),
                            TRUNCATED if status == 1 else OK))
        return out


class PackedRecords(IterableDataset):
    """Batches of `collator.shape` over units in order. Unit i is one structure (`source([i])`: its record and
    state) with the consecutive spectra `spec_lo[i] : spec_lo[i] + spec_n[i]` of the collator's conditions. A worker
    takes every `num_workers`-th chunk of `CHUNK` units, makes their records, and packs them greedily into batches,
    carrying the units that do not fill a batch into its next chunk; records are dropped once collated.

    Yields {"buf", "n_spectra"} of `Collator` plus `owner` (each spectrum's id), `state` (each spectrum's
    structure's, `OK` or `TRUNCATED`), `row_mass` (item_rows,) float64 (each item row's formula mass), `failed`
    ((n, 2) int64: first spectrum and state of the units not simulated since the last batch) and `usage`
    (`casmi.usage.process()`); a final {"buf": None, ...} carries failures no batch followed."""

    def __init__(self, source, spec_lo: np.ndarray, spec_n: np.ndarray, collator: Collator, chunk: int = CHUNK):
        self.source, self.spec_lo, self.spec_n, self.collator, self.chunk = source, spec_lo, spec_n, collator, chunk

    def _part(self, items: list, states: list[int], batch: dict, failed: list) -> dict:
        owner = np.concatenate([np.asarray(specs, np.int64) for _, specs in items])
        row_mass = np.zeros(self.collator.shape.item_rows)
        record_specs = [(src.store.record, len(specs)) for src, specs in items]
        masses = np.concatenate([np.tile(record.formula_mass, count) for record, count in record_specs])
        row_mass[:len(masses)] = masses
        assert batch["n_spectra"] == len(owner)
        fragments = [len(record.frag_lo) for record, _ in record_specs]
        pairs = sum(n * count for n, (_, count) in zip(fragments, record_specs, strict=True))
        work = (len(items), sum(len(record.atom_feat) + 1 for record, _ in record_specs),
                sum(fragments), sum(n * n for n in fragments), pairs, len(masses))
        out = batch | {"owner": torch.from_numpy(owner), "row_mass": torch.from_numpy(row_mass),
                       "state": torch.from_numpy(np.repeat(np.asarray(states, np.uint8), [len(s) for _, s in items])),
                       "failed": np.array(failed, np.int64).reshape(-1, 2), "usage": usage.process(), "work": work}
        failed.clear()
        return out

    def _emit(self, pending: list[tuple[int, MolRecord, int]], failed: list):
        from casmi.forward.train import collate_fitting

        units = [(MoleculeSource(RecordStore(rec), 0), list(range(int(self.spec_lo[u]), int(self.spec_lo[u] + self.spec_n[u]))),
                  state) for u, rec, state in pending]
        try:
            groups = [units]
            parts = [collate_fitting(self.collator, [(src, specs) for src, specs, _ in units])]
        except BatchOverflow:  # a structure no batch holds: collate one at a time, drop it
            groups, parts = [], []
            for unit in units:
                try:
                    parts.append(collate_fitting(self.collator, [unit[:2]]))
                    groups.append([unit])
                except BatchOverflow:
                    failed.append((unit[1][0], SHAPE))
        for group, split in zip(groups, parts, strict=True):
            state_of = {id(src): state for src, _, state in group}
            for items, batch in split:
                yield self._part(items, [state_of[id(src)] for src, _ in items], batch, failed)

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (0, 1) if info is None else (info.id, info.num_workers)
        limits = self.collator.shape.limits()
        pending, failed, total = [], [], np.zeros(len(COSTS), np.int64)
        for c, a in enumerate(range(0, len(self.spec_lo), self.chunk)):
            if c % workers != worker:
                continue
            units = np.arange(a, min(a + self.chunk, len(self.spec_lo)))
            for u, (record, state) in zip(units.tolist(), self.source(units), strict=True):
                if record is None:
                    failed.append((int(self.spec_lo[u]), state))
                    continue
                cost = record_cost(record, int(self.spec_n[u]))
                if pending and (total + cost > limits).any():
                    yield from self._emit(pending, failed)
                    pending, total = [], np.zeros(len(COSTS), np.int64)
                pending.append((u, record, state))
                total += cost
        if pending:
            yield from self._emit(pending, failed)
        if failed:
            yield {"buf": None, "failed": np.array(failed, np.int64).reshape(-1, 2), "usage": usage.process()}


def fit_shape(source, spec_n: np.ndarray, cfg, pair_budget: int, sample: int = 2048) -> BatchShape:
    """The static batch shape for these units (`casmi.forward.train.fit_batch_shape` on the costs of `sample` evenly
    spaced ones), every dimension at least what the largest record the store admits needs alone."""
    from casmi.forward.train import fit_batch_shape

    units = np.unique(np.linspace(0, len(spec_n) - 1, min(sample, len(spec_n))).astype(np.int64))
    costs = [record_cost(rec, int(spec_n[u])) for u, (rec, _) in zip(units.tolist(), source(units), strict=True)
             if rec is not None]
    assert costs, "no usable structure among the sampled units"
    shape = fit_batch_shape(np.stack(costs), cfg, pair_budget)
    up = lambda x: -(-int(x) // 64) * 64  # noqa: E731
    most = int(spec_n.max()) * MAX_FRAGMENTS + 1
    return dataclasses.replace(
        shape, rows=max(shape.rows, 2), formulas=max(shape.formulas, up(MAX_FRAGMENTS)),
        chunks=max(shape.chunks, -(-MAX_FRAGMENTS // shape.chunk_len) + max(shape.rows, 2)),
        item_rows=max(shape.item_rows, up(most)), pairs=max(shape.pairs, up(most)), bonds=max(shape.bonds, 256),
        edges=max(shape.edges, 16 * shape.spectra))


# --- the model's pass --------------------------------------------------------------------------------------------

class Simulation:
    """The forward model over a `PackedRecords` stream. Iterating yields per batch (owner spectrum ids, their
    structures' states, ion m/z (n, k) float32, ion log mass (n, k) float32, failures (n, 2)); a batch of failures
    alone has empty arrays. `gpu_s` is the time the device was busy (forward pass and ion selection, synchronised
    by the read-back), `cpu` the workers' readings, `mass_at_rank()` the mean share of a spectrum's item mass in
    its heaviest r merged ions, r in `RANKS`."""
    WORK = ("molecules", "graph_tokens", "fragments", "fragment_attention_cells", "ion_pairs", "item_rows")

    def __init__(self, model, cfg, dataset: PackedRecords, adducts: AdductVocab, workers: int, top_items: int, k: int):
        from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
        from casmi.device import amp_dtype

        self.device = next(model.parameters()).device
        self.dataset, self.workers, self.top_items, self.k = dataset, workers, top_items, k
        self.forward = GraphedForward(model, compile_static(model, cfg.compile_mode),
                                      StaticBatch(dataset.collator.shape, self.device), amp_dtype())
        self.offsets = torch.from_numpy(item_offsets(adducts)).to(self.device)
        self.gpu_s, self.batches, self.cpu = 0.0, 0, usage.Workers()
        self.work = np.zeros(len(self.WORK), np.int64)
        self.neural_readback_ms = []
        self.rank_mass, self.spectra = torch.zeros(len(RANKS), dtype=torch.float64, device=self.device), 0

    def mass_at_rank(self) -> dict[str, float]:
        mean = (self.rank_mass / max(self.spectra, 1)).tolist()
        return {str(r): m for r, m in zip(RANKS, mean, strict=True)}

    @torch.no_grad()
    def __iter__(self):
        loader = DataLoader(self.dataset, batch_size=None, num_workers=self.workers, pin_memory=True,
                            prefetch_factor=2 if self.workers else None)
        none = np.zeros((0, self.k), np.float32)
        for batch in loader:
            self.cpu.add(batch["usage"])
            if batch["buf"] is None:
                yield np.zeros(0, np.int64), np.zeros(0, np.uint8), none, none, np.asarray(batch["failed"])
                continue
            t = time.perf_counter()
            out = self.forward(batch["buf"])
            views = self.forward.batch.views
            row_spec = views["row_spec"].long()
            mz = batch["row_mass"].to(self.device)[:, None] + self.offsets[views["adduct_id"].long()[row_spec]]
            ion_mz, ion_logp, _, cumulative = select_ions(out["log_item"].float(), mz, row_spec, batch["n_spectra"],
                                                          self.top_items, self.k)
            self.rank_mass += cumulative.sum(0)
            self.spectra += batch["n_spectra"]
            ion_mz, ion_logp = ion_mz.float().cpu().numpy(), ion_logp.float().cpu().numpy()
            seconds = time.perf_counter() - t
            self.gpu_s += seconds
            self.neural_readback_ms.append(1000 * seconds)
            self.work += batch["work"]
            self.batches += 1
            yield batch["owner"].numpy(), batch["state"].numpy(), ion_mz, ion_logp, np.asarray(batch["failed"])


def load(ckpt: Path):
    """fwd-v2 on the GPU and its training configuration; refuses a model whose item distribution reads the peaks."""
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.score import load_model

    use_expandable_segments()
    model, cfg = load_model(ckpt, torch.device("cuda"))
    assert cfg.architecture == "graph" and not model.per_peak_noise, "a forward model that reads no observed peak"
    return model, cfg


# --- build -------------------------------------------------------------------------------------------------------

def prior_graph_rows(pack: Path, rows: np.ndarray | None = None) -> np.ndarray:
    """The drawn-graph store row of every pack prior row (`casmi.aligned.pack.prior_keys`): the isomer-store row of
    the database row of its key; -1 without one."""
    from casmi.aligned.pack import prior_keys

    keys = prior_keys(pack)
    prior = (keys if rows is None else keys.gather(rows)).to_frame()
    db = (pl.scan_parquet(DATABASE).select("ik14").with_row_index("db_row")
          .join(prior.lazy().unique(), on="ik14", how="semi").collect(engine="streaming"))
    assert db["ik14"].is_unique().all(), "the database holds one row per InChIKey14"
    db_row = prior.join(db, on="ik14", how="left", maintain_order="left")["db_row"]
    to_row = np.load(DB_TO_ROW, mmap_mode="r")
    return np.where(db_row.is_null().to_numpy(), -1, to_row[db_row.fill_null(0).to_numpy().astype(np.int64)]).astype(np.int64)


def reference_pools(spectra: SpectrumStore, pack: Path) -> dict[str, np.ndarray]:
    """Reference spectra (corpus ids) whose conditions are drawn, by pool: the pack's Enveda-180 training spectra,
    and every enveda-np-examples spectrum; singly charged, adduct known."""
    rows = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id", "role"])
    train = rows.filter((pl.col("role") & ROLE_TRAIN) > 0)["spec_id"].to_numpy()
    single = (spectra.adduct_id >= 0) & (np.abs(spectra.adducts.charge)[np.maximum(spectra.adduct_id, 0)] == 1) \
        & (spectra.domain_id == DOMAIN_INDEX[AS_DOMAIN])
    return {AS_LIB: train[single[train] & (spectra.lib_id[train] == LIB_INDEX[AS_LIB])],
            NP_LIB: np.flatnonzero(single & (spectra.lib_id == LIB_INDEX[NP_LIB]))}


def summary(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.01, 0.1, 0.5, 0.9, 0.99]) if len(x) else np.full(5, np.nan)
    return {"mean": float(np.mean(x)) if len(x) else None} | dict(zip(("p01", "p10", "p50", "p90", "p99"), q.tolist(), strict=True))


def ion_statistics(logp: np.ndarray, k: int) -> dict:
    """Of spectra's kept ions (`logp` (n, k), descending, -inf absent): the histogram of ions present, the
    cumulative mass at ranks 8, 16, 32, 64 (mean and quantiles), and how many ions weigh at least a share of the
    heaviest (the weight is on the scale of the pack's `p_w`, sqrt of relative intensity)."""
    p = np.exp(logp.astype(np.float64))
    cum = np.cumsum(p, 1)
    rel = p / np.maximum(p[:, :1], 1e-300)
    return {"spectra": len(p), "ions_present_hist": np.bincount(np.isfinite(logp).sum(1), minlength=k + 1).tolist(),
            "ions_present": summary(np.isfinite(logp).sum(1)),
            "mass_at_rank": {str(r): summary(cum[:, r - 1]) for r in (8, 16, 32, 64) if r <= k},
            "ions_at_least": {f"{t:g}_of_heaviest": summary((rel >= t).sum(1)) for t in (0.3, 0.1, 0.03, 0.01)}}


def open_arrays(out: Path, n: int, conditions: int, top: int) -> dict[str, np.memmap]:
    """The store's arrays, created (ions absent, rows pending) or reopened."""
    specs = {"ion_mz": (np.float32, (n, conditions, top)), "ion_logp": (np.float16, (n, conditions, top)),
             "state": (np.uint8, (n,))}
    arrays = {}
    for name, (dtype, shape) in specs.items():
        path = out / f"{name}.npy"
        if path.exists():
            arrays[name] = np.load(path, mmap_mode="r+")
            assert arrays[name].shape == shape and arrays[name].dtype == dtype, f"{path} is of another build"
        else:  # under another name until whole: a build stopped here starts the array again
            new = np.lib.format.open_memmap(path.with_suffix(".new"), "w+", dtype, shape)
            if name == "ion_logp":
                for a in range(0, n, 1 << 18):  # absent everywhere, in bounded pieces
                    new[a:a + (1 << 18)] = -np.inf
            new.flush()
            del new
            os.replace(path.with_suffix(".new"), path)
            arrays[name] = np.load(path, mmap_mode="r+")
    return arrays


class Results:
    """A run's results held in memory and written in one ascending pass (`flush`). Rows are simulated in random order
    and a page of the arrays holds 16-32 conditions, so writing each batch through the map lets the kernel write
    every page back many times over (on btrfs each a new extent: job 20905 left 932k extents in `ion_mz.npy` and
    slowed from 4.6k to 0.5k structures/s); one pass a run writes each page once. Held: 384 B a condition."""

    def __init__(self, arrays: dict[str, np.ndarray], conditions: int):
        self.arrays, self.C = arrays, conditions
        self.owner, self.state, self.mz, self.logp, self.failed = [], [], [], [], []
        self.held = 0

    def add(self, owner: np.ndarray, state: np.ndarray, mz: np.ndarray, logp: np.ndarray, failed: np.ndarray) -> None:
        self.owner.append(owner.copy())
        self.state.append(state.copy())
        self.mz.append(mz.astype(np.float32))
        self.logp.append(logp.astype(np.float16))
        self.failed += failed.tolist()
        self.held += len(owner)

    def flush(self) -> None:
        """Ions by ascending row, then the states: a row is done with its last condition (a batch may split a
        row's), and a failure's rows are absent whatever was written for them."""
        C, a = self.C, self.arrays
        n, k = a["state"].shape[0], a["ion_mz"].shape[-1]
        owner = np.concatenate(self.owner) if self.owner else np.zeros(0, np.int64)
        order = np.argsort(owner, kind="stable")
        owner = owner[order]
        for name, parts in (("ion_mz", self.mz), ("ion_logp", self.logp)):
            if parts:
                values, flat = np.concatenate(parts)[order], a[name].reshape(n * C, k)
                for i in range(0, len(owner), 1 << 20):
                    flat[owner[i:i + (1 << 20)]] = values[i:i + (1 << 20)]
                del values
        if self.state:
            state = np.concatenate(self.state)[order]
            last = owner % C == C - 1
            a["state"][owner[last] // C] = state[last]
        for first, code in self.failed:
            r = first // C
            a["ion_mz"][r], a["ion_logp"][r], a["state"][r] = 0, -np.inf, code
        for x in a.values():
            x.flush()
        self.owner, self.state, self.mz, self.logp, self.failed, self.held = [], [], [], [], [], 0


def save_whole(path: Path, x: np.ndarray) -> None:
    """`np.save` under another name, then renamed: a reader that mapped the old file keeps it whole."""
    with open(path.with_suffix(".new"), "wb") as f:
        np.save(f, x)
    os.replace(path.with_suffix(".new"), path)


def compact(out: Path, arrays: dict[str, np.ndarray], present: np.ndarray) -> None:
    """The present (row, condition) pairs' ions alone, in row order: what a trainer reads. The full arrays are sparse
    until the build ends (random rows of 6.4 GB: a loader page-faults on every draw, job 20929 fell to 3.7
    steps/s); these hold only what exists and are small enough to stay in the page cache."""
    n, C = present.shape
    K = arrays["ion_mz"].shape[-1]
    at = np.full(n * C, -1, np.int64)
    at[present.reshape(-1)] = np.arange(int(present.sum()))
    flat = {k: arrays[k].reshape(n * C, K) for k in ("ion_mz", "ion_logp")}
    where = np.flatnonzero(present.reshape(-1))
    for name, dtype in (("ion_mz", np.float32), ("ion_logp", np.float16)):
        new = np.lib.format.open_memmap(out / f"c_{name}.new", "w+", dtype, (len(where), K))
        for a in range(0, len(where), 1 << 18):
            new[a:a + (1 << 18)] = flat[name][where[a:a + (1 << 18)]]
        new.flush()
        del new
        os.replace(out / f"c_{name}.new", out / f"c_{name}.npy")
    save_whole(out / "c_at.npy", at.reshape(n, C))


def conditions(args, spectra: SpectrumStore, formula: np.ndarray, rows: np.ndarray) -> tuple:
    """The conditions of `rows`, drawn once from the seed (a resumed build draws the same), saved to the store, or
    checked against it where it holds them: (pools, share, pick, cond_adduct, cond_ce, cond_pmz); `pick` the
    reference spectra (corpus ids, (n, C))."""
    out, adducts = args.out, spectra.adducts
    pools = reference_pools(spectra, args.pack)
    share = [1.0 - args.np_share, args.np_share]
    counts = np.asarray(formula[rows] if args.sample else formula)
    pick = draw_conditions(list(pools.values()), share, adducts.water[np.maximum(spectra.adduct_id, 0)],
                           counts[:, I_O], args.conditions, np.random.default_rng([args.seed, 1]))
    cond_adduct = spectra.adduct_id[pick].astype(np.int16)
    lines = adduct_lines(adducts)
    cond_pmz = precursor_mz(lines, cond_adduct, (counts.astype(np.float64) @ ELEMENT_MASSES)[:, None])
    cond_energies = spectra.ce[pick].astype(np.float32)
    cond_ce = cond_energies[..., 0]
    for name, x in (("cond_adduct", cond_adduct), ("cond_ce", cond_ce), ("cond_pmz", cond_pmz), ("adduct_line", lines),
                    ("cond_energies", cond_energies)):
        if (out / f"{name}.npy").exists():
            assert np.array_equal(np.load(out / f"{name}.npy"), x, equal_nan=True), f"{name} is of another build"
        else:
            np.save(out / f"{name}.npy", x)
    return pools, share, pick, cond_adduct, cond_ce, cond_pmz


def build(args) -> None:
    start = time.monotonic()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    C, K = args.conditions, args.top
    with usage.Scope() as scope:
        spectra = SpectrumStore()
        adducts = spectra.adducts
        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        N = len(np.load(args.pack / "prior_off.npy", mmap_mode="r")) - 1
        graph_row = prior_graph_rows(args.pack)
        assert len(graph_row) == N == len(formula), "a graph row per prior row"
        rows = np.arange(N)
        if args.sample:  # a profile of the real path: a uniform sample of the rows
            rows = np.sort(np.random.default_rng(args.seed).choice(N, args.sample, replace=False))
            np.save(out / "rows.npy", rows)
        n = len(rows)

        pools, share, pick, cond_adduct, cond_ce, cond_pmz = conditions(args, spectra, formula, rows)
        conds = Conditions(adducts, cond_adduct.reshape(-1), cond_pmz.reshape(-1), Gathered(spectra.ce, pick.reshape(-1)),
                           np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), n * C), np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), n * C))

        arrays = open_arrays(out, n, C, K)
        state = arrays["state"]
        state[(np.asarray(state) == PENDING) & (graph_row[rows] < 0)] = NO_ROW
        todo = np.flatnonzero(np.asarray(state) == PENDING)
        todo = todo[np.random.default_rng([args.seed, 2]).permutation(len(todo))]  # every batch a like mix of sizes
        resumed = n - len(todo) - int((graph_row[rows] < 0).sum())
        print(f"{n} rows, {len(todo)} to simulate, {resumed} done before, {time.monotonic() - start:.0f}s", flush=True)

        sim = None
        if len(todo) and args.minutes > 0:
            from casmi.forward.train import make_collator
            from casmi.structure.graph import graph_cache

            model, cfg = load(args.ckpt)
            source = GraphRecords(graph_cache().root, graph_row[rows[todo]], formula, rows[todo])
            spec_n = np.full(len(todo), C, np.int64)
            shape = fit_shape(source, spec_n, cfg, args.pair_budget or cfg.pair_budget)
            dataset = PackedRecords(source, todo * C, spec_n, make_collator(conds, shape, cfg))
            sim = Simulation(model, cfg, dataset, adducts, args.workers, TOP_ITEMS, K)
            results = Results(arrays, C)
            done, t0 = 0, time.monotonic()
            for b, (owner, st, mz, logp, failed) in enumerate(sim):
                results.add(owner, st, mz, logp, failed)
                if results.held >= HOLD:
                    results.flush()
                done += len(owner) // C + len(failed)
                if b % 200 == 0:
                    print(f"batch {b}: {done}/{len(todo)} structures, {time.monotonic() - t0:.0f}s, gpu {sim.gpu_s:.0f}s",
                          flush=True)
                if time.monotonic() - start > 60 * args.minutes:  # the budget: what is done is a uniform sample
                    break
            loop_s = time.monotonic() - t0
            results.flush()

        st = np.asarray(state)
        ok = (st == OK) | (st == TRUNCATED)
        save_whole(out / "ok.npy", ok)
        present = np.zeros((n, C), bool)
        for a in range(0, n, 1 << 18):
            present[a:a + (1 << 18)] = np.asarray(arrays["ion_mz"][a:a + (1 << 18), :, 0]) > 0
        present &= ok[:, None]  # a pending row may hold the conditions written before a stop: it is simulated again
        save_whole(out / "present.npy", present)
        compact(out, arrays, present)
        # Distributions on at most 400k simulated rows (evenly spaced): bounded memory, percent-level precision.
        some = np.flatnonzero(ok)
        some = some[np.linspace(0, len(some) - 1, min(len(some), 400_000)).astype(np.int64)] if len(some) else some
        stats = ion_statistics(np.concatenate([np.asarray(arrays["ion_logp"][some[a:a + 50_000]], np.float32)
                                               for a in range(0, len(some), 50_000)] or [np.zeros((0, C, K), np.float32)]
                                              ).reshape(-1, K), K)
        ad, n_ok = cond_adduct[ok].ravel(), max(int(ok.sum()) * C, 1)
        ce = cond_ce[ok].ravel()
        level = np.where(np.isnan(ce), -1.0, np.round(ce, 1))  # the loader's stratum key (`wdata.Templates._level`)
        strata, strata_n = np.unique(ad.astype(np.int64) * 100_000 + np.round(level * 10).astype(np.int64) + 10,
                                     return_counts=True)
        report = {
            "rows": n, "prior_rows": N, "sample": args.sample, "conditions": C, "top": K, "ok": int(ok.sum()),
            "truncated_to_two_cuts": int((st == TRUNCATED).sum()),
            "not_simulated": {name: int((st == code).sum()) for code, name in FAILURES.items()},
            "model": {"ckpt": os.path.relpath(args.ckpt, ROOT), "as_lib": AS_LIB, "as_domain": AS_DOMAIN,
                      "distribution": "item distribution over the valid items, noise share left out; over intensity ** 0.5",
                      "top_items": TOP_ITEMS, "merge_ppm": MERGE_PPM, "merge_abs": MERGE_ABS},
            "condition_draw": {"pools": {k: len(v) for k, v in pools.items()}, "share": dict(zip(pools, share, strict=True)),
                               "seed": args.seed, "rule": "adduct water losses <= oxygens"},
            "adduct_mix": {adducts.names[a]: float((ad == a).sum() / n_ok) for a in np.unique(ad).tolist()},
            "ce_mix": {("unknown" if np.isnan(v) else f"{v:g}"): float(c / n_ok)
                       for v, c in zip(*np.unique(ce, return_counts=True, equal_nan=True), strict=True)},
            "adduct_ce_mix": [{"adduct_id": key // 100_000, "adduct": adducts.names[key // 100_000],
                               "ce": None if key % 100_000 < 10 else (key % 100_000 - 10) / 10, "share": c / n_ok}
                              for key, c in sorted(zip(strata.tolist(), strata_n.tolist(), strict=True), key=lambda x: -x[1])],
            "pending": int((st == PENDING).sum()), "present": int(present.sum()), "ions": stats,
            "resumed_rows": resumed, "seconds": time.monotonic() - start, "main": usage.process(),
        }
        if sim is not None:
            report |= {"simulated_this_run": done, "batches": sim.batches, "loop_seconds": loop_s,
                       "gpu_seconds": sim.gpu_s, "mean_mass_at_rank_this_run": sim.mass_at_rank(), "gpu_peak_gb": torch.cuda.max_memory_allocated() / usage.GIB,
                       "workers": sim.cpu.report(), "shape": dataclasses.asdict(dataset.collator.shape)}
    report["scope"] = scope.report()
    runs = json.loads((out / "build.json").read_text())["runs"] if (out / "build.json").exists() else []
    report["runs"] = [*runs, {k: report.get(k) for k in ("simulated_this_run", "seconds", "gpu_seconds", "workers", "scope")}]
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


# --- fidelity ----------------------------------------------------------------------------------------------------

COVER_PPM = 20.0


def coverage(peak_mz: np.ndarray, peak_w: np.ndarray, annotated: np.ndarray, off: np.ndarray, ion_mz: np.ndarray,
             ion_p: np.ndarray, ppm: float = COVER_PPM) -> dict[str, np.ndarray]:
    """Per spectrum s (measured peaks `off[s]:off[s + 1]` with weights and whether annotated; simulated ions
    `ion_mz[s]`, 0 absent, with masses `ion_p[s]`): its annotated peaks, the share of them (count, weight) within
    `ppm` of a simulated ion (NaN without annotated peaks), and the share of the simulated mass within `ppm` of any
    measured peak."""
    n = len(off) - 1
    out = {k: np.full(n, np.nan) for k in ("annotated", "count", "weight", "ion_mass")}
    for s in range(n):
        m, w, ann = (x[off[s]:off[s + 1]] for x in (peak_mz, peak_w, annotated))
        has = ion_mz[s] > 0
        ions = np.sort(ion_mz[s][has])
        out["annotated"][s] = ann.sum()
        if not len(ions) or not len(m):
            continue
        at = np.clip(np.searchsorted(ions, m), 1, len(ions) - 1) if len(ions) > 1 else np.zeros(len(m), np.int64)
        near = np.minimum(np.abs(ions[at] - m), np.abs(ions[at - 1] - m))
        hit = near <= ppm * 1e-6 * m
        if ann.any():
            out["count"][s] = hit[ann].mean()
            out["weight"][s] = w[ann & hit].sum() / max(w[ann].sum(), 1e-12)
        order = np.argsort(m)
        ms = m[order]
        at = np.clip(np.searchsorted(ms, ion_mz[s][has]), 1, len(ms) - 1) if len(ms) > 1 else np.zeros(int(has.sum()), np.int64)
        x = ion_mz[s][has]
        near = np.minimum(np.abs(ms[at] - x), np.abs(ms[at - 1] - x))
        out["ion_mass"][s] = ion_p[s][has][near <= ppm * 1e-6 * x].sum() / ion_p[s][has].sum()
    return out


def measured_annotations(spectra: SpectrumStore, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pack's view of corpus spectra `ids` (`casmi.aligned.pack.build`): the m/z and weight of each one's
    `PEAKS` heaviest peaks, whether a subformula of its molecule's formula fits, and the peak offsets."""
    from casmi.aligned.annotate import ALTS, annotate_spectra
    from casmi.aligned.pack import PEAKS, STRUCTURES, top_peaks
    from casmi.inverse.annotate import N_ELEMENTS, formula_counts, ion_deltas

    st = pl.read_parquet(STRUCTURES, columns=["mol_id", "formula"])
    by_mol = np.zeros((int(st["mol_id"].max()) + 1, N_ELEMENTS), np.int16)
    by_mol[st["mol_id"].to_numpy()] = formula_counts(st["formula"].to_list())
    off = np.concatenate([[0], np.cumsum(np.minimum(np.diff(spectra.peak_off)[ids], PEAKS))]).astype(np.int64)
    n = int(off[-1])
    mz, w = np.zeros(n), np.zeros(n, np.float32)
    top_peaks(spectra.mz, spectra.intensity, spectra.peak_off, ids, PEAKS, mz, w, off)
    charge, carrier = spectra.adducts.charge, spectra.adducts.carrier_mass
    deltas = np.stack([ion_deltas(int(charge[a]), float(carrier[a])) for a in range(len(charge))])[spectra.adduct_id[ids]]
    alt, err = np.zeros((n, ALTS, N_ELEMENTS), np.uint8), np.zeros((n, ALTS), np.int16)
    kind, fit = np.zeros((n, ALTS), np.uint8), np.zeros(n, np.uint8)
    annotate_spectra(by_mol[spectra.mol_id[ids]], deltas, mz, off, alt, err, kind, fit)
    return mz, w, fit > 0, off

def real(args) -> None:
    from casmi.eval.library import _pair_sims
    from casmi.forward.train import make_collator

    start = time.monotonic()
    with usage.Scope() as scope:
        spectra = SpectrumStore()
        adducts = spectra.adducts
        ids = np.load(SPLITS / "val_spectra.npy")
        known = spectra.adduct_id[ids] >= 0
        ids = ids[known & spectra.meta["high_res"].to_numpy()[ids]]
        ids = ids[np.abs(adducts.charge[spectra.adduct_id[ids]]) == 1]
        ids = ids[MolStore(CORPUS_RECORDS).status[spectra.mol_id[ids]] != 2]
        if len(ids) > args.n:
            ids = ids[np.linspace(0, len(ids) - 1, args.n).astype(np.int64)]
        ids = ids[np.argsort(spectra.mol_id[ids], kind="stable")]  # a molecule's spectra consecutive
        model, cfg = load(args.ckpt)
        # Units: a molecule's spectra, at most the training batches' per molecule.
        mol = spectra.mol_id[ids].astype(np.int64)
        first = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
        within = np.arange(len(ids)) - np.repeat(first, np.diff(np.r_[first, len(ids)]))
        spec_lo = np.flatnonzero(within % cfg.spectra_per_mol == 0)
        spec_n = np.diff(np.r_[spec_lo, len(ids)])
        conds = Conditions(adducts, spectra.adduct_id[ids], spectra.precursor_mz[ids], spectra.ce[ids],
                           spectra.lib_id[ids], spectra.domain_id[ids])
        source = StoreRecords(CORPUS_RECORDS, mol[spec_lo])
        shape = fit_shape(source, spec_n, cfg, args.pair_budget or cfg.pair_budget)
        sim = Simulation(model, cfg, PackedRecords(source, spec_lo, spec_n, make_collator(conds, shape, cfg)), adducts,
                         args.workers, TOP_ITEMS, args.top)
        mz, logp = np.zeros((len(ids), args.top)), np.full((len(ids), args.top), -np.inf, np.float32)
        for owner, _, ion_mz, ion_logp, failed in sim:
            mz[owner], logp[owner] = ion_mz, ion_logp
            assert not len(failed), "a corpus record that does not simulate"
        p = np.exp(logp.astype(np.float64))
        present = p > 0
        assert present.any(1).all(), "every spectrum simulated"
        off = np.r_[0, np.cumsum(present.sum(1))].astype(np.int64)
        by_mz = np.argsort(np.where(present, mz, np.inf), 1)
        sim_mz = np.take_along_axis(mz, by_mz, 1)[np.take_along_axis(present, by_mz, 1)]
        inten = np.take_along_axis(p, by_mz, 1)[np.take_along_axis(present, by_mz, 1)] ** (1.0 / cfg.intensity_power)
        full, frag = _pair_sims(np.arange(len(ids)), ids, sim_mz, inten.astype(np.float32), off, spectra.precursor_mz[ids],
                                np.asarray(spectra.mz), np.asarray(spectra.intensity), spectra.peak_off, spectra.precursor_mz)
        # The measured spectra as the pack holds them: which annotated peaks the simulator's ions reach.
        peak_mz, peak_w, annotated, peak_off = measured_annotations(spectra, ids)
        cover = coverage(peak_mz, peak_w, annotated, peak_off, mz, p)
        frame = pl.DataFrame({"lib": [LIBS[i] for i in spectra.lib_id[ids].tolist()], "sim": full, "frag": frag,
                              "ions": np.diff(off), "peaks": np.diff(spectra.peak_off)[ids],
                              "annotated": cover["annotated"], "covered_count": cover["count"],
                              "covered_weight": cover["weight"], "ion_mass_on_peaks": cover["ion_mass"]}
                             ).with_columns(pl.col("covered_count", "covered_weight", "ion_mass_on_peaks").fill_nan(None))
        stats = [pl.len().alias("spectra"), pl.col("sim").mean(), pl.col("sim").median().alias("sim_median"),
                 pl.col("frag").mean(), pl.col("ions").median(), pl.col("peaks").median(), pl.col("annotated").median(),
                 pl.col("covered_count", "covered_weight", "ion_mass_on_peaks").mean()]
        table = frame.group_by("lib").agg(stats).sort("spectra", descending=True)
        overall = frame.select(stats).to_dicts()[0]
        with pl.Config(tbl_rows=30, tbl_cols=12, tbl_width_chars=200):
            print(table)
        e180 = spectra.lib_id[ids] == LIB_INDEX[AS_LIB]
        report = {"spectra": len(ids), "molecules": len(first), "top": args.top, "sim": float(full.mean()),
                  "frag": float(frag.mean()), "cover_ppm": COVER_PPM, "all": overall, "by_lib": table.to_dicts(),
                  "ions": ion_statistics(logp, args.top), "ions_enveda_180": ion_statistics(logp[e180], args.top),
                  "mean_mass_at_rank": sim.mass_at_rank(), "gpu_seconds": sim.gpu_s,
                  "seconds": time.monotonic() - start, "workers": sim.cpu.report(), "main": usage.process()}
    report["scope"] = scope.report()
    print(json.dumps({k: report[k] for k in ("all", "mean_mass_at_rank", "ions", "ions_enveda_180")}, indent=1))
    print(f"all: sim {report['sim']:.4f} frag {report['frag']:.4f} over {len(ids)} spectra", flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build", "conditions", "real"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--conditions", type=int, default=2, help="conditions drawn per structure")
    ap.add_argument("--top", type=int, default=64, help="ions kept per condition")
    ap.add_argument("--np-share", type=float, default=0.0,
                    help="share of conditions drawn from enveda-np-examples (the rest: Enveda-180 training spectra)")
    ap.add_argument("--sample", type=int, default=0, help="build: a profile on this many uniformly drawn prior rows")
    ap.add_argument("--n", type=int, default=20000, help="real: validation spectra simulated")
    ap.add_argument("--report", type=Path, default=None, help="real: write the report here")
    ap.add_argument("--pair-budget", type=int, default=0, help="(fragment, spectrum) pairs a batch; 0: the model's")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=11.0,
                    help="build: wall budget; then the store is closed as it stands (rows are simulated in random order, "
                         "so it is a uniform sample of the prior) and the next run resumes. 0: only close it")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.workers = min(args.workers, 8)
    if args.stage == "build":
        build(args)
    elif args.stage == "conditions":  # a store built before `cond_energies` was kept: its conditions drawn again
        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        rows = np.load(args.out / "rows.npy") if args.sample else np.arange(len(formula))
        conditions(args, SpectrumStore(), formula, rows)
    else:
        real(args)


if __name__ == "__main__":
    main()
