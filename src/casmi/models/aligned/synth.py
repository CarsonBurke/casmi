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

from casmi.core import usage
from casmi.core.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, adduct_carrier, parse_adduct
from casmi.core.data.domains import DOMAIN_INDEX
from casmi.models.forward.data import (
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
from casmi.core.molstore import MAX_FRAGMENTS, MolRecord, MolStore, record_from_graph
from casmi.core.spectra import LIB_INDEX, LIBS, AdductVocab, SpectrumStore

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
RANKS = (8, 16, 32, 64, 128, 256, 512)
MERGE_PPM = 10.0
MERGE_ABS = 0.001
CHUNK = 256
HOLD = 12_000_000
ROLE_TRAIN = 1

PENDING, OK, TRUNCATED, NO_ROW, NO_GRAPH, FORMULA, UNUSABLE, SHAPE = 0, 1, 2, 16, 17, 18, 19, 20
FAILURES = {NO_ROW: "no_database_graph_row", NO_GRAPH: "no_drawn_graph", FORMULA: "graph_formula_differs",
            UNUSABLE: "unusable_record", SHAPE: "exceeds_batch_shape"}
I_H, I_O = ELEMENT_INDEX["H"], ELEMENT_INDEX["O"]


def draw_conditions(pools: list[np.ndarray], share: list[float], water: np.ndarray, n_o: np.ndarray, per: int,
                    rng: np.random.Generator) -> np.ndarray:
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
    parsed = [parse_adduct(n) for n in adducts.names]
    at0 = np.array([a.ion_mz(0.0) for a in parsed])
    return np.stack([at0, np.array([a.ion_mz(1.0) for a in parsed]) - at0], 1)


def precursor_mz(lines: np.ndarray, adduct_id: np.ndarray, mass: np.ndarray) -> np.ndarray:
    return lines[adduct_id, 0] + lines[adduct_id, 1] * mass


class Gathered:
    def __init__(self, table: np.ndarray, index: np.ndarray):
        self.table, self.index = table, index

    def __getitem__(self, i):
        return self.table[self.index[i]]


class Conditions:
    def __init__(self, adducts: AdductVocab, adduct_id: np.ndarray, precursor: np.ndarray, ce, lib_id: np.ndarray,
                 domain_id: np.ndarray):
        self.adducts, self.adduct_id, self.precursor_mz, self.ce = adducts, adduct_id, precursor, ce
        self.lib_id, self.domain_id = lib_id, domain_id

    def __len__(self) -> int:
        return len(self.adduct_id)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.precursor_mz[i:i + 1], np.ones(1, np.float32)


def carrier_hydrogens(adducts: AdductVocab) -> np.ndarray:
    carriers = [adduct_carrier(n)[1] for n in adducts.names]
    return np.array([c.get("H", 0) if c else 0 for c in carriers], np.int64)


def item_offsets(adducts: AdductVocab) -> np.ndarray:
    out = np.full((len(adducts), ITEMS), np.nan)
    for a in range(len(adducts)):
        charge = int(adducts.charge[a])
        deltas = (M_H if charge > 0 else -M_H, float(adducts.carrier_mass[a]))
        for hi, h in enumerate(H_SHIFTS.tolist()):
            for loss in range(N_LOSS):
                for k in range(N_CARRIER):
                    out[a, (hi * N_LOSS + loss) * N_CARRIER + k] = h * M_H - loss * M_H2O + deltas[k] - charge * ELECTRON
    return out


def select_ions(logp: torch.Tensor, mz: torch.Tensor, row_spec: torch.Tensor, n_spec: int, top_items: int, k: int,
                ppm: float = MERGE_PPM, tol_abs: float = MERGE_ABS
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert k <= top_items
    spec = row_spec[:, None].expand_as(logp)
    keep = torch.isfinite(logp) & (spec < n_spec)
    lp, m, s = logp[keep].double(), mz[keep].double(), spec[keep]
    peak = torch.full((n_spec,), -torch.inf, dtype=lp.dtype, device=lp.device).scatter_reduce(0, s, lp, "amax")
    peak = torch.where(torch.isfinite(peak), peak, 0.0)
    total = torch.zeros_like(peak).index_add_(0, s, torch.exp(lp - peak[s]))
    lp = lp - (peak + torch.log(total))[s]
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


class RecordStore:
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
    frags, formulas = len(record.frag_lo), len(record.formula_mass)
    return np.array([1, len(record.atom_feat) + 1, frags, len(record.bonds), formulas, n_spec, n_spec * formulas,
                     n_spec * frags, n_spec], np.int64)


def graph_formula(atoms: np.ndarray) -> np.ndarray:
    from casmi.core.structure.graph import HS

    counts = np.bincount(atoms[:, 0], minlength=len(ELEMENT_MASSES)).astype(np.int64)
    counts[I_H] += int(atoms[:, HS].astype(np.int64).sum())
    return counts


def graph_record(atoms: np.ndarray, bonds: np.ndarray, bond_feat: np.ndarray, formula: np.ndarray
                 ) -> tuple[MolRecord | None, int]:
    from casmi.core.structure.graph import HS, clipped

    if not len(atoms):
        return None, NO_GRAPH
    if not np.array_equal(graph_formula(atoms), formula):
        return None, FORMULA
    record = record_from_graph(clipped(atoms), bonds, bond_feat, atoms[:, HS])
    if record.status == 2:
        return None, UNUSABLE
    return record, TRUNCATED if record.status == 1 else OK


class GraphRecords:
    def __init__(self, root: Path, graph_row: np.ndarray, formula: np.ndarray, formula_row: np.ndarray):
        self.root, self.graph_row, self.formula, self.formula_row = Path(root), graph_row, formula, formula_row
        self._cols = None

    def __getstate__(self) -> dict:
        return self.__dict__ | {"_cols": None}

    def __call__(self, units: np.ndarray) -> list[tuple[MolRecord | None, int]]:
        from casmi.core.cache import CSRCache
        from casmi.core.structure.graph import GROUPS

        if self._cols is None:
            self._cols = CSRCache(self.root, None, GROUPS).columns()
        c = self._cols
        out: list = [None] * len(units)
        for j in np.argsort(self.graph_row[units], kind="stable").tolist():
            r = int(self.graph_row[units[j]])
            a, b = slice(c["atom_off"][r], c["atom_off"][r + 1]), slice(c["bond_off"][r], c["bond_off"][r + 1])
            out[j] = graph_record(np.asarray(c["atom"][a]), c["bond"][b], c["bond_feat"][b],
                                  self.formula[self.formula_row[units[j]]])
        return out


class StoreRecords:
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
        from casmi.models.forward.train import collate_fitting

        units = [(MoleculeSource(RecordStore(rec), 0), list(range(int(self.spec_lo[u]), int(self.spec_lo[u] + self.spec_n[u]))),
                  state) for u, rec, state in pending]
        try:
            groups = [units]
            parts = [collate_fitting(self.collator, [(src, specs) for src, specs, _ in units])]
        except BatchOverflow:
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
    from casmi.models.forward.train import fit_batch_shape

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


class Simulation:
    WORK = ("molecules", "graph_tokens", "fragments", "fragment_attention_cells", "ion_pairs", "item_rows")

    def __init__(self, model, cfg, dataset: PackedRecords, adducts: AdductVocab, workers: int, top_items: int, k: int):
        from casmi.nn.cuda_graph import GraphedForward, StaticBatch, compile_static
        from casmi.core.device import amp_dtype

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
    from casmi.nn.cuda_graph import use_expandable_segments
    from casmi.models.forward.score import load_model

    use_expandable_segments()
    model, cfg = load_model(ckpt, torch.device("cuda"))
    assert cfg.architecture == "graph" and not model.per_peak_noise, "a forward model that reads no observed peak"
    return model, cfg


def prior_graph_rows(pack: Path, rows: np.ndarray | None = None) -> np.ndarray:
    from casmi.models.aligned.pack import prior_keys

    keys = prior_keys(pack)
    prior = (keys if rows is None else keys.gather(rows)).to_frame()
    db = (pl.scan_parquet(DATABASE).select("ik14").with_row_index("db_row")
          .join(prior.lazy().unique(), on="ik14", how="semi").collect(engine="streaming"))
    assert db["ik14"].is_unique().all(), "the database holds one row per InChIKey14"
    db_row = prior.join(db, on="ik14", how="left", maintain_order="left")["db_row"]
    to_row = np.load(DB_TO_ROW, mmap_mode="r")
    return np.where(db_row.is_null().to_numpy(), -1, to_row[db_row.fill_null(0).to_numpy().astype(np.int64)]).astype(np.int64)


def reference_pools(spectra: SpectrumStore, pack: Path) -> dict[str, np.ndarray]:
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
    p = np.exp(logp.astype(np.float64))
    cum = np.cumsum(p, 1)
    rel = p / np.maximum(p[:, :1], 1e-300)
    return {"spectra": len(p), "ions_present_hist": np.bincount(np.isfinite(logp).sum(1), minlength=k + 1).tolist(),
            "ions_present": summary(np.isfinite(logp).sum(1)),
            "mass_at_rank": {str(r): summary(cum[:, r - 1]) for r in (8, 16, 32, 64) if r <= k},
            "ions_at_least": {f"{t:g}_of_heaviest": summary((rel >= t).sum(1)) for t in (0.3, 0.1, 0.03, 0.01)}}


def open_arrays(out: Path, n: int, conditions: int, top: int) -> dict[str, np.memmap]:
    specs = {"ion_mz": (np.float32, (n, conditions, top)), "ion_logp": (np.float16, (n, conditions, top)),
             "state": (np.uint8, (n,))}
    arrays = {}
    for name, (dtype, shape) in specs.items():
        path = out / f"{name}.npy"
        if path.exists():
            arrays[name] = np.load(path, mmap_mode="r+")
            assert arrays[name].shape == shape and arrays[name].dtype == dtype, f"{path} is of another build"
        else:
            new = np.lib.format.open_memmap(path.with_suffix(".new"), "w+", dtype, shape)
            if name == "ion_logp":
                for a in range(0, n, 1 << 18):
                    new[a:a + (1 << 18)] = -np.inf
            new.flush()
            del new
            os.replace(path.with_suffix(".new"), path)
            arrays[name] = np.load(path, mmap_mode="r+")
    return arrays


class Results:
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
    with open(path.with_suffix(".new"), "wb") as f:
        np.save(f, x)
    os.replace(path.with_suffix(".new"), path)


def compact(out: Path, arrays: dict[str, np.ndarray], present: np.ndarray) -> None:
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
        if args.sample:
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
        todo = todo[np.random.default_rng([args.seed, 2]).permutation(len(todo))]
        resumed = n - len(todo) - int((graph_row[rows] < 0).sum())
        print(f"{n} rows, {len(todo)} to simulate, {resumed} done before, {time.monotonic() - start:.0f}s", flush=True)

        sim = None
        if len(todo) and args.minutes > 0:
            from casmi.models.forward.train import make_collator
            from casmi.core.structure.graph import graph_cache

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
                if time.monotonic() - start > 60 * args.minutes:
                    break
            loop_s = time.monotonic() - t0
            results.flush()

        st = np.asarray(state)
        ok = (st == OK) | (st == TRUNCATED)
        save_whole(out / "ok.npy", ok)
        present = np.zeros((n, C), bool)
        for a in range(0, n, 1 << 18):
            present[a:a + (1 << 18)] = np.asarray(arrays["ion_mz"][a:a + (1 << 18), :, 0]) > 0
        present &= ok[:, None]
        save_whole(out / "present.npy", present)
        compact(out, arrays, present)
        some = np.flatnonzero(ok)
        some = some[np.linspace(0, len(some) - 1, min(len(some), 400_000)).astype(np.int64)] if len(some) else some
        stats = ion_statistics(np.concatenate([np.asarray(arrays["ion_logp"][some[a:a + 50_000]], np.float32)
                                               for a in range(0, len(some), 50_000)] or [np.zeros((0, C, K), np.float32)]
                                              ).reshape(-1, K), K)
        ad, n_ok = cond_adduct[ok].ravel(), max(int(ok.sum()) * C, 1)
        ce = cond_ce[ok].ravel()
        level = np.where(np.isnan(ce), -1.0, np.round(ce, 1))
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


COVER_PPM = 20.0


def coverage(peak_mz: np.ndarray, peak_w: np.ndarray, annotated: np.ndarray, off: np.ndarray, ion_mz: np.ndarray,
             ion_p: np.ndarray, ppm: float = COVER_PPM) -> dict[str, np.ndarray]:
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
    from casmi.models.aligned.annotate import ALTS, annotate_spectra
    from casmi.models.aligned.pack import PEAKS, STRUCTURES, top_peaks
    from casmi.models.inverse.annotate import N_ELEMENTS, formula_counts, ion_deltas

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
    from casmi.core.eval.library import _pair_sims
    from casmi.models.forward.train import make_collator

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
        ids = ids[np.argsort(spectra.mol_id[ids], kind="stable")]
        model, cfg = load(args.ckpt)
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
    ap = argparse.ArgumentParser()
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
    elif args.stage == "conditions":
        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        rows = np.load(args.out / "rows.npy") if args.sample else np.arange(len(formula))
        conditions(args, SpectrumStore(), formula, rows)
    else:
        real(args)


if __name__ == "__main__":
    main()
