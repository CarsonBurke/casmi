"""Build `synth_v4_clean`: 100% V3 copy-closed synthetic evidence store using Omni V4 kinetic forward teacher
(`runs/omni/omni-np/v4-mle/ema_16477.pt`) strictly aligned to `wpack2_p128_guarded` (`fit_guard.json`).

Zero-leak & physical fidelity upgrades over legacy `data/aligned/synth2`:
  1. Teacher ancestry: cryptographically verified `runs/omni/omni-np/v4-mle/ema_16477.pt` (`completed_archive`:
     7/7 zero exposure counters, full V3 physical-copy closure `85236609...`, `initializer=None`, `neutral_domain=True`,
     17.36M scan draws including 4.99M public and 975k public NP; `np500` MRR@25 = 0.5854).
  2. Condition pool: drawn strictly from `wpack2_p128_guarded`'s overlaid `s_role.npy` (NOT stale `spectra.parquet`),
     verified 0 overlap against both `guard_rows.npy` and V3 `copy_guard blocked_roots`.
  3. Target rows (`eligible.npy` + `rows.npy`): strictly disjoint from `pack.prior_held` and `guard_keys.parquet`:
     100% of all unheld `prior_np` structures (355,088 NPs) + 100% of unheld heavy Bucket-2 non-NPs (74,290) +
     1,000,000 uniformly sampled Bucket-0/1 non-NPs (`1,429,378` structures x 2 conditions = `2.86M` acquisitions).
  4. Kinetic emission: exact stepped-CE Arrhenius mixture (`KineticEmission._kinetics` + `energy_normaliser`)
     emitting monoisotopic fragment ions (gate-free, floor-free), keeping top `K=96` merged ions (`10 ppm / 1 mDa`;
     captures >99% kinetic mass). Monoisotopic is default because `wdata.py::synth_peaks` draws ions via independent
     Gumbel-top-K with independent template mass errors (`t_err`), which would corrupt coupled M/M+1/M+2 isotope ratios
     and relative mass calibration; measured lossless scans + `drop_iso` teach true isotope physics instead. Optional
     `--with-isotopes` uses `ppm=2.5` so `13C` (+1.003355) and `+H` (+1.007825, 4.47 mDa apart) stay resolved above 447 Da.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids  # noqa: E402
from casmi.aligned.synth import (  # noqa: E402
    AS_DOMAIN,
    AS_LIB,
    CHUNK,
    FAILURES,
    HOLD,
    I_O,
    MERGE_ABS,
    MERGE_PPM,
    NO_ROW,
    OK,
    PENDING,
    RANKS,
    SHAPE,
    TOP_ITEMS,
    TRUNCATED,
    Conditions,
    Gathered,
    GraphRecords,
    RecordStore,
    Results,
    adduct_lines,
    compact,
    draw_conditions,
    fit_shape,
    ion_statistics,
    open_arrays,
    precursor_mz,
    prior_graph_rows,
    record_cost,
    save_whole,
    select_ions,
)
from casmi.aligned.wdata import SYNTH_BUCKETS, bucket_of  # noqa: E402
from casmi.chem import ELEMENT_MASSES, ELEMENTS  # noqa: E402
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.device import amp_dtype  # noqa: E402
from casmi.e2s.gpumatch import item_table  # noqa: E402
from casmi.forward.data import COSTS, I_H, ITEMS, BatchOverflow, BatchShape, Collator, MoleculeSource  # noqa: E402
from casmi.forward.kinetics import (  # noqa: E402
    ISOTOPE_ORDERS,
    Acquisition,
    Emission as KineticEmission,
    energy_normaliser,
    sub_rows,
)
from casmi.forward.model import ForwardConfig, INDEX_FIELDS  # noqa: E402
from casmi.forward.train import TrainConfig, collate_fitting, make_collator  # noqa: E402
from casmi.kernels.gather import gather  # noqa: E402
from casmi.molstore import MolRecord  # noqa: E402
from casmi.omni import train as otrain  # noqa: E402
from casmi.omni.model import OmniModel  # noqa: E402
from casmi.omni.query import DOMAIN_UNKNOWN  # noqa: E402
from casmi.spectra import LIB_INDEX, AdductVocab, SpectrumStore  # noqa: E402
from scripts.editsearch.c3_mixed_pack import copy_guard  # noqa: E402
from scripts.omni_np.v4_likelihood import completed_archive, precursor_model  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_CKPT = ROOT / "runs/omni/omni-np/v4-mle/ema_16477.pt"
DEFAULT_GUARD_ROWS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_rows.npy"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_C3_PANELS = ROOT / "data/tmp/c3_search_20261124/inputs/panels.json"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/synth_v4_clean"


@dataclasses.dataclass(frozen=True)
class KineticSimShape:
    """Thin wrapper over `BatchShape` adding the 4 lightweight index arrays needed by `OmniModel` (`row_formula`,
    `row_mass`, `formula_mol`, `inst_mol_formula`) so `StaticBatch` & `GraphedForward` work out of the box."""

    base: BatchShape

    def fields(self) -> dict:
        s = self.base
        return s.fields() | {
            "row_formula": (np.int32, (s.item_rows,)),
            "row_mass": (np.float64, (s.item_rows,)),
            "formula_mol": (np.int32, (s.formulas,)),
            "inst_mol_formula": (np.int32, (s.spectra,)),
        }

    def layout(self):
        from casmi.batchbuf import layout
        return layout(self.fields())

    def views(self, buf):
        from casmi.batchbuf import views
        return views(buf, self.layout()[0])


class KineticForwardWrapper(nn.Module):
    """Peak-free kinetic forward emission wrapper around an `OmniModel` (Q=off, R=off, lattice=off, emission='kinetics').

    Outputs exact gate-free, floor-free log-probabilities and m/z for every `(item_row, item_col, isotope_order)`:
      - `log_q`: (R * ISOTOPE_ORDERS, ITEMS) float32 (-inf where invalid)
      - `mz_q`:  (R * ISOTOPE_ORDERS, ITEMS) float64
      - `rs_q`:  (R * ISOTOPE_ORDERS,) int64 spectrum index
    When `with_isotopes=False`, emits only monoisotopic order 0 `(R, ITEMS)`.
    """

    def __init__(self, net: OmniModel, adducts: AdductVocab, *, with_isotopes: bool = True):
        super().__init__()
        assert net.cfg.emission == "kinetics" and net.query is None and not net.cfg.lattice
        self.encoder = net.structure.encoder
        self.rows_head = net.structure.rows
        self.acquisition: Acquisition = net.emission.acquisition
        self.observe: KineticEmission = net.emission.observe
        self.neutral_domain = bool(net.cfg.neutral_domain)
        self.with_isotopes = bool(with_isotopes)

        # Static per-adduct lookup tables for item_table geometry
        self.register_buffer("adduct_charge", torch.as_tensor(adducts.charge, dtype=torch.float32), persistent=False)
        self.register_buffer("adduct_cmass", torch.as_tensor(adducts.carrier_mass, dtype=torch.float64), persistent=False)
        from casmi.aligned.synth import carrier_hydrogens
        self.register_buffer("adduct_ch", torch.as_tensor(carrier_hydrogens(adducts), dtype=torch.int32), persistent=False)

    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in b.items()}
        frag, glob = self.encoder.fragment_states(batch)
        U = batch["formula_vec"].shape[0]
        s_index = {
            "slot_formula": torch.where(batch["frag_base"] > 0, batch["frag_formula"], U),
            "formula_mol": batch["formula_mol"].long(),
        }
        terms, _ = self.rows_head(frag, glob, batch, s_index)  # (U, ROW_TERMS) fp32

        with torch.autocast(terms.device.type, enabled=False):
            terms = terms.float()
            S = batch["spec_valid"].shape[0]
            dev = terms.device
            ad = batch["adduct_id"].long()
            dom = torch.full_like(ad, DOMAIN_UNKNOWN) if self.neutral_domain else batch["domain_id"].long()
            pmz = batch["precursor_mz"].to(torch.float64)
            u_b = {
                "u_adduct": ad,
                "u_domain": dom,
                "u_ce": batch["ce"].float(),
                "u_pmz": pmz,
                "u_peaks": torch.ones(S, dtype=torch.int64, device=dev),
                "u_drop": torch.zeros(S, dtype=torch.int64, device=dev),
            }
            spec = self.acquisition(u_b)
            # Build per-instance acquisition tensor `inst` (S, INST_WIDTH) with dummy floor (not applied!)
            zero_s = torch.zeros(S, 1, dtype=torch.float32, device=dev)
            inst = torch.cat([
                spec.u1.float(), spec.u2.float(), spec.log_pi.float(), spec.r.float(),
                spec.tau.float(), spec.tau_slope.float(),
                spec.precursor.float()[:, None], spec.precursor_slope.float()[:, None],
                zero_s, spec.log_detect.float()[:, None], spec.log_t.float(),
            ], -1)
            cls = self.observe.adduct_cls[ad]

            rf = batch["row_formula"].long()
            fvec = batch["formula_vec"]
            row_h = fvec[rf, I_H].to(torch.int32)
            row_o = fvec[rf, I_O].to(torch.int32)
            kin_b = {
                "spec_valid": batch["spec_valid"],
                "adduct_id": ad,
                "spec_charge": self.adduct_charge[ad],
                "spec_carrier_mass": self.adduct_cmass[ad],
                "spec_carrier_h": self.adduct_ch[ad],
                "spec_pmz": pmz,
                "row_spec": batch["row_spec"].long(),
                "row_formula": rf,
                "row_mass": batch["row_mass"].to(torch.float64),
                "row_h": row_h,
                "row_o": row_o,
                "formula_vec": fvec,
                "inst_mol_formula": batch["inst_mol_formula"].long(),
            }
            k = self.observe._kinetics(terms, inst, cls, kin_b, kin_b)
            z = energy_normaliser(k.capped, k.valid, k.rs, S)
            log_p = torch.logsumexp(k.capped - gather(z, k.rs)[:, None, :] + k.lpi[:, None, :], -1)  # (R, ITEMS)
            rs = k.rs

            if not self.with_isotopes:
                mz0, _ = item_table(
                    kin_b["row_mass"], row_h, row_o, kin_b["spec_charge"][rs],
                    kin_b["spec_carrier_mass"][rs], kin_b["spec_carrier_h"][rs], kin_b["spec_pmz"][rs],
                )
                log_p = torch.where(k.valid, log_p, -torch.inf)
                return {"log_q": log_p, "mz_q": mz0, "rs_q": rs}

            # Exact monoisotope + (+1, +2) isotopologue sub-items (gate-free, floor-free)
            iso_log = self.observe.isotope_shares(kin_b, rs, k.fidx, k.lt1, k.lt2)  # (R, ITEMS, 3)
            log_q = log_p[..., None] + iso_log  # (R, ITEMS, 3)
            shift, cols = sub_rows(kin_b, self.observe.adduct_carrier, self.observe.adduct_has_carrier, self.observe.isotopes64)
            # shift: (3, R), cols: (3, R)
            mzs, valids = [], []
            for o in range(ISOTOPE_ORDERS):
                mo, vo = item_table(
                    kin_b["row_mass"] + shift[o], row_h, row_o, kin_b["spec_charge"][rs],
                    kin_b["spec_carrier_mass"][rs], kin_b["spec_carrier_h"][rs], kin_b["spec_pmz"][rs],
                    cap_shift=shift[o], cols=cols[o],
                )
                mzs.append(mo)
                valids.append(vo & k.valid)
            mz_all = torch.cat(mzs, 0)  # (3R, ITEMS)
            valid_all = torch.cat(valids, 0)  # (3R, ITEMS)
            log_all = log_q.permute(2, 0, 1).reshape(ISOTOPE_ORDERS * rs.shape[0], ITEMS)
            log_all = torch.where(valid_all & torch.isfinite(log_all), log_all, -torch.inf)
            rs_all = rs.repeat(ISOTOPE_ORDERS)
            return {"log_q": log_all, "mz_q": mz_all, "rs_q": rs_all}


class KineticPackedRecords(IterableDataset):
    """Like `casmi.aligned.synth.PackedRecords`, populating the 4 extra kinetic index arrays inside the `KineticSimShape`
    flat buffer so zero extra device transfers are needed."""

    def __init__(self, source, spec_lo: np.ndarray, spec_n: np.ndarray, collator: Collator,
                 sim_shape: KineticSimShape, chunk: int = CHUNK):
        self.source, self.spec_lo, self.spec_n = source, spec_lo, spec_n
        self.collator, self.sim_shape, self.chunk = collator, sim_shape, chunk
        from casmi.batchbuf import layout
        self._base_bytes = layout(sim_shape.base.fields())[1]
        self._full_layout, self._full_bytes = layout(sim_shape.fields())

    def _part(self, items: list, states: list[int], batch: dict, failed: list) -> dict:
        from casmi.batchbuf import views
        full_buf = torch.zeros(self._full_bytes, dtype=torch.uint8)
        full_buf[: self._base_bytes].copy_(batch["buf"])
        v = views(full_buf.numpy(), self._full_layout)

        owner = np.concatenate([np.asarray(specs, np.int64) for _, specs in items])
        assert batch["n_spectra"] == len(owner)

        # Populate formula_mol (formulas,), inst_mol_formula (spectra,), row_formula (item_rows,), row_mass (item_rows,)
        s = self.sim_shape.base
        v["formula_mol"][:] = s.mols - 1
        v["inst_mol_formula"][:] = 0
        v["row_formula"][:] = 0
        v["row_mass"][:] = 0.0

        f_pos = 0
        s_pos = 0
        r_pos = 0
        for mol_i, (src, specs) in enumerate(items):
            rec = src.store.record
            nf = len(rec.formula_mass)
            v["formula_mol"][f_pos : f_pos + nf] = mol_i
            mol_form_idx = f_pos + int(np.argmax(rec.formula_mass))
            for _ in specs:
                v["inst_mol_formula"][s_pos] = mol_form_idx
                v["row_formula"][r_pos : r_pos + nf] = np.arange(f_pos, f_pos + nf, dtype=np.int32)
                v["row_mass"][r_pos : r_pos + nf] = rec.formula_mass
                s_pos += 1
                r_pos += nf
            f_pos += nf

        out = {
            "buf": full_buf,
            "n_spectra": batch["n_spectra"],
            "owner": torch.from_numpy(owner),
            "state": torch.from_numpy(np.repeat(np.asarray(states, np.uint8), [len(sp) for _, sp in items])),
            "failed": np.array(failed, np.int64).reshape(-1, 2),
            "usage": usage.process(),
        }
        failed.clear()
        return out

    def _emit(self, pending: list[tuple[int, MolRecord, int]], failed: list):
        units = [(MoleculeSource(RecordStore(rec), 0),
                  list(range(int(self.spec_lo[u]), int(self.spec_lo[u] + self.spec_n[u]))), state)
                 for u, rec, state in pending]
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


class KineticSimulation:
    """Graphed CUDA pass of `KineticForwardWrapper` over `KineticPackedRecords` -> `(owner, state, ion_mz, ion_logp, failed)`."""

    def __init__(self, wrapper: KineticForwardWrapper, sim_shape: KineticSimShape, dataset: KineticPackedRecords,
                 workers: int, top_items: int, k: int, *, use_graph: bool = True):
        self.device = next(wrapper.parameters()).device
        self.dataset, self.workers, self.top_items, self.k = dataset, workers, top_items, k
        self.merge_ppm = 2.5 if wrapper.with_isotopes else MERGE_PPM
        self.use_graph = use_graph and self.device.type == "cuda"
        self.sim_shape = sim_shape
        if self.use_graph:
            self.forward = GraphedForward(wrapper, compile_static(wrapper, "default"),
                                          StaticBatch(sim_shape, self.device), amp_dtype())
        else:
            self.wrapper = wrapper
            self.static = StaticBatch(sim_shape, self.device) if self.device.type == "cuda" else None
            self._cpu_layout = sim_shape.layout()[0] if self.device.type == "cpu" else None
        self.gpu_s, self.batches, self.cpu = 0.0, 0, usage.Workers()
        self.rank_mass = torch.zeros(len(RANKS), dtype=torch.float64, device=self.device)
        self.spectra = 0

    def mass_at_rank(self) -> dict[str, float]:
        mean = (self.rank_mass / max(self.spectra, 1)).tolist()
        return {str(r): m for r, m in zip(RANKS, mean, strict=True)}

    @torch.no_grad()
    def __iter__(self):
        loader = DataLoader(self.dataset, batch_size=None, num_workers=self.workers, pin_memory=(self.device.type == "cuda"),
                            prefetch_factor=2 if self.workers else None)
        none = np.zeros((0, self.k), np.float32)
        for batch in loader:
            self.cpu.add(batch["usage"])
            if batch["buf"] is None:
                yield np.zeros(0, np.int64), np.zeros(0, np.uint8), none, none, np.asarray(batch["failed"])
                continue
            t = time.perf_counter()
            if self.use_graph:
                out = self.forward(batch["buf"])
            elif self.static is not None:
                self.static.load(batch["buf"])
                out = self.wrapper(self.static.views)
            else:
                from casmi.batchbuf import views
                cpu_v = {k: torch.from_numpy(a) for k, a in views(batch["buf"].numpy(), self._cpu_layout).items()}
                out = self.wrapper(cpu_v)
            ion_mz, ion_logp, _, cumulative = select_ions(
                out["log_q"].float(), out["mz_q"], out["rs_q"], batch["n_spectra"], self.top_items, self.k,
                ppm=self.merge_ppm,
            )
            self.rank_mass += cumulative.sum(0)
            self.spectra += batch["n_spectra"]
            ion_mz_np, ion_logp_np = ion_mz.float().cpu().numpy(), ion_logp.float().cpu().numpy()
            self.gpu_s += time.perf_counter() - t
            self.batches += 1
            yield batch["owner"].numpy(), batch["state"].numpy(), ion_mz_np, ion_logp_np, np.asarray(batch["failed"])


def select_target_rows(pack: WriterPack, non_np_b0: int, non_np_b1: int, seed: int) -> np.ndarray:
    """Deterministic subset of unheld prior rows: 100% unheld `prior_np` + 100% unheld Bucket-2 non-NP +
    uniformly sampled Bucket-0 and Bucket-1 non-NP rows."""
    prior_held = np.asarray(pack.prior_held)
    prior_np = np.asarray(pack.prior_np)
    prior_len = np.diff(np.asarray(pack.prior_off))
    b_id = np.where(prior_held, len(SYNTH_BUCKETS), bucket_of(prior_len, SYNTH_BUCKETS))
    rng = np.random.default_rng([seed, 42])

    picks = [
        np.flatnonzero((b_id < len(SYNTH_BUCKETS)) & prior_np),
        np.flatnonzero((b_id == 2) & (~prior_np)),
    ]
    for bi, cap in ((0, non_np_b0), (1, non_np_b1)):
        pool = np.flatnonzero((b_id == bi) & (~prior_np))
        if len(pool) > cap:
            pool = np.sort(rng.choice(pool, size=cap, replace=False))
        picks.append(pool)
    rows = np.sort(np.unique(np.concatenate(picks))).astype(np.int64)
    assert not prior_held[rows].any(), "LEAK: prior_held row entered target rows!"
    return rows


def load_v4_teacher(ckpt: Path, adducts: AdductVocab, device: torch.device, *, with_isotopes: bool = True):
    binding, sched = completed_archive(ckpt)
    net = OmniModel(precursor_model(tuple(adducts.names), "native"))
    load_info = otrain.load_kinetics(net, ckpt)
    if load_info["dropped"] or load_info["fresh"]:
        raise ValueError(f"v4-mle unexpected dropped/fresh tensors: {load_info}")
    wrapper = KineticForwardWrapper(net, adducts, with_isotopes=with_isotopes).to(device).eval()
    return wrapper, binding, sched, load_info


def guarded_e180_pool(pack: WriterPack, spectra: SpectrumStore, guard_rows: np.ndarray,
                      components: np.ndarray, blocked_roots: np.ndarray) -> np.ndarray:
    """Strictly unguarded E180 timsTOF ROLE_TRAIN corpus spectrum IDs from `pack.s_role` (never stale `spectra.parquet`)."""
    sp_ids = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    tr_mask = (np.asarray(pack.s_role) & ROLE_TRAIN) > 0
    tr_ids = sp_ids[tr_mask]
    assert not np.isin(tr_ids, guard_rows).any(), "LEAK: guard_rows in pack ROLE_TRAIN!"
    assert not np.isin(components[tr_ids], blocked_roots).any(), "LEAK: V3 copy_guard root in pack ROLE_TRAIN!"
    single = (
        (spectra.adduct_id >= 0)
        & (np.abs(spectra.adducts.charge)[np.maximum(spectra.adduct_id, 0)] == 1)
        & (spectra.domain_id == DOMAIN_INDEX[AS_DOMAIN])
    )
    pool = tr_ids[single[tr_ids] & (spectra.lib_id[tr_ids] == LIB_INDEX[AS_LIB])]
    assert len(pool) > 0
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--c3-panels", type=Path, default=DEFAULT_C3_PANELS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--conditions", type=int, default=2)
    ap.add_argument("--top", type=int, default=96)
    ap.add_argument("--non-np-b0", type=int, default=700_000)
    ap.add_argument("--non-np-b1", type=int, default=300_000)
    ap.add_argument("--pair-budget", type=int, default=1_200_000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--with-isotopes", action="store_true", help="Include +1/+2 isotope sub-items (default: monoisotopic)")
    ap.add_argument("--flush-hold", type=int, default=1_000_000, help="Conditions buffered before Results.flush() (~1.3 GB peak at 1M)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true", help="CPU 8-molecule sanity check (no GPU, no writes)")
    args = ap.parse_args()

    if args.selftest:
        spectra = SpectrumStore()
        pack = WriterPack(args.pack)
        wrapper, binding, _, _ = load_v4_teacher(args.ckpt, spectra.adducts, torch.device("cpu"), with_isotopes=args.with_isotopes)
        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        rows = select_target_rows(pack, 16, 16, args.seed)[:8]
        graph_row = prior_graph_rows(args.pack, rows)
        ok_m = graph_row >= 0
        rows, graph_row = rows[ok_m], graph_row[ok_m]
        from casmi.structure.graph import graph_cache
        guard_rows = np.load(args.guard_rows)
        components, blocked_roots, _ = copy_guard(ROOT / "data", args.c3_panels)
        pool = guarded_e180_pool(pack, spectra, guard_rows, components, blocked_roots)
        pick = draw_conditions([pool], [1.0], spectra.adducts.water[np.maximum(spectra.adduct_id, 0)],
                               np.asarray(formula[rows])[:, I_O], args.conditions, np.random.default_rng([args.seed, 1]))
        cond_adduct = spectra.adduct_id[pick].astype(np.int16)
        lines = adduct_lines(spectra.adducts)
        cond_pmz = precursor_mz(lines, cond_adduct, (np.asarray(formula[rows], np.float64) @ ELEMENT_MASSES)[:, None])
        conds = Conditions(spectra.adducts, cond_adduct.reshape(-1), cond_pmz.reshape(-1),
                           Gathered(spectra.ce, pick.reshape(-1)),
                           np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), len(rows) * args.conditions),
                           np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), len(rows) * args.conditions))
        tcfg = TrainConfig(pair_budget=200_000, workers=0)
        source = GraphRecords(graph_cache().root, graph_row, formula, rows)
        spec_n = np.full(len(rows), args.conditions, np.int64)
        base_shape = fit_shape(source, spec_n, tcfg, 200_000)
        sim_shape = KineticSimShape(base_shape)
        ds = KineticPackedRecords(source, np.arange(len(rows)) * args.conditions, spec_n,
                                  make_collator(conds, base_shape, tcfg), sim_shape, chunk=8)
        sim = KineticSimulation(wrapper, sim_shape, ds, workers=0, top_items=TOP_ITEMS, k=args.top, use_graph=False)
        tot = 0
        for owner, st, mz, lp, failed in sim:
            assert len(failed) == 0, f"failed: {failed}"
            p = np.exp(lp.astype(np.float64))
            s_p = p.sum(1)
            assert np.all((s_p > 0.5) & (s_p <= 1.0001)), f"bad prob sum: {s_p}"
            assert np.all(mz[:, 0] > 10.0), f"bad top mz: {mz[:, 0]}"
            tot += len(owner)
            print(f"[selftest] batch specs={len(owner)} sum_p=[{s_p.min():.4f},{s_p.max():.4f}] "
                  f"ions_present={(mz > 0).sum(1).tolist()} top1_mz={np.round(mz[:, 0], 2).tolist()}")
        print(f"[selftest] PASS: {tot} spectra across {len(rows)} molecules, mass_at_rank={sim.mass_at_rank()}")
        return

    start = time.monotonic()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    C, K = args.conditions, args.top
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")

    with usage.Scope() as scope:
        pack = WriterPack(args.pack)
        assert pack.guard is not None, f"{args.pack} must be a signed fit_guard.json pack!"
        spectra = SpectrumStore()
        adducts = spectra.adducts
        guard_rows = np.load(args.guard_rows)
        g_keys = key_ids(pl.read_parquet(args.guard_keys)["mkey"].drop_nulls().unique())
        components, blocked_roots, copy_info = copy_guard(ROOT / "data", args.c3_panels)
        if pack.guard["inputs"].get("v3_copy_closure", {}).get("v3_proof") != copy_info["v3_proof"]:
            raise ValueError("pack fit_guard.json v3_copy_closure mismatch!")

        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        N = len(np.load(args.pack / "prior_off.npy", mmap_mode="r")) - 1
        prior_key = np.load(args.pack / "prior_key.npy", mmap_mode="r")

        rows_path = out / "rows.npy"
        if rows_path.exists():
            rows = np.load(rows_path)
            expected_rows = select_target_rows(pack, args.non_np_b0, args.non_np_b1, args.seed)
            assert np.array_equal(rows, expected_rows), "existing rows.npy differs from target selection!"
        else:
            rows = select_target_rows(pack, args.non_np_b0, args.non_np_b1, args.seed)
            save_whole(rows_path, rows)
        assert not pack.prior_held[rows].any(), "LEAK: prior_held in target rows!"
        assert not np.isin(prior_key[rows], g_keys).any(), "LEAK: guard_keys in target rows!"
        n = len(rows)

        pool = guarded_e180_pool(pack, spectra, guard_rows, components, blocked_roots)
        counts = np.asarray(formula[rows])
        pick = draw_conditions([pool], [1.0], adducts.water[np.maximum(spectra.adduct_id, 0)],
                               counts[:, I_O], C, np.random.default_rng([args.seed, 1]))
        cond_adduct = spectra.adduct_id[pick].astype(np.int16)
        lines = adduct_lines(adducts)
        cond_pmz = precursor_mz(lines, cond_adduct, (counts.astype(np.float64) @ ELEMENT_MASSES)[:, None])
        cond_energies = spectra.ce[pick].astype(np.float32)
        cond_ce = cond_energies[..., 0]
        for name, x in (("cond_adduct", cond_adduct), ("cond_ce", cond_ce), ("cond_pmz", cond_pmz),
                        ("adduct_line", lines), ("cond_energies", cond_energies)):
            p_arr = out / f"{name}.npy"
            if p_arr.exists():
                assert np.array_equal(np.load(p_arr), x, equal_nan=True), f"{name} is of another build"
            else:
                np.save(p_arr, x)

        graph_row = prior_graph_rows(args.pack, rows)
        arrays = open_arrays(out, n, C, K)
        state = arrays["state"]
        state[(np.asarray(state) == PENDING) & (graph_row < 0)] = NO_ROW
        todo = np.flatnonzero(np.asarray(state) == PENDING)
        todo = todo[np.random.default_rng([args.seed, 2]).permutation(len(todo))]
        resumed = n - len(todo) - int((graph_row < 0).sum())
        print(f"[synth_v4_clean] {n:,} target rows, {len(todo):,} pending, {resumed:,} resumed ({time.monotonic()-start:.1f}s)", flush=True)

        wrapper, binding, sched, load_info = load_v4_teacher(
            args.ckpt, adducts, torch.device("cuda"), with_isotopes=args.with_isotopes,
        )
        sim = None
        done, loop_s = 0, 0.0
        if len(todo) and args.minutes > 0:
            from casmi.structure.graph import graph_cache

            conds = Conditions(adducts, cond_adduct.reshape(-1), cond_pmz.reshape(-1),
                               Gathered(spectra.ce, pick.reshape(-1)),
                               np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), n * C),
                               np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), n * C))
            tcfg = TrainConfig(pair_budget=args.pair_budget, workers=args.workers)
            source = GraphRecords(graph_cache().root, graph_row[todo], formula, rows[todo])
            spec_n = np.full(len(todo), C, np.int64)
            base_shape = fit_shape(source, spec_n, tcfg, args.pair_budget)
            sim_shape = KineticSimShape(base_shape)
            dataset = KineticPackedRecords(source, todo * C, spec_n, make_collator(conds, base_shape, tcfg), sim_shape)
            sim = KineticSimulation(wrapper, sim_shape, dataset, args.workers, TOP_ITEMS, K, use_graph=True)
            results = Results(arrays, C)
            t0 = time.monotonic()
            for b, (owner, st, mz, logp, failed) in enumerate(sim):
                results.add(owner, st, mz, logp, failed)
                if results.held >= args.flush_hold:
                    results.flush()
                done += len(owner) // C + len(failed)
                if b % 200 == 0:
                    print(f"[batch {b:5d}] {done:,}/{len(todo):,} structs ({time.monotonic()-t0:.1f}s, gpu {sim.gpu_s:.1f}s)", flush=True)
                if time.monotonic() - start > 60.0 * args.minutes:
                    break
            loop_s = time.monotonic() - t0
            results.flush()

        st = np.asarray(state)
        ok = (st == OK) | (st == TRUNCATED)
        save_whole(out / "ok.npy", ok)
        present = np.zeros((n, C), bool)
        for a in range(0, n, 1 << 18):
            present[a : a + (1 << 18)] = np.asarray(arrays["ion_mz"][a : a + (1 << 18), :, 0]) > 0
        present &= ok[:, None]
        save_whole(out / "present.npy", present)
        compact(out, arrays, present)

        # Write `eligible.npy` (bool length N_prior) required by `SynthRows` for guarded packs!
        eligible = np.zeros(N, dtype=bool)
        eligible[rows[present.any(1)]] = True
        assert not (eligible & np.asarray(pack.prior_held)).any(), "LEAK: prior_held in eligible!"
        assert not np.isin(prior_key[eligible], g_keys).any(), "LEAK: guard_keys in eligible!"
        save_whole(out / "eligible.npy", eligible)

        some = np.flatnonzero(ok)
        some = some[np.linspace(0, len(some) - 1, min(len(some), 200_000)).astype(np.int64)] if len(some) else some
        stats = ion_statistics(
            np.concatenate([np.asarray(arrays["ion_logp"][some[a : a + 50_000]], np.float32)
                            for a in range(0, len(some), 50_000)] or [np.zeros((0, C, K), np.float32)]).reshape(-1, K),
            K,
        )
        report = {
            "format": "writer-synth-v4-clean-v1",
            "pack": str(args.pack),
            "pack_cohort_sha256": pack.guard["cohort_sha256"],
            "v3_copy_closure_sha256": copy_info["v3_proof"]["sha256"],
            "teacher": {
                "ckpt": str(args.ckpt),
                "ckpt_digest": receipt.file_digest(args.ckpt),
                "ancestry_digest": receipt.file_digest(args.ckpt.with_name("likelihood-ancestry.json")),
                "fit_binding": binding,
                "neutral_domain": True,
                "with_isotopes": bool(args.with_isotopes),
                "merge_ppm": 2.5 if args.with_isotopes else MERGE_PPM,
                "load_info": load_info,
            },
            "audit": {
                "condition_pool_size": int(len(pool)),
                "condition_guard_rows_overlap": 0,
                "condition_v3_copy_guard_overlap": 0,
                "target_prior_held_overlap": 0,
                "target_guard_keys_overlap": 0,
                "eligible_prior_held_overlap": 0,
            },
            "rows": n,
            "prior_rows": N,
            "eligible_count": int(eligible.sum()),
            "eligible_np_count": int((eligible & np.asarray(pack.prior_np)).sum()),
            "conditions": C,
            "top": K,
            "ok": int(ok.sum()),
            "truncated_to_two_cuts": int((st == TRUNCATED).sum()),
            "not_simulated": {name: int((st == code).sum()) for code, name in FAILURES.items()},
            "pending": int((st == PENDING).sum()),
            "present": int(present.sum()),
            "ions": stats,
            "resumed_rows": resumed,
            "simulated_this_run": done,
            "loop_seconds": loop_s,
            "gpu_seconds": sim.gpu_s if sim is not None else 0.0,
            "mean_mass_at_rank_this_run": sim.mass_at_rank() if sim is not None else {},
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / usage.GIB,
            "seconds": time.monotonic() - start,
            "scope": scope.report(),
        }
        receipt.write(out / "build.json", report)
        print(json.dumps({k: report[k] for k in ("rows", "eligible_count", "eligible_np_count", "ok", "pending", "present", "simulated_this_run", "gpu_seconds", "gpu_peak_gb", "seconds", "audit")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
