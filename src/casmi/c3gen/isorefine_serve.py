"""Live-serving & eval-matched `IsoRefine v1.1` C3 generator wrapper.

Decodes directly from `CleanQueryBag` objects (no `WriterPack` dependency), using
`casmi.aligned.pack.Acquired` + `hypothesis_rows` + `fill_isorefine_context_chunk` +
`GuidedDecodeWorkspace` (`FormulaConstrainedGrammar` v2) for 100% Serve == Eval parity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem, RDLogger

from casmi.aligned.pack import PEAKS, Acquired, adduct_deltas
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import N_ELEMENTS, evidence_fields
from casmi.chem import ELEMENT_INDEX, formula_mass, metric_key, parse_formula
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import stereo_free
from casmi.spectra import AdductVocab
DEFAULT_SPECGEN_V4_SPECUNI_TRUNK: str = "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt"
from casmi.writer.isorefine import IsoRefineWriter, fill_isorefine_context_chunk
from casmi.writer.specgen import SpecUniTrunkWrapper

RDLogger.DisableLog("rdApp.*")

DEFAULT_ISOREFINE_V11_CKPT = Path("runs/isorefine/v11_distill_real_ls0/best.pt")

_DEFAULT_ADDUCT_NAMES: tuple[str, ...] = (
    "[M+2Na-H]+",
    "[M+C2H4N]+",
    "[M+C2H4O2-H]-",
    "[M+CH2O2-H]-",
    "[M+CH5O]+",
    "[M+Cl]-",
    "[M+H]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Na]+",
    "[M-2H2O+H]+",
    "[M-2H]-",
    "[M-C3H6NO2]-",
    "[M-CH3]-",
    "[M-H2N]+",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-H2O]+",
    "[M-H5O3]+",
    "[M-H]-",
    "[M]+",
    "[M]-",
)


@dataclass(frozen=True)
class IsoRefineProposal:
    """One formula-exact C3 proposal decoded by `IsoRefine v1.1`."""

    smiles: str
    metric_key: str
    ik14: str
    formula: str
    exact_mass: float
    iso_score: float
    n_draws: int


def _formula_vec(formula: str) -> np.ndarray:
    v = np.zeros(N_ELEMENTS, dtype=np.int16)
    try:
        counts = parse_formula(formula)
    except Exception:
        return v
    for el, cnt in counts.items():
        idx = ELEMENT_INDEX.get(el)
        if idx is not None:
            v[idx] = int(cnt)
    return v


def _canonical_stereo_free(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(stereo_free(mol), canonical=True, isomericSmiles=False)
    except Exception:
        return None


def build_acquired_from_bags(
    bags: Sequence[Any],
    vocab: Any,
    *,
    adduct_vocab: AdductVocab | None = None,
    max_peaks_per_scan: int = PEAKS,
) -> tuple[Acquired, list[np.ndarray]]:
    """Build an in-memory `Acquired` and per-bag scan index arrays directly from `CleanQueryBag`s."""
    av = adduct_vocab or AdductVocab(list(_DEFAULT_ADDUCT_NAMES))
    mh_id = av.index.get("[M+H]+", 0)
    m_minus_h_id = av.index.get("[M-H]-", mh_id)

    peak_off_list: list[int] = [0]
    p_mz_parts: list[np.ndarray] = []
    p_w_parts: list[np.ndarray] = []
    s_adduct_list: list[int] = []
    s_ce_list: list[list[float]] = []
    s_pmz_list: list[float] = []
    bag_scan_rows: list[np.ndarray] = []

    cur_scan = 0
    for bag in bags:
        rows_for_bag: list[int] = []
        for sc in getattr(bag, "scans", ()) or ():
            mzs = np.asarray(getattr(sc, "raw_mzs", ()), dtype=np.float64)
            ints = np.asarray(getattr(sc, "raw_ints", ()), dtype=np.float64)
            pmz = getattr(sc, "precursor_mz", None)
            if mzs.size == 0 or ints.size == 0 or pmz is None or not math.isfinite(float(pmz)):
                continue
            valid = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs > 0.0)
            mzs = mzs[valid]
            ints = ints[valid]
            if mzs.size == 0:
                continue
            # Keep top `max_peaks_per_scan` peaks by intensity (matching pack.kept_peaks)
            if mzs.size > max_peaks_per_scan:
                top_i = np.argpartition(ints, -max_peaks_per_scan)[-max_peaks_per_scan:]
                top_i = top_i[np.argsort(mzs[top_i])]
                mzs = mzs[top_i]
                ints = ints[top_i]
            else:
                ord_i = np.argsort(mzs)
                mzs = mzs[ord_i]
                ints = ints[ord_i]
            max_i = float(np.max(ints))
            w = (ints / max_i).astype(np.float32) if max_i > 0.0 else np.ones(ints.size, dtype=np.float32)

            ad_str = str(getattr(sc, "adduct", "") or "[M+H]+").strip()
            aid = av.index.get(ad_str)
            if aid is None:
                aid = m_minus_h_id if ad_str.endswith("-") else mh_id

            ce_ev = getattr(sc, "ce_ev", None) or ()
            ce_clean = [float(x) for x in ce_ev if math.isfinite(float(x)) and float(x) >= 0.0][:6]
            while len(ce_clean) < 6:
                ce_clean.append(float("nan"))

            p_mz_parts.append(mzs.astype(np.float32))
            p_w_parts.append(w)
            peak_off_list.append(peak_off_list[-1] + int(mzs.size))
            s_adduct_list.append(int(aid))
            s_ce_list.append(ce_clean)
            s_pmz_list.append(float(pmz))
            rows_for_bag.append(cur_scan)
            cur_scan += 1
        bag_scan_rows.append(np.asarray(rows_for_bag, dtype=np.int64))

    if p_mz_parts:
        p_mz = np.concatenate(p_mz_parts, axis=0)
        p_w = np.concatenate(p_w_parts, axis=0)
    else:
        p_mz = np.zeros(0, dtype=np.float32)
        p_w = np.zeros(0, dtype=np.float32)

    s_ce = np.asarray(s_ce_list, dtype=np.float32) if s_ce_list else np.zeros((0, 6), dtype=np.float32)
    acq = Acquired(
        peak_off=np.asarray(peak_off_list, dtype=np.int64),
        p_mz=p_mz,
        p_w=p_w,
        s_adduct=np.asarray(s_adduct_list, dtype=np.int16),
        s_ce=s_ce,
        s_pmz=np.asarray(s_pmz_list, dtype=np.float64),
        adduct_deltas=adduct_deltas(av),
        vocab=vocab,
    )
    return acq, bag_scan_rows


class IsoRefineServeRunner:
    """Self-contained GPU runner for `IsoRefine v1.1` on `CleanQueryBag`s."""

    def __init__(
        self,
        model: IsoRefineWriter,
        trunk: SpecUniTrunkWrapper,
        vocab: Any,
        device: torch.device,
        *,
        amp_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = model
        self.trunk = trunk
        self.vocab = vocab
        self.device = device
        self.amp_dtype = amp_dtype
        self.adduct_vocab = AdductVocab(list(_DEFAULT_ADDUCT_NAMES))
        self._gws: GuidedDecodeWorkspace | None = None
        self._gws_key: tuple[int, int, int, int, int, int] | None = None

    def close(self) -> None:
        """Release any persistent CUDA-graph workspace held by this runner."""
        if self._gws is not None:
            self._gws.close()
            self._gws = None
            self._gws_key = None

    @classmethod
    def load(
        cls,
        ckpt_path: Path,
        *,
        specuni_ckpt_path: Path | None = None,
        data_root: Path | None = None,
        device: torch.device | str = "cuda",
        amp_dtype: torch.dtype | None = None,
    ) -> IsoRefineServeRunner:
        from casmi.treecross.model import MultiScanBagEncoder

        # Compatibility shim for SpecUni trunks predating `use_v8_peak_phys`
        orig_init = MultiScanBagEncoder.__init__
        if not getattr(orig_init, "_isorefine_patched", False):
            def _patched_init(self_m, cfg, *a, **kw):
                if not hasattr(cfg, "use_v8_peak_phys"):
                    setattr(cfg, "use_v8_peak_phys", False)
                return orig_init(self_m, cfg, *a, **kw)
            _patched_init._isorefine_patched = True  # type: ignore[attr-defined]
            MultiScanBagEncoder.__init__ = _patched_init  # type: ignore[method-assign]

        dev = torch.device(device)
        eff_amp = amp_dtype
        if eff_amp is None:
            try:
                bf16_ok = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                bf16_ok = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
            eff_amp = torch.bfloat16 if bf16_ok else torch.float16

        ckpt = Path(ckpt_path)
        model, state = IsoRefineWriter.from_checkpoint(ckpt, device=dev)
        model.eval()
        vocab = model.vocab

        su_p = Path(specuni_ckpt_path) if specuni_ckpt_path is not None else None
        if su_p is None or not su_p.is_file():
            root = Path(data_root) if data_root is not None else ckpt.parents[3]
            cand_su = root / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK
            if cand_su.is_file():
                su_p = cand_su
            elif state.get("specuni_ckpt"):
                saved = Path(str(state["specuni_ckpt"]))
                su_p = saved if saved.is_absolute() else (root / saved)
        if su_p is None or not su_p.is_file():
            raise FileNotFoundError(f"SpecUni trunk checkpoint not found for IsoRefine: {su_p}")

        trunk = SpecUniTrunkWrapper(su_p).to(dev).eval()
        return cls(model, trunk, vocab, dev, amp_dtype=eff_amp)

    @torch.no_grad()
    def decode_bags(
        self,
        bags: Sequence[Any],
        blind_formulas: Sequence[str],
        seed_smiles_list: Sequence[Sequence[str]],
        *,
        max_proposals: int = 32,
        draws_per_temp: int = 32,
        temps: tuple[float, ...] = (1.0, 1.15),
        width: int = 32,
        q_batch: int = 4,
        encode_chunk: int = 32,
        graph_chunk: int = 4,
        early_exit_frac: float = 0.90,
        seed: int = 20261203,
    ) -> list[list[IsoRefineProposal]]:
        """Decode up to `max_proposals` unique formula-exact C3 proposals per bag."""
        n = len(bags)
        if n == 0:
            return []

        # Filter to valid queries (non-empty formula with >= 1 heavy atom, >= 1 scan, >= 1 seed)
        valid_idxs: list[int] = []
        norm_seeds_all: list[list[str]] = []
        seed_mk_excl: list[set[str]] = []
        f_vecs_all: list[np.ndarray] = []

        for i in range(n):
            f_str = str(blind_formulas[i] or "").strip()
            fv = _formula_vec(f_str)
            n_heavy = int(fv.sum() - fv[ELEMENT_INDEX["H"]])
            if not f_str or n_heavy <= 0:
                continue
            s_clean: list[str] = []
            s_excl: set[str] = set()
            for smi in seed_smiles_list[i]:
                csmi = _canonical_stereo_free(smi)
                if not csmi:
                    continue
                mk = (metric_key(csmi) or "")[:14]
                if not mk or mk in s_excl:
                    continue
                s_excl.add(mk)
                s_clean.append(csmi)
                if len(s_clean) >= 4:
                    break
            if not s_clean:
                continue
            valid_idxs.append(i)
            norm_seeds_all.append(s_clean)
            seed_mk_excl.append(s_excl)
            f_vecs_all.append(fv)

        out: list[list[IsoRefineProposal]] = [[] for _ in range(n)]
        if not valid_idxs:
            return out

        nv = len(valid_idxs)
        sub_bags = [bags[i] for i in valid_idxs]
        formulas = np.stack(f_vecs_all, axis=0)
        acq, spectra = build_acquired_from_bags(sub_bags, self.vocab, adduct_vocab=self.adduct_vocab)

        L = int(self.model.config.max_len)
        counts = torch.as_tensor(formulas, device=self.device)
        heavy = self.model.heavy(counts).to(torch.int32)
        hydrogens = counts[:, ELEMENT_INDEX["H"]]
        ev_fields = evidence_fields(self.model.config)
        ctx_keys = ("c_idx", "c_tok", "c_formula", "c_feat", "p_analog", "c_tok_err", "c_err_valid")

        mem_all, mask_all, cm_all, cmk_all = [], [], [], []
        seed_p_wrong = [[None] * len(s) for s in norm_seeds_all]
        for a in range(0, nv, encode_chunk):
            z = min(a + encode_chunk, nv)
            rows = hypothesis_rows(acq, self.model.config, spectra[a:z], formulas[a:z])
            ctx_np = fill_isorefine_context_chunk(
                self.model.config,
                self.vocab,
                formulas[a:z],
                norm_seeds_all[a:z],
                seed_p_wrong[a:z],
                None,
                use_error_maps=False,
            )
            ev_t = {k: torch.as_tensor(rows[k], device=self.device) for k in ev_fields}
            ctx_t = {k: torch.as_tensor(ctx_np[k], device=self.device) for k in ctx_keys}
            with torch.autocast(self.device.type, dtype=self.amp_dtype, cache_enabled=(self.device.type != "cuda")):
                qp, pv = self.trunk.encode_writer_evidence(ev_t)
                mc, mkc, cm, cmk = self.model.encode_v4(counts[a:z], ev_t, ctx_t, qp, pv)
            mem_all.append(mc.clone())
            mask_all.append(mkc.clone())
            if cm is not None and cmk is not None:
                cm_all.append(cm.clone())
                cmk_all.append(cmk.clone())

        mem_cond = torch.cat(mem_all, 0)
        mask_cond = torch.cat(mask_all, 0)
        ctx_mem = torch.cat(cm_all, 0) if cm_all else None
        ctx_mask = torch.cat(cmk_all, 0) if cmk_all else None

        # Size-sorted batching for fast decode
        row_order = np.argsort(formulas.sum(axis=1) - formulas[:, ELEMENT_INDEX["H"]], kind="mergesort")
        gather = torch.as_tensor(row_order, device=self.device)
        restore = np.argsort(row_order)

        rounds = max(1, -(-draws_per_temp // width))
        actual_d = rounds * width
        eff_qb = max(1, int(q_batch))
        mc_len = int(mem_cond.shape[1])
        ctx_len = int(ctx_mem.shape[1]) if ctx_mem is not None else 0
        ws_key = (eff_qb, int(width), L, int(graph_chunk), mc_len, ctx_len)
        all_ids, all_sc, all_dn = [], [], []

        for ti, temp in enumerate(temps):
            ids_t = np.empty((nv, actual_d, L), dtype=np.uint8)
            sc_t = np.empty((nv, actual_d), dtype=np.float32)
            dn_t = np.empty((nv, actual_d), dtype=bool)
            for a in range(0, nv, eff_qb):
                z = min(a + eff_qb, nv)
                bs = z - a
                idx = gather[a:z]
                if bs < eff_qb:
                    idx = torch.cat((idx, idx[-1:].expand(eff_qb - bs)), 0)
                mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
                cm_b = ctx_mem[idx] if ctx_mem is not None else None
                cmk_b = ctx_mask[idx] if ctx_mask is not None else None
                if self._gws is None or self._gws_key != ws_key:
                    if self._gws is not None:
                        self._gws.close()
                    self._gws = GuidedDecodeWorkspace(
                        self.model,
                        self.vocab,
                        mc_b,
                        mkc_b,
                        None,
                        None,
                        self.model.token_atoms,
                        width=width,
                        length=L,
                        guidance=0.0,
                        temperature=float(temp),
                        graph_chunk=graph_chunk,
                        ctx_mem=cm_b,
                        ctx_mask=cmk_b,
                        use_prior=False,
                        compact_cross=(eff_qb > 1),
                        grouped_cross=(eff_qb > 1),
                        strict_smiles="constrained",
                    )
                    self._gws_key = ws_key
                else:
                    self._gws.set_temperature(float(temp))
                    self._gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)

                if a == 0:
                    self._gws.rng.manual_seed(seed + 100 * ti)

                max_heavy_b = int(heavy[idx].sum(dim=-1).max().item())
                max_steps_b = min(L - 1, max_heavy_b * 3 + 16)
                b_ids, b_sc, _b_sp, b_dn = self._gws.sample_rounds(
                    heavy[idx],
                    rounds,
                    hydrogens=hydrogens[idx],
                    max_steps=max_steps_b,
                    early_exit_frac=float(early_exit_frac),
                )
                ids_t[a:z] = b_ids.numpy().reshape(eff_qb, actual_d, L)[:bs]
                sc_t[a:z] = b_sc.numpy().reshape(eff_qb, actual_d)[:bs]
                dn_t[a:z] = b_dn.numpy().reshape(eff_qb, actual_d)[:bs]
            all_ids.append(ids_t[restore])
            all_sc.append(sc_t[restore])
            all_dn.append(dn_t[restore])

        ids_cat = np.concatenate(all_ids, axis=1)
        sc_cat = np.concatenate(all_sc, axis=1)
        dn_cat = np.concatenate(all_dn, axis=1)

        # Decode unique valid canonical SMILES per query
        for vi, orig_i in enumerate(valid_idxs):
            f_str = str(blind_formulas[orig_i]).strip()
            try:
                f_mass = float(formula_mass(f_str))
            except Exception:
                f_mass = 0.0
            excl_set = seed_mk_excl[vi]
            best_by_mk: dict[str, tuple[float, int, str, str]] = {}  # mk -> (best_score, count, smi, ik14)
            for d_i in range(ids_cat.shape[1]):
                if not bool(dn_cat[vi, d_i]):
                    continue
                sc_val = float(sc_cat[vi, d_i])
                if not math.isfinite(sc_val):
                    continue
                smi = self.vocab.decode(ids_cat[vi, d_i])
                if not smi:
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                try:
                    csmi = Chem.MolToSmiles(stereo_free(mol), canonical=True, isomericSmiles=False)
                except Exception:
                    continue
                mk = (metric_key(csmi) or "")[:14]
                if not mk or mk in excl_set:
                    continue
                prev = best_by_mk.get(mk)
                if prev is None:
                    try:
                        ik14 = Chem.MolToInchiKey(mol)[:14]
                    except Exception:
                        ik14 = mk
                    best_by_mk[mk] = (sc_val, 1, csmi, ik14)
                else:
                    best_by_mk[mk] = (max(prev[0], sc_val), prev[1] + 1, prev[2], prev[3])

            ranked = sorted(best_by_mk.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))[: int(max_proposals)]
            out[orig_i] = [
                IsoRefineProposal(
                    smiles=smi,
                    metric_key=mk,
                    ik14=ik14,
                    formula=f_str,
                    exact_mass=f_mass,
                    iso_score=float(sc_v),
                    n_draws=int(cnt),
                )
                for mk, (sc_v, cnt, smi, ik14) in ranked
            ]
        return out
