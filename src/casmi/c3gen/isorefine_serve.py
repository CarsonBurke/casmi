"""Live-serving & eval-matched `IsoRefine v1.1` C3 generator wrapper.

Decodes directly from `CleanQueryBag` objects (no `WriterPack` dependency), using
`casmi.aligned.pack.Acquired` + `hypothesis_rows` + `fill_isorefine_context_chunk` +
`GuidedDecodeWorkspace` (`FormulaConstrainedGrammar` v2) for 100% Serve == Eval parity.
"""

from __future__ import annotations

import hashlib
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
from casmi.writer.isorefine import IsoRefineWriter, fill_isorefine_context_chunk
from casmi.writer.specgen import SpecUniTrunkWrapper

RDLogger.DisableLog("rdApp.*")

DEFAULT_ISOREFINE_V11_CKPT = Path("runs/isorefine/v11_distill_real_ls0/best.pt")
DEFAULT_SPECGEN_V4_SPECUNI_TRUNK: str = "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt"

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


ACQUISITION_POLICY = "acquisition-v1"


def _acquisition_key(acq: Acquired, rows: np.ndarray, seed: int) -> bytes:
    """Hash the writer's observations, independent of IDs, offsets, proposals and other queries."""
    scans = []
    for i in rows:
        ss = slice(acq.peak_off[i], acq.peak_off[i + 1])
        h = hashlib.blake2b(digest_size=16, person=b"iso-scan-v1")
        for field, dtype in (
            (acq.s_adduct[i], "<i2"),
            (acq.s_ce[i], "<f4"),
            (acq.s_pmz[i], "<f8"),
            (acq.p_mz[ss], "<f4"),
            (acq.p_w[ss], "<f4"),
        ):
            h.update(np.asarray(field, dtype=dtype).tobytes())
        scans.append(h.digest())
    h = hashlib.blake2b(digest_size=16, person=b"iso-acq-v1")
    h.update(str(int(seed)).encode("ascii"))
    for digest in sorted(scans):
        h.update(digest)
    return h.digest()


def _uniforms(keys: Sequence[bytes], temperature_index: int, rounds: int, length: int, width: int) -> np.ndarray:
    """One uniform per token step and trajectory. Each round starts at its own fixed offset."""
    out = np.empty((rounds, length, len(keys), width), dtype=np.float32)
    for i, key in enumerate(keys):
        seq = np.random.SeedSequence(int.from_bytes(key, "little"), spawn_key=(temperature_index,))
        rng = np.random.Generator(np.random.PCG64(seq))
        out[:, :, i] = rng.random((rounds, length, width), dtype=np.float32)
    return out.reshape(rounds, length, len(keys) * width)


class _AcquisitionWorkspace(GuidedDecodeWorkspace):
    """Keep both random draws and early stopping independent of the other batch members.

    A small mutable table feeds all token steps in a captured graph. A query that
    has stopped cannot produce new completed draws while a neighbor continues.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._draws = torch.zeros((self.length, self.total), device=self.token.device, dtype=torch.float32)

    def _sample_tokens(self, probs: torch.Tensor) -> torch.Tensor:
        # step() advanced the device cursor from BOS 0 to the next output position.
        u = self._draws.index_select(0, self.cond_cache.position.reshape(1)).T
        cdf = probs.float().cumsum(-1)
        # u is in [0, 1). Including ties skips leading and interior forbidden tokens.
        return (cdf / cdf[:, -1:] <= u).sum(-1)

    def _enough_finished(self, frac: float) -> bool:
        finished = self.done | ~self.score_cond.isfinite()
        quota = max(1, math.ceil(float(frac) * self.width))
        stopped = finished.view(self.q_batch, self.width).sum(1) >= quota
        stopped |= self.cond_cache.position >= self._limits
        unfinished = ~self.done.view(self.q_batch, self.width)
        self.score_cond.view(self.q_batch, self.width).masked_fill_(stopped[:, None] & unfinished, -torch.inf)
        return bool(stopped.all())

    def sample_acquisitions(self, heavy, hydrogens, draws: np.ndarray, early_exit_frac: float):
        if self.grammar is None or not 0 < early_exit_frac <= 1:
            raise ValueError("acquisition-v1 requires constrained sampling with fraction in (0, 1]")
        if draws.ndim != 3 or draws.shape[1:] != self._draws.shape or not len(draws):
            raise ValueError("misaligned acquisition draws")
        self._limits = (heavy.sum(-1) * 3 + 16).clamp_max(self.length - 1)
        samples = []
        for table in torch.from_numpy(draws):
            self._draws.copy_(table)
            samples.append(super().sample_rounds(heavy, 1, hydrogens=hydrogens, early_exit_frac=early_exit_frac))
        if len(samples) == 1:
            return samples[0]
        dim = 0 if self.q_batch == 1 else 1
        return tuple(torch.cat(tensors, dim=dim) for tensors in zip(*samples, strict=True))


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
        self._gws_key: tuple[int, int, int, int, int, int, str | None] | None = None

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
                    cfg.use_v8_peak_phys = False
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
        sampling_policy: str | None = None,
    ) -> list[list[IsoRefineProposal]]:
        """Decode formula-exact proposals. None preserves the historical batch RNG.

        acquisition-v1 isolates sampling and termination at fixed logits. A
        matched replay must bind the same explicit policy across all arms.
        """
        if sampling_policy not in (None, ACQUISITION_POLICY):
            raise ValueError(f"Unknown IsoRefine sampling policy {sampling_policy!r}")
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
        keys = (
            [_acquisition_key(acq, rows, seed) for rows in spectra]
            if sampling_policy == ACQUISITION_POLICY else None
        )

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
        ws_key = (eff_qb, int(width), L, int(graph_chunk), mc_len, ctx_len, sampling_policy)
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
                    workspace = GuidedDecodeWorkspace if keys is None else _AcquisitionWorkspace
                    self._gws = workspace(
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

                if keys is None:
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
                else:
                    if not isinstance(self._gws, _AcquisitionWorkspace):
                        raise RuntimeError("IsoRefine sampling policy does not match captured workspace")
                    batch_keys = [keys[i] for i in row_order[a:z]]
                    batch_keys.extend([batch_keys[-1]] * (eff_qb - bs))
                    draws = _uniforms(batch_keys, ti, rounds, L, width)
                    b_ids, b_sc, _b_sp, b_dn = self._gws.sample_acquisitions(
                        heavy[idx], hydrogens[idx], draws, float(early_exit_frac)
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
