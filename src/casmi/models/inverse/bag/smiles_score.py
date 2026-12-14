from __future__ import annotations

import contextlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import PROTON, formula_vector, parse_formula
from casmi.core.graph_records import MAX_ATOMS, record_from_drawn
from casmi.core.runtime import mp_context_clean
from casmi.core.structure.graph import drawn_graph
from casmi.models.inverse.fingerprint import fingerprint_mol

from .model import BagModel
from .molecules import _gather_csr
from .serve import (
    ROW_CHUNK,
    ServeEngine,
    _stage1_chunk,
    _stage1_mass_term,
    _stage1_rich_pairs,
    _staged_bag_model,
)


def _encode_chunk_args(args: tuple[list[str], bool]) -> tuple:
    return _encode_chunk(args[0], need_graphs=args[1])


def _encode_chunk(smiles_list: list[str], *, need_graphs: bool = True) -> tuple:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n = len(smiles_list)
    morgan = np.zeros((n, 32), dtype=np.uint64)
    fp_idx_parts: list[np.ndarray] = []
    fp_val_parts: list[np.ndarray] = []
    fp_lens = np.zeros(n, dtype=np.int64)
    g_parts: list[np.ndarray] = []
    g_lens = np.zeros(n, dtype=np.int64)
    forms = np.zeros((n, 16), dtype=np.int16)
    masses = np.zeros(n, dtype=np.float64)
    charges = np.zeros(n, dtype=np.int16)
    valid = np.zeros(n, dtype=np.bool_)
    has_graph = np.zeros(n, dtype=np.bool_)
    empty_u16 = np.zeros(0, dtype=np.uint16)
    empty_u8 = np.zeros(0, dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            fp_idx_parts.append(empty_u16)
            fp_val_parts.append(empty_u8)
            g_parts.append(empty_u8)
            continue
        morgan[i] = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)
        fi, fv = fingerprint_mol(mol)
        fi_a = np.asarray(fi, dtype=np.uint16)
        fv_a = np.asarray(fv, dtype=np.uint8)
        fp_idx_parts.append(fi_a)
        fp_val_parts.append(fv_a)
        fp_lens[i] = len(fi_a)
        if need_graphs:
            g_rec = np.asarray(record_from_drawn(*drawn_graph(mol)), dtype=np.uint8)
            g_parts.append(g_rec)
            g_lens[i] = len(g_rec)
            has_g = (len(g_rec) > 0) and (int(g_rec[0]) > 0)
        else:
            g_parts.append(empty_u8)
            has_g = True
        with contextlib.suppress(Exception):
            forms[i] = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))
            masses[i] = float(Descriptors.ExactMolWt(mol))
            charges[i] = int(Chem.GetFormalCharge(mol))
        valid[i] = masses[i] > 0.0
        has_graph[i] = valid[i] and has_g and (mol.GetNumHeavyAtoms() <= MAX_ATOMS)
    fp_off = np.r_[0, np.cumsum(fp_lens)].astype(np.int64)
    fp_idx = np.concatenate(fp_idx_parts) if fp_off[-1] else empty_u16
    fp_val = np.concatenate(fp_val_parts) if fp_off[-1] else empty_u8
    g_off = np.r_[0, np.cumsum(g_lens)].astype(np.int64)
    g_data = np.concatenate(g_parts) if g_off[-1] else empty_u8
    return morgan, fp_off, fp_idx, fp_val, g_off, g_data, forms, masses, charges, valid, has_graph


class InMemoryMolecules:
    def __init__(
        self,
        morgan: np.ndarray,
        fp_off: np.ndarray,
        fp_idx: np.ndarray,
        fp_val: np.ndarray,
        g_off: np.ndarray,
        g_data: np.ndarray,
        forms: np.ndarray,
        masses: np.ndarray,
        charges: np.ndarray,
        valid: np.ndarray,
        has_graph: np.ndarray,
    ):
        self._morgan = morgan
        self._fp_off = fp_off
        self._fp_idx = fp_idx
        self._fp_val = fp_val
        self._g_off = g_off
        self._g_data = g_data
        self._forms = forms
        self._masses = masses
        self._charges = charges
        self.valid = valid
        self.has_graph = has_graph

    @classmethod
    def from_smiles(cls, smiles_list: list[str], workers: int = 4, *, need_graphs: bool = True) -> InMemoryMolecules:
        n = len(smiles_list)
        if n == 0:
            return cls(
                np.zeros((0, 32), np.uint64),
                np.zeros(1, np.int64),
                np.zeros(0, np.uint16),
                np.zeros(0, np.uint8),
                np.zeros(1, np.int64),
                np.zeros(0, np.uint8),
                np.zeros((0, 16), np.int16),
                np.zeros(0, np.float64),
                np.zeros(0, np.int16),
                np.zeros(0, np.bool_),
                np.zeros(0, np.bool_),
            )
        if workers <= 1 or n < 256:
            return cls(*_encode_chunk(smiles_list, need_graphs=need_graphs))
        chunk = max(64, (n + workers * 4 - 1) // (workers * 4))
        chunks = [(smiles_list[i : i + chunk], need_graphs) for i in range(0, n, chunk)]
        with ProcessPoolExecutor(workers, mp_context=mp_context_clean()) as ex:
            parts = list(ex.map(_encode_chunk_args, chunks))
        morgan = np.concatenate([p[0] for p in parts], axis=0)
        fp_lens = np.concatenate([np.diff(p[1]) for p in parts], axis=0)
        fp_off = np.r_[0, np.cumsum(fp_lens)].astype(np.int64)
        fp_idx = np.concatenate([p[2] for p in parts], axis=0) if fp_off[-1] else np.zeros(0, np.uint16)
        fp_val = np.concatenate([p[3] for p in parts], axis=0) if fp_off[-1] else np.zeros(0, np.uint8)
        g_lens = np.concatenate([np.diff(p[4]) for p in parts], axis=0)
        g_off = np.r_[0, np.cumsum(g_lens)].astype(np.int64)
        g_data = np.concatenate([p[5] for p in parts], axis=0) if g_off[-1] else np.zeros(0, np.uint8)
        forms = np.concatenate([p[6] for p in parts], axis=0)
        masses = np.concatenate([p[7] for p in parts], axis=0)
        charges = np.concatenate([p[8] for p in parts], axis=0)
        valid = np.concatenate([p[9] for p in parts], axis=0)
        has_graph = np.concatenate([p[10] for p in parts], axis=0)
        return cls(morgan, fp_off, fp_idx, fp_val, g_off, g_data, forms, masses, charges, valid, has_graph)

    def prefetch(self, ids: np.ndarray, graphs: bool = True, want_val: bool = True, threaded: bool = False) -> None:
        return None

    def morgan(self, ids: np.ndarray) -> np.ndarray:
        return self._morgan[np.asarray(ids, np.int64)]

    def fingerprints(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _gather_csr(self._fp_off, self._fp_idx, self._fp_val, np.asarray(ids, np.int64))

    def fingerprint_indices(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        off, idx, _ = _gather_csr(self._fp_off, self._fp_idx, self._fp_idx, np.asarray(ids, np.int64), False)
        return off, idx

    def graphs(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        off, data, _ = _gather_csr(self._g_off, self._g_data, self._g_data, np.asarray(ids, np.int64), False)
        return data, off

    def formula(self, ids: np.ndarray) -> np.ndarray:
        return self._forms[np.asarray(ids, np.int64)]

    def mass(self, ids: np.ndarray) -> np.ndarray:
        return self._masses[np.asarray(ids, np.int64)]


def _prepare_u_precomputed(
    u_precomputed: dict[str, torch.Tensor | np.ndarray] | None,
    dev: torch.device,
) -> dict[str, torch.Tensor] | None:
    if u_precomputed is None:
        return None
    out: dict[str, torch.Tensor] = {}
    for k, v in u_precomputed.items():
        if torch.is_tensor(v):
            out[k] = v if v.device == dev else v.to(dev)
        elif isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v).to(dev)
        else:
            out[k] = v
    return out


@torch.no_grad()
def _score_smiles_with_mem(
    model: BagModel,
    mem: InMemoryMolecules,
    bag_ids: list[np.ndarray],
    n_uniq: int,
    spectra,
    scans: np.ndarray,
    mass: np.ndarray,
    dev: torch.device,
    *,
    score_cross: bool = True,
    u_precomputed: dict[str, torch.Tensor | np.ndarray] | None = None,
    return_rich: bool = False,
    mass_soft_ppm: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray]] | tuple[list[np.ndarray], list[np.ndarray], list[dict[str, np.ndarray]]]:
    n_bags = len(bag_ids)
    eu = min(256, max(n_bags, 1))
    er = min(144, max(eu, 4))
    tot_pairs = sum(len(ids) for ids in bag_ids)
    cu = min(32, max(n_bags, 1))
    cm = min(4128, max(tot_pairs, 32))
    cgr = min(2500, max(cm, 32))
    engine = ServeEngine(model, mem, spectra, dev, eval_units=eu, eval_rows=er, cross_units=cu, cross_mols=cm, cross_graph_rows=cgr)
    try:
        valid_rows = np.flatnonzero(mem.valid).astype(np.int64)
        if len(valid_rows) == 0:
            s1_empty = [np.full(len(ids), -1e9, dtype=np.float64) for ids in bag_ids]
            x_empty = [
                np.full(len(ids), -1e9, dtype=np.float64)
                if (score_cross and model.cross is not None and len(ids) > 0)
                else np.zeros(len(ids), dtype=np.float64)
                for ids in bag_ids
            ]
            if return_rich:
                w_dim = 256 if getattr(model.cfg, "count_bits", False) else 144
                r_empty = [
                    {
                        "s1_terms": np.zeros((len(ids), 5), dtype=np.float32),
                        "s_bit_bank": np.zeros((len(ids), 7), dtype=np.float32),
                        "ppm": np.zeros(len(ids), dtype=np.float32),
                        "iso_ll": np.zeros(len(ids), dtype=np.float32),
                        "pair_f": np.zeros((len(ids), 14), dtype=np.float32),
                        "atom_f_stats": np.zeros((len(ids), 36), dtype=np.float32),
                        "words": np.zeros((len(ids), w_dim), dtype=np.uint64),
                    }
                    for ids in bag_ids
                ]
                return s1_empty, x_empty, r_empty
            return s1_empty, x_empty
        if len(valid_rows) == n_uniq:
            emb_r, words_r = engine.embed_rows(valid_rows)
        else:
            emb_v, words_v = engine.embed_rows(valid_rows)
            v_idx_t = torch.from_numpy(valid_rows).to(dev)
            words_r = torch.zeros(n_uniq, words_v.shape[1], device=dev, dtype=words_v.dtype)
            words_r[v_idx_t] = words_v
            if emb_v is not None:
                emb_r = torch.zeros(n_uniq, emb_v.shape[1], device=dev, dtype=emb_v.dtype)
                emb_r[v_idx_t] = emb_v
            else:
                emb_r = None
        u = engine.encode_units(scans, mass) if u_precomputed is None else _prepare_u_precomputed(u_precomputed, dev)

        uniq_f, f_of_np = np.unique(mem._forms, axis=0, return_inverse=True)
        f_of = torch.from_numpy(f_of_np.ravel()).to(dev)
        row_mass = torch.from_numpy(mem._masses).to(dev)
        mass_t = torch.from_numpy(mass.astype(np.float64)).to(dev)
        uniq_f_t = torch.from_numpy(uniq_f).to(dev)
        formula_ll = (
            model.formula.loglik(u["formula"][:, None], uniq_f_t[None]).float()
            if model.cfg.formula
            else None
        )
        iso_ll = (
            model.iso_loglik(u["obs_iso"][:, None], uniq_f_t[None]).float()
            if getattr(model.cfg, "iso_physics", False)
            else None
        )

        pair_bags: list[np.ndarray] = []
        pair_cols: list[np.ndarray] = []
        valid_pos: list[np.ndarray] = []
        for i, ids in enumerate(bag_ids):
            if len(ids) == 0:
                valid_pos.append(np.zeros(0, dtype=np.int64))
                continue
            vp = np.flatnonzero(mem.valid[ids])
            valid_pos.append(vp)
            if len(vp):
                pair_bags.append(np.full(len(vp), i, dtype=np.int64))
                pair_cols.append(ids[vp])

        s1_out = [np.full(len(ids), -1e9, dtype=np.float64) for ids in bag_ids]
        rich_out: list[dict[str, np.ndarray]] | None = None
        if return_rich:
            w_np = words_r.cpu().numpy().view(np.uint64)
            rich_out = [
                {
                    "s1_terms": np.zeros((len(ids), 5), dtype=np.float32),
                    "s_bit_bank": np.zeros((len(ids), 7), dtype=np.float32),
                    "ppm": np.zeros(len(ids), dtype=np.float32),
                    "iso_ll": np.zeros(len(ids), dtype=np.float32),
                    "pair_f": np.zeros((len(ids), 14), dtype=np.float32),
                    "atom_f_stats": np.zeros((len(ids), 36), dtype=np.float32),
                    "words": w_np[ids] if len(ids) else np.zeros((0, w_np.shape[1]), dtype=np.uint64),
                }
                for ids in bag_ids
            ]
        if pair_bags:
            pb = np.concatenate(pair_bags)
            pc = np.concatenate(pair_cols)
            scores_flat = np.empty(len(pb), dtype=np.float64)
            terms_flat = np.empty((len(pb), 5), dtype=np.float32) if return_rich else None
            banks_flat = np.empty((len(pb), 7), dtype=np.float32) if return_rich else None
            ppm_flat = np.empty(len(pb), dtype=np.float32) if return_rich else None
            isoll_flat = np.empty(len(pb), dtype=np.float32) if return_rich else None
            for a in range(0, len(pb), ROW_CHUNK):
                z = min(a + ROW_CHUNK, len(pb))
                if return_rich:
                    rd = _stage1_rich_pairs(
                        model,
                        u,
                        emb_r,
                        words_r,
                        mass_t,
                        row_mass,
                        formula_ll,
                        f_of,
                        torch.from_numpy(pc[a:z]).to(dev),
                        torch.from_numpy(pb[a:z]).to(dev),
                        iso_ll=iso_ll,
                        mass_soft_ppm=mass_soft_ppm,
                    )
                    scores_flat[a:z] = rd["s1"].cpu().numpy().astype(np.float64)
                    assert terms_flat is not None and banks_flat is not None and ppm_flat is not None and isoll_flat is not None
                    terms_flat[a:z] = rd["s1_terms"].cpu().numpy()
                    banks_flat[a:z] = rd["s_bit_bank"].cpu().numpy()
                    ppm_flat[a:z] = rd["ppm"].cpu().numpy()
                    isoll_flat[a:z] = rd["iso_ll"].cpu().numpy()
                else:
                    sc = _stage1_chunk(
                        model,
                        u,
                        emb_r,
                        words_r,
                        mass_t,
                        row_mass,
                        formula_ll,
                        f_of,
                        torch.from_numpy(pc[a:z]).to(dev),
                        torch.from_numpy(pb[a:z]).to(dev),
                        pairs=True,
                        iso_ll=iso_ll,
                        mass_soft_ppm=mass_soft_ppm,
                    )
                    scores_flat[a:z] = sc.cpu().numpy().astype(np.float64)
            if model.cfg.formula:
                chg_p = mem._charges[pc]
                nz = np.flatnonzero(chg_p != 0)
                if len(nz):
                    qm_nz = mass[pb[nz]]
                    m_raw = mem._masses[pc[nz]]
                    m_alt = m_raw - chg_p[nz].astype(np.float64) * PROTON
                    use_alt = (m_alt > 1.0) & (np.abs(qm_nz - m_alt) < np.abs(qm_nz - m_raw))
                    if use_alt.any():
                        idx_u = nz[use_alt]
                        qm_u = qm_nz[use_alt]
                        mr_u = m_raw[use_alt]
                        ma_u = m_alt[use_alt]
                        ppm_r = torch.from_numpy((qm_u - mr_u) / np.maximum(mr_u, 1.0) * 1e6).to(dev)
                        ppm_a = torch.from_numpy((qm_u - ma_u) / np.maximum(ma_u, 1.0) * 1e6).to(dev)
                        delta_m = (
                            _stage1_mass_term(model, ppm_a, mass_soft_ppm=mass_soft_ppm)
                            - _stage1_mass_term(model, ppm_r, mass_soft_ppm=mass_soft_ppm)
                        ).float().cpu().numpy()
                        scores_flat[idx_u] += delta_m.astype(np.float64)
                        if return_rich and terms_flat is not None and ppm_flat is not None:
                            terms_flat[idx_u, 3] += delta_m.astype(np.float32)
                            ppm_flat[idx_u] = ppm_a.float().cpu().numpy().astype(np.float32)
            off = 0
            for i, vp in enumerate(valid_pos):
                if len(vp):
                    s1_out[i][vp] = scores_flat[off : off + len(vp)]
                    if return_rich and rich_out is not None:
                        assert terms_flat is not None and banks_flat is not None and ppm_flat is not None and isoll_flat is not None
                        rich_out[i]["s1_terms"][vp] = terms_flat[off : off + len(vp)]
                        rich_out[i]["s_bit_bank"][vp] = banks_flat[off : off + len(vp)]
                        rich_out[i]["ppm"][vp] = ppm_flat[off : off + len(vp)]
                        rich_out[i]["iso_ll"][vp] = isoll_flat[off : off + len(vp)]
                    off += len(vp)

        x_out = [np.zeros(len(ids), dtype=np.float64) for ids in bag_ids]
        if score_cross and model.cross is not None:
            chunk_bags: list[int] = []
            chunk_pos: list[np.ndarray] = []
            chunk_cands: list[np.ndarray] = []
            for i, ids in enumerate(bag_ids):
                if len(ids) == 0:
                    continue
                x_out[i] = np.where(mem.valid[ids], 0.0, -1e9).astype(np.float64)
                gp = np.flatnonzero(mem.has_graph[ids])
                for a in range(0, len(gp), 256):
                    sl = gp[a : a + 256]
                    chunk_bags.append(i)
                    chunk_pos.append(sl)
                    chunk_cands.append(ids[sl])
            if chunk_bags:
                ne_scans = scans[chunk_bags]
                ne_mass = mass[chunk_bags]
                if return_rich:
                    x_parts, pf_parts, af_parts = engine.cross_scores(
                        ne_scans, ne_mass, chunk_cands, return_physics=True
                    )
                    for i_b, sl, xp, pfp, afp in zip(chunk_bags, chunk_pos, x_parts, pf_parts, af_parts, strict=True):
                        x_out[i_b][sl] = xp
                        assert rich_out is not None
                        rich_out[i_b]["pair_f"][sl] = pfp
                        rich_out[i_b]["atom_f_stats"][sl] = afp
                else:
                    x_parts = engine.cross_scores(ne_scans, ne_mass, chunk_cands)
                    for i_b, sl, xp in zip(chunk_bags, chunk_pos, x_parts, strict=True):
                        x_out[i_b][sl] = xp
        if return_rich:
            assert rich_out is not None
            return s1_out, x_out, rich_out
        return s1_out, x_out
    finally:
        engine.pool.shutdown(wait=True)


@torch.no_grad()
def score_smiles_candidates(
    model: BagModel,
    spectra,
    scans: np.ndarray,
    mass: np.ndarray,
    smiles_per_bag: list[list[str]],
    dev: torch.device,
    *,
    workers: int = 4,
    score_cross: bool = True,
    u_precomputed: dict[str, torch.Tensor | np.ndarray] | None = None,
    return_rich: bool = False,
    mass_soft_ppm: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray]] | tuple[list[np.ndarray], list[np.ndarray], list[dict[str, np.ndarray]]]:
    n_bags = len(smiles_per_bag)
    uniq_smis: list[str] = []
    smi_to_id: dict[str, int] = {}
    bag_ids: list[np.ndarray] = []
    for smis in smiles_per_bag:
        arr = np.empty(len(smis), dtype=np.int64)
        for j, s in enumerate(smis):
            idx = smi_to_id.get(s)
            if idx is None:
                idx = len(uniq_smis)
                smi_to_id[s] = idx
                uniq_smis.append(s)
            arr[j] = idx
        bag_ids.append(arr)

    if len(uniq_smis) == 0:
        empty = [np.zeros(0, dtype=np.float64) for _ in range(n_bags)]
        if return_rich:
            w_dim = 256 if getattr(model.cfg, "count_bits", False) else 144
            r_empty = [
                {
                    "s1_terms": np.zeros((0, 5), dtype=np.float32),
                    "s_bit_bank": np.zeros((0, 7), dtype=np.float32),
                    "ppm": np.zeros(0, dtype=np.float32),
                    "iso_ll": np.zeros(0, dtype=np.float32),
                    "pair_f": np.zeros((0, 14), dtype=np.float32),
                    "atom_f_stats": np.zeros((0, 36), dtype=np.float32),
                    "words": np.zeros((0, w_dim), dtype=np.uint64),
                }
                for _ in range(n_bags)
            ]
            return empty, [np.zeros(0, dtype=np.float64) for _ in range(n_bags)], r_empty
        return empty, [np.zeros(0, dtype=np.float64) for _ in range(n_bags)]

    mem = InMemoryMolecules.from_smiles(uniq_smis, workers=workers, need_graphs=bool(score_cross or model.cfg.use_ret))
    return _score_smiles_with_mem(
        model,
        mem,
        bag_ids,
        len(uniq_smis),
        spectra,
        scans,
        mass,
        dev,
        score_cross=score_cross,
        u_precomputed=u_precomputed,
        return_rich=return_rich,
        mass_soft_ppm=mass_soft_ppm,
    )


@torch.no_grad()
def score_smiles_candidates_ensemble(
    models: Sequence[BagModel],
    spectra,
    scans: np.ndarray,
    mass: np.ndarray,
    smiles_per_bag: list[list[str]],
    dev: torch.device,
    *,
    workers: int = 4,
    score_cross: bool = True,
    stage_gpu: bool = False,
    u_precomputed: Sequence[dict[str, torch.Tensor | np.ndarray] | None] | None = None,
    return_rich: bool = False,
    mass_soft_ppm: float = 0.0,
) -> tuple[list[np.ndarray], list[np.ndarray]] | tuple[list[np.ndarray], list[np.ndarray], list[dict[str, np.ndarray]]]:
    model_list = list(models)
    if not model_list:
        raise ValueError("models must be non-empty")
    u_list: list[dict[str, torch.Tensor | np.ndarray] | None] | None = None
    if u_precomputed is not None:
        u_list = list(u_precomputed)
        if len(u_list) != len(model_list):
            raise ValueError(f"u_precomputed length {len(u_list)} != models length {len(model_list)}")
    if len(model_list) == 1:
        with _staged_bag_model(model_list[0], dev, stage_gpu):
            res1 = score_smiles_candidates(
                model_list[0],
                spectra,
                scans,
                mass,
                smiles_per_bag,
                dev,
                workers=workers,
                score_cross=score_cross,
                u_precomputed=u_list[0] if u_list is not None else None,
                return_rich=return_rich,
                mass_soft_ppm=mass_soft_ppm,
            )
            if return_rich:
                s1_1, x_1, r_1 = res1
                for i in range(len(s1_1)):
                    r_1[i]["s1_std"] = np.zeros(len(s1_1[i]), dtype=np.float32)
                    r_1[i]["x_std"] = np.zeros(len(x_1[i]), dtype=np.float32)
                return s1_1, x_1, r_1
            return res1

    n_bags = len(smiles_per_bag)
    uniq_smis: list[str] = []
    smi_to_id: dict[str, int] = {}
    bag_ids: list[np.ndarray] = []
    for smis in smiles_per_bag:
        arr = np.empty(len(smis), dtype=np.int64)
        for j, s in enumerate(smis):
            idx = smi_to_id.get(s)
            if idx is None:
                idx = len(uniq_smis)
                smi_to_id[s] = idx
                uniq_smis.append(s)
            arr[j] = idx
        bag_ids.append(arr)

    if len(uniq_smis) == 0:
        empty = [np.zeros(0, dtype=np.float64) for _ in range(n_bags)]
        if return_rich:
            w_dim = 256 if any(getattr(m.cfg, "count_bits", False) for m in model_list) else 144
            r_empty = [
                {
                    "s1_terms": np.zeros((0, 5), dtype=np.float32),
                    "s_bit_bank": np.zeros((0, 7), dtype=np.float32),
                    "ppm": np.zeros(0, dtype=np.float32),
                    "iso_ll": np.zeros(0, dtype=np.float32),
                    "pair_f": np.zeros((0, 14), dtype=np.float32),
                    "atom_f_stats": np.zeros((0, 36), dtype=np.float32),
                    "words": np.zeros((0, w_dim), dtype=np.uint64),
                    "s1_std": np.zeros(0, dtype=np.float32),
                    "x_std": np.zeros(0, dtype=np.float32),
                }
                for _ in range(n_bags)
            ]
            return empty, [np.zeros(0, dtype=np.float64) for _ in range(n_bags)], r_empty
        return empty, [np.zeros(0, dtype=np.float64) for _ in range(n_bags)]

    need_graphs = bool(score_cross or any(m.cfg.use_ret for m in model_list))
    mem = InMemoryMolecules.from_smiles(uniq_smis, workers=workers, need_graphs=need_graphs)
    s1_sum = [np.zeros(len(ids), dtype=np.float64) for ids in bag_ids]
    s1_sq = [np.zeros(len(ids), dtype=np.float64) for ids in bag_ids] if return_rich else None
    s1_cnt = [np.zeros(len(ids), dtype=np.int64) for ids in bag_ids]
    x_sum = [np.zeros(len(ids), dtype=np.float64) for ids in bag_ids]
    x_sq = [np.zeros(len(ids), dtype=np.float64) for ids in bag_ids] if return_rich else None
    x_cnt = [np.zeros(len(ids), dtype=np.int64) for ids in bag_ids]
    r_acc: list[dict[str, np.ndarray | None]] | None = None
    if return_rich:
        r_acc = [
            {
                "s1_terms": np.zeros((len(ids), 5), dtype=np.float64),
                "s_bit_bank": np.zeros((len(ids), 7), dtype=np.float64),
                "ppm": np.zeros(len(ids), dtype=np.float64),
                "iso_ll": np.zeros(len(ids), dtype=np.float64),
                "pair_f": np.zeros((len(ids), 14), dtype=np.float64),
                "atom_f_stats": np.zeros((len(ids), 36), dtype=np.float64),
                "words": None,
            }
            for ids in bag_ids
        ]
    any_cross = bool(score_cross and any(m.cross is not None for m in model_list))

    for m_i, m in enumerate(model_list):
        has_x = bool(score_cross and m.cross is not None)
        with _staged_bag_model(m, dev, stage_gpu):
            res_m = _score_smiles_with_mem(
                m,
                mem,
                bag_ids,
                len(uniq_smis),
                spectra,
                scans,
                mass,
                dev,
                score_cross=has_x,
                u_precomputed=u_list[m_i] if u_list is not None else None,
                return_rich=return_rich,
                mass_soft_ppm=mass_soft_ppm,
            )
        if return_rich:
            s1_m, x_m, r_m = res_m
        else:
            s1_m, x_m = res_m
            r_m = None
        for i in range(n_bags):
            if len(bag_ids[i]) == 0:
                continue
            v1 = np.isfinite(s1_m[i]) & (s1_m[i] > -1e8)
            s1_v = np.where(v1, s1_m[i], 0.0)
            s1_sum[i] += s1_v
            if s1_sq is not None:
                s1_sq[i] += s1_v * s1_v
            s1_cnt[i] += v1.astype(np.int64)
            if return_rich and r_acc is not None and r_m is not None:
                v1_f = v1[:, None].astype(np.float64)
                r_acc[i]["s1_terms"] += r_m[i]["s1_terms"] * v1_f
                r_acc[i]["s_bit_bank"] += r_m[i]["s_bit_bank"] * v1_f
                r_acc[i]["ppm"] += r_m[i]["ppm"] * v1.astype(np.float64)
                r_acc[i]["iso_ll"] += r_m[i]["iso_ll"] * v1.astype(np.float64)
                if r_acc[i]["words"] is None or r_m[i]["words"].shape[1] > r_acc[i]["words"].shape[1]:
                    r_acc[i]["words"] = r_m[i]["words"]
            if has_x:
                vx = np.isfinite(x_m[i]) & (x_m[i] > -1e8)
                xv = np.where(vx, x_m[i], 0.0)
                x_sum[i] += xv
                if x_sq is not None:
                    x_sq[i] += xv * xv
                x_cnt[i] += vx.astype(np.int64)
                if return_rich and r_acc is not None and r_m is not None:
                    vx_f = vx[:, None].astype(np.float64)
                    r_acc[i]["pair_f"] += r_m[i]["pair_f"] * vx_f
                    r_acc[i]["atom_f_stats"] += r_m[i]["atom_f_stats"] * vx_f

    s1_out = [
        np.where(s1_cnt[i] > 0, s1_sum[i] / np.maximum(s1_cnt[i], 1), -1e9).astype(np.float64)
        for i in range(n_bags)
    ]
    if any_cross:
        x_out = [
            np.where(x_cnt[i] > 0, x_sum[i] / np.maximum(x_cnt[i], 1), -1e9).astype(np.float64)
            for i in range(n_bags)
        ]
    else:
        x_out = [np.zeros(len(bag_ids[i]), dtype=np.float64) for i in range(n_bags)]
    if return_rich:
        assert r_acc is not None and s1_sq is not None and x_sq is not None
        rich_final: list[dict[str, np.ndarray]] = []
        for i in range(n_bags):
            d1 = np.maximum(s1_cnt[i], 1).astype(np.float64)
            dx = np.maximum(x_cnt[i], 1).astype(np.float64)
            s1_mu = np.where(s1_cnt[i] > 0, s1_sum[i] / d1, 0.0)
            s1_var = np.where(s1_cnt[i] > 1, np.maximum(s1_sq[i] / d1 - s1_mu * s1_mu, 0.0), 0.0)
            x_mu = np.where(x_cnt[i] > 0, x_sum[i] / dx, 0.0)
            x_var = np.where(x_cnt[i] > 1, np.maximum(x_sq[i] / dx - x_mu * x_mu, 0.0), 0.0)
            w_arr = r_acc[i]["words"]
            if w_arr is None:
                w_arr = np.zeros((len(bag_ids[i]), 256), dtype=np.uint64)
            rich_final.append(
                {
                    "s1_terms": (r_acc[i]["s1_terms"] / d1[:, None]).astype(np.float32),
                    "s_bit_bank": (r_acc[i]["s_bit_bank"] / d1[:, None]).astype(np.float32),
                    "ppm": (r_acc[i]["ppm"] / d1).astype(np.float32),
                    "iso_ll": (r_acc[i]["iso_ll"] / d1).astype(np.float32),
                    "pair_f": (r_acc[i]["pair_f"] / dx[:, None]).astype(np.float32),
                    "atom_f_stats": (r_acc[i]["atom_f_stats"] / dx[:, None]).astype(np.float32),
                    "words": w_arr,
                    "s1_std": np.sqrt(s1_var).astype(np.float32),
                    "x_std": np.sqrt(x_var).astype(np.float32),
                }
            )
        return s1_out, x_out, rich_final
    return s1_out, x_out
