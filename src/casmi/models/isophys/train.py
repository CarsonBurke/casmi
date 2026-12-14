from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from casmi.core.cache import release_random
from casmi.core.molstore import Heavy3CutMolStore, MolStore
from casmi.core.spectra import SpectrumStore
from casmi.models.e2s.gpumatch import expand
from casmi.models.forward.data import BatchOverflow
from casmi.models.isophys.analog import (
    AnalogIndex,
    AnalogNeighborCache,
    build_neighbor_cache_for_smiles,
    build_s2_analog_index,
    fp_u64_from_isomer_rows,
    hash_ik14_bytes,
    select_dual_polarity_analogs,
    smiles_to_fp_u64,
    subset_analog_index_by_fit_mask,
)
from casmi.models.isophys.config import SCHEMA_VERSION, IsoPhysConfig, TrainConfig
from casmi.models.isophys.data import (
    FoldData,
    IndexedNegativeStore,
    build_negative_bank,
    extract_and_augment_bag,
    fits_shape,
    load_s2_fold,
    make_static_shape,
    mol_record_from_store,
    pack_records_and_scans,
    sample_bag_view,
)
from casmi.models.isophys.model import IsoPhysModel, listwise_loss, peak_contrast_loss, swap_variance_loss
from casmi.nn.checkpoint import Checkpointer, save_atomic
from casmi.nn.cuda_graph import compiled, use_expandable_segments
from casmi.nn.training import EMA, GraphedUpdate, freeze_gc, lr_at, make_optimizers
from casmi.pipeline.crossfit import ROOT


def _hidden_matrices_and_blocks(model: IsoPhysModel) -> tuple[list[torch.nn.Parameter], dict[int, int]]:
    outs = model.output_layers
    hidden: list[torch.nn.Parameter] = []
    blocks: dict[int, int] = {}
    for name, m in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(m, torch.nn.Linear) and m.weight.requires_grad and min(m.weight.shape) >= 16 and leaf != "attn_gate" and not any(m is o for o in outs):
            hidden.append(m.weight)
            if leaf == "qkv" and m.weight.shape[0] % 3 == 0:
                blocks[id(m.weight)] = 3
            elif leaf == "kv_proj" and m.weight.shape[0] % 2 == 0:
                blocks[id(m.weight)] = 2
    return hidden, blocks


def _hidden_matrices(model: IsoPhysModel) -> list[torch.nn.Parameter]:
    return _hidden_matrices_and_blocks(model)[0]


@dataclass
class _WorkerFold:
    fit_bags: np.ndarray
    bag_mol: np.ndarray
    bag_mass: np.ndarray
    bag_cluster: np.ndarray
    bag_weights: np.ndarray
    mol_skel: np.ndarray
    mol_ik14_hashes: list[frozenset[int]]
    scans_flat: np.ndarray
    scans_off: np.ndarray

    @classmethod
    def from_fold(cls, fold: FoldData, *, use_all_scans: bool = False) -> _WorkerFold:
        src = fold.bag_train_scans if use_all_scans else fold.bag_scans
        lens = np.array([len(s) for s in src], dtype=np.int64)
        off = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=off[1:])
        flat = np.concatenate([s for s in src if len(s) > 0]).astype(np.int64) if off[-1] > 0 else np.zeros(0, dtype=np.int64)
        ik_hashes = [frozenset(int(hash_ik14_bytes(b)) for b in s if b) for s in fold.mol_all_ik14s]
        return cls(
            fit_bags=fold.fit_bags,
            bag_mol=fold.bag_mol,
            bag_mass=fold.bag_mass,
            bag_cluster=fold.bag_cluster,
            bag_weights=fold.bag_weights,
            mol_skel=fold.mol_skel,
            mol_ik14_hashes=ik_hashes,
            scans_flat=flat,
            scans_off=off,
        )

    def scans_of(self, bag: int) -> np.ndarray:
        return self.scans_flat[self.scans_off[bag] : self.scans_off[bag + 1]]


class Phase1Dataset(IterableDataset):
    def __init__(self, fold: FoldData, cfg: TrainConfig, shape, seed: int = 0):
        self.fold = _WorkerFold.from_fold(fold, use_all_scans=cfg.use_all_scans)
        self.cfg = cfg
        self.shape = shape
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = 0 if info is None else info.id
        rng = np.random.default_rng(self.seed + 10007 * wid)
        spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
        corpus_path = ROOT / "data/molstore/corpus"
        store = Heavy3CutMolStore(corpus_path, max_cache_bytes=64 << 20) if self.cfg.heavy_3cut else MolStore(corpus_path)
        adduct_ids = spectra.adduct_id
        f = self.fold
        sh = self.shape
        cdf = np.cumsum(f.bag_weights)
        cdf[-1] = 1.0
        pending = None
        yielded = 0

        while True:
            records = []
            scans_data = []
            inst_mol = []
            inst_spec = []
            inst_bag = []
            inst_pair = []
            inst_weight = []
            tot_a = tot_b = tot_u = tot_f = tot_c = tot_us = tot_up = tot_i = tot_r = tot_p = tot_pk = 0
            b_idx = 0

            draw = np.searchsorted(cdf, rng.random(max(256, int(sh.mols * 1.4)))).tolist()
            cand_stream: list[tuple] = []
            if pending is not None:
                cand_stream.append(pending)
                pending = None
            idx_pos = 0
            while cand_stream or idx_pos < len(draw):
                if cand_stream:
                    rec, sd, na, nb, nf, nu, ns, npk = cand_stream.pop(0)
                else:
                    bag = int(f.fit_bags[draw[idx_pos]])
                    idx_pos += 1
                    mid = int(f.bag_mol[bag])
                    rec = mol_record_from_store(store, mid)
                    na, nb, nf, nu = len(rec.atom_feat), len(rec.bonds), len(rec.frag_lo), len(rec.formulas)
                    if na == 0 or nf == 0:
                        continue
                    sids = sample_bag_view(f.scans_of(bag), adduct_ids, rng, self.cfg.max_scans_per_bag)
                    sd = extract_and_augment_bag(
                        spectra,
                        sids,
                        rng,
                        max_peaks=self.cfg.max_peaks_per_scan,
                        p_floor=self.cfg.p_floor,
                        floor_lo=self.cfg.floor_lo,
                        floor_hi=self.cfg.floor_hi,
                        p_ce_drop=self.cfg.p_ce_drop,
                        ce_bag_std=self.cfg.ce_bag_std,
                        ce_scan_std=self.cfg.ce_scan_std,
                        training=True,
                        richness_weight=self.cfg.model.richness_scan_weight,
                        pre_denoise_abc_iso=self.cfg.model.pre_denoise_abc_iso,
                    )
                    ns = len(sids)
                    npk = sum(len(m) for m in sd["mzs"])
                if not fits_shape(
                    sh,
                    b_idx + 1,
                    tot_a + na,
                    tot_b + nb,
                    tot_u + nu,
                    tot_f + nf,
                    tot_c + na * na,
                    tot_us + ns,
                    tot_up + npk,
                    tot_i + ns,
                    tot_r + nu * ns,
                    tot_p + nf * ns,
                    tot_pk + npk,
                ):
                    if b_idx > 0:
                        pending = (rec, sd, na, nb, nf, nu, ns, npk)
                        break
                    continue

                records.append(rec)
                scans_data.append(sd)
                for k in range(ns):
                    inst_mol.append(b_idx)
                    inst_spec.append(tot_us + k)
                    inst_bag.append(b_idx)
                    inst_pair.append(b_idx)
                    inst_weight.append(float(sd["eff_w"][k]))
                tot_a += na
                tot_b += nb
                tot_u += nu
                tot_f += nf
                tot_c += na * na
                tot_us += ns
                tot_up += npk
                tot_i += ns
                tot_r += nu * ns
                tot_p += nf * ns
                tot_pk += npk
                b_idx += 1

            if b_idx == 0:
                continue
            try:
                tensors, _ = pack_records_and_scans(
                    records,
                    scans_data,
                    np.asarray(inst_mol, np.int64),
                    np.asarray(inst_spec, np.int64),
                    np.asarray(inst_bag, np.int64),
                    np.asarray(inst_pair, np.int64),
                    np.asarray(inst_weight, np.float32),
                    row_len=self.cfg.row_len,
                    chunk_len=self.cfg.chunk_len,
                    edges_per_peak=self.cfg.edges_per_peak,
                    shape=sh,
                )
            except (ValueError, BatchOverflow):
                continue
            yielded += 1
            if yielded % 128 == 0:
                release_random()
            yield {"tensors": tensors, "n_bags": b_idx, "n_pairs": b_idx}


class Phase2Dataset(IterableDataset):
    def __init__(
        self,
        fold: FoldData,
        cfg: TrainConfig,
        shape,
        neg_bank_path: Path,
        seed: int = 0,
        *,
        analog_index_path: Path | None = None,
        fit_nbr_path: Path | None = None,
        neg_nbr_path: Path | None = None,
    ):
        self.fold = _WorkerFold.from_fold(fold, use_all_scans=cfg.use_all_scans)
        self.cfg = cfg
        self.shape = shape
        self.neg_bank_path = neg_bank_path
        self.seed = int(seed)
        self.analog_index_path = analog_index_path
        self.fit_nbr_path = fit_nbr_path
        self.neg_nbr_path = neg_nbr_path

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = 0 if info is None else info.id
        rng = np.random.default_rng(self.seed + 20011 * wid)
        spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
        corpus_path = ROOT / "data/molstore/corpus"
        store = Heavy3CutMolStore(corpus_path, max_cache_bytes=64 << 20) if self.cfg.heavy_3cut else MolStore(corpus_path)
        neg_store = IndexedNegativeStore(self.neg_bank_path, heavy_3cut=self.cfg.heavy_3cut)
        use_an = bool(
            self.cfg.model.bilat_analog
            and self.analog_index_path is not None
            and self.fit_nbr_path is not None
            and self.neg_nbr_path is not None
        )
        an_idx = AnalogIndex.load(self.analog_index_path) if use_an else None
        fit_nbrs = AnalogNeighborCache.load(self.fit_nbr_path) if use_an else None
        neg_nbrs = AnalogNeighborCache.load(self.neg_nbr_path) if use_an else None
        m_tmpl = int(self.cfg.model.bilat_m_tmpl)
        adduct_ids = spectra.adduct_id
        f = self.fold
        sh = self.shape
        K = int(self.cfg.cands_per_bag)
        max_bags = min(16, sh.mols // K)
        cdf = np.cumsum(f.bag_weights)
        cdf[-1] = 1.0
        pending = None
        yielded_p2 = 0

        while True:
            bag_entries = []
            tot_m = tot_a = tot_b = tot_u = tot_f = tot_c = tot_us = tot_up = tot_i = tot_r = tot_p = tot_pk = 0
            draw = np.searchsorted(cdf, rng.random(64)).tolist()
            seen_clusters: set[int] = set()
            cand_stream: list[tuple] = []
            if pending is not None:
                cand_stream.append(pending)
                pending = None
            idx_pos = 0
            while cand_stream or idx_pos < len(draw):
                if cand_stream:
                    cl, bag, mid, c_recs, c_meta, sd, nc_bag, ns, npk, da, db, du, df, dc = cand_stream.pop(0)
                    if cl in seen_clusters:
                        continue
                else:
                    bag = int(f.fit_bags[draw[idx_pos]])
                    idx_pos += 1
                    cl = int(f.bag_cluster[bag])
                    if cl in seen_clusters:
                        continue
                    mid = int(f.bag_mol[bag])
                    t_rec = mol_record_from_store(store, mid)
                    if len(t_rec.atom_feat) == 0 or len(t_rec.frag_lo) == 0:
                        continue
                    neg_items = neg_store.sample_records_with_meta(
                        mid, K - 1, rng, stratified=self.cfg.hard_neg_strata
                    )
                    if not neg_items:
                        continue
                    neg_items = neg_items[: K - 1]
                    c_recs = [t_rec, *[x[0] for x in neg_items]]
                    c_meta = [(True, mid, 0)] + [(False, int(x[1]), int(x[2])) for x in neg_items]
                    sids = sample_bag_view(f.scans_of(bag), adduct_ids, rng, self.cfg.max_scans_per_bag)
                    sd = extract_and_augment_bag(
                        spectra,
                        sids,
                        rng,
                        max_peaks=self.cfg.max_peaks_per_scan,
                        p_floor=self.cfg.p_floor,
                        floor_lo=self.cfg.floor_lo,
                        floor_hi=self.cfg.floor_hi,
                        p_ce_drop=self.cfg.p_ce_drop,
                        ce_bag_std=self.cfg.ce_bag_std,
                        ce_scan_std=self.cfg.ce_scan_std,
                        training=True,
                        richness_weight=self.cfg.model.richness_scan_weight,
                        pre_denoise_abc_iso=self.cfg.model.pre_denoise_abc_iso,
                    )
                    nc_bag = len(c_recs)
                    ns = len(sids)
                    npk = sum(len(m) for m in sd["mzs"])
                    da = sum(len(r.atom_feat) for r in c_recs)
                    db = sum(len(r.bonds) for r in c_recs)
                    du = sum(len(r.formulas) for r in c_recs)
                    df = sum(len(r.frag_lo) for r in c_recs)
                    dc = sum(len(r.atom_feat) ** 2 for r in c_recs)
                if not fits_shape(
                    sh,
                    tot_m + nc_bag,
                    tot_a + da,
                    tot_b + db,
                    tot_u + du,
                    tot_f + df,
                    tot_c + dc,
                    tot_us + ns,
                    tot_up + npk,
                    tot_i + nc_bag * ns,
                    tot_r + du * ns,
                    tot_p + df * ns,
                    tot_pk + nc_bag * npk,
                ):
                    if len(bag_entries) >= 2:
                        pending = (cl, bag, mid, c_recs, c_meta, sd, nc_bag, ns, npk, da, db, du, df, dc)
                        break
                    continue

                bag_entries.append((int(sd["adduct_id"][0]), float(f.bag_mass[bag]), mid, cl, c_recs, c_meta, sd))
                seen_clusters.add(cl)
                tot_m += nc_bag
                tot_a += da
                tot_b += db
                tot_u += du
                tot_f += df
                tot_c += dc
                tot_us += ns
                tot_up += npk
                tot_i += nc_bag * ns
                tot_r += du * ns
                tot_p += df * ns
                tot_pk += nc_bag * npk
                if len(bag_entries) >= max_bags:
                    break

            B = len(bag_entries)
            if B < 2:
                continue
            bag_entries.sort(key=lambda x: (x[0], x[1]))

            records = []
            scans_data = []
            inst_mol = []
            inst_spec = []
            inst_bag = []
            inst_pair = []
            inst_weight = []
            cand_valid = np.zeros((max_bags, K), dtype=bool)
            cand_mol_idx = np.zeros((B, K), dtype=np.int64)
            bag_s_start = np.zeros(B, dtype=np.int64)
            bag_s_len = np.zeros(B, dtype=np.int64)
            s_cursor = 0

            n_pairs_max = max_bags * K
            cand_mass_np = np.zeros(n_pairs_max, dtype=np.float64)
            tmpl_ref_np = np.full((n_pairs_max, m_tmpl), -1, dtype=np.int32)
            tmpl_tan_np = np.zeros((n_pairs_max, m_tmpl), dtype=np.float32)
            tmpl_ulo_np = np.zeros((n_pairs_max, m_tmpl), dtype=np.int64)
            tmpl_uhi_np = np.zeros((n_pairs_max, m_tmpl), dtype=np.int64)
            tmpl_nun_np = np.zeros((n_pairs_max, m_tmpl), dtype=np.int16)

            for b, (_ad, b_mass, b_mid, b_cl, c_recs, c_meta, sd) in enumerate(bag_entries):
                ns = len(sd["mzs"])
                bag_s_start[b] = s_cursor
                bag_s_len[b] = ns
                scans_data.append(sd)
                has_pos = bool((sd["charge"] > 0).any())
                has_neg = bool((sd["charge"] < 0).any())
                if use_an:
                    u_reg = float(rng.random())
                    max_tan = 0.0 if u_reg < 0.25 else (0.649 if u_reg < 0.60 else 0.995)
                    bag_ik_excl = set(f.mol_ik14_hashes[b_mid])
                    bag_skel_excl = int(f.mol_skel[b_mid])
                else:
                    max_tan = 0.0
                    bag_ik_excl = set()
                    bag_skel_excl = -1

                for k, (rec, meta) in enumerate(zip(c_recs, c_meta, strict=True)):
                    m_idx = len(records)
                    records.append(rec)
                    cand_valid[b, k] = True
                    cand_mol_idx[b, k] = m_idx
                    pair_id = b * K + k
                    cand_mass_np[pair_id] = float(rec.formula_mass[-1]) if len(rec.formula_mass) > 0 else b_mass
                    if use_an and max_tan > 0.0 and an_idx is not None and fit_nbrs is not None and neg_nbrs is not None:
                        is_truth_c, id_c, ikh_c = meta
                        if is_truth_c:
                            p_i = fit_nbrs.pos_idx[id_c]
                            p_s = fit_nbrs.pos_sim[id_c]
                            n_i = fit_nbrs.neg_idx[id_c]
                            n_s = fit_nbrs.neg_sim[id_c]
                            excl_iks = bag_ik_excl
                        else:
                            pos_c = neg_store.lookup_cache_row_pos(id_c)
                            if pos_c >= 0:
                                p_i = neg_nbrs.pos_idx[pos_c]
                                p_s = neg_nbrs.pos_sim[pos_c]
                                n_i = neg_nbrs.neg_idx[pos_c]
                                n_s = neg_nbrs.neg_sim[pos_c]
                            else:
                                p_i = np.zeros(0, dtype=np.int32)
                                p_s = np.zeros(0, dtype=np.float32)
                                n_i = np.zeros(0, dtype=np.int32)
                                n_s = np.zeros(0, dtype=np.float32)
                            excl_iks = bag_ik_excl | ({ikh_c} if ikh_c != 0 else set())
                        r_ref, r_tan, r_ulo, r_uhi, r_nun = select_dual_polarity_analogs(
                            an_idx,
                            p_i,
                            p_s,
                            n_i,
                            n_s,
                            rec,
                            has_pos,
                            has_neg,
                            m_tmpl=m_tmpl,
                            excl_mol_id=b_mid,
                            excl_ik14_hashes=excl_iks,
                            excl_cluster=b_cl,
                            excl_skel=bag_skel_excl,
                            max_tan=max_tan,
                        )
                        tmpl_ref_np[pair_id] = r_ref
                        tmpl_tan_np[pair_id] = r_tan
                        tmpl_ulo_np[pair_id] = r_ulo
                        tmpl_uhi_np[pair_id] = r_uhi
                        tmpl_nun_np[pair_id] = r_nun
                    for j in range(ns):
                        inst_mol.append(m_idx)
                        inst_spec.append(s_cursor + j)
                        inst_bag.append(b)
                        inst_pair.append(pair_id)
                        inst_weight.append(float(sd["eff_w"][j]))
                s_cursor += ns

            try:
                tensors, _ = pack_records_and_scans(
                    records,
                    scans_data,
                    np.asarray(inst_mol, np.int64),
                    np.asarray(inst_spec, np.int64),
                    np.asarray(inst_bag, np.int64),
                    np.asarray(inst_pair, np.int64),
                    np.asarray(inst_weight, np.float32),
                    row_len=self.cfg.row_len,
                    chunk_len=self.cfg.chunk_len,
                    edges_per_peak=self.cfg.edges_per_peak,
                    shape=sh,
                )
            except (ValueError, BatchOverflow):
                continue

            do_swap_ds = bool(
                self.cfg.swap_var_weight > 0.0
                or self.cfg.swap_slate_weight > 0.0
                or self.cfg.swap_raw_weight > 0.0
                or self.cfg.swap_gen_weight > 0.0
            )
            if do_swap_ds:
                swap_inst_mol = []
                swap_inst_spec = []
                swap_inst_bag = []
                swap_inst_pair = []
                swap_inst_weight = []
                swap_scale = np.ones(sh.spectra, dtype=np.float64)
                for b in range(B):
                    partner = b ^ 1 if (b ^ 1) < B else (b - 1)
                    rescale = bool(rng.random() < 0.5)
                    ratio = (bag_entries[b][1] / max(bag_entries[partner][1], 50.0)) if rescale else 1.0
                    p_start = int(bag_s_start[partner])
                    p_len = int(bag_s_len[partner])
                    p_eff = scans_data[partner]["eff_w"]
                    for k in range(K):
                        if not cand_valid[b, k]:
                            continue
                        m_idx = int(cand_mol_idx[b, k])
                        pair_id = b * K + k
                        for j in range(p_len):
                            idx_sw = len(swap_inst_mol)
                            swap_inst_mol.append(m_idx)
                            swap_inst_spec.append(p_start + j)
                            swap_inst_bag.append(b)
                            swap_inst_pair.append(pair_id)
                            swap_inst_weight.append(float(p_eff[j]))
                            if idx_sw < sh.spectra:
                                swap_scale[idx_sw] = ratio

                swap_n_inst = len(swap_inst_mol)
                swap_i_mol = np.zeros(sh.spectra, dtype=np.int32)
                swap_i_spec = np.zeros(sh.spectra, dtype=np.int32)
                swap_i_bag = np.zeros(sh.spectra, dtype=np.int32)
                swap_i_pair = np.zeros(sh.spectra, dtype=np.int32)
                swap_i_weight = np.zeros(sh.spectra, dtype=np.float32)
                s_peaks_np = tensors["s_peaks"].numpy()
                sw_item_rows = int(sum(len(records[m].formulas) for m in swap_inst_mol)) if swap_n_inst else 0
                sw_pairs = int(sum(len(records[m].frag_lo) for m in swap_inst_mol)) if swap_n_inst else 0
                sw_peaks = int(s_peaks_np[np.asarray(swap_inst_spec, dtype=np.int64)].sum()) if swap_n_inst else 0
                swap_ok = (
                    swap_n_inst > 0
                    and swap_n_inst <= sh.spectra - 1
                    and sw_item_rows <= sh.item_rows - 1
                    and sw_pairs <= sh.pairs - 1
                    and sw_peaks <= sh.peaks - 1
                )
                if swap_ok:
                    swap_i_mol[:swap_n_inst] = np.asarray(swap_inst_mol, np.int32)
                    swap_i_spec[:swap_n_inst] = np.asarray(swap_inst_spec, np.int32)
                    swap_i_bag[:swap_n_inst] = np.asarray(swap_inst_bag, np.int32)
                    swap_i_pair[:swap_n_inst] = np.asarray(swap_inst_pair, np.int32)
                    swap_i_weight[:swap_n_inst] = np.asarray(swap_inst_weight, np.float32)
                    swap_n = np.array([len(records), swap_n_inst], dtype=np.int32)
                else:
                    swap_n = np.array([len(records), 1], dtype=np.int32)
                    swap_i_weight[0] = 1.0
                    swap_scale[:] = 1.0
            else:
                swap_ok = False
                swap_n = np.zeros(2, dtype=np.int32)
                swap_i_mol = np.zeros(1, dtype=np.int32)
                swap_i_spec = np.zeros(1, dtype=np.int32)
                swap_i_bag = np.zeros(1, dtype=np.int32)
                swap_i_pair = np.zeros(1, dtype=np.int32)
                swap_i_weight = np.zeros(1, dtype=np.float32)
                swap_scale = np.ones(1, dtype=np.float64)

            yielded_p2 += 1
            if yielded_p2 % 48 == 0:
                release_random()
            yield {
                "tensors": tensors,
                "n_bags": max_bags,
                "n_pairs": max_bags * K,
                "K": K,
                "cand_valid": torch.from_numpy(cand_valid),
                "swap_ok": torch.tensor(1.0 if swap_ok else 0.0, dtype=torch.float32),
                "swap_n": torch.from_numpy(swap_n),
                "swap_i_mol": torch.from_numpy(swap_i_mol),
                "swap_i_spec": torch.from_numpy(swap_i_spec),
                "swap_i_bag": torch.from_numpy(swap_i_bag),
                "swap_i_pair": torch.from_numpy(swap_i_pair),
                "swap_i_weight": torch.from_numpy(swap_i_weight),
                "swap_scale": torch.from_numpy(swap_scale),
                "an_cand_mass": torch.from_numpy(cand_mass_np),
                "an_tmpl_ref_idx": torch.from_numpy(tmpl_ref_np),
                "an_tmpl_tan": torch.from_numpy(tmpl_tan_np),
                "an_tmpl_unmap_lo": torch.from_numpy(tmpl_ulo_np),
                "an_tmpl_unmap_hi": torch.from_numpy(tmpl_uhi_np),
                "an_tmpl_n_unmap": torch.from_numpy(tmpl_nun_np),
            }


def _to_device(d: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


def _build_phase1_step(model: IsoPhysModel, shape, cfg: TrainConfig):
    def _fn(v: dict[str, torch.Tensor]):
        ce_true = v["s_ce_true"][v["i_spec"].long()]
        out = model.forward_ragged(
            v,
            shape,
            n_bags=shape.mols,
            n_pairs=shape.mols,
            hits=cfg.hits,
            ce_true=ce_true,
            use_bilateral=False,
        )
        valid_s = (torch.arange(shape.spectra, device=v["n"].device) < v["n"][1]).float()
        w = v["i_weight"].float() * valid_s
        w_sum = w.sum().clamp(min=1.0)
        loss_gen = -(out["ll_gen"] * w).sum() / w_sum
        loss_ce = (out["ce_aux_loss"] * w).sum() / w_sum
        loss_cos = (out["cos_loss"] * w).sum() / w_sum
        if cfg.model.frag_kl_weight > 0.0:
            w_fkl = w * out["frag_kl_valid"].float()
            loss_fkl = (out["frag_kl"] * w_fkl).sum() / w_fkl.sum().clamp(min=1.0)
        else:
            loss_fkl = torch.zeros((), device=v["n"].device, dtype=torch.float32)
        loss = (
            loss_gen
            + cfg.model.ce_aux_weight * loss_ce
            + cfg.model.cos_loss_weight * loss_cos
            + cfg.model.frag_kl_weight * loss_fkl
        )
        metrics = torch.stack(
            (
                loss.detach(),
                (-loss_gen).detach(),
                ((out["spec_ll"] * w).sum() / w_sum).detach(),
                ((out["ll_miss"] * w).sum() / w_sum).detach(),
                ((out["explained"] * w).sum() / w_sum).detach(),
                loss_cos.detach(),
                loss_fkl.detach(),
                out["edge_overflow"].float().detach(),
                out["hit_overflow"].float().detach(),
            )
        )
        return loss, metrics

    return compiled(_fn, variants=4, mode=cfg.compile_mode, fullgraph=False) if cfg.compile_mode != "eager" else _fn


def _build_phase2_stitched_steps(
    model: IsoPhysModel,
    shape,
    cfg: TrainConfig,
    max_bags: int,
    K: int,
    analog_gpu_tables: dict[str, torch.Tensor] | None = None,
):
    do_peak_contrast = bool(cfg.peak_contrast_weight > 0.0 and cfg.model.bilat_enabled and float(cfg.trunk_lr_scale) > 0.0)
    do_slate = bool(cfg.model.slate_diff_enabled and cfg.model.bilat_enabled)
    use_analog = bool(cfg.model.bilat_analog and analog_gpu_tables is not None)
    freeze_trunk = bool(float(cfg.trunk_lr_scale) == 0.0)
    do_list_cal = bool(cfg.list_cal_weight > 0.0 and not freeze_trunk)
    freeze_mol = bool(cfg.freeze_mol_encoder and not freeze_trunk)

    def _mol_only_fn(v: dict[str, torch.Tensor]):
        batch, matching = expand(v, shape)
        with torch.no_grad():
            atom_h, glob = model.trunk.encode_mol_graph_only(batch)
        return atom_h, glob, batch, matching

    def _frag_only_fn(atom_h: torch.Tensor, glob: torch.Tensor, batch: dict[str, torch.Tensor]):
        enc = model.trunk.encode_fragments_from_atoms(batch, atom_h, glob)
        return enc["projected"], enc["fg_slot_bias"], enc["atom_h"]

    def _enc_fn(v: dict[str, torch.Tensor]):
        batch, matching = expand(v, shape)
        if freeze_trunk:
            with torch.no_grad():
                enc = model.encode_molecules_full(batch)
        else:
            enc = model.encode_molecules_full(batch)
        return enc["projected"], enc["fg_slot_bias"], enc["atom_h"], batch, matching

    def _real_fn(
        projected: torch.Tensor,
        fg_slot_bias: torch.Tensor | None,
        atom_h: torch.Tensor | None,
        batch: dict[str, torch.Tensor],
        matching: dict[str, torch.Tensor],
        v: dict[str, torch.Tensor],
        cand_valid: torch.Tensor,
        an_cand_mass: torch.Tensor,
        an_tmpl_ref_idx: torch.Tensor,
        an_tmpl_tan: torch.Tensor,
        an_tmpl_unmap_lo: torch.Tensor,
        an_tmpl_unmap_hi: torch.Tensor,
        an_tmpl_n_unmap: torch.Tensor,
    ):
        ce_true = v["s_ce_true"][v["i_spec"].long()]
        an_in = (
            {
                "cand_mass": an_cand_mass,
                "tmpl_ref_idx": an_tmpl_ref_idx,
                "tmpl_tan": an_tmpl_tan,
                "tmpl_unmap_lo": an_tmpl_unmap_lo,
                "tmpl_unmap_hi": an_tmpl_unmap_hi,
                "tmpl_n_unmap": an_tmpl_n_unmap,
            }
            if use_analog
            else None
        )
        out = model.score_projected_bags(
            projected,
            fg_slot_bias,
            batch,
            matching,
            v["i_bag"].long(),
            v["i_pair"].long(),
            v["i_weight"].float(),
            max_bags,
            max_bags * K,
            edges=shape.edges,
            hits=cfg.hits,
            presorted=True,
            ce_true=ce_true,
            use_bilateral=cfg.model.bilat_enabled,
            atom_h=atom_h,
            return_peak_contrast=do_peak_contrast,
            return_slate_inputs=do_slate,
            return_frag_cal=do_list_cal,
            analog_inputs=an_in,
            analog_gpu_tables=analog_gpu_tables if use_analog else None,
        )
        ll_gen_mat = out["ll_gen_bag"].view(max_bags, K)
        ll_obs_mat = out["ll_obs_bag"].view(max_bags, K)
        ll_miss_mat = out["ll_miss_bag"].view(max_bags, K)
        r_bilat_mat = out["r_bilat"].view(max_bags, K)
        if do_slate:
            P_obs = cfg.model.bilat_p_obs
            is_v5 = bool(cfg.model.slate_diff_v5)
            is_v4 = bool(cfg.model.slate_diff_v4 or is_v5)
            is_v2 = bool(cfg.model.slate_diff_v2 or cfg.model.slate_diff_v3 or is_v4)
            pw_t = out["obs_pw_eff"] if (is_v2 and "obs_pw_eff" in out) else out["obs_q_w"]
            r_slate_mat, r_slate_raw = model.score_slate_diff(
                out["obs_u_cp"].view(max_bags, K, P_obs),
                out["obs_q_has"].view(max_bags, K, P_obs),
                out["obs_an_cp"].view(max_bags, K, P_obs),
                pw_t.view(max_bags, K, P_obs),
                out["obs_q_valid"].view(max_bags, K, P_obs),
                out["obs_q_is_prec"].view(max_bags, K, P_obs),
                ll_obs_mat if is_v2 else ll_gen_mat,
                cand_valid,
                cal_cp=out["obs_cal_cp"].view(max_bags, K, P_obs) if is_v2 else None,
                bag_regime=out["bag_regime"].view(max_bags, K, 4) if is_v2 else None,
                ek_cp=out["obs_ek_cp"].view(max_bags, K, P_obs, 4) if is_v4 else None,
                cut_cp=out["obs_cut_cp"].view(max_bags, K, P_obs) if is_v4 else None,
                ppm_cp=out["obs_ppm_cp"].view(max_bags, K, P_obs) if is_v4 else None,
                mz_cp=out["obs_mz"].view(max_bags, K, P_obs) if is_v4 else None,
                scan_cp=out["obs_scan"].view(max_bags, K, P_obs) if is_v4 else None,
                ll_miss_c=ll_miss_mat if is_v5 else None,
                miss_summary=out["miss_summary"].view(max_bags, K, 2) if (is_v5 and "miss_summary" in out) else None,
                scan_ll_cp=out["scan_ll_cp"].view(max_bags, K, 8) if (is_v5 and "scan_ll_cp" in out) else None,
                scan_w_cp=out["scan_w_cp"].view(max_bags, K, 8) if (is_v5 and "scan_w_cp" in out) else None,
                return_raw=True,
            )
        else:
            r_slate_mat = torch.zeros_like(ll_gen_mat)
            r_slate_raw = torch.zeros_like(ll_gen_mat)
        score_mat = ll_gen_mat + r_bilat_mat + r_slate_mat
        truth_ok = cand_valid[:, 0].float()
        loss_mle = -(ll_gen_mat[:, 0] * truth_ok).sum() / truth_ok.sum().clamp(min=1.0)
        loss_list_gen = listwise_loss(ll_gen_mat, cand_valid, label_smoothing=cfg.list_label_smoothing)
        loss_list_joint = listwise_loss(score_mat, cand_valid, label_smoothing=cfg.list_label_smoothing)
        if do_list_cal:
            cal_mat = out["frag_cal_bag"].view(max_bags, K)
            cal_cv = cand_valid & out["frag_cal_valid"].view(max_bags, K)
            loss_list_cal = listwise_loss(cal_mat, cal_cv, label_smoothing=cfg.list_label_smoothing)
        else:
            loss_list_cal = torch.zeros((), device=v["n"].device, dtype=torch.float32)
        r_bilat_l2 = out["r_bilat_raw"].view(max_bags, K) if cfg.model.bilat_nonneg_gate else r_bilat_mat
        if cfg.model.slate_nonneg_gate and cfg.model.slate_diff_bound > 0.0 and model.slate_diff is not None:
            r_slate_l2 = r_slate_mat - 0.5 * model.slate_diff.slate_scale.float().abs() * float(cfg.model.slate_diff_bound)
        else:
            r_slate_l2 = r_slate_mat
        loss_bilat_l2 = ((r_bilat_l2.square() + r_slate_l2.square()) * cand_valid.float()).sum() / cand_valid.float().sum().clamp(min=1.0)
        loss_slate_raw_l2 = (r_slate_raw.square() * cand_valid.float()).sum() / cand_valid.float().sum().clamp(min=1.0)
        if do_peak_contrast:
            loss_pk_con = peak_contrast_loss(
                out["obs_q_lp_raw"],
                out["obs_q_has"],
                out["obs_q_valid"],
                out["obs_q_w"],
                out["obs_q_is_prec"],
                cand_valid,
                margin=cfg.peak_contrast_margin,
            )
        else:
            loss_pk_con = torch.zeros((), device=v["n"].device, dtype=torch.float32)

        valid_s = (torch.arange(shape.spectra, device=v["n"].device) < v["n"][1]).float()
        w_s = v["i_weight"].float() * valid_s
        loss_ce = (out["ce_aux_loss"] * w_s).sum() / w_s.sum().clamp(min=1.0)

        loss = (
            (0.0 if freeze_trunk else cfg.mle_weight) * loss_mle
            + (0.0 if freeze_trunk else cfg.list_gen_weight) * loss_list_gen
            + (0.0 if freeze_trunk else cfg.list_cal_weight) * loss_list_cal
            + cfg.list_joint_weight * loss_list_joint
            + cfg.peak_contrast_weight * loss_pk_con
            + cfg.bilat_l2_weight * loss_bilat_l2
            + cfg.slate_raw_l2_weight * loss_slate_raw_l2
            + (0.0 if freeze_trunk else cfg.model.ce_aux_weight) * loss_ce
        )
        bag_ok = cand_valid[:, 0] & (cand_valid.sum(dim=1) >= 2)
        top1_num = ((score_mat.masked_fill(~cand_valid, -1e9).argmax(dim=1) == 0) & bag_ok).float().sum()
        top1 = top1_num / bag_ok.float().sum().clamp(min=1.0)
        metrics = torch.stack(
            (
                loss.detach(),
                loss_mle.detach(),
                loss_list_gen.detach(),
                loss_list_joint.detach(),
                loss_pk_con.detach(),
                top1.detach(),
                out["edge_overflow"].float().detach(),
                out["hit_overflow"].float().detach(),
            )
        )
        return loss, metrics

    def _swap_fn(
        projected: torch.Tensor,
        fg_slot_bias: torch.Tensor | None,
        atom_h: torch.Tensor | None,
        v_sw: dict[str, torch.Tensor],
        sw_bag: torch.Tensor,
        sw_pair: torch.Tensor,
        sw_w: torch.Tensor,
        sw_scale: torch.Tensor,
        swap_ok: torch.Tensor,
        cand_valid: torch.Tensor,
        an_cand_mass: torch.Tensor,
        an_tmpl_ref_idx: torch.Tensor,
        an_tmpl_tan: torch.Tensor,
        an_tmpl_unmap_lo: torch.Tensor,
        an_tmpl_unmap_hi: torch.Tensor,
        an_tmpl_n_unmap: torch.Tensor,
    ):
        sw_batch, sw_match = expand(v_sw, shape)
        sw_match["spec_pmz"] = sw_match["spec_pmz"] * sw_scale
        sw_batch["precursor_mz"] = sw_match["spec_pmz"].float()
        sw_match["peak_mz"] = sw_match["peak_mz"] * sw_scale[sw_batch["peak_spec"].long()]
        sw_batch["log_range"] = sw_batch["log_range"] + torch.log(sw_scale.float().clamp(min=0.1))
        an_in = (
            {
                "cand_mass": an_cand_mass,
                "tmpl_ref_idx": an_tmpl_ref_idx,
                "tmpl_tan": an_tmpl_tan,
                "tmpl_unmap_lo": an_tmpl_unmap_lo,
                "tmpl_unmap_hi": an_tmpl_unmap_hi,
                "tmpl_n_unmap": an_tmpl_n_unmap,
            }
            if use_analog
            else None
        )
        out_sw = model.score_projected_bags(
            projected,
            fg_slot_bias,
            sw_batch,
            sw_match,
            sw_bag,
            sw_pair,
            sw_w,
            max_bags,
            max_bags * K,
            edges=shape.edges,
            hits=cfg.hits,
            presorted=True,
            ce_true=None,
            use_bilateral=cfg.model.bilat_enabled,
            atom_h=atom_h,
            return_slate_inputs=do_slate,
            analog_inputs=an_in,
            analog_gpu_tables=analog_gpu_tables if use_analog else None,
        )
        ll_sw = out_sw["ll_gen_bag"].view(max_bags, K)
        ll_obs_sw = out_sw["ll_obs_bag"].view(max_bags, K)
        ll_miss_sw = out_sw["ll_miss_bag"].view(max_bags, K)
        rb_sw = out_sw["r_bilat"].view(max_bags, K)
        rb_raw_sw = out_sw["r_bilat_raw"].view(max_bags, K)
        if do_slate:
            P_obs = cfg.model.bilat_p_obs
            is_v5 = bool(cfg.model.slate_diff_v5)
            is_v4 = bool(cfg.model.slate_diff_v4 or is_v5)
            is_v2 = bool(cfg.model.slate_diff_v2 or cfg.model.slate_diff_v3 or is_v4)
            pw_sw = out_sw["obs_pw_eff"] if (is_v2 and "obs_pw_eff" in out_sw) else out_sw["obs_q_w"]
            rs_sw = model.score_slate_diff(
                out_sw["obs_u_cp"].view(max_bags, K, P_obs),
                out_sw["obs_q_has"].view(max_bags, K, P_obs),
                out_sw["obs_an_cp"].view(max_bags, K, P_obs),
                pw_sw.view(max_bags, K, P_obs),
                out_sw["obs_q_valid"].view(max_bags, K, P_obs),
                out_sw["obs_q_is_prec"].view(max_bags, K, P_obs),
                ll_obs_sw if is_v2 else ll_sw,
                cand_valid,
                cal_cp=out_sw["obs_cal_cp"].view(max_bags, K, P_obs) if is_v2 else None,
                bag_regime=out_sw["bag_regime"].view(max_bags, K, 4) if is_v2 else None,
                ek_cp=out_sw["obs_ek_cp"].view(max_bags, K, P_obs, 4) if is_v4 else None,
                cut_cp=out_sw["obs_cut_cp"].view(max_bags, K, P_obs) if is_v4 else None,
                ppm_cp=out_sw["obs_ppm_cp"].view(max_bags, K, P_obs) if is_v4 else None,
                mz_cp=out_sw["obs_mz"].view(max_bags, K, P_obs) if is_v4 else None,
                scan_cp=out_sw["obs_scan"].view(max_bags, K, P_obs) if is_v4 else None,
                ll_miss_c=ll_miss_sw if is_v5 else None,
                miss_summary=out_sw["miss_summary"].view(max_bags, K, 2) if (is_v5 and "miss_summary" in out_sw) else None,
                scan_ll_cp=out_sw["scan_ll_cp"].view(max_bags, K, 8) if (is_v5 and "scan_ll_cp" in out_sw) else None,
                scan_w_cp=out_sw["scan_w_cp"].view(max_bags, K, 8) if (is_v5 and "scan_w_cp" in out_sw) else None,
            )
        else:
            rs_sw = torch.zeros_like(ll_sw)
        has_bilat_head = model.bilateral is not None
        loss_swap_bilat = (swap_ok * swap_variance_loss(rb_sw + rs_sw, cand_valid)) if has_bilat_head else torch.zeros((), device=ll_sw.device, dtype=torch.float32)
        loss_swap_slate = swap_ok * swap_variance_loss(rs_sw, cand_valid)
        loss_swap_raw = (swap_ok * swap_variance_loss(rb_raw_sw, cand_valid)) if has_bilat_head else torch.zeros((), device=ll_sw.device, dtype=torch.float32)
        loss_swap_gen = swap_ok * swap_variance_loss(ll_sw, cand_valid)
        loss_sw = (
            (cfg.swap_var_weight if has_bilat_head else 0.0) * loss_swap_bilat
            + cfg.swap_slate_weight * loss_swap_slate
            + (cfg.swap_raw_weight if has_bilat_head else 0.0) * loss_swap_raw
            + (0.0 if freeze_trunk else cfg.swap_gen_weight) * loss_swap_gen
        )
        return loss_sw, torch.stack((loss_swap_slate.detach() if not has_bilat_head else loss_swap_bilat.detach(), loss_swap_gen.detach()))

    if cfg.compile_mode == "eager":
        if freeze_mol:
            def _split_eager(v: dict[str, torch.Tensor]):
                ah, gl, batch, matching = _mol_only_fn(v)
                pr, fg, ah2 = _frag_only_fn(ah.detach(), gl.detach(), batch)
                return pr, fg, ah2, batch, matching
            return _split_eager, _real_fn, _swap_fn
        return _enc_fn, _real_fn, _swap_fn
    if freeze_mol:
        mol_c = compiled(_mol_only_fn, variants=4, mode=cfg.compile_mode, fullgraph=False)
        frag_c = compiled(_frag_only_fn, variants=4, mode=cfg.compile_mode, fullgraph=False)
        def _split_compiled(v: dict[str, torch.Tensor]):
            ah, gl, batch, matching = mol_c(v)
            pr, fg, ah2 = frag_c(ah.detach(), gl.detach(), batch)
            return pr, fg, ah2, batch, matching
        enc_ret = _split_compiled
    else:
        enc_ret = compiled(_enc_fn, variants=4, mode=cfg.compile_mode, fullgraph=False)
    return (
        enc_ret,
        compiled(_real_fn, variants=4, mode=cfg.compile_mode, fullgraph=False),
        compiled(_swap_fn, variants=4, mode=cfg.compile_mode, fullgraph=False),
    )


def _run_phase2_stitched_backward(
    enc_fn,
    real_fn,
    swap_fn,
    v: dict[str, torch.Tensor],
    cand_valid: torch.Tensor,
    v_sw: dict[str, torch.Tensor],
    sw_bag: torch.Tensor,
    sw_pair: torch.Tensor,
    sw_w: torch.Tensor,
    sw_scale: torch.Tensor,
    swap_ok: torch.Tensor,
    an_args: tuple[torch.Tensor, ...],
    *,
    do_swap_this: bool,
    swap_mult: float,
    grad_accum: int,
    use_atom_h: bool,
    amp_device_type: str,
    freeze_trunk: bool = False,
) -> torch.Tensor:
    with torch.autocast(amp_device_type, dtype=torch.bfloat16, enabled=amp_device_type == "cuda"):
        projected, fg_slot_bias, atom_h, batch, matching = enc_fn(v)

    p_r = projected.detach().requires_grad_(not freeze_trunk)
    fg_r = fg_slot_bias.detach().requires_grad_(not freeze_trunk) if fg_slot_bias is not None else None
    ah_r = atom_h.detach().requires_grad_(not freeze_trunk) if (atom_h is not None and use_atom_h) else None

    with torch.autocast(amp_device_type, dtype=torch.bfloat16, enabled=amp_device_type == "cuda"):
        loss_real, m_real = real_fn(p_r, fg_r, ah_r, batch, matching, v, cand_valid, *an_args)
    (loss_real / float(grad_accum)).backward()

    g_p = p_r.grad if not freeze_trunk else None
    g_fg = fg_r.grad if (fg_r is not None and not freeze_trunk) else None
    g_ah = ah_r.grad if (ah_r is not None and not freeze_trunk) else None

    if do_swap_this:
        p_s = projected.detach().requires_grad_(not freeze_trunk)
        fg_s = fg_slot_bias.detach().requires_grad_(not freeze_trunk) if fg_slot_bias is not None else None
        ah_s = atom_h.detach().requires_grad_(not freeze_trunk) if (atom_h is not None and use_atom_h) else None
        with torch.autocast(amp_device_type, dtype=torch.bfloat16, enabled=amp_device_type == "cuda"):
            loss_sw, m_sw = swap_fn(p_s, fg_s, ah_s, v_sw, sw_bag, sw_pair, sw_w, sw_scale, swap_ok, cand_valid, *an_args)
        (float(swap_mult) * loss_sw / float(grad_accum)).backward()
        if not freeze_trunk:
            if p_s.grad is not None:
                g_p = p_s.grad if g_p is None else (g_p + p_s.grad)
            if fg_s is not None and fg_s.grad is not None:
                g_fg = fg_s.grad if g_fg is None else (g_fg + fg_s.grad)
            if ah_s is not None and ah_s.grad is not None:
                g_ah = ah_s.grad if g_ah is None else (g_ah + ah_s.grad)
        loss_tot = m_real[0] + loss_sw.detach()
        sw_b, sw_g = m_sw[0], m_sw[1]
    else:
        loss_tot = m_real[0]
        sw_b = torch.zeros_like(loss_tot)
        sw_g = torch.zeros_like(loss_tot)

    if not freeze_trunk:
        outs_t: list[torch.Tensor] = []
        grads_t: list[torch.Tensor] = []
        if g_p is not None:
            outs_t.append(projected)
            grads_t.append(g_p)
        if fg_slot_bias is not None and g_fg is not None:
            outs_t.append(fg_slot_bias)
            grads_t.append(g_fg)
        if atom_h is not None and use_atom_h and g_ah is not None:
            outs_t.append(atom_h)
            grads_t.append(g_ah)
        if outs_t:
            torch.autograd.backward(outs_t, grads_t)

    return torch.stack(
        (
            loss_tot,
            m_real[1],
            m_real[2],
            m_real[3],
            m_real[4],
            sw_b,
            sw_g,
            m_real[5],
            m_real[6],
            m_real[7],
        )
    )


def _pack_val_suite(
    sds: list[dict | None],
    cand_recs: list[list],
    cand_smis: list[list[str]],
    cand_truth: list[np.ndarray],
    cells_order: list[str],
    cfg: TrainConfig,
    device: torch.device,
    an_idx_obj: AnalogIndex | None,
    analog_gpu_tables: dict[str, torch.Tensor] | None,
) -> dict:
    from casmi.models.isophys.score import (
        _build_analog_arrays,
        _pack_prepared_bags,
        _prepare_eval_analog_lookup,
    )

    mpk = int(cfg.model.eval_max_peaks)
    packed_batches = _pack_prepared_bags(
        sds,
        cand_recs,
        pair_budget=500_000,
        edges_per_peak=28.0,
        max_peaks=mpk,
        use_static=False,
    )
    an_arrays_cache: dict[tuple[int, int], dict[str, np.ndarray]] | None = None
    an_gpu_tbls = analog_gpu_tables
    if cfg.phase == 2 and cfg.model.bilat_enabled and cfg.model.bilat_analog and an_idx_obj is not None:
        an_lookup, an_gpu_tbls = _prepare_eval_analog_lookup(
            an_idx_obj,
            cand_smis,
            device,
            k_retrieve=16,
            analog_gpu_tables=analog_gpu_tables,
            workers=min(max(1, cfg.workers), 6),
        )
        m_tmpl = int(cfg.model.bilat_m_tmpl)
        an_arrays_cache = {}
        if an_lookup is not None:
            for b_i, (_, _, pt_in, _, recs_in) in enumerate(packed_batches):
                an_arrays_cache[(b_i, m_tmpl)] = _build_analog_arrays(
                    pt_in,
                    recs_in,
                    sds,
                    cand_smis,
                    an_idx_obj,
                    an_lookup,
                    m_tmpl,
                )
    return {
        "sds": sds,
        "cand_recs": cand_recs,
        "cand_smis": cand_smis,
        "cand_truth": cand_truth,
        "cells": cells_order,
        "packed_batches": packed_batches,
        "an_arrays_cache": an_arrays_cache,
        "an_gpu_tbls": an_gpu_tbls,
    }


def _prepare_inloop_val(
    fold: FoldData,
    cfg: TrainConfig,
    device: torch.device,
    an_idx_obj: AnalogIndex | None,
    analog_gpu_tables: dict[str, torch.Tensor] | None,
) -> dict | None:
    if cfg.val_every_steps < 0 or (not cfg.val_lists_path and not cfg.val_raw_top_path):
        return None
    import polars as pl
    from casmi.models.e2s.isomers import IsomerStore
    from casmi.models.isophys.score import SmilesRecordResolver
    from casmi.pipeline.crossfit import catalogue, roster

    t_v = time.monotonic()
    target_cells = ("present|np|timstof", "present|np|orbitrap", "present|np|qtof")
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    mpk = int(cfg.model.eval_max_peaks)
    rw = bool(cfg.model.richness_scan_weight)
    pre_dn = bool(cfg.model.pre_denoise_abc_iso)
    resolver = SmilesRecordResolver(heavy_3cut=True, max_mem=200_000, workers=min(max(1, cfg.workers), 6))

    primary_suite: dict | None = None
    aux_suite: dict | None = None

    if cfg.val_raw_top_path:
        rt_p = Path(cfg.val_raw_top_path)
        if not rt_p.is_absolute():
            rt_p = ROOT / rt_p
        sb_p = ROOT / "data/tmp/crossfit_20261212/panel_s2/staged_bags.parquet"
        if rt_p.is_file() and sb_p.is_file():
            sb = pl.read_parquet(sb_p).filter((pl.col("fold") == int(cfg.held)) & pl.col("cell").is_in(list(target_cells)))
            rdf = pl.read_parquet(rt_p).join(sb.select(["molecule_id", "bag", "truth_row", "cell"]), on="molecule_id", how="inner")
            if rdf.height > 0:
                iso = IsomerStore(unmasked=True)
                cat = catalogue.Catalogue()
                n_iso = int(cat.n)
                ext_smis = cat.ext["smiles"].to_list()
                rdf = rdf.with_columns((pl.col("s1") + pl.col("cross")).alias("_bag_sc"))
                parts_kept = []
                for (_mid,), g in rdf.group_by(["molecule_id"], maintain_order=True):
                    g_s = g.sort("_bag_sc", descending=True)
                    top_g = g_s.head(64)
                    tr = int(g["truth_row"][0])
                    if not (top_g["row"] == tr).any():
                        t_only = g_s.filter(pl.col("row") == tr)
                        if t_only.height > 0:
                            top_g = pl.concat([top_g.head(63), t_only.head(1)])
                    parts_kept.append(top_g)
                rdf_sub = pl.concat(parts_kept) if parts_kept else rdf.head(0)
                u_rows = rdf_sub["row"].unique().to_numpy().astype(np.int64)
                in_m = u_rows < n_iso
                row_to_smi: dict[int, str] = {}
                if in_m.any():
                    row_to_smi.update(zip(u_rows[in_m].tolist(), iso.smiles(u_rows[in_m]), strict=True))
                for r_v in u_rows[~in_m].tolist():
                    row_to_smi[r_v] = ext_smis[r_v - n_iso]
                u_smis = list(dict.fromkeys(row_to_smi.values()))
                smi_to_rec = dict(zip(u_smis, resolver.resolve(u_smis), strict=True))
                sds, c_recs, c_smis, c_truth, c_cells = [], [], [], [], []
                for (_mid,), part in rdf_sub.group_by(["molecule_id"], maintain_order=True):
                    b = int(part["bag"][0])
                    sids = fold.bag_scans[b]
                    if len(sids) == 0:
                        continue
                    r_list = part["row"].to_list()
                    tr = int(part["truth_row"][0])
                    smis = [row_to_smi[int(rv)] for rv in r_list]
                    recs = [smi_to_rec[s] for s in smis]
                    sds.append(
                        extract_and_augment_bag(
                            spectra, sids, None, max_peaks=mpk, p_floor=0.0, p_ce_drop=0.0,
                            ce_bag_std=0.0, ce_scan_std=0.0, training=False,
                            richness_weight=rw, pre_denoise_abc_iso=pre_dn,
                        )
                    )
                    c_recs.append(recs)
                    c_smis.append(smis)
                    c_truth.append(np.asarray([int(rv) == tr for rv in r_list], dtype=bool))
                    c_cells.append(str(part["cell"][0]))
                if sds:
                    primary_suite = _pack_val_suite(sds, c_recs, c_smis, c_truth, c_cells, cfg, device, an_idx_obj, analog_gpu_tables)

    if cfg.val_lists_path:
        lists_p = Path(cfg.val_lists_path)
        if not lists_p.is_absolute():
            lists_p = ROOT / lists_p
        if lists_p.is_file():
            rt = roster.load().sort("bag")
            rt = rt.with_columns(roster.cell(rt))
            rt_f = rt.filter((pl.col("fold") == int(cfg.held)) & pl.col("cell").is_in(list(target_cells))).select(["bag", "cell"])
            bag_to_cell = dict(zip(rt_f["bag"].to_list(), rt_f["cell"].to_list(), strict=True))
            if bag_to_cell:
                df = pl.read_parquet(lists_p).filter(pl.col("bag").is_in(list(bag_to_cell.keys())) & pl.col("neighbour"))
                if df.height > 0:
                    uniq_smis = df["smiles"].unique().to_list()
                    smi_to_rec = dict(zip(uniq_smis, resolver.resolve(uniq_smis), strict=True))
                    sds, c_recs, c_smis, c_truth, c_cells = [], [], [], [], []
                    for (bag_id,), part in df.group_by(["bag"], maintain_order=True):
                        b = int(bag_id)
                        sids = fold.bag_scans[b]
                        if len(sids) == 0:
                            continue
                        smis = part["smiles"].to_list()
                        recs = [smi_to_rec[s] for s in smis]
                        sds.append(
                            extract_and_augment_bag(
                                spectra, sids, None, max_peaks=mpk, p_floor=0.0, p_ce_drop=0.0,
                                ce_bag_std=0.0, ce_scan_std=0.0, training=False,
                                richness_weight=rw, pre_denoise_abc_iso=pre_dn,
                            )
                        )
                        c_recs.append(recs)
                        c_smis.append(smis)
                        c_truth.append(part["is_truth"].to_numpy().astype(bool))
                        c_cells.append(bag_to_cell[b])
                    if sds:
                        suite_l = _pack_val_suite(sds, c_recs, c_smis, c_truth, c_cells, cfg, device, an_idx_obj, analog_gpu_tables)
                        if primary_suite is None:
                            primary_suite = suite_l
                        else:
                            aux_suite = suite_l

    if primary_suite is None:
        return None
    n_p = len(primary_suite["sds"])
    n_b = len(primary_suite["packed_batches"])
    n_a = len(aux_suite["sds"]) if aux_suite is not None else 0
    print(f"prepared in-loop val (primary={n_p} NP bags/{n_b} batches, aux={n_a} bags) in {time.monotonic()-t_v:.1f}s", flush=True)
    return {"primary": primary_suite, "aux": aux_suite}


@torch.no_grad()
def _score_val_suite(
    model: IsoPhysModel,
    suite: dict,
    device: torch.device,
    *,
    use_bilateral: bool,
    hits: int,
    prefix: str = "",
) -> dict[str, float]:
    from casmi.models.isophys.score import _score_packed_batches

    res = _score_packed_batches(
        model,
        suite["packed_batches"],
        suite["sds"],
        suite["cand_recs"],
        device,
        hits=hits,
        use_bilateral=use_bilateral,
        cand_smiles_list=suite["cand_smis"],
        analog_index=None,
        analog_lookup=None,
        analog_gpu_tables=suite["an_gpu_tbls"] if use_bilateral else None,
        analog_arrays_cache=suite["an_arrays_cache"] if use_bilateral else None,
        finalize_abstain=True,
    )
    key = "score" if use_bilateral else "ll_gen"
    by_cell: dict[str, list[float]] = {}
    for b_i, r_b in enumerate(res):
        tm = suite["cand_truth"][b_i]
        if not tm.any():
            continue
        sc = r_b[key]
        t_sc = float(sc[tm].max())
        oth = sc[~tm]
        better = int((oth > t_sc).sum())
        tied = int((oth == t_sc).sum())
        rr = float(np.mean([1.0 / (better + 1 + j) for j in range(tied + 1)]))
        by_cell.setdefault(suite["cells"][b_i], []).append(rr)
    out: dict[str, float] = {}
    vals_for_mean: list[float] = []
    for c_nm, short in (("present|np|timstof", "np_ts"), ("present|np|orbitrap", "np_orb"), ("present|np|qtof", "np_qtof")):
        if c_nm in by_cell and by_cell[c_nm]:
            m_v = float(np.mean(by_cell[c_nm]))
            out[f"{prefix}{short}"] = m_v
            vals_for_mean.append(m_v)
    out[f"{prefix}np_mean"] = float(np.mean(vals_for_mean)) if vals_for_mean else 0.0
    return out


@torch.no_grad()
def _run_inloop_val(
    model: IsoPhysModel,
    val_pack: dict,
    device: torch.device,
    *,
    use_bilateral: bool,
    hits: int,
) -> dict[str, float]:
    t0 = time.monotonic()
    out = _score_val_suite(model, val_pack["primary"], device, use_bilateral=use_bilateral, hits=hits, prefix="")
    if val_pack.get("aux") is not None:
        out.update(_score_val_suite(model, val_pack["aux"], device, use_bilateral=use_bilateral, hits=hits, prefix="aux_"))
    out["elapsed_s"] = float(time.monotonic() - t0)
    return out


def train(cfg: TrainConfig) -> dict:
    use_expandable_segments()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spectra_check = SpectrumStore(ROOT / "data/corpus/spectra_store")
    if tuple(spectra_check.adducts.names) != cfg.model.adducts:
        raise ValueError("IsoPhysConfig.adducts does not match SpectrumStore adducts.txt")
    del spectra_check

    held_extra = tuple(int(h) for h in cfg.held_extra)
    held_set = tuple(sorted({int(cfg.held), *held_extra}))
    ftag = "_".join(str(h) for h in held_set)
    fold = load_s2_fold(cfg.held, cfg.balance, filter_mass_ok=cfg.filter_mass_ok, held_extra=held_extra)
    model = IsoPhysModel(cfg.model).to(device)
    if cfg.mol_ssl_init and not cfg.init:
        ssl_ckpt = torch.load(cfg.mol_ssl_init, map_location="cpu", weights_only=False)
        if ssl_ckpt.get("fold_generation") != fold.generation:
            raise ValueError(f"mol_ssl_init fold_generation mismatch: {ssl_ckpt.get('fold_generation')} vs {fold.generation}")
        ssl_held = int(ssl_ckpt.get("held", -999))
        if int(cfg.held) >= 0:
            if ssl_held != int(cfg.held):
                raise ValueError(f"mol_ssl_init held mismatch: {ssl_held} vs {cfg.held}")
        elif ssl_held != -1:
            raise ValueError(f"mol_ssl_init held mismatch: {ssl_held} vs {cfg.held}")
        ssl_sd = ssl_ckpt.get("ema", ssl_ckpt.get("model", ssl_ckpt))
        cur = model.state_dict()
        mapped: dict[str, torch.Tensor] = {}
        for k, v_t in ssl_sd.items():
            if k.startswith("mol.graph."):
                nk = "trunk.mol." + k[len("mol.graph.") :]
            elif k == "mol.global_tok":
                nk = "trunk.mol.global_tok"
            else:
                continue
            if nk in cur and cur[nk].shape == v_t.shape:
                mapped[nk] = v_t
        if not mapped:
            raise ValueError(f"No matching MoleculeEncoder weights found in {cfg.mol_ssl_init}")
        missing_s, unexpected_s = model.load_state_dict(mapped, strict=False)
        if unexpected_s:
            raise ValueError(f"Unexpected keys loading {cfg.mol_ssl_init}: {unexpected_s[:10]}")
        print(f"loaded mol_ssl_init {cfg.mol_ssl_init} (loaded={len(mapped)}, missing={len(missing_s)})", flush=True)

    if cfg.init:
        ckpt = torch.load(cfg.init, map_location="cpu", weights_only=False)
        if "fold_generation" in ckpt and ckpt["fold_generation"] != fold.generation:
            raise ValueError(f"init fold_generation {ckpt['fold_generation']!r} != {fold.generation!r}")
        if "held" in ckpt:
            init_held = {int(ckpt["held"]), *(int(h) for h in (ckpt.get("held_extra") or ()))}
            if not set(held_set).issubset(init_held):
                raise ValueError(f"init {cfg.init} held={sorted(init_held)} does not cover required held_set={held_set}")
        state = ckpt.get("ema", ckpt.get("model", ckpt))
        cur = model.state_dict()
        filtered = {k: v for k, v in state.items() if k in cur and cur[k].shape == v.shape}
        skipped = [k for k in state if k not in filtered]
        if "slate_diff.peak_mlp.0.weight" in skipped or "slate_diff.out_head.0.weight" in skipped:
            slate_drop = [k for k in filtered if k.startswith("slate_diff.")]
            for k in slate_drop:
                del filtered[k]
                skipped.append(k)
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys loading {cfg.init}: {unexpected[:10]}")
        if model.bilateral is not None and "bilateral.head.0.weight" in skipped:
            torch.nn.init.zeros_(model.bilateral.head[-1].weight)
            torch.nn.init.zeros_(model.bilateral.head[-1].bias)
        print(f"loaded init {cfg.init} (loaded={len(filtered)}, missing={len(missing)}, shape_skipped={len(skipped)})", flush=True)

    out_dir = Path(cfg.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shape = make_static_shape(
        phase=cfg.phase,
        pair_budget=cfg.pair_budget,
        row_len=cfg.row_len,
        chunk_len=cfg.chunk_len,
        edges_per_peak=cfg.edges_per_peak,
        max_peaks_per_scan=cfg.max_peaks_per_scan,
        p1_mols=cfg.p1_mols,
        p2_mols=cfg.p2_mols,
    )
    (out_dir / "config.json").write_text(
        json.dumps({"schema": SCHEMA_VERSION, "train": asdict(cfg), "shape": asdict(shape)}, indent=2) + "\n"
    )

    val_pack: dict | None = None
    if cfg.phase == 1:
        val_pack = _prepare_inloop_val(fold, cfg, device, None, None)
        ds = Phase1Dataset(fold, cfg, shape, seed=cfg.seed)
        step_fn = _build_phase1_step(model, shape, cfg)
        p2_fns = None
        metric_names = ("loss", "ll_gen", "ll_obs", "ll_miss", "expl", "cos", "fkl", "edge_ovf", "hit_ovf")
        est_bags_per_step = shape.mols
    else:
        s1_h_path = Path(cfg.s1_hard_dir) if cfg.s1_hard_dir else None
        if s1_h_path is not None and not s1_h_path.is_absolute():
            s1_h_path = ROOT / s1_h_path
        use_v4_bank = s1_h_path is not None
        use_v3_bank = bool(cfg.hard_neg_strata or cfg.model.bilat_analog)
        if use_v4_bank:
            assert s1_h_path is not None
            s1_meta_p = s1_h_path / "meta.json"
            if not s1_meta_p.is_file():
                raise FileNotFoundError(f"missing s1_hard meta.json at {s1_meta_p}")
            s1_meta = json.loads(s1_meta_p.read_text())
            if s1_meta.get("fold_generation") != fold.generation or int(s1_meta.get("held", -999)) != int(fold.held):
                raise ValueError(f"s1_hard meta mismatch: {s1_meta} vs fold {fold.held}/{fold.generation}")
            bank_name = f"isophys_negbank_f{ftag}_{fold.generation}_v4_{s1_h_path.name}.npz"
        elif use_v3_bank:
            bank_name = f"isophys_negbank_f{ftag}_s2_v3.npz"
        else:
            bank_name = f"isophys_negbank_f{ftag}_s2_v2.npz"
        bank_path = ROOT / "data/tmp" / bank_name
        if not bank_path.is_file():
            print(f"building s2 negative bank at {bank_path}...", flush=True)
            t_b = time.monotonic()
            build_negative_bank(
                fold,
                bank_path,
                k_pool=48 if use_v4_bank else (32 if use_v3_bank else 16),
                wrong_formula_frac=cfg.wrong_formula_frac,
                seed=cfg.seed + 42,
                s1_hard_dir=s1_h_path,
            )
            print(f"negative bank built in {time.monotonic()-t_b:.1f}s", flush=True)

        IndexedNegativeStore.ensure_mmap(bank_path)
        an_idx_path: Path | None = None
        fit_nbr_path: Path | None = None
        neg_nbr_path: Path | None = None
        analog_gpu_tables: dict[str, torch.Tensor] | None = None
        if cfg.model.bilat_analog:
            an_idx_path = (
                Path(cfg.analog_index_path)
                if cfg.analog_index_path
                else (ROOT / f"data/tmp/isophys_analog_idx_f{ftag}_s2_v1.npz")
            )
            if not an_idx_path.is_file():
                base_an_path = ROOT / f"data/tmp/isophys_analog_idx_f{cfg.held}_s2_v1.npz"
                if cfg.held_extra and not cfg.analog_index_path and base_an_path.is_file():
                    print(f"subsetting AnalogIndex from {base_an_path} -> {an_idx_path}...", flush=True)
                    t_a = time.monotonic()
                    an_idx_obj = subset_analog_index_by_fit_mask(AnalogIndex.load(base_an_path), fold.fit_mol_mask, an_idx_path)
                    print(f"AnalogIndex subset ({len(an_idx_obj.mol_id)} entries) in {time.monotonic()-t_a:.1f}s", flush=True)
                else:
                    print(f"building s2 fit-only AnalogIndex at {an_idx_path}...", flush=True)
                    t_a = time.monotonic()
                    an_idx_obj = build_s2_analog_index(fold, an_idx_path, fit_only=True, use_all_scans=True)
                    print(f"AnalogIndex built ({len(an_idx_obj.mol_id)} entries) in {time.monotonic()-t_a:.1f}s", flush=True)
            else:
                an_idx_obj = AnalogIndex.load(an_idx_path)
            an_idx_obj.ensure_mmap(an_idx_path)
            n_an_ref = len(an_idx_obj.mol_id)
            default_an_stem = f"isophys_analog_idx_f{ftag}_s2_v1"
            default_bank_stem = f"isophys_negbank_f{ftag}_s2_v3"
            bank_tag = "" if bank_path.stem == default_bank_stem else f"_{bank_path.stem}"
            if an_idx_path.stem == default_an_stem:
                fit_nbr_path = ROOT / f"data/tmp/isophys_analog_fit_nbrs_f{ftag}_s2_v1.npz"
                neg_nbr_path = ROOT / f"data/tmp/isophys_analog_neg_nbrs_f{ftag}_s2_v1{bank_tag}.npz"
            else:
                fit_nbr_path = ROOT / f"data/tmp/isophys_analog_fit_nbrs_{an_idx_path.stem}.npz"
                neg_nbr_path = ROOT / f"data/tmp/isophys_analog_neg_nbrs_f{ftag}_{an_idx_path.stem}{bank_tag}.npz"

            an_st = an_idx_path.stat()
            an_sig = (int(n_an_ref), int(an_st.st_size), int(an_st.st_mtime_ns))

            def _nbr_meta_path(p_nbr: Path) -> Path:
                return p_nbr.with_suffix(".an_meta.json")

            def _nbr_valid(p_nbr: Path, expected_n: int) -> bool:
                if not p_nbr.is_file():
                    return False
                try:
                    mp_f = _nbr_meta_path(p_nbr)
                    if mp_f.is_file():
                        md = json.loads(mp_f.read_text())
                        if (int(md.get("n_ref", -1)), int(md.get("size", -1)), int(md.get("mtime_ns", -1))) != an_sig:
                            return False
                    nc = AnalogNeighborCache.load(p_nbr)
                    if nc.pos_idx.shape[0] != expected_n or nc.neg_idx.shape[0] != expected_n:
                        return False
                    if nc.pos_idx.size > 0 and int(nc.pos_idx.max()) >= n_an_ref:
                        return False
                    if nc.neg_idx.size > 0 and int(nc.neg_idx.max()) >= n_an_ref:
                        return False
                    nc.ensure_mmap(p_nbr)
                    if not mp_f.is_file():
                        mp_f.write_text(json.dumps({"n_ref": an_sig[0], "size": an_sig[1], "mtime_ns": an_sig[2]}))
                    return True
                except Exception:
                    return False

            if not _nbr_valid(fit_nbr_path, len(fold.mol_smiles)):
                shutil.rmtree(fit_nbr_path.with_suffix(".mmap"), ignore_errors=True)
                print(f"building fit AnalogNeighborCache at {fit_nbr_path}...", flush=True)
                t_a = time.monotonic()
                fn_c = build_neighbor_cache_for_smiles(an_idx_obj, fold.mol_smiles, fit_nbr_path, k=24, device=device)
                fn_c.ensure_mmap(fit_nbr_path)
                _nbr_meta_path(fit_nbr_path).write_text(json.dumps({"n_ref": an_sig[0], "size": an_sig[1], "mtime_ns": an_sig[2]}))
                print(f"fit neighbors built in {time.monotonic()-t_a:.1f}s", flush=True)
            nb_d = np.load(bank_path, allow_pickle=True)
            uniq_smis = [str(s) for s in nb_d["uniq_smiles"].tolist()]
            if not _nbr_valid(neg_nbr_path, len(uniq_smis)):
                shutil.rmtree(neg_nbr_path.with_suffix(".mmap"), ignore_errors=True)
                print(f"building neg AnalogNeighborCache at {neg_nbr_path}...", flush=True)
                t_a = time.monotonic()
                neg_cand_fps = None
                if "uniq_cache_rows" in nb_d and "neg_cache_rows" in nb_d and "neg_iso_rows" in nb_d:
                    ucr = np.asarray(nb_d["uniq_cache_rows"], dtype=np.int64)
                    ncr = np.asarray(nb_d["neg_cache_rows"], dtype=np.int64).ravel()
                    nir = np.asarray(nb_d["neg_iso_rows"], dtype=np.int64).ravel()
                    v_m = (ncr >= 0) & (nir >= 0)
                    c2i: dict[int, int] = dict(zip(ncr[v_m].tolist(), nir[v_m].tolist(), strict=True))
                    iso_for_u = np.array([c2i.get(int(c), -1) for c in ucr.tolist()], dtype=np.int64)
                    hit_pos = np.flatnonzero(iso_for_u >= 0)
                    miss_pos = np.flatnonzero(iso_for_u < 0)
                    fps_all = np.zeros((len(uniq_smis), 32), dtype=np.uint64)
                    bits_all = np.zeros(len(uniq_smis), dtype=np.int16)
                    if len(hit_pos) > 0:
                        f_h, b_h = fp_u64_from_isomer_rows(iso_for_u[hit_pos])
                        fps_all[hit_pos] = f_h
                        bits_all[hit_pos] = b_h
                    if len(miss_pos) > 0:
                        f_m, b_m = smiles_to_fp_u64([uniq_smis[int(i)] for i in miss_pos.tolist()])
                        fps_all[miss_pos] = f_m
                        bits_all[miss_pos] = b_m
                    neg_cand_fps = (fps_all, bits_all)
                nn_c = build_neighbor_cache_for_smiles(
                    an_idx_obj, uniq_smis, neg_nbr_path, k=24, device=device, cand_fps=neg_cand_fps
                )
                nn_c.ensure_mmap(neg_nbr_path)
                _nbr_meta_path(neg_nbr_path).write_text(json.dumps({"n_ref": an_sig[0], "size": an_sig[1], "mtime_ns": an_sig[2]}))
                print(f"neg neighbors ({len(uniq_smis)} mols) built in {time.monotonic()-t_a:.1f}s", flush=True)
            analog_gpu_tables = an_idx_obj.to_gpu_tables(device)
            val_pack = _prepare_inloop_val(fold, cfg, device, an_idx_obj, analog_gpu_tables)
            del an_idx_obj
        else:
            val_pack = _prepare_inloop_val(fold, cfg, device, None, None)

        ds = Phase2Dataset(
            fold,
            cfg,
            shape,
            bank_path,
            seed=cfg.seed,
            analog_index_path=an_idx_path,
            fit_nbr_path=fit_nbr_path,
            neg_nbr_path=neg_nbr_path,
        )
        max_bags = min(16, shape.mols // cfg.cands_per_bag)
        step_fn = None
        p2_fns = _build_phase2_stitched_steps(
            model, shape, cfg, max_bags, cfg.cands_per_bag, analog_gpu_tables=analog_gpu_tables
        )
        metric_names = ("loss", "mle", "list_gen", "list_joint", "pk_con", "swap_bilat", "swap_gen", "top1", "edge_ovf", "hit_ovf")
        est_bags_per_step = max_bags

    loader = DataLoader(
        ds,
        batch_size=None,
        num_workers=cfg.workers,
        pin_memory=device.type == "cuda",
        prefetch_factor=2 if cfg.workers > 0 else None,
        persistent_workers=cfg.workers > 0,
        multiprocessing_context=mp.get_context("forkserver") if cfg.workers > 0 else None,
    )

    steps_per_epoch = max(1, len(fold.fit_bags) // (est_bags_per_step * cfg.grad_accum))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else int(round(cfg.epochs * steps_per_epoch))
    warmup_steps = min(max(10, int(round(cfg.warmup_epochs * steps_per_epoch))), max(1, total_steps // 10))

    freeze_trunk = bool(cfg.phase == 2 and float(cfg.trunk_lr_scale) == 0.0)
    if freeze_trunk:
        for p_t in model.trunk.parameters():
            p_t.requires_grad_(False)
        model.trunk.eval()
    elif cfg.phase == 2 and cfg.freeze_mol_encoder:
        for p_m in model.trunk.mol.parameters():
            p_m.requires_grad_(False)
        model.trunk.mol.eval()
        if model.trunk.rich_bond_bias is not None:
            for p_rb in model.trunk.rich_bond_bias.parameters():
                p_rb.requires_grad_(False)

    mol_param_ids: set[int] = set()
    if cfg.phase == 2 and (not freeze_trunk):
        mol_param_ids = {id(p) for p in model.trunk.mol.parameters() if p.requires_grad}
        if model.trunk.rich_bond_bias is not None:
            mol_param_ids.update(id(p) for p in model.trunk.rich_bond_bias.parameters() if p.requires_grad)

    lr_scale: dict[int, float] | None = None
    if not freeze_trunk:
        eff_mol_s = float(cfg.mol_lr_scale) if float(cfg.mol_lr_scale) >= 0.0 else float(cfg.trunk_lr_scale)
        if float(cfg.trunk_lr_scale) != 1.0 or (not cfg.freeze_mol_encoder and eff_mol_s != 1.0):
            lr_scale = {}
            for p in model.trunk.parameters():
                if not p.requires_grad:
                    continue
                if id(p) in mol_param_ids:
                    lr_scale[id(p)] = eff_mol_s
                else:
                    lr_scale[id(p)] = float(cfg.trunk_lr_scale)

    hidden_mats, muon_blocks = _hidden_matrices_and_blocks(model)
    opts = make_optimizers(model, hidden_mats, cfg, lr_scale=lr_scale, blocks=muon_blocks)
    anchors: list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, float]] = []
    if cfg.phase == 2 and (not freeze_trunk) and (not cfg.freeze_mol_encoder) and cfg.mol_anchor_wd > 0.0 and mol_param_ids:
        for opt in opts:
            new_groups: list[dict] = []
            for g in opt.param_groups:
                mol_ps = [p for p in g["params"] if id(p) in mol_param_ids]
                oth_ps = [p for p in g["params"] if id(p) not in mol_param_ids]
                if mol_ps and oth_ps:
                    g["params"] = oth_ps
                    new_groups.append(g)
                    g_m = dict(g)
                    g_m["params"] = mol_ps
                    g_m["weight_decay"] = 0.0
                    g_m["lr"] = g["lr"].clone()
                    new_groups.append(g_m)
                    for p in mol_ps:
                        anchors.append((p, p.detach().clone(), g_m["lr"], float(cfg.mol_anchor_wd)))
                elif mol_ps:
                    g["weight_decay"] = 0.0
                    new_groups.append(g)
                    for p in mol_ps:
                        anchors.append((p, p.detach().clone(), g["lr"], float(cfg.mol_anchor_wd)))
                else:
                    new_groups.append(g)
            opt.param_groups = new_groups

    ema_half = min(max(10, int(round(cfg.ema_epochs * steps_per_epoch))), max(10, total_steps // 10))
    ema_params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(ema_params, decay=math.exp(-math.log(2.0) / ema_half), fused=(device.type == "cuda"))
    updater = GraphedUpdate(
        ema_params,
        opts,
        ema,
        cfg.max_grad_norm if cfg.max_grad_norm > 0.0 else 1e9,
        enabled=(cfg.graphed_update and device.type == "cuda"),
        anchors=anchors or None,
    )

    step = 0
    accum = 0
    micro_step = 0
    t0 = time.monotonic()
    last_log = t0
    running = torch.zeros(len(metric_names), device=device, dtype=torch.float64)
    running_n = 0
    has_bilat_head = model.bilateral is not None
    do_swap_any = bool(
        (has_bilat_head and (cfg.swap_var_weight > 0.0 or cfg.swap_raw_weight > 0.0))
        or (model.slate_diff is not None and cfg.swap_slate_weight > 0.0)
        or ((not freeze_trunk) and cfg.swap_gen_weight > 0.0)
    )
    swap_every = max(1, int(cfg.swap_every_steps))

    for opt in opts:
        opt.zero_grad(set_to_none=True)

    val_every = (
        int(cfg.val_every_steps)
        if cfg.val_every_steps > 0
        else (500 if cfg.phase == 2 else 2000)
    )
    best_val = -1.0
    best_step = 0
    val_hist_path = out_dir / "val_history.jsonl"

    def _make_ckpt_rec(cur_step: int) -> dict:
        model_sd = {k: v_.detach().cpu() for k, v_ in model.state_dict().items()}
        with ema.applied(decontract=True):
            ema_sd = {k: v_.detach().cpu() for k, v_ in model.state_dict().items()}
        return {
            "schema": SCHEMA_VERSION,
            "fold_generation": fold.generation,
            "held": cfg.held,
            "held_extra": list(held_extra),
            "phase": cfg.phase,
            "step": cur_step,
            "config": asdict(cfg.model),
            "model": model_sd,
            "ema": ema_sd,
        }

    def _restore_train_mode() -> None:
        model.train()
        if freeze_trunk:
            model.trunk.eval()
        elif cfg.phase == 2 and cfg.freeze_mol_encoder:
            model.trunk.mol.eval()

    ckpter = Checkpointer(out_dir / "last.pt", lambda: {}, minutes=0.0)
    try:
        with freeze_gc():
            for item in loader:
                v = _to_device(item["tensors"], device)
                if cfg.phase == 1:
                    assert step_fn is not None
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        loss, m_vec = step_fn(v)
                    (loss / cfg.grad_accum).backward()
                else:
                    assert p2_fns is not None
                    enc_fn, real_fn, swap_fn = p2_fns
                    cand_valid = item["cand_valid"].to(device, non_blocking=True)
                    do_swap_this = do_swap_any and (micro_step % swap_every == 0)
                    if do_swap_this:
                        v_sw = dict(v)
                        v_sw["n"] = item["swap_n"].to(device, non_blocking=True)
                        v_sw["i_mol"] = item["swap_i_mol"].to(device, non_blocking=True)
                        v_sw["i_spec"] = item["swap_i_spec"].to(device, non_blocking=True)
                        sw_bag = item["swap_i_bag"].to(device, non_blocking=True).long()
                        sw_pair = item["swap_i_pair"].to(device, non_blocking=True).long()
                        sw_w = item["swap_i_weight"].to(device, non_blocking=True).float()
                        sw_scale = item["swap_scale"].to(device, non_blocking=True)
                        swap_ok = item["swap_ok"].to(device, non_blocking=True)
                    else:
                        v_sw = v
                        sw_bag = cand_valid
                        sw_pair = cand_valid
                        sw_w = cand_valid
                        sw_scale = cand_valid
                        swap_ok = cand_valid
                    an_args = (
                        item["an_cand_mass"].to(device, non_blocking=True),
                        item["an_tmpl_ref_idx"].to(device, non_blocking=True),
                        item["an_tmpl_tan"].to(device, non_blocking=True),
                        item["an_tmpl_unmap_lo"].to(device, non_blocking=True),
                        item["an_tmpl_unmap_hi"].to(device, non_blocking=True),
                        item["an_tmpl_n_unmap"].to(device, non_blocking=True),
                    )
                    m_vec = _run_phase2_stitched_backward(
                        enc_fn,
                        real_fn,
                        swap_fn,
                        v,
                        cand_valid,
                        v_sw,
                        sw_bag,
                        sw_pair,
                        sw_w,
                        sw_scale,
                        swap_ok,
                        an_args,
                        do_swap_this=do_swap_this,
                        swap_mult=float(swap_every),
                        grad_accum=cfg.grad_accum,
                        use_atom_h=bool(cfg.model.bilat_peak_atom),
                        amp_device_type=device.type,
                        freeze_trunk=freeze_trunk,
                    )

                micro_step += 1
                accum += 1
                running.add_(m_vec.double())
                running_n += 1

                if accum < cfg.grad_accum:
                    continue

                scale = lr_at(step, total_steps, warmup_steps, cfg) / max(cfg.lr, 1e-12)
                updater(scale)
                step += 1
                accum = 0

                if step % cfg.log_every_steps == 0 or step == 1 or step == total_steps:
                    avg = (running / max(running_n, 1)).cpu().numpy()
                    now = time.monotonic()
                    dt = max(now - last_log, 1e-6)
                    last_log = now
                    msg = " ".join(f"{k}={v_:.4f}" for k, v_ in zip(metric_names, avg.tolist(), strict=True))
                    print(f"step={step}/{total_steps} lr_s={scale:.3f} s/it={dt/max(running_n,1):.3f} {msg}", flush=True)
                    running.zero_()
                    running_n = 0

                do_val = (val_pack is not None and val_every > 0 and (step % val_every == 0 or step == total_steps))
                do_ckpt = (cfg.eval_every_steps > 0 and step % cfg.eval_every_steps == 0) or step == total_steps
                is_new_best = False
                if do_val:
                    assert val_pack is not None
                    model.eval()
                    with ema.applied(decontract=True):
                        vm = _run_inloop_val(
                            model,
                            val_pack,
                            device,
                            use_bilateral=bool(cfg.phase == 2 and cfg.model.bilat_enabled),
                            hits=cfg.hits,
                        )
                    _restore_train_mode()
                    cur_v = float(vm["np_mean"])
                    if cur_v > best_val:
                        best_val = cur_v
                        best_step = step
                        is_new_best = True
                    vm_row = {"step": step, **vm, "best_np_mean": best_val, "best_step": best_step}
                    with open(val_hist_path, "a", encoding="utf-8") as vf:
                        vf.write(json.dumps(vm_row) + "\n")
                    print(
                        f"val step={step}/{total_steps} np_ts={vm.get('np_ts', 0.0):.4f} "
                        f"np_orb={vm.get('np_orb', 0.0):.4f} np_qtof={vm.get('np_qtof', 0.0):.4f} "
                        f"np_mean={cur_v:.4f} best={best_val:.4f}@{best_step} ({vm['elapsed_s']:.1f}s)",
                        flush=True,
                    )
                    last_log = time.monotonic()
                if do_ckpt or is_new_best:
                    rec = _make_ckpt_rec(step)
                    if step == total_steps:
                        ckpter.close()
                        save_atomic(rec, out_dir / "last.pt")
                        save_atomic(rec, out_dir / "final.pt")
                        if is_new_best or not (out_dir / "best.pt").is_file():
                            save_atomic(rec, out_dir / "best.pt")
                    else:
                        if is_new_best:
                            ckpter.save(rec, out_dir / "best.pt")
                        if do_ckpt:
                            ckpter.save(rec, out_dir / "last.pt")
                if step >= total_steps:
                    break
    finally:
        ckpter.close()

    elapsed = time.monotonic() - t0
    summary = {
        "steps": step,
        "elapsed_s": elapsed,
        "fold_generation": fold.generation,
        "held": cfg.held,
        "held_extra": list(held_extra),
        "phase": cfg.phase,
        "best_val_np_mean": best_val,
        "best_step": best_step,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--held", type=int, default=0)
    p.add_argument("--held-extra", type=str, default="")
    p.add_argument("--phase", type=int, choices=(1, 2), default=1)
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--init", type=str, default="")
    p.add_argument("--mol-ssl-init", type=str, default="")
    p.add_argument("--epochs", type=float, default=12.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--pair-budget", type=int, default=1_000_000)
    p.add_argument("--p1-mols", type=int, default=128)
    p.add_argument("--p2-mols", type=int, default=96)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--cands-per-bag", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--muon-lr", type=float, default=5e-3)
    p.add_argument("--warmup-epochs", type=float, default=0.5)
    p.add_argument("--trunk-lr-scale", type=float, default=1.0)
    p.add_argument("--mol-lr-scale", type=float, default=-1.0)
    p.add_argument("--mol-anchor-wd", type=float, default=0.0)
    p.add_argument("--freeze-mol-encoder", action="store_true")
    p.add_argument("--mle-weight", type=float, default=1.0)
    p.add_argument("--list-gen-weight", type=float, default=0.5)
    p.add_argument("--list-cal-weight", type=float, default=0.0)
    p.add_argument("--swap-gen-weight", type=float, default=0.25)
    p.add_argument("--balance", type=str, default="np2")
    p.add_argument("--use-all-scans", action="store_true")
    p.add_argument("--filter-mass-ok", action="store_true")
    p.add_argument("--hits", type=int, default=32)
    p.add_argument("--max-peaks-per-scan", type=int, default=128)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--mol-attn-gate", action="store_true")
    p.add_argument("--mol-resid-lambdas", action="store_true")
    p.add_argument("--mol-v-res", action="store_true")
    p.add_argument("--aprotic-carrier-nl", action="store_true")
    p.add_argument("--absence-weight", type=float, default=0.5)
    p.add_argument("--bernoulli-miss-weight", type=float, default=0.5)
    p.add_argument("--attn-pool-heads", type=int, default=6)
    p.add_argument("--d-pair", type=int, default=128)
    p.add_argument("--frag-layers", type=int, default=3)
    p.add_argument("--frag-heads", type=int, default=4)
    p.add_argument("--frag-cascade-modes", type=int, default=0)
    p.add_argument("--frag-ssmax", action="store_true")
    p.add_argument("--frag-scale-invariant", action="store_true")
    p.add_argument("--adduct-energy-film", action="store_true")
    p.add_argument("--prob-subgraph-attr", action="store_true")
    p.add_argument("--checkpoint-cascade", action="store_true")
    p.add_argument("--grass-tau", type=float, default=0.01)
    p.add_argument("--denoise-mode", type=str, default="raw")
    p.add_argument("--pre-denoise-abc-iso", action="store_true")
    p.add_argument("--freeze-floor-shift", action="store_true")
    p.add_argument("--unweighted-bernoulli-miss", action="store_true")
    p.add_argument("--cut-chem-feats", action="store_true")
    p.add_argument("--latent-ppm-grid", type=str, default="")
    p.add_argument("--latent-ppm-two-regime", action="store_true")
    p.add_argument("--latent-ppm-prior-std", type=float, default=3.5)
    p.add_argument("--miss-low-mz-cutoff", action="store_true")
    p.add_argument("--post-isotope-censor", action="store_true")
    p.add_argument("--cos-loss-weight", type=float, default=0.0)
    p.add_argument("--frag-kl-weight", type=float, default=0.0)
    p.add_argument("--rich-bond-bias", action="store_true")
    p.add_argument("--richness-scan-weight", action="store_true")
    p.add_argument("--bilat-d", type=int, default=192)
    p.add_argument("--bilat-layers", type=int, default=3)
    p.add_argument("--bilat-heads", type=int, default=6)
    p.add_argument("--bilat-atom-max", type=int, default=128)
    p.add_argument("--bilat-cut-feats", action="store_true")
    p.add_argument("--bilat-peak-atom", action="store_true")
    p.add_argument("--bilat-v3-pair-bias", action="store_true")
    p.add_argument("--bilat-scan-veto", action="store_true")
    p.add_argument("--bilat-rel-ppm", action="store_true")
    p.add_argument("--bilat-attn-gate", action="store_true")
    p.add_argument("--bilat-x0-resid", action="store_true")
    p.add_argument("--bilat-analog", action="store_true")
    p.add_argument("--bilat-m-tmpl", type=int, default=8)
    p.add_argument("--bilat-bound", type=float, default=0.0)
    p.add_argument("--bilat-nonneg-gate", action="store_true")
    p.add_argument("--bilat-v4-norm", action="store_true")
    p.add_argument("--bilat-head-disabled", action="store_true")
    p.add_argument("--bilat-trunk-grad-scale", type=float, default=0.1)
    p.add_argument("--slate-diff", action="store_true")
    p.add_argument("--slate-diff-v2", action="store_true")
    p.add_argument("--slate-diff-v3", action="store_true")
    p.add_argument("--slate-diff-v4", action="store_true")
    p.add_argument("--slate-diff-v5", action="store_true")
    p.add_argument("--slate-diff-attn-layers", type=int, default=1)
    p.add_argument("--slate-diff-p-max", type=int, default=64)
    p.add_argument("--slate-diff-d", type=int, default=64)
    p.add_argument("--slate-diff-tau", type=float, default=2.0)
    p.add_argument("--slate-diff-bound", type=float, default=0.0)
    p.add_argument("--slate-nonneg-gate", action="store_true")
    p.add_argument("--no-checkpoint-energies", action="store_true")
    p.add_argument("--no-bilat-checkpoint", action="store_true")
    p.add_argument("--swap-every-steps", type=int, default=1)
    p.add_argument("--swap-slate-weight", type=float, default=0.0)
    p.add_argument("--swap-raw-weight", type=float, default=0.0)
    p.add_argument("--hard-neg-strata", action="store_true")
    p.add_argument("--s1-hard-dir", type=str, default="")
    p.add_argument("--analog-index-path", type=str, default="")
    p.add_argument("--graphed-update", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--peak-contrast-weight", type=float, default=0.0)
    p.add_argument("--peak-contrast-margin", type=float, default=1.0)
    p.add_argument("--list-label-smoothing", type=float, default=0.0)
    p.add_argument("--bilat-l2-weight", type=float, default=0.0)
    p.add_argument("--slate-raw-l2-weight", type=float, default=0.0)
    p.add_argument("--log-every-steps", type=int, default=50)
    p.add_argument("--eval-every-steps", type=int, default=2000)
    p.add_argument("--val-every-steps", type=int, default=0)
    p.add_argument("--val-lists-path", type=str, default="data/tmp/crossfit_20261212/forward_panel_s2/lists.parquet")
    p.add_argument("--val-raw-top-path", type=str, default="")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    m_cfg = IsoPhysConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        mol_attn_gate=args.mol_attn_gate,
        mol_resid_lambdas=args.mol_resid_lambdas,
        mol_v_res=args.mol_v_res,
        aprotic_carrier_nl=args.aprotic_carrier_nl,
        absence_weight=args.absence_weight,
        bernoulli_miss_weight=args.bernoulli_miss_weight,
        attn_pool_heads=args.attn_pool_heads,
        d_pair=args.d_pair,
        frag_layers=args.frag_layers,
        frag_heads=args.frag_heads,
        frag_cascade_modes=args.frag_cascade_modes,
        frag_ssmax=args.frag_ssmax,
        frag_scale_invariant=args.frag_scale_invariant,
        adduct_energy_film=args.adduct_energy_film,
        prob_subgraph_attr=args.prob_subgraph_attr,
        checkpoint_cascade=args.checkpoint_cascade,
        grass_tau=args.grass_tau,
        denoise_mode=args.denoise_mode,
        pre_denoise_abc_iso=args.pre_denoise_abc_iso,
        freeze_floor_shift=args.freeze_floor_shift,
        unweighted_bernoulli_miss=args.unweighted_bernoulli_miss,
        cut_chem_feats=args.cut_chem_feats,
        latent_ppm_grid=tuple(float(x) for x in args.latent_ppm_grid.split(",") if x.strip()) if args.latent_ppm_grid else (),
        latent_ppm_two_regime=args.latent_ppm_two_regime,
        latent_ppm_prior_std=args.latent_ppm_prior_std,
        miss_low_mz_cutoff=args.miss_low_mz_cutoff,
        post_isotope_censor=args.post_isotope_censor,
        cos_loss_weight=args.cos_loss_weight,
        frag_kl_weight=args.frag_kl_weight,
        use_rich_bond_bias=args.rich_bond_bias,
        richness_scan_weight=args.richness_scan_weight,
        eval_max_peaks=args.max_peaks_per_scan,
        bilat_d=args.bilat_d,
        bilat_layers=args.bilat_layers,
        bilat_heads=args.bilat_heads,
        bilat_atom_max=args.bilat_atom_max,
        bilat_cut_feats=args.bilat_cut_feats,
        bilat_peak_atom=args.bilat_peak_atom,
        bilat_v3_pair_bias=args.bilat_v3_pair_bias,
        bilat_scan_veto=args.bilat_scan_veto,
        bilat_rel_ppm=args.bilat_rel_ppm,
        bilat_attn_gate=args.bilat_attn_gate,
        bilat_x0_resid=args.bilat_x0_resid,
        bilat_analog=args.bilat_analog,
        bilat_m_tmpl=args.bilat_m_tmpl,
        bilat_bound=args.bilat_bound,
        bilat_nonneg_gate=args.bilat_nonneg_gate,
        bilat_v4_norm=args.bilat_v4_norm,
        bilat_head_disabled=args.bilat_head_disabled,
        bilat_trunk_grad_scale=args.bilat_trunk_grad_scale,
        slate_diff_enabled=args.slate_diff,
        slate_diff_v2=args.slate_diff_v2,
        slate_diff_v3=args.slate_diff_v3,
        slate_diff_v4=args.slate_diff_v4,
        slate_diff_v5=args.slate_diff_v5,
        slate_diff_attn_layers=args.slate_diff_attn_layers,
        slate_diff_p_max=args.slate_diff_p_max,
        slate_diff_d=args.slate_diff_d,
        slate_diff_tau=args.slate_diff_tau,
        slate_diff_bound=args.slate_diff_bound,
        slate_nonneg_gate=args.slate_nonneg_gate,
        checkpoint_energies=not args.no_checkpoint_energies,
        bilat_checkpoint=not args.no_bilat_checkpoint,
    )
    cfg = TrainConfig(
        model=m_cfg,
        held=args.held,
        held_extra=tuple(int(x) for x in args.held_extra.split(",") if x.strip()),
        phase=args.phase,
        run_dir=args.run_dir,
        init=args.init,
        mol_ssl_init=args.mol_ssl_init,
        epochs=args.epochs,
        max_steps=args.max_steps,
        pair_budget=args.pair_budget,
        p1_mols=args.p1_mols,
        p2_mols=args.p2_mols,
        grad_accum=args.grad_accum,
        max_peaks_per_scan=args.max_peaks_per_scan,
        cands_per_bag=args.cands_per_bag,
        workers=args.workers,
        lr=args.lr,
        muon_lr=args.muon_lr,
        warmup_epochs=args.warmup_epochs,
        trunk_lr_scale=args.trunk_lr_scale,
        mol_lr_scale=args.mol_lr_scale,
        mol_anchor_wd=args.mol_anchor_wd,
        freeze_mol_encoder=args.freeze_mol_encoder,
        mle_weight=args.mle_weight,
        list_gen_weight=args.list_gen_weight,
        list_cal_weight=args.list_cal_weight,
        swap_gen_weight=args.swap_gen_weight,
        balance=args.balance,
        use_all_scans=args.use_all_scans,
        filter_mass_ok=args.filter_mass_ok,
        hits=args.hits,
        hard_neg_strata=args.hard_neg_strata,
        s1_hard_dir=args.s1_hard_dir,
        analog_index_path=args.analog_index_path,
        peak_contrast_weight=args.peak_contrast_weight,
        peak_contrast_margin=args.peak_contrast_margin,
        list_label_smoothing=args.list_label_smoothing,
        bilat_l2_weight=args.bilat_l2_weight,
        slate_raw_l2_weight=args.slate_raw_l2_weight,
        swap_every_steps=args.swap_every_steps,
        swap_slate_weight=args.swap_slate_weight,
        swap_raw_weight=args.swap_raw_weight,
        graphed_update=args.graphed_update,
        log_every_steps=args.log_every_steps,
        eval_every_steps=args.eval_every_steps,
        val_every_steps=args.val_every_steps,
        val_lists_path=args.val_lists_path,
        val_raw_top_path=args.val_raw_top_path,
        compile_mode=args.compile_mode,
        seed=args.seed,
    )
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "data/cache/inductor"))
    train(cfg)


if __name__ == "__main__":
    main()
