"""Arbitrary-K, arbitrary-M inference engine for SpecDuel (shared by standalone and v7-fix evaluation).

Computes exact within-set WL uniqueness across all K finalists of a same-formula bag,
runs ForwardEvidenceExtractor in bounded chunks (so even K=256, M=20 bags never overflow
static RaggedShape capacities), and runs ComparativeArbitrator jointly across all K
candidates and M physical scans of the bag.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from casmi import batchbuf
from casmi.e2s.kpack import COSTS, Costs, PackedSpectra, PackedStore, RaggedCollator, RaggedShape, pack_instances
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.resident_data import SpectrumRows
from casmi.spectra import SpectrumStore
from casmi.specduel.model import SpecDuel, SpecDuelConfig
from casmi.specduel.wl import (
    N_WL_FEATURES,
    compute_wl_hashes,
    project_fragment_uniqueness,
    within_set_uniqueness,
)

INFER_HITS = 20
# Lean chunk capacities for ForwardEvidenceExtractor (< 4.2 GiB VRAM peak, fits any bag cleanly).
INFER_CAPS = np.array([
    48, 1536, 20480, 1536, 12288, 40960,
    48, 12288, 256, 81920, 163840, 65536, 524288,
], dtype=np.int64)


def build_full_spectra(raw: SpectrumStore, physical_scans: np.ndarray) -> PackedSpectra:
    """Pack physical scans without truncating any observed peaks."""
    if len(physical_scans) == 0 or (physical_scans < 0).any() or (physical_scans >= len(raw)).any():
        raise ValueError("invalid physical scan IDs")
    peaks = raw.peak_off[physical_scans + 1] - raw.peak_off[physical_scans]
    packed = PackedSpectra.build(SpectrumRows(raw, physical_scans), max_peaks=int(peaks.max()), features=True)
    if not np.array_equal(np.diff(packed.off), peaks) or not packed.kept.all():
        raise ValueError("acquisition was truncated or lacked complete metadata")
    return packed


@torch.no_grad()
def _compute_bag_wl_per_mol_formula(
    stores: list[PackedStore],
    mol_refs: list[tuple[int, int]],  # (store_idx, mol_row) for k = 0..K-1
    device: torch.device,
    atom_cap: int = 128,
) -> list[torch.Tensor]:
    """Compute per-formula WL uniqueness (n_formulas_k, 16) for every candidate k in a bag of size K."""
    K = len(mol_refs)
    if K <= 1:
        st, mr = stores[mol_refs[0][0]], mol_refs[0][1]
        nf = int(st.formula_off[mr + 1] - st.formula_off[mr])
        return [torch.zeros((nf, N_WL_FEATURES), dtype=torch.float32, device=device)]

    # Gather compact atom & bond arrays for the K candidates on CPU -> single H2D transfer.
    atom_feats, bonds_l, bond_feats, bond_mols = [], [], [], []
    n_atoms_list, atom_starts = [], []
    a_off = 0
    for k, (si, mr) in enumerate(mol_refs):
        st = stores[si]
        af = np.asarray(st.atom_feat[st.atom_off[mr]:st.atom_off[mr + 1]], dtype=np.uint8)
        b = np.asarray(st.bonds[st.bond_off[mr]:st.bond_off[mr + 1]], dtype=np.int64)
        bf = np.asarray(st.bond_feat[st.bond_off[mr]:st.bond_off[mr + 1]], dtype=np.uint8)
        atom_feats.append(af)
        bonds_l.append(b)
        bond_feats.append(bf)
        bond_mols.append(np.full(len(b), k, dtype=np.int64))
        atom_starts.append(a_off)
        n_atoms_list.append(len(af))
        a_off += len(af)

    af_t = torch.from_numpy(np.concatenate(atom_feats, axis=0)).to(device)
    b_t = torch.from_numpy(np.concatenate(bonds_l, axis=0) if any(len(x) for x in bonds_l) else np.zeros((0, 2), np.int64)).to(device)
    bf_t = torch.from_numpy(np.concatenate(bond_feats, axis=0) if any(len(x) for x in bond_feats) else np.zeros((0, 3), np.uint8)).to(device)
    bm_t = torch.from_numpy(np.concatenate(bond_mols, axis=0) if any(len(x) for x in bond_mols) else np.zeros((0,), np.int64)).to(device)
    astart_t = torch.tensor(atom_starts, dtype=torch.int64, device=device)

    hashes = compute_wl_hashes(
        af_t, torch.ones(a_off, dtype=torch.bool, device=device),
        b_t, bf_t, torch.ones(len(b_t), dtype=torch.bool, device=device),
        astart_t, bm_t,
    )  # (a_off, 4)

    A_max = max(max(n_atoms_list), 1)
    A_use = min(max(A_max, 1), atom_cap)
    bag_h = torch.zeros((1, K, A_use, 4), dtype=torch.int64, device=device)
    bag_av = torch.zeros((1, K, A_use), dtype=torch.bool, device=device)
    for k, (st_a, na) in enumerate(zip(atom_starts, n_atoms_list, strict=True)):
        use = min(na, A_use)
        bag_h[0, k, :use] = hashes[st_a:st_a + use]
        bag_av[0, k, :use] = True
    u_atom = within_set_uniqueness(bag_h, bag_av, torch.ones((1, K), dtype=torch.bool, device=device))[0]  # (K, A_use, 4)

    # Project onto each candidate's fragments and average per formula row.
    n_atoms_t = torch.tensor(n_atoms_list, dtype=torch.int64, device=device)
    f_lo_l, f_hi_l, f_slot_l, f_cu_l, f_cv_l, f_cok_l, f_form_l = [], [], [], [], [], [], []
    form_counts = []
    for k, (si, mr) in enumerate(mol_refs):
        st = stores[si]
        flo = np.asarray(st.frag_lo[st.frag_off[mr]:st.frag_off[mr + 1]], dtype=np.int64)
        fhi = np.asarray(st.frag_hi[st.frag_off[mr]:st.frag_off[mr + 1]], dtype=np.int64)
        fcb = np.asarray(st.frag_cut_bonds[st.frag_off[mr]:st.frag_off[mr + 1]], dtype=np.int64)
        fform = np.asarray(st.frag_formula[st.frag_off[mr]:st.frag_off[mr + 1]], dtype=np.int64)
        b = np.asarray(st.bonds[st.bond_off[mr]:st.bond_off[mr + 1]], dtype=np.int64)
        nf = len(flo)
        nform = int(st.formula_off[mr + 1] - st.formula_off[mr])
        form_counts.append(nform)
        cok = fcb >= 0
        if len(b):
            safe_cb = np.clip(fcb, 0, len(b) - 1)
            cu = np.where(cok, b[safe_cb, 0], 0)
            cv = np.where(cok, b[safe_cb, 1], 0)
        else:
            cu = np.zeros_like(fcb)
            cv = np.zeros_like(fcb)
        f_lo_l.append(flo)
        f_hi_l.append(fhi)
        f_slot_l.append(np.full(nf, k, dtype=np.int64))
        f_cu_l.append(cu)
        f_cv_l.append(cv)
        f_cok_l.append(cok)
        f_form_l.append(fform)

    tot_f = sum(len(x) for x in f_lo_l)
    if tot_f == 0:
        return [torch.zeros((nf, N_WL_FEATURES), dtype=torch.float32, device=device) for nf in form_counts]

    frag_u = project_fragment_uniqueness(
        u_atom, n_atoms_t,
        torch.from_numpy(np.concatenate(f_lo_l)).to(device),
        torch.from_numpy(np.concatenate(f_hi_l)).to(device),
        torch.from_numpy(np.concatenate(f_slot_l)).to(device),
        torch.from_numpy(np.concatenate(f_cu_l)).to(device),
        torch.from_numpy(np.concatenate(f_cv_l)).to(device),
        torch.from_numpy(np.concatenate(f_cok_l)).to(device),
    )  # (tot_f, 16)

    form_starts = np.r_[0, np.cumsum(form_counts[:-1])] if K > 1 else np.array([0])
    tot_forms = int(sum(form_counts))
    g_form = np.concatenate([ff + form_starts[k] for k, ff in enumerate(f_form_l)])
    g_form_t = torch.from_numpy(g_form).to(device)
    u_sum = torch.zeros((tot_forms, N_WL_FEATURES), dtype=torch.float32, device=device)
    u_cnt = torch.zeros((tot_forms,), dtype=torch.float32, device=device)
    u_sum.index_add_(0, g_form_t, frag_u)
    u_cnt.index_add_(0, g_form_t, torch.ones(tot_f, dtype=torch.float32, device=device))
    all_form_u = u_sum / u_cnt.clamp_min(1.0)[:, None]
    return list(all_form_u.split(form_counts, dim=0))


class SpecDuelScorer:
    """Reusable arbitrary-K, arbitrary-M inference scorer for SpecDuel."""

    def __init__(self, model: SpecDuel, device: torch.device):
        self.model = model.eval()
        self.device = device
        self._collators: dict[tuple[int, int, tuple[int, ...]], tuple[RaggedShape, RaggedCollator, tuple]] = {}

    def _get_collator(self, store: PackedStore, spectra: PackedSpectra, caps: np.ndarray):
        key = (id(store), id(spectra), tuple(caps.tolist()))
        entry = self._collators.get(key)
        if entry is None:
            rshape = RaggedShape.from_caps(dict(zip(COSTS, caps.tolist(), strict=True)), 256, 256, N_PEAK_FEATURES)
            coll = RaggedCollator(store, spectra, rshape)
            lay = batchbuf.layout(rshape.fields())
            entry = (rshape, coll, lay)
            self._collators[key] = entry
        return entry

    @torch.inference_mode()
    def score_bag(
        self,
        stores: list[PackedStore],
        packed_spectra: PackedSpectra,
        mol_refs: list[tuple[int, int]],   # (store_idx, mol_row) for k = 0..K-1
        scan_slots: np.ndarray,            # (M,) int64 indices into packed_spectra
    ) -> dict[str, np.ndarray]:
        """Score a single same-formula bag of K candidates against M physical scans.

        Returns dict with:
          - score: (K,) float64 calibrated score: mean(LL) + ((K-1)/K) * copeland_score
                   (exact Forward-v4.0 LL at step 0, scale-invariant across K!)
          - copeland: (K,) float64 raw zero-mean SpecDuel Copeland score
          - ll: (K,) float64 Forward-v4 + ChemAdapter bag LL (with reliability weighting)
          - raw_ll: (K,) float64 unweighted sum of spec_ll across scans
        """
        K = len(mol_refs)
        M = len(scan_slots)
        dev = self.device
        cfg = self.model.cfg
        de = cfg.d_frag_emb
        T = cfg.top_ions
        scan_dim = 2 * 6 + 8

        # 1) Exact within-set WL uniqueness for all K candidates.
        per_cand_form_u = _compute_bag_wl_per_mol_formula(stores, mol_refs, dev, atom_cap=cfg.wl_atom_cap)

        # Peak counts per scan in this bag.
        peak_lens = (packed_spectra.off[scan_slots + 1] - packed_spectra.off[scan_slots]).astype(np.int64)
        peak_starts = np.r_[0, np.cumsum(peak_lens[:-1])] if M > 1 else np.array([0], dtype=np.int64)
        P_grp = int(peak_lens.sum())

        # Allocate compact bag-level evidence buffers on GPU.
        spec_ll = torch.zeros((M, K), dtype=torch.float32, device=dev)
        explained = torch.zeros((M, K), dtype=torch.float32, device=dev)
        scan_feat = torch.zeros((M, scan_dim), dtype=torch.float32, device=dev)
        ce_vals = torch.zeros((M, 6), dtype=torch.float32, device=dev)
        ce_known = torch.zeros((M, 6), dtype=torch.bool, device=dev)
        scan_min_w = torch.zeros((M,), dtype=torch.float32, device=dev)
        prec_mz = torch.zeros((M,), dtype=torch.float32, device=dev)
        scan_filled = np.zeros(M, dtype=bool)

        gain = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        resp = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        supported = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        dmz_ppm = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        u_obs = torch.zeros((P_grp, K, N_WL_FEATURES), dtype=torch.float32, device=dev)
        e_obs = torch.zeros((P_grp, K, de), dtype=torch.float32, device=dev)
        peak_w = torch.zeros((P_grp,), dtype=torch.float32, device=dev)
        peak_mz = torch.zeros((P_grp,), dtype=torch.float32, device=dev)
        peak_noise = torch.zeros((P_grp,), dtype=torch.float32, device=dev)
        peak_feat = torch.zeros((P_grp, N_PEAK_FEATURES), dtype=torch.float32, device=dev)

        top_mz = torch.zeros((M, K, T), dtype=torch.float64, device=dev)
        top_p = torch.zeros((M, K, T), dtype=torch.float32, device=dev)
        top_valid = torch.zeros((M, K, T), dtype=torch.bool, device=dev)
        top_u = torch.zeros((M, K, T, N_WL_FEATURES), dtype=torch.float32, device=dev)
        top_e = torch.zeros((M, K, T, de), dtype=torch.float32, device=dev)

        # Group candidates by backing PackedStore so each store collates natively.
        by_store: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for k, (si, mr) in enumerate(mol_refs):
            by_store[si].append((k, mr))

        for si, items in by_store.items():
            st = stores[si]
            ks = np.array([k for k, _ in items], dtype=np.int64)
            mrs = np.array([mr for _, mr in items], dtype=np.int64)
            n_k = len(ks)
            # Expand (cand, scan) instances for this store.
            inst_k = np.repeat(ks, M)
            inst_mr = np.repeat(mrs, M)
            inst_m = np.tile(np.arange(M, dtype=np.int64), n_k)
            inst_sc = np.tile(scan_slots, n_k)

            costs = Costs.of(st, packed_spectra, inst_mr, inst_sc)
            single_max = np.r_[costs.mol.max(0), costs.spec.max(0), costs.inst.max(0)]
            caps = np.maximum(INFER_CAPS, single_max + np.array([4, 256, 4096, 256, 2048, 8192, 4, 2048, 8, 8192, 16384, 8192, 65536]))
            rshape, coll, (layout, size) = self._get_collator(st, packed_spectra, caps)
            ends = pack_instances(costs, rshape)

            for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
                n_sub = int(hi - lo)
                buf = torch.empty(size, dtype=torch.uint8)
                coll(inst_mr[lo:hi], inst_sc[lo:hi], out=buf.numpy())
                dev_buf = buf.to(dev)
                views = batchbuf.views(dev_buf, layout)

                # Build exact row_wl_u for the instances in this chunk.
                row_chunks = [per_cand_form_u[int(inst_k[idx])] for idx in range(lo, hi)]
                cat_u = torch.cat(row_chunks, dim=0)
                row_wl_u = torch.zeros((rshape.item_rows, N_WL_FEATURES), dtype=torch.float32, device=dev)
                row_wl_u[:cat_u.shape[0]] = cat_u

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ev = self.model.extractor(views, rshape, INFER_HITS, row_wl_u=row_wl_u)

                # Scatter chunk outputs into bag-level tensors.
                sub_m = torch.from_numpy(inst_m[lo:hi]).to(dev)
                sub_k = torch.from_numpy(inst_k[lo:hi]).to(dev)
                idx_s = torch.arange(n_sub, device=dev)
                spec_ll[sub_m, sub_k] = ev["spec_ll"][:n_sub]
                explained[sub_m, sub_k] = ev["explained"][:n_sub]
                top_mz[sub_m, sub_k] = ev["top_mz"][:n_sub]
                top_p[sub_m, sub_k] = ev["top_p"][:n_sub]
                top_valid[sub_m, sub_k] = ev["top_valid"][:n_sub]
                top_u[sub_m, sub_k] = ev["top_u"][:n_sub]
                top_e[sub_m, sub_k] = ev["top_e"][:n_sub]

                # Copy per-peak outputs (contiguous per instance in order lo..hi).
                sub_pk_lens = peak_lens[inst_m[lo:hi]]
                sub_pk_off = np.r_[0, np.cumsum(sub_pk_lens)]
                for j_loc in range(n_sub):
                    m_i = int(inst_m[lo + j_loc])
                    k_i = int(inst_k[lo + j_loc])
                    p0, p1 = int(sub_pk_off[j_loc]), int(sub_pk_off[j_loc + 1])
                    g0, g1 = int(peak_starts[m_i]), int(peak_starts[m_i] + peak_lens[m_i])
                    if p1 > p0:
                        gain[g0:g1, k_i] = ev["gain"][p0:p1]
                        resp[g0:g1, k_i] = ev["resp"][p0:p1]
                        supported[g0:g1, k_i] = ev["supported"][p0:p1]
                        dmz_ppm[g0:g1, k_i] = ev["dmz_ppm"][p0:p1]
                        u_obs[g0:g1, k_i] = ev["u_obs"][p0:p1]
                        e_obs[g0:g1, k_i] = ev["e_obs"][p0:p1]
                    if not scan_filled[m_i]:
                        scan_filled[m_i] = True
                        scan_feat[m_i] = ev["scan_feat"][j_loc]
                        ce_vals[m_i] = ev["ce_vals"][j_loc]
                        ce_known[m_i] = ev["ce_known"][j_loc]
                        scan_min_w[m_i] = ev["scan_min_w"][j_loc]
                        prec_mz[m_i] = ev["precursor_mz"][j_loc]
                        if p1 > p0:
                            peak_w[g0:g1] = ev["peak_w"][p0:p1]
                            peak_mz[g0:g1] = ev["peak_mz"][p0:p1]
                            peak_noise[g0:g1] = ev["noise"][p0:p1]
                            peak_feat[g0:g1] = ev["peak_feat"][p0:p1]

        raw_ll = spec_ll.sum(dim=0)  # (K,)
        if K == 1:
            v = raw_ll.double().cpu().numpy()
            return {
                "score": v,
                "copeland": np.zeros(1, np.float64),
                "scores_neural": np.zeros(1, np.float64),
                "ll": v,
                "raw_ll": v,
                "bag_spec_gate": 1.0,
            }

        gpeak_group = torch.from_numpy(np.repeat(np.arange(M, dtype=np.int64), peak_lens)).to(dev)
        gpeak_valid = torch.ones(P_grp, dtype=torch.bool, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.arbitrator(
                group_bag=torch.zeros(M, dtype=torch.int64, device=dev),
                group_valid=torch.ones((M, K), dtype=torch.bool, device=dev),
                group_real=torch.ones(M, dtype=torch.bool, device=dev),
                n_bags=1,
                bag_cand_valid=torch.ones((1, K), dtype=torch.bool, device=dev),
                spec_ll=spec_ll,
                explained=explained,
                scan_feat=scan_feat,
                ce_vals=ce_vals,
                ce_known=ce_known,
                scan_min_w=scan_min_w,
                prec_mz=prec_mz,
                gpeak_group=gpeak_group,
                gpeak_valid=gpeak_valid,
                gain=gain,
                resp=resp,
                supported=supported,
                dmz_ppm=dmz_ppm,
                u_obs=u_obs,
                e_obs=e_obs,
                peak_w=peak_w,
                peak_mz=peak_mz,
                peak_noise=peak_noise,
                peak_feat=peak_feat,
                top_mz=top_mz,
                top_p=top_p,
                top_valid=top_valid,
                top_u=top_u,
                top_e=top_e,
            )

        copeland = out["scores"][0].double().cpu().numpy()
        scores_neural = out["scores_neural"][0].double().cpu().numpy()
        ll_w = out["LL"][0].double().cpu().numpy()
        raw_ll_np = raw_ll.double().cpu().numpy()
        bag_gate = float(out["bag_spec_gate"][0].item()) if "bag_spec_gate" in out else 1.0
        # Scale-calibrated score across arbitrary K: mean(raw_ll) + ((K - 1) / K) * copeland.
        # At step 0, this is bit-for-bit equal to raw_ll (Forward-v4.0) for EVERY K >= 2!
        cal_score = raw_ll_np.mean() + ((K - 1.0) / K) * copeland
        return {
            "score": cal_score,
            "copeland": copeland,
            "scores_neural": scores_neural,
            "ll": ll_w,
            "raw_ll": raw_ll_np,
            "bag_spec_gate": bag_gate,
        }


def load_specduel(checkpoint_path, forward_path, device: torch.device, *, use_ema: bool = True) -> SpecDuel:
    """Load frozen Forward-v4.0 + trained SpecDuel checkpoint weights (supports both epoch/best and last.pt with EMA)."""
    from casmi.forward.model import ForwardConfig, ForwardModel
    from casmi.specworld.data import check_unsealed
    from casmi.training import EMA

    fwd_saved = torch.load(check_unsealed(forward_path), map_location="cpu", weights_only=True)
    fwd = ForwardModel(ForwardConfig(**fwd_saved["config"]["model"]))
    fwd.load_state_dict(fwd_saved["weights"], strict=True)
    sd_saved = torch.load(check_unsealed(checkpoint_path), map_location="cpu", weights_only=True)
    cfg = SpecDuelConfig(**sd_saved["cfg"])
    model = SpecDuel(fwd, cfg)
    model.extractor.adapter.load_state_dict(sd_saved["adapter"], strict=True)
    model.arbitrator.load_state_dict(sd_saved["arbitrator"], strict=True)
    model = model.to(device)
    if use_ema and "ema" in sd_saved:
        params = model.trainable_parameters()
        ema = EMA(params, decay=0.995, fused=False)
        ema.load_state_dict(sd_saved["ema"])
        with ema.applied():
            ema_vals = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, v in zip(params, ema_vals, strict=True):
                p.copy_(v)
    return model.eval()
