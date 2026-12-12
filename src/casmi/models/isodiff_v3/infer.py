"""Fast arbitrary-K, arbitrary-M inference engine for IsoDiff-v3 (eval, SwapGuard, & Kaggle 2xT4 serving).

Runs frozen Forward-v5-10xData-ZeroCE (+ trunk-once Anchored Latent-CE) + frozen Forward-v4.5-Hybrid-DAG
+ pairwise WL structural diff + IsoDiffV3Arbitrator over Top-8 same-formula finalists, strictly FP16/BF16-safe,
zero RDKit on the hot path, and <= 2.5 GiB total peak FP16 VRAM (T4-safe!).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from casmi import batchbuf
from casmi.e2s.kpack import (
    COSTS,
    BatchOverflow,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    pack_instances,
)
from casmi.forward.data import N_PEAK_FEATURES
from casmi.isodiff_v2.graph_diff import N_PAIR_WL_FEATURES
from casmi.isodiff_v2.infer import _cap_scans_isodiff
from casmi.isodiff_v3.extractor import (
    N_LCE_HYPS,
    build_v3_scan_features,
    compute_anchored_latent_ce_gpu,
    compute_bag_pairwise_wl,
    load_forward_v5,
    load_forward_v45,
)
from casmi.isodiff_v3.model import IsoDiffV3, IsoDiffV3Config

INFER_HITS = 24
INFER_CAPS = np.array(
    [16, 512, 8192, 512, 6144, 16384, 24, 4096, 128, 32768, 65536, 32768, 131072],
    dtype=np.int64,
)
# Tight multi-bag micro-batch caps keeping peak FP16 VRAM <= 2.2 GiB on 2xT4!
BATCH_INFER_CAPS = np.array(
    [96, 2048, 16384, 2048, 12288, 40960, 96, 12288, 384, 49152, 98304, 49152, 196608],
    dtype=np.int64,
)
BATCH_MAX_BAGS = 24
BATCH_MAX_GROUPS = 128
BATCH_GPEAKS_CAP = 12288


def load_isodiff_v3(
    ckpt_path: Path,
    forward_v5_ckpt: Path,
    device: torch.device,
    *,
    forward_v45_ckpt: Path | None = None,
) -> IsoDiffV3:
    """Load trained `IsoDiffV3` weights on top of frozen Forward-v5 (+ optional Forward-v4.5)."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = state.get("config", {}).get("model", {})
    cfg = IsoDiffV3Config(**cfg_d)
    fwd5 = load_forward_v5(forward_v5_ckpt, device)
    fwd45 = None
    if cfg.use_fwd45:
        if forward_v45_ckpt is None:
            raise ValueError("IsoDiffV3 checkpoint requires forward_v45_ckpt (cfg.use_fwd45=True)")
        fwd45 = load_forward_v45(forward_v45_ckpt, device)
    model = IsoDiffV3(fwd5, fwd45, cfg).to(device).eval()
    sd = state["weights"] if "weights" in state else state["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_missing = [
        k for k in missing if not (k.startswith("extractor.forward_v5.") or k.startswith("extractor.forward_v45."))
    ]
    if bad_missing:
        raise RuntimeError(f"IsoDiffV3 checkpoint missing trainable keys: {bad_missing}")
    if unexpected:
        raise RuntimeError(f"IsoDiffV3 checkpoint had unexpected keys: {unexpected}")
    return model.eval()


class IsoDiffV3Scorer:
    """Reusable FP16/BF16-safe inference scorer for IsoDiff-v3 over Top-8 same-formula finalist bags."""

    def __init__(
        self,
        model: IsoDiffV3,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
    ):
        self.model = model.eval()
        self.device = device
        self.amp_dtype = amp_dtype if amp_dtype is not None else (
            torch.float16 if device.type == "cuda" else None
        )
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
        mol_refs: list[tuple[int, int]],
        scan_slots: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Arbitrate a single same-formula bag of K finalists against M physical scans."""
        K = len(mol_refs)
        M = len(scan_slots)
        dev = self.device
        cfg = self.model.cfg
        de = cfg.d_frag_emb
        T = cfg.top_ions

        if K <= 1 or M == 0:
            z = np.zeros(K, dtype=np.float64)
            return {
                "score": z,
                "delta_score": z,
                "raw_bilat": z,
                "raw_v45": z,
                "raw_ll": z,
                "bag_spec_gate": 0.0,
            }

        pair_diff, per_cand_form_wl, _na = compute_bag_pairwise_wl(stores, mol_refs, dev, atom_cap=cfg.atom_cap)
        A_use = pair_diff.shape[2]

        peak_lens = (packed_spectra.off[scan_slots + 1] - packed_spectra.off[scan_slots]).astype(np.int64)
        peak_starts = np.r_[0, np.cumsum(peak_lens[:-1])] if M > 1 else np.array([0], dtype=np.int64)
        P_grp = int(peak_lens.sum())

        spec_ll = torch.zeros((M, K), dtype=torch.float32, device=dev)
        bilateral_ll = torch.zeros((M, K), dtype=torch.float32, device=dev)
        bilat_5 = torch.zeros((M, K, N_LCE_HYPS), dtype=torch.float32, device=dev)
        explained = torch.zeros((M, K), dtype=torch.float32, device=dev)
        v45_spec_ll = torch.zeros((M, K), dtype=torch.float32, device=dev)
        v45_bilat_ll = torch.zeros((M, K), dtype=torch.float32, device=dev)
        v45_explained = torch.zeros((M, K), dtype=torch.float32, device=dev)

        spec_charge = torch.zeros((M,), dtype=torch.float32, device=dev)
        ce_vals = torch.zeros((M, 6), dtype=torch.float32, device=dev)
        ce_known = torch.zeros((M, 6), dtype=torch.bool, device=dev)
        has_ce_raw = torch.zeros((M,), dtype=torch.bool, device=dev)
        ce_span_raw = torch.zeros((M,), dtype=torch.float32, device=dev)
        is_stepped = torch.zeros((M,), dtype=torch.float32, device=dev)
        ce_nat_mean = torch.full((M,), 35.0, dtype=torch.float32, device=dev)
        breakdown_6 = torch.zeros((M, 6), dtype=torch.float32, device=dev)
        scan_min_w = torch.zeros((M,), dtype=torch.float32, device=dev)
        scan_conc = torch.zeros((M,), dtype=torch.float32, device=dev)
        prec_mz = torch.zeros((M,), dtype=torch.float32, device=dev)
        scan_filled = np.zeros(M, dtype=bool)

        gain = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        resp = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        supported = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        dmz_ppm = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        v45_gain = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        v45_resp = torch.zeros((P_grp, K), dtype=torch.float32, device=dev)
        u_obs_pair = torch.zeros((P_grp, K, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
        e_obs = torch.zeros((P_grp, K, de), dtype=torch.float32, device=dev)
        peak_w = torch.zeros((P_grp,), dtype=torch.float32, device=dev)
        peak_keep = torch.zeros((P_grp,), dtype=torch.bool, device=dev)
        peak_mz = torch.zeros((P_grp,), dtype=torch.float32, device=dev)
        peak_noise = torch.zeros((P_grp,), dtype=torch.float32, device=dev)
        peak_feat = torch.zeros((P_grp, N_PEAK_FEATURES), dtype=torch.float32, device=dev)

        top_mz = torch.zeros((M, K, T), dtype=torch.float64, device=dev)
        top_p = torch.zeros((M, K, T), dtype=torch.float32, device=dev)
        top_valid = torch.zeros((M, K, T), dtype=torch.bool, device=dev)
        top_u_pair = torch.zeros((M, K, T, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
        top_e = torch.zeros((M, K, T, de), dtype=torch.float32, device=dev)

        cand_atom_h = torch.zeros((K, A_use, de), dtype=torch.float32, device=dev)
        cand_atom_filled = np.zeros(K, dtype=bool)

        by_store: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for k, (si, mr) in enumerate(mol_refs):
            by_store[si].append((k, mr))

        for si, items in by_store.items():
            st = stores[si]
            ks = np.array([k for k, _ in items], dtype=np.int64)
            mrs = np.array([mr for _, mr in items], dtype=np.int64)
            n_k = len(ks)
            inst_k = np.repeat(ks, M)
            inst_mr = np.repeat(mrs, M)
            inst_m = np.tile(np.arange(M, dtype=np.int64), n_k)
            inst_sc = np.tile(scan_slots, n_k)

            costs = Costs.of(st, packed_spectra, inst_mr, inst_sc)
            single_max = np.r_[costs.mol.max(0), costs.spec.max(0), costs.inst.max(0)]
            caps = np.maximum(
                INFER_CAPS,
                single_max + np.array([4, 256, 4096, 256, 2048, 8192, 4, 2048, 8, 8192, 16384, 8192, 65536]),
            )
            rshape, coll, (layout, size) = self._get_collator(st, packed_spectra, caps)
            ends = pack_instances(costs, rshape)

            for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
                lo, hi = int(lo), int(hi)
                n_sub = hi - lo
                buf = torch.empty(size, dtype=torch.uint8)
                coll(inst_mr[lo:hi], inst_sc[lo:hi], out=buf.numpy())
                views = batchbuf.views(buf.to(dev, non_blocking=True), layout)

                row_chunks = [per_cand_form_wl[int(inst_k[idx])] for idx in range(lo, hi)]
                cat_wl = torch.cat(row_chunks, dim=0)
                row_wl = torch.zeros((rshape.item_rows, K, N_PAIR_WL_FEATURES), dtype=torch.float32, device=dev)
                row_wl[: cat_wl.shape[0]] = cat_wl

                with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=(self.amp_dtype is not None)):
                    ev = self.model.extractor(views, rshape, INFER_HITS, row_pair_wl=row_wl, with_embeddings=True)

                sub_m = torch.from_numpy(inst_m[lo:hi]).to(dev)
                sub_k = torch.from_numpy(inst_k[lo:hi]).to(dev)
                spec_ll[sub_m, sub_k] = ev["spec_ll"][:n_sub]
                bilateral_ll[sub_m, sub_k] = ev["bilateral_ll"][:n_sub]
                bilat_5[sub_m, sub_k] = ev["bilat_5"][:n_sub]
                explained[sub_m, sub_k] = ev["explained"][:n_sub]
                v45_spec_ll[sub_m, sub_k] = ev["v45_spec_ll"][:n_sub]
                v45_bilat_ll[sub_m, sub_k] = ev["v45_bilat_ll"][:n_sub]
                v45_explained[sub_m, sub_k] = ev["v45_explained"][:n_sub]
                top_mz[sub_m, sub_k] = ev["top_mz"][:n_sub]
                top_p[sub_m, sub_k] = ev["top_p"][:n_sub]
                top_valid[sub_m, sub_k] = ev["top_valid"][:n_sub]
                top_u_pair[sub_m, sub_k] = ev["top_u_pair"][:n_sub]
                top_e[sub_m, sub_k] = ev["top_e"][:n_sub].float()

                if ev["atom_h_tok"] is not None:
                    is_atom = ev["tok_kind"] == 2
                    atom_pos = torch.nonzero(is_atom, as_tuple=False).squeeze(-1)
                    if atom_pos.numel() > 0:
                        t_mols = ev["tok_mol"][atom_pos]
                        ah = ev["atom_h_tok"][atom_pos].float()
                        chunk_inst_mol = (views["i_mol"] if "i_mol" in views else views["inst_mol"])[:n_sub].long().cpu().numpy()
                        for j_loc in range(n_sub):
                            k_i = int(inst_k[lo + j_loc])
                            if not cand_atom_filled[k_i]:
                                m_id = int(chunk_inst_mol[j_loc])
                                sel = torch.nonzero(t_mols == m_id, as_tuple=False).squeeze(-1)
                                use_n = min(int(sel.numel()), A_use)
                                if use_n > 0:
                                    cand_atom_h[k_i, :use_n] = ah[sel[:use_n]]
                                cand_atom_filled[k_i] = True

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
                        v45_gain[g0:g1, k_i] = ev["v45_gain"][p0:p1]
                        v45_resp[g0:g1, k_i] = ev["v45_resp"][p0:p1]
                        u_obs_pair[g0:g1, k_i] = ev["u_obs_pair"][p0:p1]
                        e_obs[g0:g1, k_i] = ev["e_obs"][p0:p1].float()
                    if not scan_filled[m_i]:
                        scan_filled[m_i] = True
                        spec_charge[m_i] = ev["spec_charge"][j_loc]
                        ce_vals[m_i] = ev["ce_vals"][j_loc]
                        ce_known[m_i] = ev["ce_known"][j_loc]
                        has_ce_raw[m_i] = ev["has_ce_raw"][j_loc]
                        ce_span_raw[m_i] = ev["ce_span_raw"][j_loc]
                        is_stepped[m_i] = ev["is_stepped"][j_loc]
                        ce_nat_mean[m_i] = ev["ce_nat_mean"][j_loc]
                        breakdown_6[m_i] = ev["breakdown_6"][j_loc]
                        scan_min_w[m_i] = ev["scan_min_w"][j_loc]
                        scan_conc[m_i] = ev["scan_conc"][j_loc]
                        prec_mz[m_i] = ev["precursor_mz"][j_loc]
                        if p1 > p0:
                            peak_w[g0:g1] = ev["peak_w"][p0:p1]
                            peak_keep[g0:g1] = ev["peak_keep"][p0:p1]
                            peak_mz[g0:g1] = ev["peak_mz"][p0:p1]
                            peak_noise[g0:g1] = ev["noise"][p0:p1]
                            peak_feat[g0:g1] = ev["peak_feat"][p0:p1]

        group_valid = torch.ones((M, K), dtype=torch.bool, device=dev)
        lce = compute_anchored_latent_ce_gpu(
            bilat_5,
            group_valid,
            has_ce_raw,
            ce_nat_mean,
            p_native_ce=cfg.lce_p_native_ce,
            p_native_nan=cfg.lce_p_native_nan,
            beta=cfg.lce_beta,
        )
        scan_feat = build_v3_scan_features(
            ce_eff_post=lce["ce_eff_post"],
            ce_nat_mean=ce_nat_mean,
            q_ge=lce["q_ge"],
            q_ent=lce["q_ent"],
            ce_std_post=lce["ce_std_post"],
            has_ce_raw=has_ce_raw,
            ce_span_raw=ce_span_raw,
            is_stepped=is_stepped,
            spec_charge=spec_charge,
            prec_mz=prec_mz,
            scan_min_w=scan_min_w,
            scan_conc=scan_conc,
            breakdown_6=breakdown_6,
        )

        w_atom = pair_diff[..., 1:].mean(dim=-1)
        w_sum = w_atom.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        sub_diff_emb = (torch.einsum("ija,iad->ijd", w_atom, cand_atom_h) / w_sum)[None]
        n_a_est = (cand_atom_h.abs().sum(dim=-1) > 0).float().sum(dim=-1).clamp_min(1.0)
        sub_diff_frac = (pair_diff.sum(dim=2) / n_a_est[:, None, None])[None]

        gpeak_group = torch.from_numpy(np.repeat(np.arange(M, dtype=np.int64), peak_lens)).to(dev)
        with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=(self.amp_dtype is not None)):
            out = self.model.arbitrator(
                group_bag=torch.zeros(M, dtype=torch.int64, device=dev),
                group_valid=group_valid,
                group_real=torch.ones(M, dtype=torch.bool, device=dev),
                n_bags=1,
                bag_cand_valid=torch.ones((1, K), dtype=torch.bool, device=dev),
                spec_ll=spec_ll,
                bilateral_ll=bilateral_ll,
                lce_bilat=lce["lce_bilat"],
                lce_resid=lce["lce_resid"],
                explained=explained,
                v45_spec_ll=v45_spec_ll,
                v45_bilat_ll=v45_bilat_ll,
                v45_explained=v45_explained,
                spec_charge=spec_charge,
                scan_feat=scan_feat,
                ce_vals=ce_vals,
                ce_known=ce_known,
                has_ce_raw=has_ce_raw,
                ce_nat_mean=ce_nat_mean,
                q_ge=lce["q_ge"],
                q_ent=lce["q_ent"],
                scan_min_w=scan_min_w,
                prec_mz=prec_mz,
                gpeak_group=gpeak_group,
                gpeak_valid=peak_keep,
                gain=gain,
                resp=resp,
                supported=supported,
                dmz_ppm=dmz_ppm,
                v45_gain=v45_gain,
                v45_resp=v45_resp,
                u_obs_pair=u_obs_pair,
                e_obs=e_obs,
                peak_w=peak_w,
                peak_mz=peak_mz,
                peak_noise=peak_noise,
                peak_feat=peak_feat,
                top_mz=top_mz,
                top_p=top_p,
                top_valid=top_valid,
                top_u_pair=top_u_pair,
                top_e=top_e,
                sub_diff_emb=sub_diff_emb,
                sub_diff_frac=sub_diff_frac,
            )

        return {
            "score": out["scores"][0].double().cpu().numpy(),
            "delta_score": out["delta_score"][0].double().cpu().numpy(),
            "raw_bilat": lce["lce_bilat"].sum(dim=0).double().cpu().numpy(),
            "raw_v45": v45_bilat_ll.sum(dim=0).double().cpu().numpy(),
            "raw_ll": spec_ll.sum(dim=0).double().cpu().numpy(),
            "bag_spec_gate": float(out["bag_spec_gate"][0].item()),
        }

    @torch.inference_mode()
    def score_bags(
        self,
        store: PackedStore,
        packed_spectra: PackedSpectra,
        bag_mol_rows: list[np.ndarray],
        bag_scan_slots: list[np.ndarray],
        *,
        max_width: int = 8,
    ) -> list[dict[str, np.ndarray]]:
        """Fast micro-batched multi-bag FP16/BF16 inference (~8-16 Top-8 bags per GPU pass)."""
        n_bags = len(bag_mol_rows)
        results: list[dict[str, np.ndarray] | None] = [None] * n_bags
        dev = self.device

        rshape, coll, (layout, size) = self._get_collator(store, packed_spectra, BATCH_INFER_CAPS)
        pk_lens = (packed_spectra.off[1:] - packed_spectra.off[:-1]).astype(np.int64)
        cap_15 = np.r_[BATCH_INFER_CAPS, BATCH_MAX_GROUPS, BATCH_GPEAKS_CAP].astype(np.int64)
        pack_cap = (cap_15 * 0.90).astype(np.int64)

        def _bag_cost(mrs: np.ndarray, scs: np.ndarray) -> np.ndarray:
            k = len(mrs)
            m = len(scs)
            a = int((store.atom_off[mrs + 1] - store.atom_off[mrs]).sum())
            f = int((store.frag_off[mrs + 1] - store.frag_off[mrs]).sum())
            b = int((store.bond_off[mrs + 1] - store.bond_off[mrs]).sum())
            u = int((store.formula_off[mrs + 1] - store.formula_off[mrs]).sum())
            c = int(((store.atom_off[mrs + 1] - store.atom_off[mrs]) ** 2).sum())
            sp = int(pk_lens[scs].sum())
            return np.array(
                [k, a + k, f, b, u, c, m, sp, k * m, u * m, f * m, sp * k, sp * k * 12, m, sp],
                dtype=np.int64,
            )

        batchable: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for idx, (mrs, scs) in enumerate(zip(bag_mol_rows, bag_scan_slots, strict=True)):
            k, m = len(mrs), len(scs)
            if k < 2 or m == 0:
                z = np.zeros(k, dtype=np.float64)
                results[idx] = {
                    "score": z,
                    "delta_score": z,
                    "raw_bilat": z,
                    "raw_v45": z,
                    "raw_ll": z,
                    "bag_spec_gate": 0.0,
                }
                continue
            bc = _bag_cost(mrs, scs)
            if k > max_width or np.any(bc > pack_cap):
                results[idx] = self.score_bag([store], packed_spectra, [(0, int(r)) for r in mrs.tolist()], scs)
            else:
                batchable.append((idx, mrs, scs, bc))

        if not batchable:
            return results  # type: ignore[return-value]

        chunks: list[list[tuple[int, np.ndarray, np.ndarray]]] = []
        cur: list[tuple[int, np.ndarray, np.ndarray]] = []
        used = np.zeros(15, dtype=np.int64)
        for idx, mrs, scs, bc in batchable:
            if cur and (len(cur) >= BATCH_MAX_BAGS or np.any(used + bc > pack_cap)):
                chunks.append(cur)
                cur = []
                used[:] = 0
            cur.append((idx, mrs, scs))
            used += bc
        if cur:
            chunks.append(cur)

        buf = torch.empty(size, dtype=torch.uint8, pin_memory=(dev.type == "cuda"))
        host = buf.numpy()
        K = max_width

        for ch in chunks:
            B_c = len(ch)
            mols_l, scans_l, i_own_l, i_cand_l, i_grp_l, g_bag_l = [], [], [], [], [], []
            g_idx = 0
            for b_loc, (_, mrs, scs) in enumerate(ch):
                for s in scs.tolist():
                    g_bag_l.append(b_loc)
                    for c_i, mr in enumerate(mrs.tolist()):
                        mols_l.append(mr)
                        scans_l.append(s)
                        i_own_l.append(b_loc)
                        i_cand_l.append(c_i)
                        i_grp_l.append(g_idx)
                    g_idx += 1
            mol_arr = np.asarray(mols_l, dtype=np.int64)
            scan_arr = np.asarray(scans_l, dtype=np.int64)
            n_inst = len(mol_arr)
            n_grp = len(g_bag_l)

            try:
                coll(mol_arr, scan_arr, out=host)
            except BatchOverflow:
                for idx, mrs, scs in ch:
                    results[idx] = self.score_bag(
                        [store], packed_spectra, [(0, int(r)) for r in mrs.tolist()], scs
                    )
                continue

            host_views = batchbuf.views(host, layout)
            i_mol_coll = host_views["i_mol"][:n_inst]
            i_spec_coll = host_views["i_spec"][:n_inst]

            i_own_np = np.asarray(i_own_l, dtype=np.int64)
            i_cand_np = np.asarray(i_cand_l, dtype=np.int64)
            i_grp_np = np.asarray(i_grp_l, dtype=np.int64)

            bag_mols_np = np.full((B_c, K), -1, dtype=np.int64)
            bag_valid_np = np.zeros((B_c, K), dtype=bool)
            bag_mols_np[i_own_np, i_cand_np] = i_mol_coll
            for b_loc, (_, mrs, _) in enumerate(ch):
                bag_valid_np[b_loc, : len(mrs)] = True

            S_cap = rshape.spectra
            inst_owner = np.zeros(S_cap, dtype=np.int64)
            inst_cand = np.zeros(S_cap, dtype=np.int64)
            inst_group = np.full(S_cap, n_grp, dtype=np.int64)
            inst_owner[:n_inst] = i_own_np
            inst_cand[:n_inst] = i_cand_np
            inst_group[:n_inst] = i_grp_np

            g_spec_np = np.zeros(n_grp, dtype=np.int64)
            g_spec_np[i_grp_np] = i_spec_coll

            dev_buf = buf.to(dev, non_blocking=True)
            views = batchbuf.views(dev_buf, layout)
            bag_mols_t = torch.from_numpy(bag_mols_np).to(dev)
            bag_valid_t = torch.from_numpy(bag_valid_np).to(dev)
            inst_owner_t = torch.from_numpy(inst_owner).to(dev)
            inst_cand_t = torch.from_numpy(inst_cand).to(dev)
            inst_group_t = torch.from_numpy(inst_group).to(dev)
            group_bag_t = torch.from_numpy(np.asarray(g_bag_l, dtype=np.int64)).to(dev)
            group_spec_t = torch.from_numpy(g_spec_np).to(dev)
            group_real_t = torch.ones(n_grp, dtype=torch.bool, device=dev)

            with torch.autocast(dev.type, dtype=self.amp_dtype, enabled=(self.amp_dtype is not None)):
                out = self.model.forward_ragged(
                    views,
                    rshape,
                    INFER_HITS,
                    bag_mols=bag_mols_t,
                    bag_valid=bag_valid_t,
                    inst_owner=inst_owner_t,
                    inst_cand=inst_cand_t,
                    inst_group=inst_group_t,
                    group_bag=group_bag_t,
                    group_spec=group_spec_t,
                    group_real=group_real_t,
                    bag_cand_valid=bag_valid_t,
                    gpeaks_cap=BATCH_GPEAKS_CAP,
                )

            sc_np = out["scores"].double().cpu().numpy()
            dl_np = out["delta_score"].double().cpu().numpy()
            ll_np = out["LL"].double().cpu().numpy()
            v45_np = out["LL_v45"].double().cpu().numpy()
            gt_np = out["bag_spec_gate"].double().cpu().numpy()
            for b_loc, (idx, mrs, _) in enumerate(ch):
                k = len(mrs)
                results[idx] = {
                    "score": sc_np[b_loc, :k],
                    "delta_score": dl_np[b_loc, :k],
                    "raw_bilat": ll_np[b_loc, :k],
                    "raw_v45": v45_np[b_loc, :k],
                    "raw_ll": ll_np[b_loc, :k],
                    "bag_spec_gate": float(gt_np[b_loc]),
                }

        return results  # type: ignore[return-value]


def score_isodiff_v3_top8_live(
    top8_df,
    pack_queries,
    query_store_dir: Path,
    isodiff_ckpt: Path,
    forward_v5_ckpt: Path,
    device: torch.device,
    work_dir: Path,
    *,
    forward_v45_ckpt: Path | None = None,
    workers: int = 4,
    max_scans: int = 16,
    max_width: int = 8,
    force_fp16: bool = True,
):
    """Live Kaggle FP16 Top-8 same-formula finalist scoring via `IsoDiffV3Scorer.score_bags`."""
    import gc
    import time

    import polars as pl

    from casmi.specduel.infer import build_full_spectra
    from casmi.spectra import SpectrumStore
    from casmi.specworld.data import check_unsealed
    from casmi.v10_native.serve import pack_v10_native_candidates

    t0 = time.monotonic()
    empty_out = pl.DataFrame(
        {
            "qid": pl.Series([], dtype=pl.Int64),
            "metric_key": pl.Series([], dtype=pl.String),
            "iso_delta": pl.Series([], dtype=pl.Float64),
            "iso_gate": pl.Series([], dtype=pl.Float64),
            "iso_score": pl.Series([], dtype=pl.Float64),
            "iso_bilat": pl.Series([], dtype=pl.Float64),
            "iso_v45": pl.Series([], dtype=pl.Float64),
        }
    )
    if top8_df.is_empty():
        return empty_out, {"enabled": True, "bags_scored": 0, "rows_scored": 0, "nan_count": 0, "wall_s": 0.0}

    work_dir.mkdir(parents=True, exist_ok=True)
    key_col = "metric_key" if "metric_key" in top8_df.columns else "ik14"
    clean = (
        top8_df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col(key_col).cast(pl.String).alias("metric_key"),
            pl.col("smiles").cast(pl.String),
        )
        .filter(pl.col("smiles").is_not_null() & (pl.col("smiles").str.len_chars() > 0))
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
    )
    if clean.is_empty():
        return empty_out, {"enabled": True, "bags_scored": 0, "rows_scored": 0, "nan_count": 0, "wall_s": round(time.monotonic() - t0, 2)}

    packed_dir = work_dir / "packed"
    mat_df, pack_stats = pack_v10_native_candidates(clean, packed_dir, workers=workers)
    if mat_df.is_empty():
        return empty_out, {"enabled": True, "bags_scored": 0, "rows_scored": 0, "nan_count": 0, "wall_s": round(time.monotonic() - t0, 2)}

    raw_store = SpectrumStore(check_unsealed(query_store_dir))
    q_to_sps = {
        int(q): [int(s) for s in (sps or ())]
        for q, sps in pack_queries.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows()
    }
    qids_present = sorted(int(q) for q in mat_df["qid"].unique().to_list())
    q_scans = {q: _cap_scans_isodiff(q_to_sps.get(q, []), raw_store, max_scans=max_scans) for q in qids_present}
    unique_scans = np.array(sorted({s for sc in q_scans.values() for s in sc}), dtype=np.int64)
    if len(unique_scans) == 0:
        return empty_out, {"enabled": True, "bags_scored": 0, "rows_scored": 0, "nan_count": 0, "wall_s": round(time.monotonic() - t0, 2)}

    packed_spectra = build_full_spectra(raw_store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}
    store = PackedStore(packed_dir)

    mat_idx = mat_df.with_row_index("__rid")
    n_rows = mat_idx.height
    iso_score = np.full(n_rows, np.nan, dtype=np.float64)
    iso_delta = np.full(n_rows, np.nan, dtype=np.float64)
    iso_bilat = np.full(n_rows, np.nan, dtype=np.float64)
    iso_v45 = np.full(n_rows, np.nan, dtype=np.float64)
    iso_gate = np.full(n_rows, np.nan, dtype=np.float64)

    bag_rids, bag_mrs, bag_scs = [], [], []
    for (qid,), grp in mat_idx.group_by("qid", maintain_order=True):
        q = int(qid)
        sps = q_scans.get(q, [])
        if not sps:
            continue
        rids = grp["__rid"].to_numpy()
        mrs = grp["row"].to_numpy().astype(np.int64)
        ok = mrs >= 0
        if int(ok.sum()) < 2:
            continue
        bag_rids.append(rids[ok])
        bag_mrs.append(mrs[ok])
        bag_scs.append(np.array([scan_to_slot[s] for s in sps], dtype=np.int64))

    if not bag_rids:
        return empty_out, {"enabled": True, "bags_scored": 0, "rows_scored": 0, "nan_count": 0, "wall_s": round(time.monotonic() - t0, 2)}

    amp_dt = (torch.float16 if force_fp16 else torch.bfloat16) if device.type == "cuda" else None
    model = None
    scorer = None
    peak_vram = 0.0
    t_gpu = time.monotonic()
    try:
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.empty(0, device=device)
                torch.cuda.reset_peak_memory_stats(device)
        model = load_isodiff_v3(
            check_unsealed(isodiff_ckpt),
            check_unsealed(forward_v5_ckpt),
            device,
            forward_v45_ckpt=check_unsealed(forward_v45_ckpt) if forward_v45_ckpt is not None else None,
        )
        scorer = IsoDiffV3Scorer(model, device, amp_dtype=amp_dt)
        bag_results = scorer.score_bags(store, packed_spectra, bag_mrs, bag_scs, max_width=max_width)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3)
    finally:
        if scorer is not None:
            del scorer
        if model is not None:
            del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    gpu_s = round(time.monotonic() - t_gpu, 2)

    attempted = np.zeros(mat_idx.height, dtype=bool)
    for rids, res in zip(bag_rids, bag_results, strict=True):
        iso_score[rids] = res["score"]
        iso_delta[rids] = res["delta_score"]
        iso_bilat[rids] = res["raw_bilat"]
        iso_v45[rids] = res["raw_v45"]
        iso_gate[rids] = res["bag_spec_gate"]
        attempted[rids] = True

    scored_df = (
        mat_idx.select("qid", "metric_key")
        .with_columns(
            pl.Series("iso_delta", iso_delta, dtype=pl.Float64),
            pl.Series("iso_gate", iso_gate, dtype=pl.Float64),
            pl.Series("iso_score", iso_score, dtype=pl.Float64),
            pl.Series("iso_bilat", iso_bilat, dtype=pl.Float64),
            pl.Series("iso_v45", iso_v45, dtype=pl.Float64),
        )
        .filter(pl.Series(attempted))
    )
    rows_attempted = int(attempted.sum())
    tel = {
        "enabled": True,
        "ckpt": str(isodiff_ckpt),
        "bags_scored": len(bag_rids),
        "rows_scored": int(scored_df.height),
        "nan_count": int(sum((~np.isfinite(arr[attempted])).sum() for arr in (iso_score, iso_delta, iso_bilat, iso_v45, iso_gate))),
        "mean_gate": round(float(np.mean(iso_gate[attempted])), 4) if rows_attempted > 0 else 0.0,
        "peak_vram_gib": peak_vram,
        "gpu_s": gpu_s,
        "pack_s": pack_stats.get("pack_s", 0.0),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    return scored_df, tel


__all__ = ["IsoDiffV3Scorer", "load_isodiff_v3", "score_isodiff_v3_top8_live"]
