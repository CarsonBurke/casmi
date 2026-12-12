"""Fast arbitrary-K (`K=8` or `K=16`) FP16/BF16-safe inference engine for `IsoDiff-v3-Fwd6v2`.

Runs 100% H2-alias-clean frozen `Forward-v6b-v2-AliasClean` (+ trunk-once Anchored Latent-CE)
+ `IsoDiffV3Fwd6v2Arbitrator` over Top-K same-formula/same-precursor finalist bags, with:
  - Zero RDKit on the hot path
  - Micro-batched multi-bag packing (`<= 2.0 GiB` peak FP16 VRAM, `2xT4`-safe)
  - Fail-closed provenance verification of `Forward-v6b-v2` checkpoint SHA-256 & H2 audit
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from casmi import batchbuf
from casmi.e2s.kpack import (
    COSTS,
    BatchOverflow,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
)
from casmi.forward.data import N_PEAK_FEATURES
from casmi.isodiff_v3.fwd6v2 import (
    EXPECTED_FWD6V2_CKPT_SHA256,
    IsoDiffV3Fwd6v2,
    IsoDiffV3Fwd6v2Config,
    load_verified_fwd6v2,
)

INFER_HITS = 24
INFER_CAPS = np.array(
    [32, 1024, 16384, 1024, 12288, 32768, 48, 8192, 256, 65536, 131072, 65536, 262144],
    dtype=np.int64,
)
# Tight multi-bag micro-batch caps keeping peak FP16 VRAM <= 2.0 GiB on 2xT4!
BATCH_INFER_CAPS = np.array(
    [128, 2560, 24576, 2560, 16384, 49152, 128, 16384, 512, 65536, 131072, 65536, 262144],
    dtype=np.int64,
)
BATCH_MAX_BAGS = 24


def select_isodiff_scans(
    sps: list[int],
    raw_store: Any,
    max_scans: int = 16,
    *,
    _npk: np.ndarray | None = None,
    _modes: np.ndarray | None = None,
) -> list[int]:
    """Select up to `max_scans` valid non-empty scans matching `eval_isodiff_v2.py:_cap_scans` verbatim.

    Filters empty (`n_peaks == 0`) and out-of-range scan IDs BEFORE applying the `max_scans` cap
    so an empty/invalid scan never consumes a slot of the 16-scan budget.
    """
    npk = np.diff(raw_store.peak_off) if _npk is None else _npk
    n_store = len(raw_store)
    uniq = list(dict.fromkeys(int(s) for s in sps if 0 <= int(s) < n_store and npk[int(s)] > 0))
    if len(uniq) <= max_scans:
        return uniq
    modes = (
        np.array([1 if str(m).lower().startswith("pos") else -1 for m in raw_store.meta["mode"].to_list()], dtype=np.int8)
        if _modes is None
        else _modes
    )
    ce = raw_store.ce
    keys: list[tuple[int, int, float, int, int]] = []
    for s in uniq:
        cr = np.atleast_1d(ce[s])
        fin = cr[np.isfinite(cr) & (cr > 0.0)]
        mce = float(fin.mean()) if len(fin) else -1.0
        keys.append((int(modes[s]), int(raw_store.adduct_id[s]), mce, -int(npk[s]), s))
    keys.sort()
    idx = np.linspace(0, len(keys) - 1, max_scans).round().astype(int)
    return list(dict.fromkeys(keys[i][-1] for i in idx.tolist()))
BATCH_MAX_GROUPS = 128
BATCH_GPEAKS_CAP = 12288


def load_isodiff_v3_fwd6v2(
    ckpt_path: Path,
    forward_v6_ckpt: Path,
    device: torch.device,
    *,
    epoch_v2_dir: Path | None = None,
    expected_fwd6_sha256: str = EXPECTED_FWD6V2_CKPT_SHA256,
) -> tuple[IsoDiffV3Fwd6v2, dict[str, Any]]:
    """Fail-closed load of `IsoDiffV3Fwd6v2` on top of verified 100% H2-alias-clean Forward-v6b-v2."""
    fwd6, prov = load_verified_fwd6v2(
        forward_v6_ckpt, device, epoch_v2_dir=epoch_v2_dir, expected_sha256=expected_fwd6_sha256
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # FAIL-CLOSED: reject any legacy/superseded checkpoint lacking wrong_scans donor embargo audit or with nonzero leaks!
    meta = state.get("meta") if isinstance(state.get("meta"), dict) else {}
    data_audit = meta.get("data_audit") if "data_audit" in meta else state.get("data_audit")
    if (
        not isinstance(data_audit, dict)
        or "n_wrong_donors_cleared" not in data_audit
        or int(data_audit.get("h2_alias_leak_check", -1)) != 0
    ):
        raise RuntimeError(
            "FAIL-CLOSED: IsoDiffV3Fwd6v2 checkpoint failed data_audit provenance check "
            f"(requires 'n_wrong_donors_cleared' and h2_alias_leak_check == 0; got {data_audit!r})"
        )
    prov["data_audit"] = data_audit
    cfg_d = state.get("config", {}).get("model", {})
    cfg = IsoDiffV3Fwd6v2Config(**cfg_d)
    model = IsoDiffV3Fwd6v2(fwd6, cfg).to(device).eval()
    sd = state["weights"] if "weights" in state else state["model"]
    # FAIL-CLOSED: never allow an IsoDiff checkpoint to overwrite SHA-256-pinned frozen Forward-v6b-v2 weights!
    forbidden_backbone = [k for k in sd if k.startswith("extractor.forward_v6.")]
    if forbidden_backbone:
        raise RuntimeError(
            f"FAIL-CLOSED: IsoDiffV3Fwd6v2 checkpoint must not contain frozen backbone keys: {forbidden_backbone[:5]}"
        )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith("extractor.forward_v6.")]
    if bad_missing:
        raise RuntimeError(f"IsoDiffV3Fwd6v2 checkpoint missing trainable keys: {bad_missing}")
    if unexpected:
        raise RuntimeError(f"IsoDiffV3Fwd6v2 checkpoint had unexpected keys: {unexpected}")
    return model.eval(), prov


class IsoDiffV3Fwd6v2Scorer:
    """Reusable FP16/BF16-safe inference scorer for `IsoDiff-v3-Fwd6v2` over arbitrary-K bags."""

    def __init__(
        self,
        model: IsoDiffV3Fwd6v2,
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
        store: PackedStore,
        packed_spectra: PackedSpectra,
        mol_rows: np.ndarray,
        scan_slots: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Score a single candidate bag (K >= 2 candidates, M >= 1 scans)."""
        K = int(len(mol_rows))
        M = int(len(scan_slots))
        if K == 0:
            z = np.zeros(0, dtype=np.float64)
            return {"scores": z, "delta_score": z, "LL": z, "gate": np.float64(0.0)}
        if M == 0 or K == 1:
            z = np.zeros(K, dtype=np.float64)
            return {"scores": z, "delta_score": z, "LL": z, "gate": np.float64(0.0)}

        mol_arr = np.repeat(mol_rows.astype(np.int64), M)
        scan_arr = np.tile(scan_slots.astype(np.int64), K)
        inst_cand = np.repeat(np.arange(K, dtype=np.int64), M)
        inst_group = np.tile(np.arange(M, dtype=np.int64), K)
        n_inst = K * M

        # Compute exact peak count for gpeaks_cap
        pk_counts = np.diff(packed_spectra.off)[scan_slots]
        gpeaks_cap = max(64, int(pk_counts.sum()) + 16)

        caps = INFER_CAPS.copy()
        for _ in range(5):
            rshape, coll, (layout, size) = self._get_collator(store, packed_spectra, caps)
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=(self.device.type == "cuda"))
            host = buf.numpy()
            try:
                coll(mol_arr, scan_arr, out=host)
                break
            except BatchOverflow:
                caps = caps * 2
        else:
            raise RuntimeError(f"IsoDiffV3Fwd6v2Scorer.score_bag overflowed caps even at {caps.tolist()}")

        views_cpu = batchbuf.views(host, layout)
        i_spec_coll = views_cpu["i_spec"][:n_inst]
        g_spec = np.zeros(M, dtype=np.int64)
        g_spec[inst_group] = i_spec_coll

        raw_gpu = batchbuf.views(buf.to(self.device, non_blocking=True), layout)
        S = int(rshape.spectra)
        io_t = torch.zeros(S, dtype=torch.long, device=self.device)
        ic_t = torch.zeros(S, dtype=torch.long, device=self.device)
        ig_t = torch.full((S,), M, dtype=torch.long, device=self.device)
        ic_t[:n_inst] = torch.from_numpy(inst_cand).to(self.device, non_blocking=True)
        ig_t[:n_inst] = torch.from_numpy(inst_group).to(self.device, non_blocking=True)

        gb_t = torch.zeros(M, dtype=torch.long, device=self.device)
        gs_t = torch.from_numpy(g_spec).to(self.device, non_blocking=True)
        gr_t = torch.ones(M, dtype=torch.bool, device=self.device)
        bv_t = torch.ones((1, K), dtype=torch.bool, device=self.device)
        bm_t = torch.zeros((1, K), dtype=torch.long, device=self.device)

        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.amp_dtype is not None)):
            out = self.model.forward_ragged(
                raw_gpu,
                rshape,
                INFER_HITS,
                bag_mols=bm_t,
                bag_valid=bv_t,
                inst_owner=io_t,
                inst_cand=ic_t,
                inst_group=ig_t,
                group_bag=gb_t,
                group_spec=gs_t,
                group_real=gr_t,
                bag_cand_valid=bv_t,
                n_bags=1,
                gpeaks_cap=gpeaks_cap,
                exact_match=True,
            )

        return {
            "scores": out["scores"][0].detach().float().cpu().numpy().astype(np.float64),
            "delta_score": out["delta_score"][0].detach().float().cpu().numpy().astype(np.float64),
            "LL": out["LL"][0].detach().float().cpu().numpy().astype(np.float64),
            "gate": float(out["bag_spec_gate"][0].detach().float().cpu().item()),
        }

    @torch.inference_mode()
    def score_bags(
        self,
        store: PackedStore,
        packed_spectra: PackedSpectra,
        bags: list[tuple[np.ndarray, np.ndarray]],
        *,
        max_k: int = 16,
    ) -> list[dict[str, np.ndarray]]:
        """Micro-batched multi-bag scoring (`<= 2.0 GiB` peak FP16 VRAM) for fast panel/T4 serving."""
        results: list[dict[str, np.ndarray] | None] = [None] * len(bags)
        pk_lens = np.diff(packed_spectra.off)

        # Group bags into micro-batches fitting within BATCH_INFER_CAPS
        cur_indices: list[int] = []
        cur_mol_list: list[np.ndarray] = []
        cur_scan_list: list[np.ndarray] = []
        cur_ic: list[np.ndarray] = []
        cur_ig: list[np.ndarray] = []
        cur_gb: list[np.ndarray] = []
        cur_ks: list[int] = []
        cur_g = 0
        cur_inst = 0
        cur_gp = 0

        def _flush():
            nonlocal cur_indices, cur_mol_list, cur_scan_list, cur_ic, cur_ig, cur_gb, cur_ks, cur_g, cur_inst, cur_gp
            if not cur_indices:
                return
            B_b = len(cur_indices)
            K_b = max(cur_ks)
            mol_arr = np.concatenate(cur_mol_list)
            scan_arr = np.concatenate(cur_scan_list)
            ic_arr = np.concatenate(cur_ic)
            ig_arr = np.concatenate(cur_ig)
            gb_arr = np.concatenate(cur_gb)
            n_inst = len(mol_arr)
            G_b = cur_g
            gpeaks_cap = max(64, cur_gp + 16)

            rshape, coll, (layout, size) = self._get_collator(store, packed_spectra, BATCH_INFER_CAPS)
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=(self.device.type == "cuda"))
            host = buf.numpy()
            try:
                coll(mol_arr, scan_arr, out=host)
            except BatchOverflow:
                # Fallback to per-bag scoring for oversized bags
                for idx in cur_indices:
                    mr, sc = bags[idx]
                    results[idx] = self.score_bag(store, packed_spectra, mr, sc)
                cur_indices, cur_mol_list, cur_scan_list, cur_ic, cur_ig, cur_gb, cur_ks = [], [], [], [], [], [], []
                cur_g = cur_inst = cur_gp = 0
                return

            views_cpu = batchbuf.views(host, layout)
            i_spec_coll = views_cpu["i_spec"][:n_inst]
            g_spec = np.zeros(G_b, dtype=np.int64)
            g_spec[ig_arr] = i_spec_coll

            raw_gpu = batchbuf.views(buf.to(self.device, non_blocking=True), layout)
            S = int(rshape.spectra)
            io_t = torch.zeros(S, dtype=torch.long, device=self.device)
            ic_t = torch.zeros(S, dtype=torch.long, device=self.device)
            ig_t = torch.full((S,), G_b, dtype=torch.long, device=self.device)
            ic_t[:n_inst] = torch.from_numpy(ic_arr).to(self.device, non_blocking=True)
            ig_t[:n_inst] = torch.from_numpy(ig_arr).to(self.device, non_blocking=True)

            gb_t = torch.from_numpy(gb_arr).to(self.device, non_blocking=True)
            gs_t = torch.from_numpy(g_spec).to(self.device, non_blocking=True)
            gr_t = torch.ones(G_b, dtype=torch.bool, device=self.device)
            bv_np = np.zeros((B_b, K_b), dtype=bool)
            for bi, kb in enumerate(cur_ks):
                bv_np[bi, :kb] = True
            bv_t = torch.from_numpy(bv_np).to(self.device, non_blocking=True)
            bm_t = torch.zeros((B_b, K_b), dtype=torch.long, device=self.device)

            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=(self.amp_dtype is not None)):
                out = self.model.forward_ragged(
                    raw_gpu,
                    rshape,
                    INFER_HITS,
                    bag_mols=bm_t,
                    bag_valid=bv_t,
                    inst_owner=io_t,
                    inst_cand=ic_t,
                    inst_group=ig_t,
                    group_bag=gb_t,
                    group_spec=gs_t,
                    group_real=gr_t,
                    bag_cand_valid=bv_t,
                    n_bags=B_b,
                    gpeaks_cap=gpeaks_cap,
                    exact_match=True,
                )

            sc_cpu = out["scores"].detach().float().cpu().numpy().astype(np.float64)
            dl_cpu = out["delta_score"].detach().float().cpu().numpy().astype(np.float64)
            ll_cpu = out["LL"].detach().float().cpu().numpy().astype(np.float64)
            gt_cpu = out["bag_spec_gate"].detach().float().cpu().numpy().astype(np.float64)

            for bi, idx in enumerate(cur_indices):
                kb = cur_ks[bi]
                results[idx] = {
                    "scores": sc_cpu[bi, :kb].copy(),
                    "delta_score": dl_cpu[bi, :kb].copy(),
                    "LL": ll_cpu[bi, :kb].copy(),
                    "gate": float(gt_cpu[bi]),
                }

            cur_indices, cur_mol_list, cur_scan_list, cur_ic, cur_ig, cur_gb, cur_ks = [], [], [], [], [], [], []
            cur_g = cur_inst = cur_gp = 0

        for idx, (mr, sc) in enumerate(bags):
            K = int(len(mr))
            M = int(len(sc))
            if K <= 1 or M == 0:
                z = np.zeros(K, dtype=np.float64)
                results[idx] = {"scores": z, "delta_score": z, "LL": z, "gate": 0.0}
                continue
            gp_add = int(pk_lens[sc].sum())
            inst_add = K * M
            if cur_indices and (
                len(cur_indices) >= BATCH_MAX_BAGS
                or cur_g + M > BATCH_MAX_GROUPS
                or cur_inst + inst_add > int(BATCH_INFER_CAPS[8]) - 8
                or cur_gp + gp_add > BATCH_GPEAKS_CAP - 32
                or (len(cur_mol_list) * max_k + K > int(BATCH_INFER_CAPS[0]) - 4)
            ):
                _flush()
            bi = len(cur_indices)
            cur_indices.append(idx)
            cur_ks.append(K)
            cur_mol_list.append(np.repeat(mr.astype(np.int64), M))
            cur_scan_list.append(np.tile(sc.astype(np.int64), K))
            cur_ic.append(np.repeat(np.arange(K, dtype=np.int64), M))
            cur_ig.append(cur_g + np.tile(np.arange(M, dtype=np.int64), K))
            cur_gb.append(np.full(M, bi, dtype=np.int64))
            cur_g += M
            cur_inst += inst_add
            cur_gp += gp_add

        _flush()
        return [r for r in results if r is not None]
