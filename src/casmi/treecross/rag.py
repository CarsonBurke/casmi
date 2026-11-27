"""Thin copy-closed spectral-library RAG adapter (`TreeCross-v6b`) reusing certified v3 `LibrarySidecar` & `LibraryDonorReadout`."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from casmi.isoformer.library import (
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryDonorReadout,
    LibraryEvidence,
    LibraryReadoutOut,
)
from casmi.isoformer.library_data import LibrarySidecar, _lookup


def assemble_sidecar_for_treecross(
    sidecar: LibrarySidecar,
    bag_ids: np.ndarray,
    cand_rows: np.ndarray,
    peak_sid: np.ndarray,
    peak_local_pos: np.ndarray,
    peak_valid: np.ndarray,
) -> LibraryEvidence:
    """Assemble certified `LibraryEvidence` directly from a v3 `LibrarySidecar` in TreeCross batch layout.

    Parameters
    ----------
    bag_ids : (B,) int64 native bag IDs (`-1` for padded bags)
    cand_rows : (B, C) int64 native candidate row IDs (`-1` for padded candidates)
    peak_sid : (B, P) int64 physical acquisition row IDs matching `sidecar.scan_keys` (`-1` for padded peaks)
    peak_local_pos : (B, P) int64 local peak index inside each physical scan (`-1` for padded peaks)
    peak_valid : (B, P) bool active peak mask
    """
    bag_ids = np.asarray(bag_ids, dtype=np.int64)
    cand_rows = np.asarray(cand_rows, dtype=np.int64)
    peak_sid = np.asarray(peak_sid, dtype=np.int64)
    peak_local_pos = np.asarray(peak_local_pos, dtype=np.int64)
    peak_valid = np.asarray(peak_valid, dtype=bool)

    B, C = cand_rows.shape
    P = peak_valid.shape[1]
    R = int(sidecar.donor.shape[1])
    R_peak = int(sidecar.peak.shape[1])

    peak_arr = np.zeros((B, P, R_peak, PEAK_FEATURES), dtype=sidecar.peak.dtype)
    pv_arr = np.zeros((B, P, R_peak), dtype=bool)
    direct_arr = np.zeros((B, P, R_peak), dtype=bool)
    donor_arr = np.zeros((B, R, DONOR_FEATURES), dtype=sidecar.donor.dtype)
    pair_arr = np.zeros((B, C, R, PAIR_FEATURES), dtype=sidecar.pair.dtype)
    same_key_arr = np.zeros((B, C, R), dtype=bool)
    donor_valid_arr = np.zeros((B, R), dtype=bool) if sidecar.donor_present is not None else None
    flash_arr = np.zeros((B, R), dtype=sidecar.flash_entropy.dtype) if sidecar.flash_entropy is not None else None
    same_mk_arr = np.zeros((B, C, R), dtype=bool) if sidecar.same_metric_key is not None else None

    active = bag_ids >= 0
    if active.any():
        b_idx, _ = _lookup(sidecar.bag_ids.reshape(-1, 1), bag_ids[active, None], required="bag")
        donor_arr[active] = sidecar.donor[b_idx]
        if donor_valid_arr is not None and sidecar.donor_present is not None:
            donor_valid_arr[active] = sidecar.donor_present[b_idx]
        if flash_arr is not None and sidecar.flash_entropy is not None:
            flash_arr[active] = sidecar.flash_entropy[b_idx]

    cb, ck = np.nonzero(cand_rows >= 0)
    if len(cb) > 0:
        c_idx, _ = _lookup(sidecar.candidate_keys, np.column_stack((bag_ids[cb], cand_rows[cb, ck])), required="candidate")
        pair_arr[cb, ck] = sidecar.pair[c_idx]
        same_key_arr[cb, ck] = sidecar.same_key[c_idx]
        if same_mk_arr is not None and sidecar.same_metric_key is not None:
            same_mk_arr[cb, ck] = sidecar.same_metric_key[c_idx]

    pb, pp = np.nonzero(peak_valid & (peak_sid >= 0) & (peak_local_pos >= 0))
    if len(pb) > 0:
        scan_q = np.column_stack((bag_ids[pb], peak_sid[pb, pp]))
        # Authorize every referenced physical acquisition against the signed sidecar manifest!
        _lookup(sidecar.scan_keys, scan_q, required="query scan")
        p_idx, hit = _lookup(sidecar.peak_keys, np.column_stack((scan_q, peak_local_pos[pb, pp])))
        if hit.any():
            ob, op, idx = pb[hit], pp[hit], p_idx[hit]
            peak_arr[ob, op] = sidecar.peak[idx]
            pv_arr[ob, op] = sidecar.peak_valid[idx]
            direct_arr[ob, op] = sidecar.direct[idx]

    return LibraryEvidence(
        peak=torch.from_numpy(peak_arr),
        peak_valid=torch.from_numpy(pv_arr),
        direct=torch.from_numpy(direct_arr),
        donor=torch.from_numpy(donor_arr),
        pair=torch.from_numpy(pair_arr),
        same_key=torch.from_numpy(same_key_arr),
        donor_valid=torch.from_numpy(donor_valid_arr) if donor_valid_arr is not None else None,
        flash_entropy=torch.from_numpy(flash_arr) if flash_arr is not None else None,
        same_metric_key=torch.from_numpy(same_mk_arr) if same_mk_arr is not None else None,
    )


def compute_rag_aux_loss(
    lib_out: LibraryReadoutOut | None,
    readout: LibraryDonorReadout | None,
    elig: torch.Tensor,
    truth_slot: torch.Tensor,
    valid_q: torch.Tensor,
) -> torch.Tensor:
    """Compute decoupled analog + exact auxiliary ranking CE (`lib_aux_ce`) matching `isoformer`."""
    zero = elig.new_zeros((), dtype=torch.float32)
    if lib_out is None or readout is None or lib_out.s_analog is None or lib_out.s_exact is None:
        return zero
    loss = zero
    if lib_out.has_analog is not None and readout.log_tau_analog is not None:
        ok_a = valid_q & lib_out.has_analog
        if ok_a.any():
            tau_a = torch.exp(readout.log_tau_analog.float().clamp(-2.0, 3.0))
            logits_a = (tau_a * lib_out.s_analog.float()).masked_fill(~elig, -1e9)
            ce_a = F.cross_entropy(logits_a, truth_slot, reduction="none")
            loss = loss + (ce_a * ok_a.float()).sum() / ok_a.float().sum().clamp(min=1.0)
    if lib_out.has_exact is not None and readout.log_tau_exact is not None:
        ok_e = valid_q & lib_out.has_exact
        if ok_e.any():
            tau_e = torch.exp(readout.log_tau_exact.float().clamp(-2.0, 3.0))
            logits_e = (tau_e * lib_out.s_exact.float()).masked_fill(~elig, -1e9)
            ce_e = F.cross_entropy(logits_e, truth_slot, reduction="none")
            loss = loss + (ce_e * ok_e.float()).sum() / ok_e.float().sum().clamp(min=1.0)
    return loss
