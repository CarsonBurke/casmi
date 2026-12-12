"""One ragged buffer layout for direct, prefetched and subset molecule-scan scoring.

The caller fills molecule columns from the store or slices them from an
existing host batch. Only the main thread requests pinned storage or uploads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from casmi.e2s import gpumatch
from casmi.e2s.kpack import PackedSpectra, RaggedShape, _copy_rows, first_fit, first_unique, gather_views
from casmi.forward.kinetics import peak_features as gpu_peak_features


def instance_indices(
    mol_rows: np.ndarray, scan_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """First occurrence order, with a gather index per molecule and scan."""
    rows = np.asarray(mol_rows, dtype=np.int64)
    scans = np.asarray(scan_ids, dtype=np.int64)
    if rows.ndim != 1 or rows.shape != scans.shape:
        raise ValueError("Expected one molecule row and one scan ID per instance")
    if not rows.size:
        raise ValueError("Packing requires at least 1 instance")
    return *first_unique(rows), *first_unique(scans)


def _geom_bucket(n: int, floor: int = 64) -> int:
    """Use powers of two and 1.5× midpoints to bound shape-specialized kernel variants."""
    v_i = max(int(floor), int(n))
    p = 1 << (v_i - 1).bit_length()
    half = (p >> 1) + (p >> 2)
    return half if v_i <= half else p


def plan_ragged_host_layout(
    mols: np.ndarray,
    im: np.ndarray,
    unique_sids: np.ndarray,
    isp: np.ndarray,
    na: np.ndarray,
    nb: np.ndarray,
    nu: np.ndarray,
    nf: np.ndarray,
    npk: np.ndarray,
    *,
    n_inst: int,
    edge_mult: int,
) -> tuple[RaggedShape, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Place distinct molecules once and budget instance-dependent pairs and peaks per scan."""
    nm = int(mols.shape[0])
    ns = int(unique_sids.shape[0])
    max_atoms = int(na.max()) if nm > 0 else 1
    row_len = max(64, int(1 << max(6, (max_atoms + 1).bit_length())))
    chunk_len = 64

    max_rows_cap = max(nm + 2, int(np.ceil((na + 1).sum() / max(1, row_len))) + nm)
    row, off = first_fit(na + 1, row_len, max_rows_cap)
    if (row < 0).any():
        row_len = max(row_len, max_atoms + 2)
        row, off = first_fit(na + 1, row_len, nm + 2)
    nr = int(row.max()) + 1
    row_tot = np.bincount(row, weights=nf, minlength=nr).astype(np.int64)
    row_pad = np.maximum(chunk_len, -(-row_tot // chunk_len) * chunk_len)
    n_chunks = int((row_pad // chunk_len).sum())

    order = np.lexsort((off, row))
    row_base = np.cumsum(row_pad) - row_pad
    cum = np.cumsum(nf[order]) - nf[order]
    first_of_row = np.cumsum(row_tot) - row_tot
    slot0 = np.empty(nm, dtype=np.int64)
    slot0[order] = row_base[row[order]] + cum - first_of_row[row[order]]
    chunks_per_row = row_pad // chunk_len

    tot_atoms = _geom_bucket(max(1, int(na.sum())), floor=256)
    tot_bonds = _geom_bucket(max(1, int(nb.sum())), floor=256)
    tot_formulas = _geom_bucket(max(1, int(nu.sum())), floor=256)
    tot_frags = _geom_bucket(max(1, int(nf.sum())), floor=256)
    tot_codes = _geom_bucket(max(1, int((na * na).sum())), floor=1024)
    tot_upeaks = _geom_bucket(max(1, int(npk.sum())), floor=256)
    tot_item_rows = _geom_bucket(max(1, int(nu[im].sum())) + 1, floor=1024)
    tot_pairs = _geom_bucket(max(1, int(nf[im].sum())) + 1, floor=1024)
    tot_peaks = _geom_bucket(max(1, int(npk[isp].sum())) + 1, floor=512)
    n_spectra_pad = _geom_bucket(n_inst + 1, floor=64)
    edges_cap = _geom_bucket(max(64, int(tot_peaks) * max(4, int(edge_mult))), floor=4096)

    shape = RaggedShape(
        rows=_geom_bucket(nr, floor=32),
        row_len=row_len,
        chunks=_geom_bucket(max(1, n_chunks), floor=64),
        chunk_len=chunk_len,
        mols=_geom_bucket(nm, floor=64),
        atoms=tot_atoms,
        bonds=tot_bonds,
        formulas=tot_formulas,
        frags=tot_frags,
        codes=tot_codes,
        uspectra=_geom_bucket(ns, floor=64),
        upeaks=tot_upeaks,
        spectra=n_spectra_pad,
        item_rows=tot_item_rows,
        pairs=tot_pairs,
        peaks=tot_peaks,
        edges=edges_cap,
    )
    return shape, row, off, slot0, chunks_per_row, nr, n_chunks, edges_cap


@dataclass
class InstanceBuffer:
    """Header, spectra and space for the caller's molecule gather."""

    buf_t: torch.Tensor
    shape: RaggedShape
    meta: dict[str, Any]

    @property
    def nbytes(self) -> int:
        return int(self.buf_t.numel())

    def to_device(
        self, device: torch.device
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
        buf_dev = self.buf_t.to(device, non_blocking=(device.type == "cuda"))
        raw = self.shape.views(buf_dev)
        batch, matching = gpumatch.expand(raw, self.shape)
        if "peak_feat" not in batch:
            s_peaks = raw["s_peaks"].long()
            up_spec, _, up_valid, _ = gpumatch.segments(s_peaks, int(self.shape.upeaks))
            up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
            up_feat = gpu_peak_features(
                raw["p_mz"].double(),
                raw["p_w"].float(),
                up_spec_pad,
                raw["s_pmz"].double(),
                s_peaks,
            )
            up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
            batch["peak_feat"] = up_feat[matching["peak_u"].long()]
        return batch, matching, self.meta


def prepare_instance_buffer(
    spectra: PackedSpectra,
    mols: np.ndarray,
    im: np.ndarray,
    unique_sids: np.ndarray,
    isp: np.ndarray,
    na: np.ndarray,
    nb: np.ndarray,
    nu: np.ndarray,
    nf: np.ndarray,
    *,
    edge_mult: int,
    pin_memory: bool = False,
) -> tuple[InstanceBuffer, dict[str, np.ndarray]]:
    """Return one transfer buffer and typed views of its unfilled molecule columns."""
    nm, ns, n_inst = len(mols), len(unique_sids), len(im)
    sp_off = np.asarray(spectra.off)
    npk = (sp_off[unique_sids + 1] - sp_off[unique_sids]).astype(np.int64)
    shape, row, off, slot0, chunks_per_row, nr, n_chunks, edges_cap = plan_ragged_host_layout(
        mols, im, unique_sids, isp, na, nb, nu, nf, npk, n_inst=n_inst, edge_mult=edge_mult
    )
    lay, nbytes = shape.layout()
    if pin_memory:
        buf_t = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        buf = buf_t.numpy()
    else:
        buf = np.empty(nbytes, dtype=np.uint8)
        buf_t = torch.from_numpy(buf)
    v = {k: buf[o : o + int(np.prod(s)) * d.itemsize].view(d).reshape(s) for k, (d, s, o) in lay.items()}
    for k in (
        "n",
        "m_tok0",
        "m_atoms",
        "m_bonds",
        "m_formulas",
        "m_frags",
        "m_slot0",
        "chunk_row",
        "s_peaks",
        "i_mol",
        "i_spec",
    ):
        v[k][...] = 0
    v["chunk_row"][:n_chunks] = np.repeat(np.arange(nr), chunks_per_row)
    v["n"][:] = (nm, n_inst)
    for k, x in (
        ("tok0", row * shape.row_len + off),
        ("atoms", na),
        ("bonds", nb),
        ("formulas", nu),
        ("frags", nf),
        ("slot0", slot0),
    ):
        v[f"m_{k}"][:nm] = x

    v["s_peaks"][:ns] = npk
    v["s_ce"][:ns] = spectra.ce[unique_sids]
    v["s_adduct"][:ns] = spectra.adduct_id[unique_sids]
    v["s_lib"][:ns] = spectra.lib_id[unique_sids]
    v["s_domain"][:ns] = spectra.domain_id[unique_sids]
    v["s_charge"][:ns] = spectra.charge[unique_sids]
    v["s_pmz"][:ns] = spectra.precursor_mz[unique_sids]
    v["s_carrier_mass"][:ns] = spectra.carrier_mass[unique_sids]
    v["s_carrier_h"][:ns] = spectra.carrier_h[unique_sids]

    sp_mz = np.asarray(spectra.mz)
    sp_w = np.asarray(spectra.w)
    _copy_rows(v["p_mz"].reshape(-1), sp_mz, sp_off, unique_sids, 1)
    _copy_rows(v["p_w"].reshape(-1), sp_w, sp_off, unique_sids, 1)
    tot_up = int(npk.sum())
    if tot_up < v["p_mz"].size:
        v["p_mz"].reshape(-1)[tot_up:] = 0.0
        v["p_w"].reshape(-1)[tot_up:] = 0.0
    v["i_mol"][:n_inst] = im
    v["i_spec"][:n_inst] = isp
    inst_peak_counts = npk[isp].astype(np.int64)
    inst_peak_starts = np.cumsum(inst_peak_counts) - inst_peak_counts
    meta = {
        "shape": shape,
        "n_inst": n_inst,
        "unique_sids": unique_sids,
        "inst_to_uspec": isp,
        "inst_peak_counts": inst_peak_counts,
        "inst_peak_starts": inst_peak_starts,
        "edges_cap": edges_cap,
    }
    return InstanceBuffer(buf_t, shape, meta), gather_views(v)
