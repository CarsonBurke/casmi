from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from casmi.core import device as casmi_device
from casmi.core.molgraph import MAX_ATOMS
from casmi.models.inverse.bag.batch import fill_molecules
from casmi.models.inverse.bag.molecules import WORDS_COUNT
from casmi.models.inverse.bag.spectra import UnitShape, units

from .data import ListwiseShape, fill_pairs_aligned
from .model import ListwiseConfig, ListwiseMolSpecReranker


def load_listwise_checkpoint(
    path: Path | str,
    device: torch.device,
    *,
    use_ema: bool = True,
) -> tuple[ListwiseMolSpecReranker, list[str], dict]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    m_rec = ckpt["config"]["model"]
    cfg = ListwiseConfig(**{k: v for k, v in m_rec.items() if k in ListwiseConfig.__dataclass_fields__})
    model = ListwiseMolSpecReranker(cfg).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    if use_ema and isinstance(ckpt.get("ema"), dict) and "avg" in ckpt["ema"]:
        params = [p for p in model.parameters() if p.requires_grad]
        with torch.no_grad():
            for p, avg in zip(params, ckpt["ema"]["avg"], strict=True):
                p.copy_(avg.to(torch.device("cpu")))
    model = model.to(device).eval()
    return model, list(ckpt["adduct_names"]), ckpt


@torch.no_grad()
def score_whole_bags(
    model: ListwiseMolSpecReranker,
    mols,
    spectra,
    scans_arr: np.ndarray,
    mass_arr: np.ndarray,
    cand_rows_list: list[np.ndarray],
    device: torch.device,
    *,
    max_pairs_per_batch: int = 512,
    max_cands: int = 256,
) -> list[np.ndarray]:
    nb = len(cand_rows_list)
    out: list[np.ndarray] = [np.zeros(len(r), dtype=np.float64) for r in cand_rows_list]
    if nb == 0:
        return out
    amp_dt = casmi_device.amp_dtype(device) if device.type == "cuda" else torch.float32
    rng = np.random.default_rng(0)
    cuts = int(model.cfg.fragment_cuts)

    order = sorted(range(nb), key=lambda i: len(cand_rows_list[i]), reverse=True)
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_k = 0
    for bi in order:
        nc = min(len(cand_rows_list[bi]), max_cands)
        if nc == 0:
            continue
        next_k = max(cur_k, nc)
        if cur and (len(cur) + 1) * next_k > max_pairs_per_batch:
            batches.append(cur)
            cur = [bi]
            cur_k = nc
        else:
            cur.append(bi)
            cur_k = next_k
    if cur:
        batches.append(cur)

    for b_ids in batches:
        u_n = len(b_ids)
        k_n = max(min(len(cand_rows_list[bi]), max_cands) for bi in b_ids)
        p_tot = u_n * k_n
        n_rows_u = max(4, u_n)
        u_sh = UnitShape(
            u_n,
            n_rows_u,
            512,
            cross_peaks=model.cfg.cross_peaks,
        )
        entries = max(65536, p_tot * 1600)
        g_rows = max(64, p_tot)
        sh = ListwiseShape(
            units=u_sh,
            mols=p_tot + 1,
            entries=entries,
            graph_rows=g_rows,
            cands=k_n,
            words=WORDS_COUNT,
            cross_peaks=model.cfg.cross_peaks,
        )
        buf = sh.empty()
        v = sh.views(buf)

        b_scans = scans_arr[b_ids]
        b_mass = mass_arr[b_ids]
        cross = units(
            spectra,
            u_sh,
            v,
            b_scans,
            b_mass,
            True,
            384,
            rng,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            raw_iso=True,
            raw_iso_m2=True,
            p_iso_drop=0.0,
            balanced_cross_pool=True,
        )

        slot_u_l: list[int] = []
        slot_c_l: list[int] = []
        flat_l: list[int] = []
        for u_i, bi in enumerate(b_ids):
            if not cross["fit"][u_i]:
                continue
            rs = cand_rows_list[bi][:k_n]
            for c_i, r_val in enumerate(rs.tolist()):
                if int(r_val) < 0:
                    continue
                slot_u_l.append(u_i)
                slot_c_l.append(c_i)
                flat_l.append(int(r_val))
        if not flat_l:
            continue
        slot_u = np.asarray(slot_u_l, dtype=np.int64)
        slot_c = np.asarray(slot_c_l, dtype=np.int64)
        flat = np.asarray(flat_l, dtype=np.int64)
        slots = slot_u * k_n + slot_c

        mols.prefetch(flat, True, want_val=True)
        ok, graphs = fill_molecules(v, mols, flat, slots, write_words=True, count_bits=True)
        valid = np.zeros((u_n, k_n), dtype=np.bool_)
        valid[slot_u[ok], slot_c[ok]] = True
        v["cand_valid"][:] = valid
        formula = mols.formula(flat)
        v["cand_formula"][slot_u, slot_c] = formula
        v["cand_ppm"][slot_u, slot_c] = (b_mass[slot_u] - mols.mass(flat)) / mols.mass(flat).clip(1) * 1e6

        pick = np.flatnonzero(valid[slot_u, slot_c])
        fill_pairs_aligned(v, graphs, pick, slot_u[pick], slots[pick], formula[pick], cross, cuts)
        max_a = int(v["g_len"][:p_tot].max()) if len(pick) else 16
        a_eff = min(MAX_ATOMS, max(16, ((max_a + 15) // 16) * 16))

        vt = {k_: torch.from_numpy(arr_).to(device, non_blocking=True) for k_, arr_ in v.items()}
        with torch.amp.autocast(device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            res = model(vt, a_eff=a_eff)
        sc = res["s_list"].float().cpu().numpy().astype(np.float64)
        for u_i, bi in enumerate(b_ids):
            nc = min(len(cand_rows_list[bi]), max_cands)
            v_i = valid[u_i, :nc]
            if v_i.any():
                fill_v = float(np.min(sc[u_i, :nc][v_i])) - 2.0
                out[bi][:nc] = np.where(v_i, sc[u_i, :nc], fill_v)
                if nc < len(cand_rows_list[bi]):
                    out[bi][nc:] = fill_v
    return out
