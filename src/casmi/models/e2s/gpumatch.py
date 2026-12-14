from __future__ import annotations

import math

import numpy as np
import torch

from casmi.nn.batchbuf import TORCH_DTYPES
from casmi.core.chem import ELECTRON
from casmi.nn.cuda_graph import GraphedStep, StaticBatch, compiled
from casmi.models.e2s.kpack import SIZE_BITS, size_class
from casmi.models.forward.data import (
    I_C,
    I_H,
    I_N,
    I_O,
    ITEMS,
    ITEMS_V8,
    ITEMS_V10,
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    M_H,
    M_H2O,
    MATCH_ABS,
    MATCH_PPM,
    N_BOND_CODES,
    N_CARRIER,
    N_H,
    N_LOSS,
    NO_BOND,
    SPD_GLOBAL_IN,
    SPD_GLOBAL_OUT,
    SPD_MASKED,
    SPD_SELF,
)
from casmi.core.molstore import MAX_K, N_ATOM_FEAT


def columns(device, dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    j = torch.arange(ITEMS, device=device)
    return tuple(c.to(dtype) for c in (j // (N_LOSS * N_CARRIER) - N_H // 2, j // N_CARRIER % N_LOSS, j % N_CARRIER))


SCALE = 16384.0
COL_ALL, COL_PROTON, COL_CARRIER, COL_EITHER, COL_PLAIN = -1, 0, 1, 2, 4


def item_mz(mass, charge, carrier_mass, shift, loss, k):
    has_carrier = ~torch.isnan(carrier_mass)
    carrier = torch.where(has_carrier, carrier_mass, torch.zeros_like(carrier_mass))
    delta = torch.where(k == 0, torch.sign(charge) * M_H, carrier)
    return mass + shift * M_H - loss * M_H2O + delta - charge * ELECTRON


def item_mz_v10(mass, charge, carrier_mass, device, *, carrier_h=None, aprotic_carrier_nl: bool = False):
    shift42, loss42, k42 = columns(device)
    m42 = item_mz(mass, charge, carrier_mass, shift42, loss42, k42)
    nl_delta = torch.as_tensor(LANE64_NL_MASS_DELTA[ITEMS_V8:ITEMS_V10], device=device, dtype=torch.float64)
    delta_p = torch.sign(charge) * M_H
    if aprotic_carrier_nl and carrier_h is not None:
        is_ap = (charge > 0) & torch.isfinite(carrier_mass) & (carrier_mass > 5.0) & (carrier_h == 0)
        safe_car = torch.where(torch.isfinite(carrier_mass), carrier_mass, torch.zeros_like(carrier_mass))
        delta_p = torch.where(is_ap, safe_car, delta_p)
    m22 = mass + nl_delta + delta_p - charge * ELECTRON
    return torch.cat((m42, m22), dim=-1)


def item_table(mass, h, o, charge, carrier_mass, carrier_h, p_mz, max_water: int = N_LOSS - 1,
               tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS, cap_shift=None, cols=None,
               *, n_items: int = ITEMS, c=None, n=None, aprotic_carrier_nl: bool = False):
    if n_items not in (ITEMS_V8, ITEMS_V10):
        raise ValueError(f"Unsupported n_items={n_items}; expected {ITEMS_V8} or {ITEMS_V10}")
    dev = mass.device
    charge64 = charge.to(torch.float64)[:, None]
    is_ap = (
        (charge.to(torch.int32) > 0) & torch.isfinite(carrier_mass) & (carrier_mass > 5.0) & (carrier_h.to(torch.int32) == 0)
        if aprotic_carrier_nl
        else None
    )
    if n_items == ITEMS_V8:
        m = item_mz(mass[:, None], charge64, carrier_mass[:, None], *columns(dev))
    else:
        if c is None or n is None:
            raise ValueError("item_table with n_items=64 requires row_c (c) and row_n (n)")
        m = item_mz_v10(
            mass[:, None], charge64, carrier_mass[:, None], dev,
            carrier_h=carrier_h.to(torch.int32)[:, None], aprotic_carrier_nl=aprotic_carrier_nl,
        )
    shift, loss, k = columns(dev, torch.int32)
    proton = k == 0
    has_carrier = ~torch.isnan(carrier_mass)[:, None]
    sign_i = torch.sign(charge.to(torch.int32)[:, None])
    dh = torch.where(proton, sign_i, carrier_h.to(torch.int32)[:, None])
    n_h = h.to(torch.int32)[:, None] + shift + dh - 2 * loss
    valid42 = (loss <= max_water) & (o.to(torch.int32)[:, None] >= loss) & (proton | has_carrier) & (n_h >= 0)
    if n_items == ITEMS_V8:
        valid = valid42
    else:
        dc = torch.as_tensor(LANE64_DC[ITEMS_V8:ITEMS_V10], device=dev, dtype=torch.int32)[None, :]
        dhl = torch.as_tensor(LANE64_DH_LOSS[ITEMS_V8:ITEMS_V10], device=dev, dtype=torch.int32)[None, :]
        dn = torch.as_tensor(LANE64_DN[ITEMS_V8:ITEMS_V10], device=dev, dtype=torch.int32)[None, :]
        do = torch.as_tensor(LANE64_DO[ITEMS_V8:ITEMS_V10], device=dev, dtype=torch.int32)[None, :]
        dh_nl = torch.where(is_ap[:, None], torch.zeros_like(sign_i), sign_i) if is_ap is not None else sign_i
        valid22 = (
            (c.to(torch.int32)[:, None] >= dc)
            & (n.to(torch.int32)[:, None] >= dn)
            & (o.to(torch.int32)[:, None] >= do)
            & (h.to(torch.int32)[:, None] + dh_nl - dhl >= 0)
        )
        valid = torch.cat((valid42, valid22), dim=1)
    p = p_mz[:, None]
    capped = m if cap_shift is None else m - cap_shift[:, None]
    valid &= (capped > 1.0) & (capped <= p + torch.clamp(tol_ppm * 1e-6 * p, min=tol_abs))
    if cols is not None:
        c_col = cols.to(torch.int32)[:, None]
        field = c_col & 3
        if n_items == ITEMS_V8:
            plain = ((c_col & COL_PLAIN) == 0) | ((shift == 0) & (loss == 0))
            k_all = k[None, :]
        else:
            plain42 = (shift == 0) & (loss == 0)
            plain_all = torch.cat((plain42, torch.zeros(ITEMS_V10 - ITEMS_V8, device=dev, dtype=torch.bool)))
            plain = ((c_col & COL_PLAIN) == 0) | plain_all[None, :]
            k_all = torch.as_tensor(LANE64_CARRIER, device=dev, dtype=torch.int32)[None, :]
            if is_ap is not None:
                is_nl = torch.arange(ITEMS_V10, device=dev)[None, :] >= ITEMS_V8
                k_all = torch.where(is_ap[:, None] & is_nl, torch.ones_like(k_all), k_all)
        valid &= (c_col < 0) | (((field == COL_EITHER) | (k_all == field)) & plain)
    return m, valid


def segments(counts: torch.Tensor, cap: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    pos = torch.arange(cap, device=counts.device)
    seg = torch.searchsorted(ends, pos, right=True)
    valid = seg < counts.shape[0]
    seg = seg.clamp(max=counts.shape[0] - 1)
    return seg, pos - starts[seg], valid, starts


def _put(
    n: int,
    fill,
    dtype,
    *puts: tuple[torch.Tensor, torch.Tensor | int | float],
    trail: tuple[int, ...] = (),
) -> torch.Tensor:
    dev = puts[0][0].device
    can_triton = (
        dev.type == "cuda"
        and not torch.compiler.is_compiling()
        and len(trail) <= 1
        and all(isinstance(val, torch.Tensor) or (len(trail) == 0 and isinstance(val, int)) for _, val in puts)
    )
    if can_triton:
        from casmi.models.kernels.scatter_unique import scatter_unique_into

        out = torch.full((n, *trail), fill, dtype=dtype, device=dev)
        for index, values in puts:
            scatter_unique_into(out, index, values)
        return out
    out = torch.full((n + 1, *trail), fill, dtype=dtype, device=dev)
    for index, values in puts:
        val_t = torch.full_like(index, values, dtype=dtype) if isinstance(values, (int, float)) else values.to(dtype)
        out = out.index_put((index,), val_t)
    return out[:n]


def _rows(v: dict[str, torch.Tensor], shape, *, native_order: bool = False
          ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    S, R, Q, U = shape.spectra, shape.item_rows, shape.peaks, shape.formulas
    dev = v["n"].device
    n_inst = v["n"][1]
    nu = v["m_formulas"].long()
    b, x = {}, {}
    umol, _, uvalid, ustart = segments(nu, U)
    b["formula_vec"] = torch.where(uvalid[:, None], v["formulas"], 0)
    fmass = torch.where(uvalid, v["formula_mass"], 0.0)
    x["formula_mol"] = torch.where(uvalid, umol, 0)
    x["formula_valid"] = uvalid
    ivalid = torch.arange(S, device=dev) < n_inst
    im = torch.where(ivalid, v["i_mol"].long(), 0)
    isp = torch.where(ivalid, v["i_spec"].long(), 0)
    b["spec_valid"] = ivalid
    b["adduct_id"] = torch.where(ivalid, v["s_adduct"][isp], 0).int()
    charge = torch.where(ivalid, v["s_charge"][isp].long(), 0)
    pmz = torch.where(ivalid, v["s_pmz"][isp], 0.0)
    x |= {"spec_charge": charge, "spec_carrier_mass": torch.where(ivalid, v["s_carrier_mass"][isp], 0.0),
          "spec_carrier_h": torch.where(ivalid, v["s_carrier_h"][isp].long(), 0), "spec_pmz": pmz, "inst_spec": isp,
          "inst_mol_formula": torch.where(ivalid, ustart[im] + nu[im] - 1, 0).clamp(min=0)}
    rs, rl, rv, rstart = segments(torch.where(ivalid, nu[im], 0), R)
    fidx = (ustart[im[rs]] + rl).clamp(max=U - 1)
    b["row_spec"] = torch.where(rv, rs, S - 1).int()
    x["row_mass"] = torch.where(rv, fmass[fidx], 0.0)
    x["row_c"] = torch.where(rv, b["formula_vec"][fidx, I_C].long(), 0)
    x["row_h"] = torch.where(rv, b["formula_vec"][fidx, I_H].long(), 0)
    x["row_n"] = torch.where(rv, b["formula_vec"][fidx, I_N].long(), 0)
    x["row_o"] = torch.where(rv, b["formula_vec"][fidx, I_O].long(), 0)
    x["row_formula"] = fidx
    if native_order:
        x["row_order"] = torch.argsort(b["row_spec"].to(torch.float64) * SCALE + x["row_mass"], stable=True)
    npk = v["s_peaks"].long()
    qs, ql, qv, _ = segments(torch.where(ivalid, npk[isp], 0), Q)
    up = ((torch.cumsum(npk, 0) - npk)[isp[qs]] + ql).clamp(max=shape.upeaks - 1)
    b["peak_spec"] = torch.where(qv, qs, S - 1).int()
    x["peak_mz"] = torch.where(qv, v["p_mz"][up], 0.0)
    x["peak_u"] = up
    return b, x, {"ustart": ustart, "ivalid": ivalid, "im": im, "isp": isp, "rstart": rstart, "qv": qv, "up": up}


def count_rows(v: dict[str, torch.Tensor], shape, *, native_order: bool = False) -> dict[str, torch.Tensor]:
    b, x, _ = _rows(v, shape, native_order=native_order)
    return b | x


def expand(v: dict[str, torch.Tensor], shape, *, native_order: bool = False
           ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    bs = shape.batch_shape()
    L, LL, rows = shape.row_len, shape.row_len * shape.row_len, shape.rows
    T, SL, M = bs.tokens, bs.slots, shape.mols
    R, P = shape.item_rows, shape.pairs
    u8 = torch.uint8
    dev = v["n"].device
    n_mols = v["n"][0]
    mol = torch.arange(M, device=dev)
    mvalid = mol < n_mols
    tok0, na, nb, nu, nf, slot0 = (v[f"m_{k}"].long() for k in ("tok0", "atoms", "bonds", "formulas", "frags", "slot0"))
    mrow, moff = torch.div(tok0, L, rounding_mode="floor"), torch.remainder(tok0, L)
    b = {}

    am, aj, av, _ = segments(na, shape.atoms)
    atok = torch.where(av, tok0[am] + 1 + aj, T)
    gtok = torch.where(mvalid, tok0, T)
    b["tok_feat"] = _put(T, 0, u8, (atok, v["atom_feat"].view(u8)), trail=(N_ATOM_FEAT,))
    b["tok_kind"] = _put(T, 0, u8, (gtok, 1), (atok, 2))
    b["tok_mol"] = _put(T, 0, torch.int32, (gtok, mol), (atok, am))
    b["mol_tok"] = torch.where(mvalid, tok0, 0).int()
    b["mol_atoms"] = torch.where(mvalid, na, 0).int()
    r = torch.arange(rows, device=dev)[:, None] * LL + torch.arange(L, device=dev) * (L + 1)
    cm, cl, cv, _ = segments(na * na, shape.codes)
    n = na[cm].clamp(min=1)
    ci, cj = torch.div(cl, n, rounding_mode="floor"), torch.remainder(cl, n)
    code_idx = torch.where(cv, mrow[cm] * LL + (moff[cm] + 1 + ci) * L + moff[cm] + 1 + cj, rows * LL)
    o = moff[am]
    out_ = torch.where(av, mrow[am] * LL + o * L + o + 1 + aj, rows * LL)
    in_ = torch.where(av, mrow[am] * LL + (o + 1 + aj) * L + o, rows * LL)
    code = _put(
        rows * LL,
        SPD_MASKED * N_BOND_CODES + NO_BOND,
        u8,
        (r.reshape(-1), SPD_SELF * N_BOND_CODES + NO_BOND),
        (code_idx, v["code"]),
        (out_, SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND),
        (in_, SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND),
    )
    b["pair_code"] = code.view(rows, L, L)
    b["chunk_row"] = v["chunk_row"]

    bm, _, bv, bstart = segments(nb, shape.bonds)
    bl = v["bonds"].long()
    b["bond_tok"] = torch.where(bv[:, None], tok0[bm][:, None] + 1 + bl, 0).int()
    b["bond_u"] = torch.where(bv, bl[:, 0], 0).to(u8)
    b["bond_feat"] = torch.where(bv[:, None], v["bond_feat"].view(u8), 0)
    r, rx, at = _rows(v, shape, native_order=native_order)
    b |= r
    ustart, ivalid, im, isp, qv, up = (at[k] for k in ("ustart", "ivalid", "im", "isp", "qv", "up"))

    fm, fl, fv, fstart = segments(nf, shape.frags)
    fslot = torch.where(fv, slot0[fm] + fl, SL)
    b["frag_lo"] = _put(SL, 0, torch.int64, (fslot, v["frag_lo"]))
    b["frag_hi"] = _put(SL, 0, torch.int64, (fslot, v["frag_hi"]))
    b["frag_base"] = _put(SL, 0, torch.int32, (fslot, moff[fm] + 1))
    b["frag_mol"] = _put(SL, 0, torch.int32, (fslot, fm))
    b["frag_cuts"] = _put(SL, 0, u8, (fslot, v["frag_cuts"].view(u8)))
    cb = v["frag_cut_bonds"].long()
    b["frag_cut_bonds"] = _put(SL, -1, torch.int32, (fslot, torch.where(cb >= 0, cb + bstart[fm][:, None], -1)), trail=(MAX_K,))
    b["frag_formula"] = _put(SL, 0, torch.int32, (fslot, v["frag_formula"].long() + ustart[fm]))
    x = {"slot_formula": _put(SL, shape.formulas, torch.int64, (fslot, v["frag_formula"].long() + ustart[fm]))}

    b["spec_mol"] = im.int()
    for k, src in (("lib_id", "s_lib"), ("domain_id", "s_domain")):
        b[k] = torch.where(ivalid, v[src][isp], 0).int()
    b["mode"] = (rx["spec_charge"] > 0).int()
    b["ce"] = torch.where(ivalid[:, None], v["s_ce"][isp], math.nan)
    b["precursor_mz"] = rx["spec_pmz"].float()
    b["log_range"] = torch.where(ivalid, torch.log(rx["spec_pmz"] + 2.0), math.log(2.0)).float()
    x |= rx
    ps, pl, pv, _ = segments(torch.where(ivalid, nf[im], 0), P)
    pm = im[ps]
    fr = (fstart[pm] + pl).clamp(max=shape.frags - 1)
    if not native_order:
        by_formula = torch.argsort(torch.where(fv, fm * shape.formulas + v["frag_formula"].long(),
                                              torch.iinfo(torch.int64).max), stable=True)
        fr = by_formula[fr]
    b["pair_frag"] = torch.where(pv, slot0[pm] + fr - fstart[pm], 0).int()
    b["pair_row"] = torch.where(pv, v["frag_formula"][fr].long() + at["rstart"][ps], R - 1).int()
    b["peak_w"] = torch.where(qv, v["p_w"][up], 0.0)
    if shape.peak_feats:
        b["peak_feat"] = torch.where(qv[:, None], v["p_feat"][up], 0.0)
    npk = v["s_peaks"].long()
    Su, Pu = shape.uspectra, shape.upeaks
    uv = npk > 0
    x |= {"u_valid": uv, "u_peaks": npk, "u_adduct": torch.where(uv, v["s_adduct"].long(), 0),
          "u_lib": torch.where(uv, v["s_lib"].long(), 0), "u_domain": torch.where(uv, v["s_domain"].long(), 0),
          "u_charge": torch.where(uv, v["s_charge"].long(), 0),
          "u_ce": torch.where(uv[:, None], v["s_ce"], math.nan), "u_pmz": torch.where(uv, v["s_pmz"], 0.0),
          "u_drop": torch.where(uv, v["s_drop"].long(), 0) if "s_drop" in v else torch.zeros(Su, dtype=torch.int64, device=dev)}
    us, _, upv, _ = segments(npk, Pu)
    x |= {"up_spec": torch.where(upv, us, Su), "up_valid": upv, "up_mz": torch.where(upv, v["p_mz"], 0.0),
          "up_w": torch.where(upv, v["p_w"], 0.0)}
    return b, x


MATCHED = ("item_valid", "e_peak", "e_item", "e_dmz", "e_mz")


def _search(v: dict[str, torch.Tensor], tol_ppm: float, tol_abs: float, *, n_items: int = ITEMS, aprotic_carrier_nl: bool = False):
    if n_items not in (ITEMS_V8, ITEMS_V10):
        raise ValueError(f"Unsupported n_items={n_items}; expected {ITEMS_V8} or {ITEMS_V10}")
    S = v["spec_valid"].shape[0]
    dev = v["row_mass"].device
    rs = v["row_spec"].long()
    row_real = v["spec_valid"][rs] & (rs < S - 1)
    charge = v["spec_charge"].to(torch.float64)
    row_c = v["row_c"].long() if n_items == ITEMS_V10 else None
    row_n = v["row_n"].long() if n_items == ITEMS_V10 else None
    _, valid = item_table(v["row_mass"], v["row_h"].long(), v["row_o"].long(), v["spec_charge"][rs].long(),
                          v["spec_carrier_mass"][rs], v["spec_carrier_h"][rs].long(), v["spec_pmz"][rs],
                          tol_ppm=tol_ppm, tol_abs=tol_abs, cap_shift=v.get("row_shift"),
                          cols=v.get("row_cols"), n_items=n_items, c=row_c, n=row_n,
                          aprotic_carrier_nl=aprotic_carrier_nl)
    valid &= row_real[:, None]
    shift42, loss42, k42 = (c[:, None] for c in columns(dev))
    nl_delta64 = (
        torch.as_tensor(LANE64_NL_MASS_DELTA, device=dev, dtype=torch.float64)
        if n_items == ITEMS_V10
        else None
    )
    order = v.get("row_order")
    ch_spec = v["spec_carrier_h"].long()

    def at(r, c):
        if order is not None:
            r = order[r]
        rm = v["row_mass"][r]
        chg = charge[rs[r]]
        cm = v["spec_carrier_mass"][rs[r]]
        if n_items == ITEMS_V8:
            return item_mz(rm, chg, cm, shift42[c, 0], loss42[c, 0], k42[c, 0])
        assert nl_delta64 is not None
        is_nl = c >= ITEMS_V8
        c42 = c.clamp(max=ITEMS_V8 - 1)
        m42 = item_mz(rm, chg, cm, shift42[c42, 0], loss42[c42, 0], k42[c42, 0])
        delta_nl = torch.sign(chg) * M_H
        if aprotic_carrier_nl:
            is_ap_r = (chg > 0) & torch.isfinite(cm) & (cm > 5.0) & (ch_spec[rs[r]] == 0)
            safe_cm = torch.where(torch.isfinite(cm), cm, torch.zeros_like(cm))
            delta_nl = torch.where(is_ap_r, safe_cm, delta_nl)
        m_nl = rm + nl_delta64[c] + delta_nl - chg * ELECTRON
        return torch.where(is_nl, m_nl, m42)

    key = rs.to(torch.float64) * SCALE + v["row_mass"]
    if order is not None:
        key, valid = key[order], valid[order]
    ps = v["peak_spec"].long()
    peak_real = v["spec_valid"][ps] & (ps < S - 1)
    mz = v["peak_mz"]
    w = torch.clamp(tol_ppm * 1e-6 * mz, min=tol_abs)
    offset42 = item_mz(0.0, charge[ps][None, :], v["spec_carrier_mass"][ps][None, :], shift42, loss42, k42)
    if n_items == ITEMS_V8:
        offset = offset42
    else:
        assert nl_delta64 is not None
        chg_p = charge[ps][None, :]
        delta_p = torch.sign(chg_p) * M_H
        if aprotic_carrier_nl:
            cm_p = v["spec_carrier_mass"][ps][None, :]
            ch_p = ch_spec[ps][None, :]
            is_ap_p = (chg_p > 0) & torch.isfinite(cm_p) & (cm_p > 5.0) & (ch_p == 0)
            safe_cm_p = torch.where(torch.isfinite(cm_p), cm_p, torch.zeros_like(cm_p))
            delta_p = torch.where(is_ap_p, safe_cm_p, delta_p)
        offset_nl = nl_delta64[ITEMS_V8:ITEMS_V10, None] + delta_p - chg_p * ELECTRON
        offset = torch.cat((offset42, offset_nl), dim=0)
    base = (ps.to(torch.float64) * SCALE + mz)[None, :] - offset
    lo = torch.searchsorted(key, base - (w + 1e-6))
    hi = torch.searchsorted(key, base + (w + 1e-6), right=True)
    return valid, at, lo, hi, mz, w, peak_real


def _windows(v: dict[str, torch.Tensor], hits: int, tol_ppm: float, tol_abs: float, *, n_items: int = ITEMS, aprotic_carrier_nl: bool = False):
    R = v["row_mass"].shape[0]
    valid, at, lo, hi, mz, w, peak_real = _search(v, tol_ppm, tol_abs, n_items=n_items, aprotic_carrier_nl=aprotic_carrier_nl)
    dev = valid.device
    count = (hi - lo).T
    cand = lo.T[:, :, None] + torch.arange(hits, device=dev)
    inside = cand < hi.T[:, :, None]
    cand = torch.clamp(cand, max=R - 1)
    col = torch.arange(n_items, device=dev)[None, :, None].expand_as(cand)
    val = at(cand, col)
    ok = inside & valid[cand, col] & peak_real[:, None, None]
    ok &= (val >= (mz - w)[:, None, None]) & (val <= (mz + w)[:, None, None])
    return valid, cand, col, val, ok, count, peak_real


def _packed_windows(v: dict[str, torch.Tensor], capacity: int, tol_ppm: float, tol_abs: float, *, n_items: int = ITEMS, aprotic_carrier_nl: bool = False):
    valid, at, lo, hi, mz, w, peak_real = _search(v, tol_ppm, tol_abs, n_items=n_items, aprotic_carrier_nl=aprotic_carrier_nl)
    counts = torch.where(peak_real[:, None], (hi - lo).T, 0).reshape(-1)
    window, offset, real, starts = segments(counts, capacity)
    peak, col = window // n_items, window % n_items
    cand = (lo[col, peak] + offset).clamp(max=valid.shape[0] - 1)
    val = at(cand, col)
    ok = real & valid[cand, col] & (val >= mz[peak] - w[peak]) & (val <= mz[peak] + w[peak])
    overflow = (starts[-1] + counts[-1] - capacity).clamp_min(0)
    return valid, cand, col, val, ok, peak, overflow


def match(v: dict[str, torch.Tensor], edges: int, hits: int = 4, tol_ppm: float = MATCH_PPM,
          tol_abs: float = MATCH_ABS, *, window_capacity: int | None = None, n_items: int = ITEMS,
          aprotic_carrier_nl: bool = False
          ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    R, Q, E = v["row_mass"].shape[0], v["peak_mz"].shape[0], edges
    dev = v["row_mass"].device
    if window_capacity is None:
        valid, cand, col, val, ok, count, peak_real = _windows(
            v, hits, tol_ppm, tol_abs, n_items=n_items, aprotic_carrier_nl=aprotic_carrier_nl
        )
        q_idx = torch.arange(Q, device=dev)[:, None, None].expand_as(cand).reshape(-1)
        overflow = ((count > hits) & peak_real[:, None]).sum()
        peak_mz = v["peak_mz"][:, None, None].expand_as(val).reshape(-1)
    else:
        valid, cand, col, val, ok, q_idx, overflow = _packed_windows(
            v, window_capacity, tol_ppm, tol_abs, n_items=n_items, aprotic_carrier_nl=aprotic_carrier_nl
        )
        peak_mz = v["peak_mz"][q_idx]
    bits = torch.ones((), dtype=torch.int64, device=dev) << torch.arange(n_items, device=dev, dtype=torch.int64)
    item_valid = (valid.long() * bits).sum(1)
    order = v.get("row_order")
    if order is not None:
        item_valid = torch.empty_like(item_valid).scatter_(0, order, item_valid)
        cand = order[cand]
    item_valid[R - 1] = 1
    flat = ok.reshape(-1)
    pos = torch.cumsum(flat.long(), 0) - 1
    keep = flat & (pos < E)
    dst = torch.where(keep, pos, torch.full_like(pos, E))
    item_index = cand * n_items + col
    if order is not None:
        item_index = item_index.clone(memory_format=torch.contiguous_format)
        val = val.clone(memory_format=torch.contiguous_format)
    e_peak = torch.full((E + 1,), Q - 1, dtype=torch.int64, device=dev).scatter_(0, dst, q_idx)
    e_item = torch.full((E + 1,), (R - 1) * n_items, dtype=torch.int64, device=dev).scatter_(
        0, dst, item_index.reshape(-1))
    e_dmz = torch.zeros(E + 1, dtype=torch.float64, device=dev).scatter_(0, dst, peak_mz - val.reshape(-1))
    e_mz = torch.full((E + 1,), 100.0, dtype=torch.float64, device=dev).scatter_(0, dst, peak_mz)
    fields = {"item_valid": item_valid, "e_peak": e_peak[:E], "e_item": e_item[:E], "e_dmz": e_dmz[:E], "e_mz": e_mz[:E]}
    if order is not None:
        ions = torch.zeros(E + 1, dtype=torch.float64, device=dev).scatter_(0, dst, val.reshape(-1))[:E]
        edge_order = torch.argsort(fields["e_item"], stable=True)
        edge_order = edge_order[torch.argsort(ions[edge_order], stable=True)]
        edge_order = edge_order[torch.argsort(fields["e_peak"][edge_order], stable=True)]
        for name in ("e_peak", "e_item", "e_dmz", "e_mz"):
            fields[name] = fields[name][edge_order]
    n = flat.sum()
    return fields, {"edges": n, "edge_overflow": torch.clamp(n - E, min=0), "hit_overflow": overflow}


TRIM = 4


def peak_edges(bx: dict[str, torch.Tensor], tol_ppm: float = MATCH_PPM,
               tol_abs: float = MATCH_ABS, *, n_items: int = ITEMS) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid, at, lo, hi, mz, w, peak_real = _search(bx, tol_ppm, tol_abs, n_items=n_items)
    R, dev = valid.shape[0], valid.device
    prefix = torch.nn.functional.pad(torch.cumsum(valid.T.to(torch.int32), 1), (1, 0))
    n = prefix.gather(1, hi) - prefix.gather(1, lo)
    col = torch.arange(n_items, device=dev)[:, None, None]
    k = torch.arange(TRIM, device=dev)
    beyond = (lambda val: val < (mz - w)[:, None], lambda val: val > (mz + w)[:, None])
    last = []
    for pos, outside in zip((lo[..., None] + k, hi[..., None] - 1 - k), beyond, strict=True):
        p = pos.clamp(0, R - 1)
        out = (pos >= lo[..., None]) & (pos < hi[..., None]) & outside(at(p, col))
        n -= (out & valid.T[col, p]).sum(-1, dtype=torch.int32)
        last.append(out[..., -1])
    per_peak = torch.where(peak_real, n.sum(0), 0).long()
    widest = ((hi - lo) * peak_real).max()
    trimmed = ((last[0] | last[1]) & peak_real).sum()
    return per_peak, widest, trimmed


def count_edges(v: dict[str, torch.Tensor], shape, *, rows=None, tol_ppm: float = MATCH_PPM,
                tol_abs: float = MATCH_ABS) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bx = count_rows(v, shape)
    bx = bx if rows is None else bx | rows(bx)
    per_peak, widest, trimmed = peak_edges(bx, tol_ppm, tol_abs)
    spec = bx["peak_spec"].long()
    inst = torch.arange(shape.spectra, device=spec.device)
    total = torch.nn.functional.pad(torch.cumsum(per_peak, 0), (1, 0))
    return (total[torch.searchsorted(spec, inst, right=True)] - total[torch.searchsorted(spec, inst)]), widest, trimmed


class EdgeCount(GraphedStep):
    def __init__(self, shape, device: torch.device, rows_of=None):
        super().__init__(StaticBatch(shape, device), warmup=2)
        self.shape = shape

        def count(v):
            return count_edges(v, shape, rows=None if rows_of is None else rows_of(v))

        self.fn = compiled(count, variants=2, fullgraph=True)
        self.widest_max = torch.zeros((), dtype=torch.int64, device=device)
        self.trimmed_total = torch.zeros((), dtype=torch.int64, device=device)

    def reset(self) -> None:
        self.widest_max.zero_()
        self.trimmed_total.zero_()

    def _body(self) -> None:
        self.counts, self.widest, self.trimmed = self.fn(self.batch.views)
        torch.maximum(self.widest_max, self.widest, out=self.widest_max)
        self.trimmed_total.add_(self.trimmed)

    @torch.no_grad()
    def __call__(self, buf: torch.Tensor) -> torch.Tensor:
        super().__call__(buf)
        return self.counts


class RaggedModel(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, shape, hits: int = 4, *, native_order: bool = False):
        super().__init__()
        if getattr(model, "pair_lse_backend", "scatter") != "scatter":
            raise ValueError("ragged batches carry no segment metadata: the model must reduce pairs by scatter")
        self.model, self.shape, self.hits = model, shape, size_class(hits, SIZE_BITS["hits"])
        self.native_order = native_order
        self.dtypes = {k: TORCH_DTYPES[np.dtype(d)] for k, (d, _) in shape.batch_shape().fields().items()}

    def expanded(self, v: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        b, x = expand(v, self.shape, native_order=self.native_order)
        fields, info = match(b | x, self.shape.edges, self.hits)
        return b | {k: t.to(self.dtypes[k]) for k, t in fields.items()}, info

    def _forward_tensor(self, v):
        b, info = self.expanded(v)
        return self.model._forward_tensor(b) | info

    def _validate_forward(self, batch, *, amp_dtype=None):
        return self.model._validate_forward({}, amp_dtype=amp_dtype)

    def _static_forward(self):
        return self._forward_tensor, self._validate_forward

    def forward(self, batch):
        self._validate_forward(batch)
        return self._forward_tensor(batch)
