"""A ragged batch (`casmi.e2s.kpack.RaggedShape`) laid out on the device, inside the compiled step: the padded
`casmi.forward.data.BatchShape` a forward model reads, then the item tables and peak-item matches that
`casmi.forward.data.Collator` makes per (molecule, spectrum) on the CPU. Static shapes throughout, no
synchronisation and no input mutation (CUDA-graph and compile safe).

`expand` scatters each distinct molecule's compact arrays (atoms, bonds, fragments, pair codes) into its token
row and fragment slots, and builds everything shaped by instances: each instance's item rows (its molecule's
formula table), its pairs (its molecule's fragments against those rows) and its peaks (its spectrum's). A
position's segment (molecule, instance, spectrum) is a `searchsorted` over the segments' cumulative counts.

An item's m/z is its formula's neutral mass plus a constant per item column for a given spectrum (H shift, water
loss, proton or carrier). The batch's item rows are sorted by (spectrum, formula mass): `SliceCollator` writes
each spectrum's rows contiguously, in the packed store's mass order. Every column of the item m/z table is
therefore sorted along the rows. Each peak's candidates per column are then a `searchsorted` window, of at
most `hits` rows. The matches are compacted into the static edge arrays in (peak, column, row) order. Both caps
are hard: `count_edges` measures each instance's edges and the largest window once, `pack_instances` packs
batches under the edge capacity, and every step returns its overflow counts (zero, asserted by the caller).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from casmi.batchbuf import TORCH_DTYPES
from casmi.chem import ELECTRON
from casmi.forward.data import (
    I_H,
    I_O,
    ITEMS,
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
from casmi.molstore import MAX_K, N_ATOM_FEAT


def columns(device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per item column: H shift, water losses, carrier (0: proton), float64 on `device` (made there: a CPU
    constant copied in would break CUDA-graph capture; float64 so that every product below is float64)."""
    j = torch.arange(ITEMS, device=device, dtype=torch.float64)
    return (torch.div(j, N_LOSS * N_CARRIER, rounding_mode="floor") - (N_H // 2),
            torch.remainder(torch.div(j, N_CARRIER, rounding_mode="floor"), N_LOSS), torch.remainder(j, N_CARRIER))


SCALE = 16384.0  # spectrum stride of the sort key: above any ion m/z


def item_table(mass, h, o, charge, carrier_mass, carrier_h, p_mz, max_water: int = N_LOSS - 1,
               tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS):
    """Per row (float64 mass, H and O counts; its spectrum's charge, carrier mass (NaN: none), carrier H and
    precursor m/z): item m/z (R, ITEMS), monotone in mass along every column, and validity, as
    `casmi.forward.data.item_table` plus the precursor cap of `Collator.match`."""
    dev = mass.device
    shift, loss, k = columns(dev)
    charge = charge.to(torch.float64)[:, None]
    sign = torch.sign(charge)
    has_carrier = ~torch.isnan(carrier_mass)[:, None]
    carrier = torch.where(has_carrier, carrier_mass[:, None], torch.zeros_like(carrier_mass[:, None]))
    delta = torch.where(k == 0, sign * M_H, carrier)
    dh = torch.where(k == 0, sign, carrier_h.to(torch.float64)[:, None])
    m = mass[:, None] + shift * M_H - loss * M_H2O + delta - charge * ELECTRON
    n_h = h.to(torch.float64)[:, None] + shift + dh - 2 * loss
    valid = (loss <= max_water) & (o[:, None] >= loss) & ((k == 0) | has_carrier) & (n_h >= 0) & (m > 1.0)
    p = p_mz[:, None]
    valid &= m <= p + torch.clamp(tol_ppm * 1e-6 * p, min=tol_abs)
    return m, valid


def segments(counts: torch.Tensor, cap: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions 0..cap-1 of the concatenation of segments of `counts` (int64): each position's segment
    (clamped to the last), its index within it and whether it is real; and the segments' starts."""
    ends = torch.cumsum(counts, 0)
    starts = ends - counts
    pos = torch.arange(cap, device=counts.device)
    seg = torch.searchsorted(ends, pos, right=True)
    valid = seg < counts.shape[0]
    seg = seg.clamp(max=counts.shape[0] - 1)
    return seg, pos - starts[seg], valid, starts


def _put(n: int, fill, dtype, *puts: tuple[torch.Tensor, torch.Tensor], trail: tuple[int, ...] = ()) -> torch.Tensor:
    """A new (n, *trail) tensor of `fill` with each (index, values) of `puts` written in turn (index n: dropped)."""
    out = torch.full((n + 1, *trail), fill, dtype=dtype, device=puts[0][0].device)
    for index, values in puts:
        out = out.index_put((index,), values.to(dtype))
    return out[:n]


def expand(v: dict[str, torch.Tensor], shape) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The `BatchShape` fields of a `RaggedShape` batch (`shape`), but for `item_valid` and the edges (`match`),
    in `BatchShape`'s dtypes and laid out as `Collator` lays out the same items (but for the order of an
    instance's pairs: by formula row here, so each row's pairs are contiguous); and what `match` needs besides:
    per item row its formula's mass, H and O counts; per peak its m/z; per instance its charge, carrier and
    precursor m/z (float64)."""
    bs = shape.batch_shape()
    L, LL, rows = shape.row_len, shape.row_len * shape.row_len, shape.rows
    T, SL, M, S = bs.tokens, bs.slots, shape.mols, shape.spectra
    R, P, Q = shape.item_rows, shape.pairs, shape.peaks
    u8 = torch.uint8
    dev = v["n"].device
    n_mols, n_inst = v["n"][0], v["n"][1]
    mol = torch.arange(M, device=dev)
    mvalid = mol < n_mols
    tok0, na, nb, nu, nf, slot0 = (v[f"m_{k}"].long() for k in ("tok0", "atoms", "bonds", "formulas", "frags", "slot0"))
    mrow, moff = torch.div(tok0, L, rounding_mode="floor"), torch.remainder(tok0, L)
    b = {}

    # Tokens: a global token then the atoms, per molecule; pair codes masked but for each molecule's block.
    am, aj, av, _ = segments(na, shape.atoms)
    atok = torch.where(av, tok0[am] + 1 + aj, T)
    gtok = torch.where(mvalid, tok0, T)
    b["tok_feat"] = _put(T, 0, u8, (atok, v["atom_feat"].view(u8)), trail=(N_ATOM_FEAT,))
    b["tok_kind"] = _put(T, 0, u8, (gtok, torch.ones_like(gtok)), (atok, torch.full_like(atok, 2)))
    b["tok_mol"] = _put(T, 0, torch.int32, (gtok, mol), (atok, am))
    b["mol_tok"] = torch.where(mvalid, tok0, 0).int()
    b["mol_atoms"] = torch.where(mvalid, na, 0).int()
    r = torch.arange(rows, device=dev)[:, None] * LL + torch.arange(L, device=dev) * (L + 1)
    code = torch.full((rows * LL + 1,), SPD_MASKED * N_BOND_CODES + NO_BOND, dtype=u8, device=dev)
    code = code.index_put((r.reshape(-1),), torch.full((rows * L,), SPD_SELF * N_BOND_CODES + NO_BOND, dtype=u8, device=dev))
    cm, cl, cv, _ = segments(na * na, shape.codes)
    n = na[cm].clamp(min=1)
    ci, cj = torch.div(cl, n, rounding_mode="floor"), torch.remainder(cl, n)
    code = code.index_put((torch.where(cv, mrow[cm] * LL + (moff[cm] + 1 + ci) * L + moff[cm] + 1 + cj, rows * LL),), v["code"])
    o = moff[am]
    out_ = torch.where(av, mrow[am] * LL + o * L + o + 1 + aj, rows * LL)
    in_ = torch.where(av, mrow[am] * LL + (o + 1 + aj) * L + o, rows * LL)
    code = code.index_put((out_,), torch.full_like(out_, SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND, dtype=u8))
    code = code.index_put((in_,), torch.full_like(in_, SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND, dtype=u8))
    b["pair_code"] = code[: rows * LL].view(rows, L, L)
    b["chunk_row"] = v["chunk_row"]

    # Bonds and formulas: compact in molecule order, as `Collator` writes them.
    bm, _, bv, bstart = segments(nb, shape.bonds)
    bl = v["bonds"].long()
    b["bond_tok"] = torch.where(bv[:, None], tok0[bm][:, None] + 1 + bl, 0).int()
    b["bond_u"] = torch.where(bv, bl[:, 0], 0).to(u8)
    b["bond_feat"] = torch.where(bv[:, None], v["bond_feat"].view(u8), 0)
    _, _, uvalid, ustart = segments(nu, shape.formulas)
    b["formula_vec"] = torch.where(uvalid[:, None], v["formulas"], 0)
    fmass = torch.where(uvalid, v["formula_mass"], 0.0)

    # Fragments into their slots.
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

    # Instances: conditions from their spectrum (padding as `Collator` pads).
    ivalid = torch.arange(S, device=dev) < n_inst
    im = torch.where(ivalid, v["i_mol"].long(), 0)
    isp = torch.where(ivalid, v["i_spec"].long(), 0)
    b["spec_mol"] = im.int()
    b["spec_valid"] = ivalid
    for k, src in (("adduct_id", "s_adduct"), ("lib_id", "s_lib"), ("domain_id", "s_domain")):
        b[k] = torch.where(ivalid, v[src][isp], 0).int()
    charge = torch.where(ivalid, v["s_charge"][isp].long(), 0)
    b["mode"] = (charge > 0).int()
    b["ce"] = torch.where(ivalid[:, None], v["s_ce"][isp], math.nan)
    pmz = torch.where(ivalid, v["s_pmz"][isp], 0.0)
    b["precursor_mz"] = pmz.float()
    b["log_range"] = torch.where(ivalid, torch.log(pmz + 2.0), math.log(2.0)).float()
    x = {"spec_charge": charge, "spec_carrier_mass": torch.where(ivalid, v["s_carrier_mass"][isp], 0.0),
         "spec_carrier_h": torch.where(ivalid, v["s_carrier_h"][isp].long(), 0), "spec_pmz": pmz}

    # Item rows: per instance, its molecule's formulas (mass order).
    rs, rl, rv, rstart = segments(torch.where(ivalid, nu[im], 0), R)
    fidx = (ustart[im[rs]] + rl).clamp(max=shape.formulas - 1)
    b["row_spec"] = torch.where(rv, rs, S - 1).int()
    x["row_mass"] = torch.where(rv, fmass[fidx], 0.0)
    x["row_h"] = torch.where(rv, b["formula_vec"][fidx, I_H].long(), 0)
    x["row_o"] = torch.where(rv, b["formula_vec"][fidx, I_O].long(), 0)
    # Pairs: per instance, every fragment of its molecule against the instance's row of the fragment's formula,
    # the fragments taken in formula order (a stable sort of the batch's fragments by molecule, then formula). So
    # `pair_row` is nondecreasing (the padding pairs, last, read the dummy row R - 1) and an item row's pairs are
    # one contiguous run, which segmented row reductions rely on.
    by_formula = torch.sort(torch.where(fv, fm * shape.formulas + v["frag_formula"].long(), torch.iinfo(torch.int64).max),
                            stable=True).indices
    ps, pl, pv, _ = segments(torch.where(ivalid, nf[im], 0), P)
    pm = im[ps]
    fr = by_formula[(fstart[pm] + pl).clamp(max=shape.frags - 1)]
    b["pair_frag"] = torch.where(pv, slot0[pm] + fr - fstart[pm], 0).int()
    b["pair_row"] = torch.where(pv, v["frag_formula"][fr].long() + rstart[ps], R - 1).int()
    # Peaks: per instance, its spectrum's.
    npk = v["s_peaks"].long()
    qs, ql, qv, _ = segments(torch.where(ivalid, npk[isp], 0), Q)
    up = ((torch.cumsum(npk, 0) - npk)[isp[qs]] + ql).clamp(max=shape.upeaks - 1)
    b["peak_spec"] = torch.where(qv, qs, S - 1).int()
    b["peak_w"] = torch.where(qv, v["p_w"][up], 0.0)
    x["peak_mz"] = torch.where(qv, v["p_mz"][up], 0.0)
    if shape.peak_feats:
        b["peak_feat"] = torch.where(qv[:, None], v["p_feat"][up], 0.0)
    return b, x


MATCHED = ("item_valid", "e_peak", "e_item", "e_dmz", "e_mz")


def _windows(v: dict[str, torch.Tensor], hits: int, tol_ppm: float, tol_abs: float):
    """Item tables and each real peak's candidate rows per column: (m, valid, cand, col, val, ok, count,
    peak_real); `ok` (Q, ITEMS, hits) the matches within the first `hits` rows of each window, `count` (Q,
    ITEMS) the windows' sizes."""
    R, Q = v["row_mass"].shape[0], v["peak_mz"].shape[0]
    S = v["spec_valid"].shape[0]
    dev = v["row_mass"].device
    rs = v["row_spec"].long()
    row_real = v["spec_valid"][rs] & (rs < S - 1)
    m, valid = item_table(v["row_mass"], v["row_h"].long(), v["row_o"].long(), v["spec_charge"][rs].long(),
                          v["spec_carrier_mass"][rs], v["spec_carrier_h"][rs].long(), v["spec_pmz"][rs],
                          tol_ppm=tol_ppm, tol_abs=tol_abs)
    valid &= row_real[:, None]
    # Sorted keys per column: (ITEMS, R). Rows are in (instance, mass) order, so each column is sorted.
    key = ((rs.to(torch.float64) * SCALE)[None, :] + m.T).contiguous()
    ps = v["peak_spec"].long()
    peak_real = v["spec_valid"][ps] & (ps < S - 1)  # padded peaks point at the dummy spectrum
    mz = v["peak_mz"]
    w = torch.clamp(tol_ppm * 1e-6 * mz, min=tol_abs)
    target = (ps.to(torch.float64) * SCALE + mz)[None, :].expand(ITEMS, Q).contiguous()
    lo = torch.searchsorted(key, target - w - 1e-6)
    hi = torch.searchsorted(key, target + w + 1e-6, right=True)
    count = (hi - lo).T  # (Q, ITEMS)
    cand = lo.T[:, :, None] + torch.arange(hits, device=dev)  # (Q, ITEMS, hits)
    inside = cand < hi.T[:, :, None]
    cand = torch.clamp(cand, max=R - 1)
    col = torch.arange(ITEMS, device=dev)[None, :, None].expand_as(cand)
    val = m[cand, col]
    ok = inside & valid[cand, col] & peak_real[:, None, None]
    ok &= (val >= (mz - w)[:, None, None]) & (val <= (mz + w)[:, None, None])
    return m, valid, cand, col, val, ok, count, peak_real


def match(v: dict[str, torch.Tensor], edges: int, hits: int = 4, tol_ppm: float = MATCH_PPM,
          tol_abs: float = MATCH_ABS) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """`item_valid` and the `edges` edge fields (`MATCHED`, int64 / float64) of an expanded batch (`expand`'s
    two dicts, merged), and {"edges", "edge_overflow", "hit_overflow"} as device tensors (no sync)."""
    R, Q, E = v["row_mass"].shape[0], v["peak_mz"].shape[0], edges
    dev = v["row_mass"].device
    m, valid, cand, col, val, ok, count, peak_real = _windows(v, hits, tol_ppm, tol_abs)
    bits = torch.ones((), dtype=torch.int64, device=dev) << torch.arange(ITEMS, device=dev)
    item_valid = (valid.long() * bits).sum(1)
    item_valid[R - 1] = 1  # the dummy row's one valid item (padding stays finite)
    flat = ok.reshape(-1)
    pos = torch.cumsum(flat.long(), 0) - 1
    keep = flat & (pos < E)
    dst = torch.where(keep, pos, torch.full_like(pos, E))
    q_idx = torch.arange(Q, device=dev)[:, None, None].expand_as(cand).reshape(-1)
    e_peak = torch.full((E + 1,), Q - 1, dtype=torch.int64, device=dev).scatter_(0, dst, q_idx)
    e_item = torch.full((E + 1,), (R - 1) * ITEMS, dtype=torch.int64, device=dev).scatter_(
        0, dst, (cand * ITEMS + col).reshape(-1))
    mz = v["peak_mz"]
    peak_mz = mz[:, None, None].expand_as(val).reshape(-1)
    e_dmz = torch.zeros(E + 1, dtype=torch.float64, device=dev).scatter_(0, dst, peak_mz - val.reshape(-1))
    e_mz = torch.full((E + 1,), 100.0, dtype=torch.float64, device=dev).scatter_(0, dst, peak_mz)
    fields = {"item_valid": item_valid, "e_peak": e_peak[:E], "e_item": e_item[:E], "e_dmz": e_dmz[:E], "e_mz": e_mz[:E]}
    n = flat.sum()
    return fields, {"edges": n, "edge_overflow": torch.clamp(n - E, min=0),
                    "hit_overflow": ((count > hits) & peak_real[:, None]).sum()}


def count_edges(v: dict[str, torch.Tensor], shape, hits: int = 16, tol_ppm: float = MATCH_PPM,
                tol_abs: float = MATCH_ABS) -> tuple[torch.Tensor, torch.Tensor]:
    """Per instance of a `RaggedShape` batch, its edges (S,) int64; and the largest window over its real peaks
    (edges are exact only if that is at most `hits`: the caller checks)."""
    b, x = expand(v, shape)
    _, _, _, _, _, ok, count, peak_real = _windows(b | x, hits, tol_ppm, tol_abs)
    per_peak = ok.sum((1, 2))
    inst = torch.zeros(shape.spectra, dtype=torch.int64, device=per_peak.device).index_add_(0, b["peak_spec"].long(), per_peak)
    return inst, (count * peak_real[:, None]).max()


class RaggedModel(torch.nn.Module):
    """A forward model (`casmi.forward.model.ForwardModel` or one with its static-forward protocol, scatter
    reduction) on `RaggedShape` batches: `expand` and `match` run inside the same compiled, captured step
    (`casmi.cuda_graph.compile_static` / `GraphedForward`). Outputs gain "edges", "edge_overflow" and
    "hit_overflow", which the caller must find zero."""

    def __init__(self, model: torch.nn.Module, shape, hits: int = 4):
        super().__init__()
        if getattr(model, "pair_lse_backend", "scatter") != "scatter":
            raise ValueError("ragged batches carry no segment metadata: the model must reduce pairs by scatter")
        self.model, self.shape, self.hits = model, shape, hits
        self.dtypes = {k: TORCH_DTYPES[np.dtype(d)] for k, (d, _) in shape.batch_shape().fields().items()}

    def expanded(self, v: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """The `BatchShape` batch the model reads, and the overflow counts."""
        b, x = expand(v, self.shape)
        fields, info = match(b | x, self.shape.edges, self.hits)
        return b | {k: t.to(self.dtypes[k]) for k, t in fields.items()}, info

    def _forward_tensor(self, v):
        b, info = self.expanded(v)
        return self.model._forward_tensor(b) | info

    def _validate_forward(self, batch, *, amp_dtype=None):
        # The scatter reduction reads nothing of the batch to admit it.
        return self.model._validate_forward({}, amp_dtype=amp_dtype)

    def _static_forward(self):
        return self._forward_tensor, self._validate_forward

    def forward(self, batch):
        self._validate_forward(batch)
        return self._forward_tensor(batch)
