"""Listwise reference reader: which candidate's references is this query, or none of them.

Batch layout. A batch holds U scan units (one query scan of one list each) over B lists; every unit sees its list's
C candidates (padded to the batch's C) and each candidate's k drawn references (the same k for every candidate, so
reference count never enters). Peaks are the top `P` by intensity of each spectrum (`Peaks`).

Per unit u, candidate c, reference r and query peak i the alignment cell holds (no gradient):
  direct channel   strongest reference peak within the fine tolerance (max(.01 Da, 10 ppm)) and within .3 Da of
                   the query peak, and the fine m/z error; an opposite-polarity reference is shifted by two protons
  shifted channel  the same on fragments with the reference moved by the precursor difference (adducts, losses)
and per (u, c, r) the reference intensity the query explains (fine, coarse), the query intensity the reference
explains, and the acquisition pair: polarity, adduct, collision energy (difference, units, unknown), domains,
precision flag, peak counts, precursor difference.

Cells are embedded and pooled over references by attention (a weighted mean, so the number of draws does not add
evidence; draws cycle through a candidate's references, so multiplicities differ by at most one),
giving h[u, c, i]. A null row (learned, with the query-peak embedding) joins the candidates; axial attention runs
along peaks within a candidate and along candidates within a peak. Each row is pooled over peaks to a per-scan
logit and a gate; scan logits are pooled per list by the gate's softmax. Output: logits [B, 1 + C], null first.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

PROTON = 1.007276
N_DOMAIN = 16
N_ADDUCT = 64
N_UNIT = 4


@dataclass
class Peaks:
    """Store-resident spectrum arrays on one device: mz [N, P] f32, inten [N, P] (0 = padding), and per-row meta
    (adduct shifted by one so that 0 is unknown)."""
    mz: torch.Tensor
    inten: torch.Tensor
    mode: torch.Tensor
    adduct: torch.Tensor
    domain: torch.Tensor
    precursor: torch.Tensor
    ce_unit: torch.Tensor
    ce: torch.Tensor
    accurate: torch.Tensor
    n: torch.Tensor

    @classmethod
    def from_store(cls, arrays: dict, p: int, device: torch.device, chunk: int = 1 << 18) -> Peaks:
        """Top-`p` peaks by intensity of the `casmi.libmatch.store` arrays (which hold the top K, m/z sorted)."""
        n_rows = len(arrays["n"])
        mz = torch.empty(n_rows, p, dtype=torch.float32, device=device)
        it = torch.empty(n_rows, p, dtype=torch.float16, device=device)
        for s in range(0, n_rows, chunk):
            m = torch.from_numpy(arrays["mz"][s:s + chunk]).to(device)
            x = torch.from_numpy(arrays["inten"][s:s + chunk]).to(device)
            top = x.float().topk(p, dim=1).indices
            mz[s:s + chunk] = m.gather(1, top)
            it[s:s + chunk] = x.gather(1, top)
        ce = torch.from_numpy(arrays["ce_lo"] / 2 + arrays["ce_hi"] / 2)

        def t(a, dtype):
            return torch.as_tensor(a).to(device=device, dtype=dtype)

        return cls(mz=mz, inten=it, mode=t(arrays["mode"], torch.int64), adduct=(t(arrays["adduct"], torch.int64) + 1).clamp(0, N_ADDUCT - 1),
                   domain=t(arrays["domain"], torch.int64).clamp(0, N_DOMAIN - 1), precursor=t(arrays["precursor"], torch.float32),
                   ce_unit=t(arrays["ce_unit"], torch.int64), ce=ce.to(device=device, dtype=torch.float32),
                   accurate=t(arrays["accurate"], torch.float32), n=t(arrays["n"], torch.float32))


@torch.no_grad()
def align(peaks: Peaks, q_row: torch.Tensor, r_row: torch.Tensor):
    """q_row [U], r_row [U, C, k] (store rows; -1 = padding candidate). Returns cell features [U, C, k, P, 5],
    pair features [U, C, k, F_pair] (float), pair categoricals (q domain, r domain, q adduct, r adduct, r unit)."""
    pad = r_row < 0
    r = r_row.clamp(min=0)
    qm = peaks.mz[q_row]                        # [U, P]
    qi = peaks.inten[q_row].float()
    rm = peaks.mz[r]                            # [U, C, k, P]
    ri = peaks.inten[r].float()
    q_mode = peaks.mode[q_row][:, None, None]
    same_mode = peaks.mode[r] == q_mode
    shift = torch.where(same_mode, 0.0, torch.where(q_mode == 0, 2 * PROTON, -2 * PROTON))
    rm_d = rm + shift[..., None]
    q_prec = peaks.precursor[q_row][:, None, None]
    r_prec = peaks.precursor[r] + shift
    rm_s = rm_d + (q_prec - r_prec)[..., None]
    r_frag = (rm_d < r_prec[..., None] - 1.6) & (ri > 0)
    q_frag = (qm < peaks.precursor[q_row][:, None] - 1.6) & (qi > 0)

    tol = torch.clamp(qm * 1e-5, min=0.01)[:, None, None, :, None]          # [U,1,1,P,1]
    ri_ = ri[..., None, :]                                                     # [U,C,k,1,P]

    def channel(ref_mz, valid):
        d = (qm[:, None, None, :, None] - ref_mz[..., None, :]).abs()           # [U,C,k,P,P]
        v = valid[..., None, :]
        fine = (d <= tol) & v
        coarse = (d <= 0.3) & v
        m_fine = torch.where(fine, ri_, 0).amax(-1)
        m_coarse = torch.where(coarse, ri_, 0).amax(-1)
        err = torch.where(fine, d, 1.0).amin(-1) / tol[..., 0]
        # reference peaks explained by any query peak (fine / coarse)
        qv = (qi > 0)[:, None, None, :, None]
        ex_fine = ((d <= tol) & qv).any(-2)
        ex_coarse = ((d <= 0.3) & qv).any(-2)
        return m_fine, m_coarse, err.clamp(max=1.0), ex_fine, ex_coarse

    d_f, d_c, d_e, ex_f, ex_c = channel(rm_d, ri > 0)
    s_f, s_c, _, _, _ = channel(rm_s, r_frag)
    s_f = s_f * q_frag[:, None, None, :]
    s_c = s_c * q_frag[:, None, None, :]
    cell = torch.stack([d_f, d_c, d_e, s_f, s_c], -1)

    ri_sum = ri.sum(-1).clamp(min=1e-6)
    qw = qi / qi.sum(-1, keepdim=True).clamp(min=1e-6)
    q_ce = peaks.ce[q_row][:, None, None]
    r_ce = peaks.ce[r]
    q_unit = peaks.ce_unit[q_row][:, None, None]
    r_unit = peaks.ce_unit[r]
    ce_ok = (q_unit == r_unit) & (q_unit > 0) & torch.isfinite(q_ce) & torch.isfinite(r_ce)
    dce = torch.where(ce_ok, (q_ce - r_ce).abs() / 20.0, 0.0).clamp(max=5.0)
    pair = torch.stack([
        (ri * ex_f).sum(-1) / ri_sum, (ri * ex_c).sum(-1) / ri_sum,
        (qw[:, None, None] * (d_f > 0)).sum(-1), (qw[:, None, None] * (d_c > 0)).sum(-1),
        (qw[:, None, None] * (s_f > 0)).sum(-1),
        same_mode.float(), ((peaks.adduct[r] == peaks.adduct[q_row][:, None, None]) & (peaks.adduct[r] > 0)).float(),
        dce, ce_ok.float(), peaks.accurate[r], torch.log1p(peaks.n[r]) / 5, torch.log1p(peaks.n[q_row])[:, None, None].expand_as(dce) / 5,
        ((q_prec - r_prec).abs() / 50.0).clamp(max=5.0), (q_prec - r_prec).abs().lt(0.02).float(),
    ], -1)
    cats = (peaks.domain[q_row][:, None, None].expand_as(r), peaks.domain[r],
            peaks.adduct[q_row][:, None, None].expand_as(r), peaks.adduct[r], r_unit)
    cell = torch.where(pad[..., None, None], 0.0, cell)
    pair = torch.where(pad[..., None], 0.0, pair)
    return cell, pair, cats


def query_features(peaks: Peaks, q_row: torch.Tensor) -> torch.Tensor:
    """[U, P, 5]: m/z, sqrt intensity, neutral loss, fragment flag, padding flag."""
    qm = peaks.mz[q_row]
    qi = peaks.inten[q_row].float()
    prec = peaks.precursor[q_row][:, None]
    return torch.stack([qm / 1000, qi.sqrt(), ((prec - qm) / 500).clamp(-1, 5), (qm < prec - 1.6).float(), (qi > 0).float()], -1)


class Block(nn.Module):
    """Axial block over x [U, R, P, d]: attention along P (peaks of a row), then along R (rows at a peak), then MLP."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv1, self.qkv2 = nn.Linear(d, 3 * d), nn.Linear(d, 3 * d)
        self.o1, self.o2 = nn.Linear(d, d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def _attn(self, x, qkv, o, mask):
        # x [N, L, d]; mask [N, L] True = valid
        n, l, d = x.shape
        q, k, v = qkv(x).view(n, l, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return o(y.transpose(1, 2).reshape(n, l, d))

    def forward(self, x, row_mask, peak_mask):
        u, r, p, d = x.shape
        pm = peak_mask[:, None, :].expand(u, r, p).reshape(u * r, p)
        x = x + self._attn(self.n1(x).reshape(u * r, p, d), self.qkv1, self.o1, pm).view(u, r, p, d)
        xt = self.n2(x).transpose(1, 2).reshape(u * p, r, d)
        rm = row_mask[:, None, :].expand(u, p, r).reshape(u * p, r)
        x = x + self._attn(xt, self.qkv2, self.o2, rm).view(u, p, r, d).transpose(1, 2)
        return x + self.mlp(self.n3(x))


class Reader(nn.Module):
    def __init__(self, d: int = 64, blocks: int = 4, heads: int = 4):
        super().__init__()
        self.cell = nn.Linear(5, d)
        self.pair = nn.Linear(14, d)
        self.q_dom, self.r_dom = nn.Embedding(N_DOMAIN, d), nn.Embedding(N_DOMAIN, d)
        self.q_add, self.r_add = nn.Embedding(N_ADDUCT, d), nn.Embedding(N_ADDUCT, d)
        self.r_unit = nn.Embedding(N_UNIT, d)
        self.qpeak = nn.Linear(5, d)
        self.cell_mlp = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.pool = nn.Linear(d, 1)
        self.null = nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(d)
        self.peak_pool = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, cell, pair, cats, qfeat, cand_mask, unit_list, unit_pos, n_lists: int, s_max: int):
        """cell [U,C,k,P,5], pair [U,C,k,14], cats 5 x [U,C,k], qfeat [U,P,5], cand_mask [U,C] (valid candidates),
        unit_list/unit_pos [U] (list index in batch, scan slot). Returns logits [n_lists, 1 + C]."""
        u, c, k, p, _ = cell.shape
        acq = (self.pair(pair) + self.q_dom(cats[0]) + self.r_dom(cats[1]) + self.q_add(cats[2]) + self.r_add(cats[3])
               + self.r_unit(cats[4]))                                         # [U,C,k,d]
        qp = self.qpeak(qfeat)                                                  # [U,P,d]
        e = self.cell_mlp(self.cell(cell) + acq[:, :, :, None] + qp[:, None, None])   # [U,C,k,P,d]
        w = self.pool(e).softmax(dim=2)
        h = (w * e).sum(2)                                                      # [U,C,P,d]
        null = (self.null + qp)[:, None]                                        # [U,1,P,d]
        x = torch.cat([null, h], 1)
        row_mask = torch.cat([torch.ones_like(cand_mask[:, :1]), cand_mask], 1)
        peak_mask = qfeat[..., 4] > 0
        peak_mask[:, 0] = True
        for b in self.blocks:
            x = b(x, row_mask, peak_mask)
        x = self.norm(x)
        a = self.peak_pool(x).squeeze(-1).masked_fill(~peak_mask[:, None], float("-inf")).softmax(-1)
        z = self.head((a[..., None] * x).sum(2)).float()                       # [U, 1+C, 2], fp32 logits
        logit, gate = z[..., 0], z[..., 1]
        logit = logit.masked_fill(~row_mask, float("-inf"))
        L = logit.new_full((n_lists, s_max, 1 + c), 0.0)
        G = logit.new_full((n_lists, s_max, 1 + c), float("-inf"))
        L = L.index_put((unit_list, unit_pos), torch.where(row_mask, logit, 0.0))
        G = G.index_put((unit_list, unit_pos), gate.masked_fill(~row_mask, float("-inf")))
        g = torch.nan_to_num(G.softmax(1), nan=0.0)
        out = (g * L).sum(1)
        valid = (G > float("-inf")).any(1)
        return out.masked_fill(~valid, float("-inf"))
