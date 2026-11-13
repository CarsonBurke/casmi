"""DreaMS evidence columns for every (qid, ik14) row of the frozen A3 shortlist (one GPU job).

M[q, m] = max cosine between query q's spectra and the same-polarity library spectra of structure m (library and
holdouts from prep.py; the query's own structure is removed for C2/C3, as the analog features do). Per candidate c
with Morgan bits (r2, 2048; Tanimoto T exact via popcounts):

  dre_self   M[q, c]: the candidate's own library spectra (C1-type evidence; null when it has none)
  dre_nbr    max M[q, m] over library structures m != c with T(c, m) >= 0.7 (analog transfer; null when none)
  dre_kern   sum k M / sum k, k = exp(GAMMA (T - 1)) over m != c with T >= 0.4 (Nadaraya-Watson estimate of how
             much c's own spectrum would resemble q, from its structural neighbours; null when none)
  dre_ana    sum_m softmax(BETA M[q])_m T(c, m) over every library structure (incl. c): expected Tanimoto to the
             structures whose spectra resemble q; BETA per run so the softmax's effective size is ~25 structures
             in the median query (label-free; casmi.analogs keeps 25 analogs)

Every sum runs over the full library: no top-k truncation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "data/tmp/dreams_20261108/feat"
T_HARD, T_SOFT, GAMMA = 0.7, 0.4, 10.0
INVALID = -2.0


@triton.jit
def _kernel(cfp, lfp, cpc, lpc, cq, cself, M, qmax, out, n_c, n_m, m_stride, beta, gamma,
            T_HARD: tl.constexpr, T_SOFT: tl.constexpr, WORDS: tl.constexpr, BC: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    c = pid * BC + tl.arange(0, BC)
    cm = c < n_c
    pa = tl.load(cpc + c, mask=cm, other=0).to(tl.float32)
    q = tl.load(cq + c, mask=cm, other=0).to(tl.int64)
    me = tl.load(cself + c, mask=cm, other=-1)
    qm = tl.load(qmax + q, mask=cm, other=0.0)
    best = tl.full((BC,), -3.0, tl.float32)
    knum = tl.zeros((BC,), tl.float32)
    kden = tl.zeros((BC,), tl.float32)
    anum = tl.zeros((BC,), tl.float32)
    aden = tl.zeros((BC,), tl.float32)
    for m0 in range(0, n_m, BM):
        m = m0 + tl.arange(0, BM)
        mm = m < n_m
        inter = tl.zeros((BC, BM), tl.int32)
        for w in tl.static_range(WORDS):
            a = tl.load(cfp + w * n_c + c, mask=cm, other=0)
            b = tl.load(lfp + w * n_m + m, mask=mm, other=0)
            inter += libdevice.popc(a[:, None] & b[None, :])
        pb = tl.load(lpc + m, mask=mm, other=0).to(tl.float32)
        fi = inter.to(tl.float32)
        un = pa[:, None] + pb[None, :] - fi
        t = tl.where(un > 0, fi / tl.maximum(un, 1.0), 0.0)
        v = tl.load(M + q[:, None] * m_stride + m[None, :], mask=cm[:, None] & mm[None, :], other=-2.0).to(tl.float32)
        valid = v > -1.5
        other = valid & (m[None, :] != me[:, None])
        best = tl.maximum(best, tl.max(tl.where(other & (t >= T_HARD), v, -3.0), 1))
        k = tl.where(other & (t >= T_SOFT), tl.exp(gamma * (t - 1.0)), 0.0)
        knum += tl.sum(k * v, 1)
        kden += tl.sum(k, 1)
        e = tl.where(valid, tl.exp(beta * (v - qm[:, None])), 0.0)
        anum += tl.sum(e * t, 1)
        aden += tl.sum(e, 1)
    tl.store(out + 0 * n_c + c, best, mask=cm)
    tl.store(out + 1 * n_c + c, knum, mask=cm)
    tl.store(out + 2 * n_c + c, kden, mask=cm)
    tl.store(out + 3 * n_c + c, anum, mask=cm)
    tl.store(out + 4 * n_c + c, aden, mask=cm)


def popcount(fp: np.ndarray) -> np.ndarray:
    return np.bitwise_count(fp).sum(1).astype(np.int32)


@torch.inference_mode()
def build_m(emb: torch.Tensor, lib: pl.DataFrame, qs: pl.DataFrame, mols: np.ndarray, qids: np.ndarray) -> torch.Tensor:
    """(len(qids), len(mols)) fp16 max same-polarity cosine; INVALID where no usable spectrum."""
    dev = emb.device
    L = emb[torch.from_numpy(lib["emb"].to_numpy()).to(dev)]
    lpos = torch.from_numpy(lib["positive"].to_numpy()).to(dev)
    lcol = torch.from_numpy(np.searchsorted(mols, lib["mol_id"].to_numpy())).to(dev)
    excl_col = np.searchsorted(mols, qs["exclude_mol"].to_numpy())
    excl_col = np.where((qs["exclude_mol"].to_numpy() >= 0) & (excl_col < len(mols))
                        & (mols[np.minimum(excl_col, len(mols) - 1)] == qs["exclude_mol"].to_numpy()), excl_col, -1)
    Q = emb[torch.from_numpy(qs["emb"].to_numpy()).to(dev)]
    qpos = torch.from_numpy(qs["positive"].to_numpy()).to(dev)
    qrow = torch.from_numpy(np.searchsorted(qids, qs["qid"].to_numpy())).to(dev)
    ex = torch.from_numpy(excl_col).to(dev)
    M = torch.full((len(qids), len(mols)), INVALID, dtype=torch.float16, device=dev)
    for a in range(0, len(Q), 64):
        b = min(a + 64, len(Q))
        s = Q[a:b] @ L.T  # (64, n_lib)
        bad = (qpos[a:b, None] != lpos[None, :]) | (lcol[None, :] == ex[a:b, None])
        s.masked_fill_(bad, INVALID)
        per = torch.full((b - a, len(mols)), INVALID, dtype=torch.float16, device=dev)
        per.index_reduce_(1, lcol, s, "amax")
        M.index_reduce_(0, qrow[a:b], per, "amax")
    return M


def effective_size(M: torch.Tensor, beta: float, rows: torch.Tensor) -> float:
    x = M[rows].float()
    x = torch.where(x > -1.5, x * beta, torch.full_like(x, -torch.inf))
    p = torch.softmax(x, 1)
    return float((1.0 / (p * p).sum(1)).median())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=Path, required=True, help="directory of emb_K.npy shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-size", type=float, default=25.0)
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    shards = sorted(args.emb.glob("emb_*.npy"), key=lambda p: int(p.stem.split("_")[1]))
    emb = torch.cat([torch.from_numpy(np.load(p)) for p in shards]).to(dev)
    assert len(emb) == len(np.load(ROOT / "data/tmp/dreams_20261108/emb/rows.npy"))
    lib = pl.read_parquet(FEAT / "lib.parquet")
    qs = pl.read_parquet(FEAT / "query_spectra.parquet")
    cands = pl.read_parquet(FEAT / "cands.parquet")
    mols = np.load(FEAT / "lib_mols.npy")
    qids = np.unique(cands["qid"].to_numpy())
    qs = qs.filter(pl.col("qid").is_in(qids.tolist()))
    M = build_m(emb, lib, qs, mols, qids)
    del emb
    torch.cuda.empty_cache()
    valid = M > -1.5
    print(f"M {tuple(M.shape)} built {time.time() - t0:.0f}s; valid share {valid.float().mean():.3f}; "
          f"query max cos median {M.float().max(1).values.median():.3f}", flush=True)
    # Label-free BETA: the softmax over structures has a median effective size of target_size.
    sample = torch.arange(0, len(qids), 7, device=dev)
    lo, hi = 1.0, 400.0
    for _ in range(30):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if effective_size(M, mid, sample) > args.target_size else (lo, mid)
    beta = (lo * hi) ** 0.5
    print(f"beta {beta:.2f}: median effective size {effective_size(M, beta, sample):.1f}", flush=True)
    qmax = torch.where(valid, M.float(), torch.full_like(M, -torch.inf, dtype=torch.float32)).max(1).values
    qmax = torch.where(torch.isfinite(qmax), qmax, torch.zeros_like(qmax)).contiguous()

    cfp = np.load(FEAT / "cand_fp.npy")
    lfp = np.load(FEAT / "lib_fp.npy")
    n_c, n_m = len(cfp), len(lfp)
    cq = np.searchsorted(qids, cands["qid"].to_numpy()).astype(np.int32)
    self_mol = cands["self_mol"].to_numpy()
    scol = np.searchsorted(mols, self_mol)
    scol = np.where((self_mol >= 0) & (scol < n_m) & (mols[np.minimum(scol, n_m - 1)] == self_mol), scol, -1).astype(np.int32)
    g = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)  # noqa: E731
    cfp_t, lfp_t = g(cfp.view(np.int64).T), g(lfp.view(np.int64).T)
    out = torch.empty((5, n_c), dtype=torch.float32, device=dev)
    BC, BM = 64, 64
    t1 = time.time()
    _kernel[(triton.cdiv(n_c, BC),)](cfp_t, lfp_t, g(popcount(cfp)), g(popcount(lfp)), g(cq), g(scol), M, qmax, out,
                                     n_c, n_m, M.stride(0), beta, GAMMA, T_HARD=T_HARD, T_SOFT=T_SOFT, WORDS=32,
                                     BC=BC, BM=BM, num_warps=8)
    torch.cuda.synchronize()
    print(f"kernel {time.time() - t1:.0f}s over {n_c} x {n_m} pairs", flush=True)
    o = out.cpu().numpy()
    # Exact CPU check of the kernel on a few hundred rows.
    rng = np.random.default_rng(0)
    chk = rng.choice(n_c, 300, replace=False)
    bits_l = np.unpackbits(lfp.view(np.uint8), axis=1).astype(np.float32)
    pl_ = bits_l.sum(1)
    errs = []
    for i in chk:
        bc = np.unpackbits(cfp[i].view(np.uint8)).astype(np.float32)
        inter = bits_l @ bc
        t = np.where(pl_ + bc.sum() - inter > 0, inter / np.maximum(pl_ + bc.sum() - inter, 1), 0)
        v = M[int(cq[i])].float().cpu().numpy()
        val = v > -1.5
        oth = val & (np.arange(n_m) != scol[i])
        h = oth & (t >= T_HARD)
        best = v[h].max() if h.any() else -3.0
        e = np.where(val, np.exp(beta * (v - qmax[cq[i]].item())), 0)
        errs.append([abs(best - o[0, i]), abs((e * t).sum() / max(e.sum(), 1e-30) - o[3, i] / max(o[4, i], 1e-30))])
    print(f"kernel vs CPU max abs err: nbr {np.max([x[0] for x in errs]):.2e}, ana {np.max([x[1] for x in errs]):.2e}",
          flush=True)
    srow = M[g(cq).long(), g(np.maximum(scol, 0)).long()].float().cpu().numpy()
    feats = cands.select("qid", "ik14").with_columns(
        dre_self=pl.Series(np.where((scol >= 0) & (srow > -1.5), srow, np.nan)),
        dre_nbr=pl.Series(np.where(o[0] > -1.5, o[0], np.nan)),
        dre_kern=pl.Series(np.where(o[2] > 0, o[1] / np.maximum(o[2], 1e-30), np.nan)),
        dre_ana=pl.Series(np.where(o[4] > 0, o[3] / np.maximum(o[4], 1e-30), np.nan)),
    ).fill_nan(None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    t = cands["is_true"].to_numpy()
    summary = {"beta": beta, "gamma": GAMMA, "t_hard": T_HARD, "t_soft": T_SOFT, "rows": n_c, "lib_structures": n_m,
               "null_share": {c: feats[c].null_count() / n_c for c in feats.columns[2:]},
               "null_share_truth": {c: float(feats[c].is_null().to_numpy()[t].mean()) for c in feats.columns[2:]}}
    (args.out.with_suffix(".json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
