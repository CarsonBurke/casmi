"""D4 / D6: a within-formula contrast prior on Morgan r2/2048 bits, cross-fitted by formula-group fold.

Each training list is one positive and up to 8 same-formula negatives (the 4 most similar of 32 uniform draws and 4
more); the loss is the softmax cross-entropy of the positive within its list, so the score learns
log p_pos(G) / p_neg(G) within a formula. Designs:
- np        positives: catalogue natural products (COCONUT | LOTUS); negatives: other identities of the formula.
- measured  positives: catalogue NPs with corpus spectra (measured); negatives: unmeasured catalogue NPs of the formula.
Every panel truth's series (rows at Tanimoto >= SERIES to any panel truth, the truths included) is dropped from all
training, positives and negatives alike. Fold k's model trains on formula groups outside fold k (5% of them held for early stopping) and scores
the panel queries whose formula is in fold k: truths and rivals alike are out of fold.

    PYTHONPATH=src python scripts/toys/prior/contrast.py --design np --arch mlp [--frac 1] [--full]
Output: score_<design>_<arch>[_f<frac>].parquet (q, row; row -1 = the truth), contrast_<name>.json.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.e2s.isomers import IsomerStore
from casmi.studies import prior as pr
from casmi.usage import Scope, process

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
OUT = "data/tmp/toys_20261119/prior/"
SERIES = 0.7
N_DRAW, N_NEAR, N_RAND = 32, 4, 4
BATCH = 512
THREADS = 2  # CSR matmul: 1-2 threads use ~8x less CPU per step than an 8-thread EmbeddingBag (profiled)


class Model(torch.nn.Module):
    """Score of a set of Morgan bits: a sum of per-bit embeddings (a CSR multi-hot matmul, the cheapest bag on CPU),
    then an MLP; `linear` is the sum of per-bit weights."""

    def __init__(self, arch: str, width: int = 256):
        super().__init__()
        self.arch = arch
        d = 1 if arch == "linear" else width
        self.emb = torch.nn.Parameter(
            torch.randn(2048, d) * (50**-0.5 if d > 1 else 0.0)
        )  # ~50 on-bits: h is O(1)
        self.b0 = torch.nn.Parameter(torch.zeros(d))
        if arch != "linear":
            self.mlp = torch.nn.Sequential(
                torch.nn.GELU(), torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Linear(width, 1)
            )

    def forward(self, crow, col):
        a = torch.sparse_csr_tensor(
            crow, col, torch.ones(len(col)), (len(crow) - 1, 2048), check_invariants=False
        )
        h = a @ self.emb + self.b0
        return h[:, 0] if self.arch == "linear" else self.mlp(h)[:, 0]


class Bits:
    """On-bit lists of a set of store rows (sorted, unique) and of extra fingerprints, gathered for a batch."""

    def __init__(self, fp, rows):
        self.rows = rows
        parts_off, parts_idx = [], []
        for lo in range(0, len(rows), 1 << 20):
            off, idx = pr.bit_lists(np.asarray(fp[rows[lo : lo + (1 << 20)]]))
            parts_off.append(np.diff(off))
            parts_idx.append(idx)
        lens = np.concatenate(parts_off)
        self.off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.idx = np.concatenate(parts_idx)

    def where(self, rows):
        u = np.searchsorted(self.rows, rows)
        assert (self.rows[u] == rows).all()
        return u

    def batch(self, u):
        """(crow, col) CSR tensors of the rows at positions u."""
        s, e = self.off[u], self.off[u + 1]
        lens = e - s
        crow = np.concatenate([[0], np.cumsum(lens)])
        pos = np.arange(int(crow[-1]), dtype=np.int64) + np.repeat(s - crow[:-1], lens)
        return torch.from_numpy(crow), torch.from_numpy(self.idx[pos].astype(np.int64))


def lists_loss(model, bits, lists):
    """Mean softmax cross-entropy of the positive (column 0) within each list of row positions (-1 = padding)."""
    valid = lists >= 0
    flat = lists[valid]
    s = model(*bits.batch(flat))
    full = torch.full(lists.shape, -torch.inf, dtype=s.dtype)
    full[torch.from_numpy(valid)] = s
    return -(full[:, 0] - torch.logsumexp(full, 1)).mean()


def train_fold(bits, lists, val, arch, log, max_epochs=12):
    torch.manual_seed(0)
    model = Model(arch)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(max_epochs):
        model.train()
        order = rng.permutation(len(lists))
        tl = 0.0
        for b in range(0, len(order), BATCH):
            loss = lists_loss(model, bits, lists[order[b : b + BATCH]])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * min(BATCH, len(order) - b)
        model.eval()
        with torch.no_grad():
            vl = sum(
                lists_loss(model, bits, val[b : b + 8192]).item() * len(val[b : b + 8192])
                for b in range(0, len(val), 8192)
            ) / len(val)
        hist.append((ep, tl / len(order), vl))
        log(f"  epoch {ep} train {tl / len(order):.4f} val {vl:.4f}")
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 2:
                break
    model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def score_fp(model, fp_rows):
    off, idx = pr.bit_lists(fp_rows)
    out = []
    for lo in range(0, len(fp_rows), 1 << 16):
        hi = min(lo + (1 << 16), len(fp_rows))
        s, e = off[lo], off[hi]
        crow = torch.from_numpy((off[lo : hi + 1] - s).astype(np.int64))
        out.append(model(crow, torch.from_numpy(idx[s:e].astype(np.int64))).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def main(args):
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)

    torch.set_num_threads(THREADS)
    s = IsomerStore(unmasked=True)
    flags = np.asarray(s.flags)
    n = len(flags)
    rep = np.asarray(s.ident) == np.arange(n, dtype=np.uint32)
    is_np = ((flags & pr.NP_FLAGS) > 0) & rep
    own = np.asarray(s.anchors.own)
    measured = np.zeros(n, bool)
    measured[own[own >= 0]] = True
    if args.design == "np":
        pos_mask, eligible = is_np, rep & ~is_np
    else:
        pos_mask, eligible = is_np & measured, is_np & ~measured
    del rep
    pos = np.flatnonzero(pos_mask)
    g = s.group_of(pos)
    # groups with at least one eligible negative
    has = np.add.reduceat(eligible, s.group_off[:-1], dtype=np.int64)
    keep = has[g] > 0
    pos, g = pos[keep], g[keep]
    t_fp = np.load(OUT + "t_fp.npy")
    series = pr.series_mask(t_fp, np.ascontiguousarray(s.fp[pos]), SERIES)
    log(f"positives {len(pos):,}; series of panel truths dropped {int(series.sum()):,}")
    pos, g = pos[~series], g[~series]
    if args.frac < 1:  # data-scaling curve: a uniform share of the positives (nested across fractions)
        keep = np.random.default_rng(1).random(len(pos)) < args.frac
        pos, g = pos[keep], g[keep]
    neg = np.empty((len(pos), N_NEAR + N_RAND), np.int64)
    pr.draw_negatives(s.fp, s.group_off, s.group_rep, eligible, pos, g, N_DRAW, N_NEAR, N_RAND, 0, neg)
    # the series is held out of both labels: a negative in a panel truth's series would teach "non-NP here"
    u, inv = np.unique(neg[neg >= 0], return_inverse=True)
    neg_series = pr.series_mask(t_fp, np.asarray(s.fp[u]), SERIES)
    neg[neg >= 0] = np.where(neg_series[inv], -1, neg[neg >= 0])
    neg = -np.sort(-neg, 1)  # valid negatives first, padding last
    live = (neg >= 0).any(1)
    log(
        f"negatives in the series dropped {int(neg_series.sum()):,} of {len(u):,} distinct; lists left without a "
        f"negative {int((~live).sum()):,}"
    )
    pos, g, neg = pos[live], g[live], neg[live]
    lists_rows = np.concatenate([pos[:, None], neg], 1)
    log(f"lists {len(pos):,}; negatives per list {np.mean((neg >= 0).sum(1)):.2f}")
    rows = np.unique(lists_rows[lists_rows >= 0])
    bits = Bits(s.fp, rows)
    lists = np.where(lists_rows >= 0, np.searchsorted(rows, np.maximum(lists_rows, 0)), -1)
    log(f"bit lists for {len(rows):,} rows ({bits.idx.nbytes / 2**20:.0f} MiB)")
    fold = pr.fold_of(g)
    val_group = (np.asarray(g, np.uint64) * np.uint64(0x9E3779B1) % np.uint64(100)) < np.uint64(5)

    Q = pl.read_parquet(OUT + "queries.parquet", columns=["q", "group"])
    q_fold = pr.fold_of(Q["group"].to_numpy())
    R = pl.read_parquet(OUT + "rivals.parquet", columns=["q", "row", "tan"])
    if not args.full:
        R = R.filter(pl.col("tan") > 0.3)
    rq, rr = R["q"].to_numpy(), R["row"].to_numpy()
    out_q, out_row, out_s = [], [], []
    report = {"args": vars(args), "positives": int(len(pos)), "folds": []}
    for k in range(pr.FOLDS):
        tr = (fold != k) & ~val_group
        va = (fold != k) & val_group
        log(f"fold {k}: train lists {int(tr.sum()):,}, val {int(va.sum()):,}")
        model, hist = train_fold(bits, lists[tr], lists[va], args.arch, log)
        qs = np.flatnonzero(q_fold == k)
        ts = score_fp(model, t_fp[qs])
        m = np.isin(rq, qs)
        rows_k = rr[m]
        order = np.argsort(rows_k, kind="stable")
        sc = np.empty(len(rows_k), np.float32)
        for lo in range(0, len(order), 1 << 20):
            sel = order[lo : lo + (1 << 20)]
            sc[sel] = score_fp(model, np.asarray(s.fp[rows_k[sel]]))
        out_q += [qs, rq[m]]
        out_row += [np.full(len(qs), -1), rows_k]
        out_s += [ts, sc]
        report["folds"].append({"fold": k, "train": int(tr.sum()), "val": int(va.sum()), "history": hist})
        log(f"fold {k} scored {len(qs)} truths, {int(m.sum()):,} rivals")
    name = f"{args.design}_{args.arch}" + (f"_f{args.frac:g}" if args.frac < 1 else "")
    pl.DataFrame(
        {
            "q": np.concatenate(out_q).astype(np.int32),
            "row": np.concatenate(out_row),
            "score": np.concatenate(out_s),
        }
    ).write_parquet(OUT + f"score_{name}.parquet")
    return name, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["np", "measured"], default="np")
    ap.add_argument("--arch", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--full", action="store_true", help="score every rival, not only the confusable")
    args = ap.parse_args()
    with Scope() as scope:
        name, report = main(args)
    report.update({"scope": scope.report(), "main": process()})
    Path(OUT + f"contrast_{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("scope", "main")}))
