"""Toy T-B scorers: train one design listwise over real same-formula rivals, read it on held-out series.

    python scripts/toys/discriminate/train.py --arm frag --fold 0 [--frac 1] [--steps 4000] [--name NAME]

Every arm scores (view, candidate) and is trained with a softmax over the truth and `K` sampled rivals of its
formula's store bucket (half from the rivals holding a flavonoid core, half from the rest), so the loss is the
rank the read measures. Arms:
  prior  structure only (pooled GNN -> scalar): what knowing the domain buys, no spectrum
  dual   contrastive two-tower: token transformer -> z_s, GNN -> z_g, score z_s . z_g
  cross  annotated-formula tokens cross-attend to the candidate's atoms (no fragment information)
  frag   fragment explanation: a token is explained by the candidate's bond-cleavage fragments (k <= 3) of its
         heavy formula, H within +-3; per (token, fragment) a learned logit from the fragment's atoms (mean of
         GNN states over its mask), its cut count and H shift, and the token; per token logsumexp over its
         fragments, or a learned unexplained logit; score = sum_t sigmoid(gate(t)) logsigmoid(that logit)
  fwd    forward presence likelihood on frag's fragment states, trained on truths only (no rivals): per fragment and
         H shift a Bernoulli logit that its ion is seen; an ion of several fragments is a noisy-OR; score = log p(the
         view's token set | candidate) = sum over the candidate's ions of log p(seen or not) + LOG_EPS per token none
         of its ions explains. The likelihood objective F uses, on the same inputs as frag: the objective contrast.
  frag+prior, cross+prior: the arm plus the structure term
Data: everything resident on the GPU (pack, lists, views); no loader.

Read: every read view of the held-out fold's queries against its whole bucket. Per query: better/tied counts ->
expected RR@25 (`casmi.metric.expected_rr`), top-1; also within in-core rivals and within out-of-core rivals.
Model selection on an inner dev split of the training series (10%), read every `--every` steps; the test fold is
read once, at the selected step. Writes runs/<name>/: result.json, test.parquet (per view), scores.parquet
(every test candidate's score), best.pt, tb/.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path("/home/marvin/Documents/repositories/casmi")
DATA = ROOT / "data/tmp/toys_20261119/discriminate"
RUNS = DATA / "runs"
D = 128
DH = 3  # H shift window of a fragment explaining a token
MAX_TOK = 256  # tokens a view keeps (by max weight); read views: median 72, p90 181
LOG_EPS = -4.0  # fwd: log-probability of a token no ion of the candidate explains (not learnable from truths alone)


def ragged(off: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat positions of the ranges off[idx]:off[idx+1], and which entry of idx each came from."""
    start, n = off[idx], off[idx + 1] - off[idx]
    owner = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), n)
    base = torch.repeat_interleave(start - torch.cumsum(n, 0) + n, n)
    return base + torch.arange(int(n.sum()), device=idx.device), owner


def match_pairs(t_slot, t_gid, t_h, f_slot, f_gid, f_h, dh_max: int = DH):
    """(fragment, token, shift + dh_max) of every fragment and token of one view slot with the same heavy formula and
    token H - fragment H = shift, |shift| <= dh_max. Tokens are unique per (slot, gid, h)."""
    tkey = (t_slot.long() << 40) | (t_gid << 8) | (t_h + 16)
    if len(tkey) == 0:  # no view holds a token: nothing to match
        e = torch.zeros(0, dtype=torch.long, device=t_gid.device)
        return e, e, e
    order = torch.argsort(tkey)
    sk = tkey[order]
    fk = (f_slot.long() << 40) | (f_gid << 8)
    pf, pt, pdh = [], [], []
    for dh in range(-dh_max, dh_max + 1):
        k = fk | (f_h + dh + 16)
        at = torch.searchsorted(sk, k).clamp(max=len(sk) - 1)
        hit = sk[at] == k
        pf.append(torch.nonzero(hit).squeeze(-1))
        pt.append(order[at[hit]])
        pdh.append(torch.full((int(hit.sum()),), dh + dh_max, device=t_gid.device, dtype=torch.long))
    return torch.cat(pf), torch.cat(pt), torch.cat(pdh)


class Data:
    def __init__(self, device: torch.device):
        t = lambda a, dt=None: torch.as_tensor(np.asarray(a), device=device, dtype=dt)
        p = DATA / "pack"
        # native dtypes resident (5.7 GB); gathers widen to int64
        for name, file in (("atom_off", "atom_off"), ("atom_feat", "atom_feat"), ("bond_off", "bond_off"), ("bonds", "bonds"),
                           ("bond_feat", "bond_feat"), ("frag_off", "frag_off"), ("frag_gid", "frag_heavy"), ("frag_h", "frag_h"),
                           ("frag_cuts", "frag_cuts")):
            setattr(self, name, t(np.load(p / f"{file}.npy")))
        self.frag_lo = t(np.load(p / "frag_lo.npy").view(np.int64))
        self.frag_hi = t(np.load(p / "frag_hi.npy").view(np.int64))
        v = np.load(DATA / "views.npz")
        self.v_qid = v["qid"]
        self.v_kind = v["kind"]
        self.t_off = t(v["t_off"], torch.int64)
        self.v_nspec = t(v["nspec"], torch.float32)
        self.v_wm, self.v_wu = t(v["w_matched"], torch.float32), t(v["w_unmatched"], torch.float32)
        self.t_gid = t(v["gid"], torch.int64)
        self.t_h = t(v["h"], torch.int64)
        self.t_feat = t(v["feats"], torch.float32)
        self.n_feat = self.t_feat.shape[1]
        q = pl.read_parquet(DATA / "queries.parquet")
        self.q = q
        lists = pl.read_parquet(DATA / "lists.parquet")
        cands = pl.read_parquet(DATA / "cands.parquet", columns=["row"]).with_row_index("cand")
        riv = pl.read_parquet(DATA / "rivals.parquet", columns=["row", "core", "member", "pc_literature"])
        cands = cands.join(riv, on="row", how="left", maintain_order="left").with_columns(
            pl.col("core").fill_null(255), pl.col("member").fill_null(False))  # a truth outside the store: core unknown
        self.core = cands["core"].to_numpy().copy()  # writable: the truths outside the store are filled below
        self.member = cands["member"].to_numpy()
        lists = lists.sort("qid", "cand")
        self.l_cand = lists["cand"].to_numpy().astype(np.int64)
        self.l_true = lists["is_true"].to_numpy()
        self.l_tan = lists["tan"].to_numpy()
        lq = lists["qid"].to_numpy()
        self.l_off = np.searchsorted(lq, np.arange(len(q) + 1))
        # the truth outside the store has core 255: read its core from the truth table
        tcore = dict(zip(q["qid"].to_list(), q["core"].to_list(), strict=True))
        for qi in range(len(q)):
            a, b = self.l_off[qi], self.l_off[qi + 1]
            c = self.l_cand[a:b][self.l_true[a:b]]
            for x in c:
                if self.core[x] == 255:
                    self.core[x] = tcore[qi]
        self.core[self.core == 255] = 0
        self.l_core = self.core[self.l_cand] > 0
        self.device = device

    def views_of(self, qids: np.ndarray, kind: int) -> np.ndarray:
        m = np.isin(self.v_qid, qids) & (self.v_kind == kind)
        return np.flatnonzero(m)


class GNN(nn.Module):
    SIZES = (16, 7, 5, 5, 2, 4, 10, 8, 7)

    def __init__(self, layers: int = 5):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(s + 1, D) for s in self.SIZES])
        self.bemb = nn.ModuleList([nn.Embedding(6, D) for _ in range(3)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(D) for _ in range(layers)])

    def forward(self, af: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        h = sum(e(af[:, i].clamp(0, s)) for i, (e, s) in enumerate(zip(self.emb, self.SIZES, strict=True)))
        e = sum(m(bf[:, i].clamp(0, 5)) for i, m in enumerate(self.bemb))
        s2, d2 = torch.cat([src, dst]), torch.cat([dst, src])
        e2 = torch.cat([e, e])
        for mlp, norm in zip(self.mlps, self.norms, strict=True):
            msg = Fn.gelu(h[s2] + e2)
            agg = torch.zeros_like(h).index_add_(0, d2, msg)
            h = norm(h + mlp(h + agg))
        return h


class Scorer(nn.Module):
    def __init__(self, arm: str, n_feat: int, head: str = "free", pair: str = "concat", gate_bias: float | None = None):
        super().__init__()
        self.arm = arm.split("+")[0]
        self.head, self.pair_form = head, pair
        self.prior = arm.endswith("+prior") or arm == "prior"
        self.gnn = GNN()
        self.tok = nn.Sequential(nn.Linear(n_feat, D), nn.GELU(), nn.Linear(D, D))
        if self.prior:
            self.prior_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        if self.arm == "dual":
            layer = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.0, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 2)
            self.zs, self.zg = nn.Linear(D, D), nn.Linear(D, D)
        if self.arm == "cross":
            self.ca = nn.ModuleList([nn.MultiheadAttention(D, 4, batch_first=True) for _ in range(2)])
            self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D)) for _ in range(2)])
            self.ln = nn.ModuleList([nn.LayerNorm(D) for _ in range(2)])
            self.out = nn.Linear(D, 1)
            self.gate = nn.Linear(D, 1)
            if gate_bias is not None:
                nn.init.constant_(self.gate.bias, gate_bias)
        if self.arm in ("frag", "fwd"):
            self.cut_emb = nn.Embedding(5, D)
            # pair logit MLP([fragment, token, shift]) with its first layer factorised: per fragment and per token
            # projections added per pair, so no (pairs, 3D) input is built
            if pair == "factor":
                self.pair_f = nn.Linear(D, 2 * D)
                self.pair_t = nn.Linear(D, 2 * D, bias=False)
                self.pair_d = nn.Embedding(2 * DH + 1, 2 * D)
                nn.init.normal_(self.pair_d.weight, std=0.02)
            else:  # "concat": Linear over [fragment, token, shift embedding] (round 1's form; builds (pairs, 3D))
                self.dh_emb = nn.Embedding(2 * DH + 1, D)
                self.pair_in = nn.Linear(3 * D, 2 * D)
            self.pair = nn.Sequential(nn.GELU(), nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 1))
            self.null = nn.Linear(D, 1)
            self.gate = nn.Linear(D, 1)
            if gate_bias is not None:  # -3: token weights start near .05, the list scores near uniform
                nn.init.constant_(self.gate.bias, gate_bias)
        if self.arm == "fwd":
            self.ion = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, 2 * DH + 1))

    def frag_states(self, dv: "Data", h: torch.Tensor, gpos: torch.Tensor, cand_of: torch.Tensor, a_start: torch.Tensor) -> torch.Tensor:
        """Fragment embedding: the mean GNN state of its atoms (from the masks) plus its cut-count embedding."""
        bits = torch.arange(64, device=h.device)
        lo = ((dv.frag_lo[gpos][:, None] >> bits) & 1).bool()
        hi = ((dv.frag_hi[gpos][:, None] >> bits) & 1).bool()
        fi, ai = torch.nonzero(torch.cat([lo, hi], 1), as_tuple=True)
        ga = a_start[cand_of[fi]] + ai
        n = torch.bincount(fi, minlength=len(gpos))
        # mean over each fragment's atoms without materialising h[ga] (fi is sorted: nonzero is row-major)
        fe = Fn.embedding_bag(ga, h, torch.cumsum(n, 0) - n, mode="mean")
        return fe + self.cut_emb(dv.frag_cuts[gpos].long().clamp(0, 4))

    def forward(self, data: Data, views: torch.Tensor, cands: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        """Score of candidate cands[i] for view views[owner[i]]."""
        dv = data
        a_pos, a_own = ragged(dv.atom_off, cands)
        b_pos, b_own = ragged(dv.bond_off, cands)
        a_start = torch.cumsum(dv.atom_off[cands + 1] - dv.atom_off[cands], 0) - (dv.atom_off[cands + 1] - dv.atom_off[cands])
        bonds = dv.bonds[b_pos].long() + a_start[b_own, None]
        h = self.gnn(dv.atom_feat[a_pos].long(), bonds[:, 0], bonds[:, 1], dv.bond_feat[b_pos].long())
        n_c = len(cands)
        n_at = (dv.atom_off[cands + 1] - dv.atom_off[cands]).float()
        pooled = torch.zeros(n_c, D, device=h.device, dtype=h.dtype).index_add_(0, a_own, h) / n_at[:, None]
        score = torch.zeros(n_c, device=h.device, dtype=torch.float32)
        if self.prior:
            score = score + self.prior_head(pooled).squeeze(-1).float()
        if self.arm == "prior":
            return score
        # tokens of the views, padded
        t_pos, t_own = ragged(dv.t_off, views)
        n_t = dv.t_off[views + 1] - dv.t_off[views]
        T = max(1, int(n_t.max().clamp(max=MAX_TOK)))  # a view may hold no matched peak
        rank = torch.arange(len(t_pos), device=h.device) - (torch.cumsum(n_t, 0) - n_t)[t_own]
        keep = rank < T
        t_pos, t_own, rank = t_pos[keep], t_own[keep], rank[keep]
        tf = self.tok(dv.t_feat[t_pos])
        tok = torch.zeros(len(views), T, D, device=h.device, dtype=tf.dtype)
        tok[t_own, rank] = tf
        tmask = torch.zeros(len(views), T, dtype=torch.bool, device=h.device)
        tmask[t_own, rank] = True
        if self.arm == "dual":
            keys = tmask.clone()
            keys[:, 0] = True  # a view without tokens attends to one zero token, not to nothing
            z = self.enc(tok, src_key_padding_mask=~keys)
            z = (z * tmask[..., None]).sum(1) / tmask.sum(1, keepdim=True).clamp(min=1)
            zs = Fn.normalize(self.zs(z), dim=-1)
            zg = Fn.normalize(self.zg(pooled), dim=-1)
            return score + 20.0 * (zs[owner] * zg).sum(-1).float()
        if self.arm == "cross":
            A = int(n_at.max())
            local = torch.arange(len(a_pos), device=h.device) - a_start[a_own]
            at = torch.zeros(n_c, A, D, device=h.device, dtype=h.dtype)
            at[a_own, local] = h
            amask = torch.zeros(n_c, A, dtype=torch.bool, device=h.device)
            amask[a_own, local] = True
            x = tok[owner]
            for ca, ff, ln in zip(self.ca, self.ff, self.ln, strict=True):
                y, _ = ca(ln(x), at, at, key_padding_mask=~amask, need_weights=False)
                x = x + y
                x = x + ff(x)
            m = tmask[owner]
            g = Fn.softplus(self.gate(tok[owner])).squeeze(-1)
            return score + (self.out(x).squeeze(-1) * g * m).sum(1).float()
        if self.arm == "fwd":
            return score + self.likelihood(dv, h, a_start, cands, owner, views, t_pos, t_own)
        # frag: match fragments of each candidate to its view's tokens on (gid, h + shift)
        f_pos, f_own = ragged(dv.frag_off, cands)
        slot = owner[f_own]
        pf, pt, pdh = match_pairs(t_own, dv.t_gid[t_pos], dv.t_h[t_pos], slot, dv.frag_gid[f_pos].long(), dv.frag_h[f_pos].long())
        uf, inv = torch.unique(pf, return_inverse=True)
        gpos = f_pos[uf]
        fe = self.frag_states(dv, h, gpos, f_own[uf], a_start)
        if self.pair_form == "factor":
            pre = self.pair_f(fe)[inv] + self.pair_t(tf)[pt] + self.pair_d(pdh)
        else:
            pre = self.pair_in(torch.cat([fe[inv], tf[pt], self.dh_emb(pdh)], -1))
        logit = self.pair(pre).squeeze(-1).float()
        # per (candidate, token): logsumexp over its fragments
        cand_p = f_own[pf]
        tokidx = rank[pt]
        seg = cand_p * T + tokidx
        mx = torch.full((n_c * T,), -1e4, device=h.device).scatter_reduce(0, seg, logit, "amax")
        se = torch.zeros(n_c * T, device=h.device).index_add_(0, seg, torch.exp(logit - mx[seg]))
        explained = se > 0
        lse = torch.where(explained, mx + torch.log(se.clamp(min=1e-30)), torch.zeros_like(se))
        null = self.null(tok).squeeze(-1).float()[owner].reshape(-1)  # per token, gathered per candidate
        # per token the log-probability that the candidate accounts for it (bounded above, gradient <= 1), weighted
        # by a bounded token gate: unbounded terms and softplus gates exploded at lr 1e-3 and left the gates dead
        m = torch.where(explained, lse, null).reshape(n_c, T)
        if self.head == "bounded":
            m, g = Fn.logsigmoid(m), torch.sigmoid(self.gate(tok))
        elif self.head == "tanh":  # either sign, |m| < 5, gate in (0, 1)
            m, g = 5.0 * torch.tanh(m / 5.0), torch.sigmoid(self.gate(tok))
        else:  # "free": the raw logit and a softplus gate (round 1's form)
            g = Fn.softplus(self.gate(tok))
        g = (g.squeeze(-1).float() * tmask)[owner]
        return score + (g * m).sum(1)

    def likelihood(self, dv, h, a_start, cands, owner, views, t_pos, t_own) -> torch.Tensor:
        """log p(token set of view owner[i] | cands[i]) under the per-ion Bernoulli model."""
        f_pos, f_own = ragged(dv.frag_off, cands)
        logit = self.ion(self.frag_states(dv, h, f_pos, f_own, a_start)).float()  # (nF, 2DH+1)
        shift = torch.arange(-DH, DH + 1, device=h.device)
        ion_h = dv.frag_h[f_pos].long()[:, None] + shift + 16
        key = (f_own[:, None] << 40) | (dv.frag_gid[f_pos].long()[:, None] << 8) | ion_h
        u, inv = torch.unique(key.reshape(-1), return_inverse=True)
        absent = torch.zeros(len(u), device=h.device).index_add_(0, inv, -Fn.softplus(logit.reshape(-1)))  # noisy-OR
        # log(1 - exp(absent)); absent is clamped off 0 (softplus underflows for very negative logits), so neither
        # branch of the where is -inf (an inf in the unselected branch still makes the gradient NaN)
        absent = absent.clamp(max=-1e-6)
        present = torch.where(absent > -0.693, torch.log(-torch.expm1(absent)), torch.log1p(-torch.exp(absent)))
        ion_c = u >> 40
        tkey = (t_own << 40) | (dv.t_gid[t_pos] << 8) | (dv.t_h[t_pos] + 16)
        sk = torch.sort(tkey).values
        qk = (owner[ion_c] << 40) | (u & ((1 << 40) - 1))
        if len(sk):
            seen = sk[torch.searchsorted(sk, qk).clamp(max=len(sk) - 1)] == qk
        else:
            seen = torch.zeros(len(qk), dtype=torch.bool, device=qk.device)
        n_c = len(cands)
        ll = torch.zeros(n_c, device=h.device).index_add_(0, ion_c, torch.where(seen, present, absent))
        hit = torch.zeros(n_c, device=h.device).index_add_(0, ion_c, seen.float())
        n_tok = torch.bincount(t_own, minlength=len(views)).float()[owner]
        return ll + LOG_EPS * (n_tok - hit)


def listwise(s: torch.Tensor, owner: torch.Tensor, target: torch.Tensor, n: int) -> torch.Tensor:
    """Mean over the n lists of -log softmax(s within its list)[its truth]."""
    mx = torch.full((n,), -1e9, device=s.device).scatter_reduce(0, owner, s, "amax")
    lse = mx + torch.log(torch.zeros(n, device=s.device).index_add_(0, owner, torch.exp(s - mx[owner])))
    return (lse - s[target]).mean()


def read(model: Scorer, data: Data, views: np.ndarray, chunk: int = 1024, scores: list | None = None) -> pl.DataFrame:
    """Every candidate of each view's list scored; per view: better / tied counts overall, within core, without."""
    from casmi.metric import expected_rr

    dev = data.device
    out = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for v in views.tolist():
            qid = int(data.v_qid[v])
            a, b = data.l_off[qid], data.l_off[qid + 1]
            cand = data.l_cand[a:b]
            s = []
            for i in range(0, len(cand), chunk):
                c = torch.as_tensor(cand[i:i + chunk], device=dev)
                s.append(model(data, torch.tensor([v], device=dev), c, torch.zeros(len(c), dtype=torch.long, device=dev)))
            s = torch.cat(s).float().cpu().numpy()
            if not np.isfinite(s).all():
                raise FloatingPointError(f"non-finite scores for view {v}")
            tr = data.l_true[a:b]
            core = data.l_core[a:b]
            ts = s[tr].max()
            r = {"view": v, "qid": qid, "n": int(len(s) - 1), "truth": float(ts)}
            tan = data.l_tan[a:b]
            for name, m in (("all", ~tr), ("core", ~tr & core), ("noncore", ~tr & ~core), ("far", ~tr & (tan < .5)),
                            ("mid", ~tr & (tan >= .5) & (tan < .7)), ("near", ~tr & (tan >= .7))):
                r[f"better_{name}"] = int((s[m] > ts).sum())
                r[f"tied_{name}"] = int((s[m] == ts).sum())
                r[f"n_{name}"] = int(m.sum())
            top = np.argsort(-s)[:5]
            r["top_cands"] = data.l_cand[a:b][top].tolist()
            out.append(r)
            if scores is not None:  # every candidate's score, for within-query analyses
                scores.append(pl.DataFrame({"view": np.full(len(s), v, np.int32), "cand": cand.astype(np.int32), "score": s.astype(np.float32)}))
    model.train()
    df = pl.DataFrame(out)
    for name in BANDS:
        df = df.with_columns(pl.Series(f"rr_{name}", expected_rr(df[f"better_{name}"].to_numpy(), df[f"tied_{name}"].to_numpy())))
    return df


BANDS = ("all", "core", "noncore", "far", "mid", "near")


def summary(df: pl.DataFrame) -> dict:
    out = {"n": len(df), "rr": df["rr_all"].mean(), "top1": (df["better_all"] == 0).mean()}
    for b in BANDS[1:]:
        out[f"rr_{b}"] = df[f"rr_{b}"].mean()
    return out


def main() -> None:
    from casmi import usage

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--views", type=int, default=8, help="views a step")
    ap.add_argument("--k", type=int, default=256, help="candidates a view (truth included)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--head", default="free", choices=("bounded", "tanh", "free"), help="frag per-token term")
    ap.add_argument("--pair", default="concat", choices=("factor", "concat"), help="frag pair layer")
    ap.add_argument("--gate-bias", default="default", help='token gate bias at init, or "default" (torch init)')
    ap.add_argument("--truth-negatives", action="store_true",
                    help="every other training truth of the formula is a negative in each list (else sampled like any rival)")
    ap.add_argument("--widen", action="store_true", help="train on all D folds' training series; read S and P")
    args = ap.parse_args()
    name = args.name or f"{args.arm}_f{args.fold}_x{args.frac:g}"
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda")
    start = time.monotonic()
    with usage.Scope() as scope:
        data = Data(dev)
        q = data.q
        dq = q.filter(pl.col("tier") == "D")
        if args.widen:
            train_q = dq
            test_q = q.filter(pl.col("tier") != "D")
        else:
            train_q = dq.filter(pl.col("fold") != args.fold)
            test_q = dq.filter(pl.col("fold") == args.fold)
        # inner dev: 10% of the training series; the data fraction is taken of the remaining series
        series = np.unique(train_q["series"].to_numpy())
        perm = rng.permutation(series)
        n_dev = max(1, len(series) // 10)
        dev_series, fit_series = perm[:n_dev], perm[n_dev:]
        fit_series = fit_series[:max(1, int(round(len(fit_series) * args.frac)))]
        fit_q = train_q.filter(pl.col("series").is_in(fit_series))["qid"].to_numpy()
        dev_q = train_q.filter(pl.col("series").is_in(dev_series))["qid"].to_numpy()
        fit_v = data.views_of(fit_q, 1)
        fit_v_q = data.v_qid[fit_v]
        dev_v = data.views_of(dev_q, 0)
        test_v = data.views_of(test_q["qid"].to_numpy(), 0)
        # uniform over truths, then over a truth's views
        by_q: dict[int, list[int]] = {}
        for v, qq in zip(fit_v.tolist(), fit_v_q.tolist(), strict=True):
            by_q.setdefault(qq, []).append(v)
        fit_keys = np.array(sorted(by_q))
        # candidates that are the truth of a training query (for --truth-negatives)
        known_cand = np.zeros(int(data.l_cand.max()) + 1, bool)
        for qq in fit_keys.tolist():
            a, b = data.l_off[qq], data.l_off[qq + 1]
            known_cand[data.l_cand[a:b][data.l_true[a:b]]] = True
        model = Scorer(args.arm, data.n_feat, args.head, args.pair, None if args.gate_bias == "default" else float(args.gate_bias)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        warm = 200
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        from torch.utils.tensorboard import SummaryWriter

        tb = SummaryWriter(str(out / "tb"))
        best, best_step, log = -1.0, -1, []
        state_best = None
        t_train = 0.0
        dead = 0
        for step in range(1, args.steps + 1):
            t0 = time.monotonic()
            picks = rng.choice(fit_keys, size=args.views, replace=len(fit_keys) < args.views)
            views, cands, owner, target = [], [], [], []
            for i, qq in enumerate(picks.tolist()):
                vs = by_q[qq]
                views.append(vs[int(rng.integers(len(vs)))])
                a, b = data.l_off[qq], data.l_off[qq + 1]
                tr = np.flatnonzero(data.l_true[a:b])
                neg = np.flatnonzero(~data.l_true[a:b])[:0 if args.arm == "fwd" else None]
                known = neg[known_cand[data.l_cand[a:b][neg]]] if args.truth_negatives else neg[:0]
                if len(known):  # the other training truths of this formula: always negatives here
                    known = known[:args.k - 1]
                    neg = np.setdiff1d(neg, known, assume_unique=True)
                if len(neg) > args.k - 1 - len(known):
                    kk = args.k - len(known)
                    core = neg[data.l_core[a:b][neg]]
                    rest = neg[~data.l_core[a:b][neg]]
                    nc = min(len(core), (kk - 1) // 2)
                    nr = min(len(rest), kk - 1 - nc)
                    nc = min(len(core), kk - 1 - nr)
                    neg = np.concatenate([rng.choice(core, nc, replace=False), rng.choice(rest, nr, replace=False)])
                sel = np.concatenate([tr[:1], known, neg])
                cands.append(data.l_cand[a:b][sel])
                owner.append(np.full(len(sel), i))
                target.append(len(np.concatenate(cands)) - len(sel))
            c = torch.as_tensor(np.concatenate(cands), device=dev)
            o = torch.as_tensor(np.concatenate(owner), device=dev)
            with torch.autocast("cuda", torch.bfloat16):
                s = model(data, torch.as_tensor(np.array(views), device=dev), c, o)
            if model.arm == "fwd":  # likelihood of the truth's own view; rivals unseen
                loss = -s[torch.as_tensor(target, device=dev)].mean() / 100.0
            else:  # listwise: log-softmax within each view's list
                loss = listwise(s, o, torch.as_tensor(target, device=dev), args.views)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(loss) or gnorm.item() == 0.0:
                dead += 1
                if dead >= 50:  # a dead or diverged network: stop rather than spend the slice
                    raise FloatingPointError(f"step {step}: loss {loss.item()}, grad norm {gnorm.item()} for 50 steps")
            else:
                dead = 0
            opt.step()
            sched.step()
            torch.cuda.synchronize()
            t_train += time.monotonic() - t0
            if step % 50 == 0:
                tb.add_scalar("train/loss", loss.item(), step)
                tb.add_scalar("train/grad_norm", gnorm.item(), step)
            if step % args.every == 0 or step == args.steps:
                r = summary(read(model, data, dev_v))
                r.update(step=step, loss=loss.item(), train_s=t_train)
                log.append(r)
                for k_, v_ in r.items():
                    if k_ not in ("step",):
                        tb.add_scalar(f"dev/{k_}", v_, step)
                print(json.dumps(r), flush=True)
                if r["rr"] > best:
                    best, best_step = r["rr"], step
                    state_best = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
        model.load_state_dict(state_best)
        t1 = time.monotonic()
        all_scores: list = []
        test = read(model, data, test_v, scores=all_scores)
        pl.concat(all_scores).write_parquet(out / "scores.parquet")
        t_read = time.monotonic() - t1
        test.write_parquet(out / "test.parquet")
        torch.save(state_best, out / "best.pt")
        res = {"arm": args.arm, "truth_negatives": args.truth_negatives, "head": args.head, "pair": args.pair, "gate_bias": args.gate_bias, "lr": args.lr, "steps": args.steps, "fold": args.fold, "frac": args.frac, "widen": args.widen, "fit_truths": len(fit_keys),
               "fit_views": len(fit_v), "best_step": best_step, "dev_best": best, "test": summary(test),
               "log": log, "train_s": t_train, "read_s": t_read, "test_candidates": int(test["n"].sum() + len(test)),
               "seconds": time.monotonic() - start, "main": usage.process(),
               "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}
    res["scope"] = scope.report()
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))


if __name__ == "__main__":
    main()
