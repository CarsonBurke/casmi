"""T-B scorer pieces: ragged gathers and fragment/token matching against brute force."""
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

spec = importlib.util.spec_from_file_location("toyb_train", Path(__file__).parents[2] / "scripts/toys/discriminate/train.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def test_ragged():
    off = torch.tensor([0, 3, 3, 7, 9])
    pos, own = tr.ragged(off, torch.tensor([2, 0, 3]))
    assert pos.tolist() == [3, 4, 5, 6, 0, 1, 2, 7, 8]
    assert own.tolist() == [0, 0, 0, 0, 1, 1, 1, 2, 2]


def test_match_pairs_brute_force():
    g = np.random.default_rng(0)
    nt, nf = 60, 400
    t = {"slot": g.integers(0, 3, nt), "gid": g.integers(0, 10, nt), "h": g.integers(0, 12, nt)}
    _, u = np.unique(np.stack([t["slot"], t["gid"], t["h"]], 1), axis=0, return_index=True)
    t = {k: v[u] for k, v in t.items()}
    f = {"slot": g.integers(0, 3, nf), "gid": g.integers(0, 10, nf), "h": g.integers(0, 12, nf)}
    T = {k: torch.tensor(v) for k, v in t.items()}
    F = {k: torch.tensor(v) for k, v in f.items()}
    pf, pt, pdh = tr.match_pairs(T["slot"], T["gid"], T["h"], F["slot"], F["gid"], F["h"], 3)
    got = sorted(zip(pf.tolist(), pt.tolist(), pdh.tolist()))
    want = sorted((i, j, int(t["h"][j] - f["h"][i]) + 3) for i in range(len(f["h"])) for j in range(len(t["h"]))
                  if f["slot"][i] == t["slot"][j] and f["gid"][i] == t["gid"][j] and abs(int(t["h"][j]) - int(f["h"][i])) <= 3)
    assert got == want and len(want) > 0


def test_fwd_likelihood_brute_force():
    """Noisy-OR ion likelihood plus LOG_EPS per unexplained token, against a direct enumeration."""
    from types import SimpleNamespace

    g = np.random.default_rng(1)
    n_c, n_v = 3, 2
    nf = g.integers(1, 6, n_c)
    frag_off = torch.tensor(np.concatenate([[0], np.cumsum(nf)]))
    F = int(nf.sum())
    gid, h = g.integers(0, 3, F), g.integers(0, 4, F)
    owner = torch.tensor([0, 1, 1])
    toks = sorted({(int(v), int(a), int(b)) for v, a, b in zip(g.integers(0, n_v, 12), g.integers(0, 3, 12), g.integers(0, 6, 12))})
    t_own = torch.tensor([t[0] for t in toks])
    dv = SimpleNamespace(frag_off=frag_off, frag_gid=torch.tensor(gid), frag_h=torch.tensor(h),
                         t_gid=torch.tensor([t[1] for t in toks]), t_h=torch.tensor([t[2] for t in toks]))
    logits = torch.tensor(g.normal(size=(F, 2 * tr.DH + 1)), dtype=torch.float32)
    m = tr.Scorer("fwd", 4)
    m.frag_states = lambda dv_, h_, gpos, cand_of, a_start: logits[gpos]
    m.ion = torch.nn.Identity()
    got = m.likelihood(dv, torch.zeros(1, tr.D), None, torch.arange(n_c), owner, torch.arange(n_v),
                       torch.arange(len(toks)), t_own).numpy()
    for c in range(n_c):
        ions: dict = {}
        for f in range(int(frag_off[c]), int(frag_off[c + 1])):
            for k, dh in enumerate(range(-tr.DH, tr.DH + 1)):
                ions.setdefault((int(gid[f]), int(h[f]) + dh), []).append(float(logits[f, k]))
        mine = {(a, b) for v, a, b in toks if v == int(owner[c])}
        ll = 0.0
        for ion, ls in ions.items():
            p_abs = np.prod([1 - 1 / (1 + np.exp(-x)) for x in ls])
            ll += np.log(1 - p_abs) if ion in mine else np.log(p_abs)
        ll += tr.LOG_EPS * len(mine - set(ions))
        assert abs(got[c] - ll) < 1e-3 * max(1, abs(ll)), (c, got[c], ll)


def test_match_pairs_without_tokens():
    e = torch.zeros(0, dtype=torch.long)
    pf, pt, pdh = tr.match_pairs(e, e, e, torch.tensor([0, 1]), torch.tensor([3, 4]), torch.tensor([1, 2]))
    assert len(pf) == len(pt) == len(pdh) == 0


def test_fwd_likelihood_finite_gradient_at_extreme_logits():
    """Logits far below zero (softplus underflow) and far above must give a finite likelihood and gradient."""
    from types import SimpleNamespace

    dv = SimpleNamespace(frag_off=torch.tensor([0, 2]), frag_gid=torch.tensor([0, 1]), frag_h=torch.tensor([2, 3]),
                         t_gid=torch.tensor([0, 1]), t_h=torch.tensor([2, 5]))
    logits = torch.tensor([[-200.0] * (2 * tr.DH + 1), [200.0] * (2 * tr.DH + 1)], requires_grad=True)
    m = tr.Scorer("fwd", 4)
    m.frag_states = lambda *a: logits
    m.ion = torch.nn.Identity()
    ll = m.likelihood(dv, torch.zeros(1, tr.D), None, torch.arange(1), torch.zeros(1, dtype=torch.long),
                      torch.arange(1), torch.arange(2), torch.zeros(2, dtype=torch.long))
    ll.sum().backward()
    assert torch.isfinite(ll).all() and torch.isfinite(logits.grad).all()


def _toy_data(g: np.random.Generator):
    """Three candidates (4-6 atoms, chain bonds, 2-5 fragments each) and two views (3 and 0 tokens)."""
    from types import SimpleNamespace

    n_at = [4, 6, 5]
    atom_off = np.concatenate([[0], np.cumsum(n_at)])
    bonds = [np.stack([np.arange(n - 1), np.arange(1, n)], 1) for n in n_at]
    bond_off = np.concatenate([[0], np.cumsum([len(b) for b in bonds])])
    nf = [3, 2, 5]
    frag_off = np.concatenate([[0], np.cumsum(nf)])
    masks = [int(g.integers(1, 1 << n_at[c])) for c in range(3) for _ in range(nf[c])]
    F = sum(nf)
    t = lambda a: torch.as_tensor(np.asarray(a))
    return SimpleNamespace(
        atom_off=t(atom_off), atom_feat=t(g.integers(0, 3, (atom_off[-1], 9))), bond_off=t(bond_off),
        bonds=t(np.concatenate(bonds)), bond_feat=t(g.integers(0, 3, (bond_off[-1], 3))), frag_off=t(frag_off),
        frag_gid=t(g.integers(0, 3, F)), frag_h=t(g.integers(0, 4, F)), frag_cuts=t(g.integers(1, 4, F)),
        frag_lo=t(np.array(masks, np.int64)), frag_hi=t(np.zeros(F, np.int64)),
        t_off=t([0, 3, 3]), t_gid=t([0, 1, 2]), t_h=t([1, 2, 0]), t_feat=t(g.normal(size=(3, 5)).astype(np.float32)))


def test_frag_score_brute_force():
    """The vectorised frag score equals a per-candidate, per-token, per-fragment evaluation."""
    g = np.random.default_rng(3)
    dv = _toy_data(g)
    torch.manual_seed(0)
    m = tr.Scorer("frag", 5).eval()
    cands, owner, views = torch.arange(3), torch.tensor([0, 0, 1]), torch.tensor([0, 1])
    got = m(dv, views, cands, owner).detach()
    for c in range(3):
        a0, a1 = int(dv.atom_off[c]), int(dv.atom_off[c + 1])
        b0, b1 = int(dv.bond_off[c]), int(dv.bond_off[c + 1])
        h = m.gnn(dv.atom_feat[a0:a1].long(), dv.bonds[b0:b1, 0].long(), dv.bonds[b0:b1, 1].long(), dv.bond_feat[b0:b1].long())
        v = int(owner[c])
        total = 0.0
        for k in range(int(dv.t_off[v]), int(dv.t_off[v + 1])):
            tf = m.tok(dv.t_feat[k])
            logits = []
            for f in range(int(dv.frag_off[c]), int(dv.frag_off[c + 1])):
                dh = int(dv.t_h[k]) - int(dv.frag_h[f])
                if int(dv.frag_gid[f]) != int(dv.t_gid[k]) or abs(dh) > tr.DH:
                    continue
                atoms = [i for i in range(a1 - a0) if (int(dv.frag_lo[f]) >> i) & 1]
                fe = h[atoms].mean(0) + m.cut_emb(dv.frag_cuts[f].long())
                pre = m.pair_in(torch.cat([fe, tf, m.dh_emb(torch.tensor(dh + tr.DH))]))
                logits.append(m.pair(pre).squeeze())
            term = torch.logsumexp(torch.stack(logits), 0) if logits else m.null(tf).squeeze()
            total += float(Fn.softplus(m.gate(tf)).squeeze() * term)
        assert abs(float(got[c]) - total) < 1e-4 * max(1.0, abs(total)), (c, float(got[c]), total)
    assert float(got[2]) == 0.0  # a view without tokens scores 0 without the prior
