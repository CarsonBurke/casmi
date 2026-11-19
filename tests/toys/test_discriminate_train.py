"""T-B scorer pieces: ragged gathers and fragment/token matching against brute force."""
import importlib.util
from pathlib import Path

import numpy as np
import torch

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
