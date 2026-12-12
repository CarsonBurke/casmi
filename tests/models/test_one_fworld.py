"""F-world (`casmi.one.fworld`): world spectra drawn from F's items, and the verifier that scores them (CPU)."""

from __future__ import annotations

import math

import numpy as np
import torch
from test_one_forward import SHAPE, batch, tensors  # noqa: F401  (batch: the fixture)
from test_one_fsynth import Model

from casmi.one import fworld


def _items(n_items=40, seed=0):
    rng = np.random.default_rng(seed)
    mz = np.sort(rng.uniform(60, 400, n_items))
    mz[5] = mz[4] + 1e-8  # one ion formula reached by two items
    logp = np.log(rng.dirichlet(np.ones(n_items)))
    logp[7] = -np.inf  # an invalid item
    return logp, mz


def test_expected_spectrum_is_pi_merged_by_m_z():
    logp, mz = _items()
    m, w = fworld.draw(np.random.default_rng(0), logp, mz, 0, 0.2, 500.0, lambda x: 0 * x)
    p = np.exp(logp)
    assert len(m) == len(mz) - 2  # the invalid item dropped, two items of one m/z merged
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-9) and (np.diff(m) > 0).all()
    at = int(np.argmin(np.abs(m - mz[4])))
    assert math.isclose(w[at], (p[4] + p[5]) / (p.sum() - p[7]), rel_tol=1e-9)


def test_drawn_spectrum_counts_ions_and_noise():
    logp, mz = _items()
    rng = np.random.default_rng(1)
    n = 50
    m, w = fworld.draw(rng, logp, mz, n, 0.2, 500.0, lambda x: 1e-6 * x)
    counts = w * n
    assert np.allclose(counts, np.round(counts), atol=1e-6) and math.isclose(counts.sum(), n, rel_tol=1e-9)
    near = np.min(np.abs(m[:, None] - mz[None, np.isfinite(logp)]), 1) < 1e-3
    assert (~near).sum() > 0 and (counts[~near] == 1).all()  # noise ions are single peaks off every item
    assert ((m > 0) & (m < 500)).all()


def test_cosine_of_a_spectrum_with_itself_is_one_and_disjoint_zero():
    a = (np.array([100.0, 200.0]), np.array([.6, .4]))
    assert math.isclose(fworld.cosine(a, a), 1.0)
    assert fworld.cosine(a, (np.array([150.0]), np.array([1.0]))) == 0.0


def test_verifier_is_the_world_likelihood(batch):  # noqa: F811
    """With the constant gate, F's spectrum log-likelihood is sum_p w_p log((1 - eps) sum_i pi_i N(dmz) + eps / pmz)."""
    b, _ = batch
    m, t = Model(), tensors(b)
    eps = 0.2
    m.f.noise = fworld.ConstantNoise(eps)
    with torch.no_grad():
        m.f.offset_ppm.zero_()
        v = m.states(t)
        ll = m.f.spectrum_ll(v, t)["ll"]
        log_item, _, _ = m.f.items(v, t)
    f = m.f
    S, P = t["peak_w"].shape
    expect = np.zeros(S)
    e_peak, e_item, e_dmz = (t[k].numpy() for k in ("e_peak", "e_item", "e_dmz"))
    valid_e = t["e_valid"].numpy()
    flat = log_item.reshape(-1).numpy()
    for s in np.flatnonzero(t["spec_valid"].numpy()):
        dom = int(t["domain"][s])
        pmz = max(float(t["pmz"][s]), 50.0)
        for p in np.flatnonzero(t["peak_valid"][s].numpy()):
            mz = float(t["peak_mz"][s, p])
            var = (math.exp(float(f.log_sigma_ppm[dom])) * mz * 1e-6) ** 2 + math.exp(float(f.log_sigma_abs)) ** 2
            sel = valid_e & (e_peak == s * P + p)
            dens = sum(math.exp(flat[i] - 0.5 * d * d / var) / math.sqrt(2 * math.pi * var)
                       for i, d in zip(e_item[sel], e_dmz[sel], strict=True))
            expect[s] += float(t["peak_w"][s, p]) * math.log((1 - eps) * dens + eps / pmz)
    valid = t["spec_valid"].numpy()
    assert np.allclose(ll.numpy()[valid], expect[valid], rtol=1e-4, atol=1e-3)
