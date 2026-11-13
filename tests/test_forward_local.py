"""Local forward model: same likelihood contract as the graph model on the shared toy data."""

from __future__ import annotations

import torch
from test_forward import _shape, setup  # noqa: F401  (module fixture)

from casmi.forward.data import ITEMS, Collator, MoleculeSource
from casmi.forward.local import LocalConfig, LocalForwardModel


def _batch(store, spectra, items, shape, pair_codes=False):
    out = Collator(spectra, shape, max_peaks=64, pair_codes=pair_codes)([(MoleculeSource(store, m), s) for m, s in items])
    return out["n_spectra"], shape.views(out["buf"])


def test_local_normalised_and_trainable(setup):  # noqa: F811
    store, spectra = setup
    items = [(i, [3 * i, 3 * i + 1, 3 * i + 2]) for i in range(len(store))]
    n, batch = _batch(store, spectra, items, _shape(store, spectra, items))
    torch.manual_seed(0)
    model = LocalForwardModel(LocalConfig(n_adducts=len(spectra.adducts)))
    out = model(batch)
    assert torch.isfinite(out["spec_ll"]).all() and (out["spec_ll"][n:] == 0).all()
    valid = ((batch["item_valid"][:, None] >> torch.arange(ITEMS)) & 1) == 1
    per_row = torch.logsumexp(out["log_item"].masked_fill(~valid, -torch.inf), -1)
    mass = torch.zeros(len(batch["spec_valid"])).index_add_(0, batch["row_spec"].long(), per_row.exp())
    torch.testing.assert_close((mass + out["log_noise"].exp())[:n], torch.ones(n))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = model(batch)
    assert torch.allclose(mixed["spec_ll"].float(), out["spec_ll"], rtol=0.05, atol=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss = -model(batch)["spec_ll"].sum() / n
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
    assert loss.item() < first - 1.0


def test_local_padding_and_pair_codes_inert(setup):  # noqa: F811
    """Outputs and gradients do not depend on padding, placement, or whether pair codes were collated."""
    store, spectra = setup
    items = [(1, [3, 4]), (0, [0, 1, 2]), (2, [7])]
    tight = _shape(store, spectra, items)
    loose = _shape(store, spectra, items, slack=37, row_len=192, chunk_len=8)
    torch.manual_seed(0)
    model = LocalForwardModel(LocalConfig(n_adducts=3))
    torch.nn.init.normal_(model.film.weight, std=0.1)  # exercise the conditioning path
    results = []
    for shape, codes in ((tight, False), (loose, False), (tight, True)):
        n, batch = _batch(store, spectra, items, shape, pair_codes=codes)
        model.zero_grad(set_to_none=True)
        out = model(batch)
        out["spec_ll"].sum().backward()
        results.append((out["spec_ll"][:n].detach(), [p.grad.clone() for p in model.parameters()]))
    for ll, grads in results[1:]:
        torch.testing.assert_close(ll, results[0][0], rtol=1e-5, atol=1e-4)
        for a, b in zip(grads, results[0][1], strict=True):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
