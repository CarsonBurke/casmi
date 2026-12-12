from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import posterior_award
from scripts.discovery import rel_reader_data as obs
from scripts.discovery import rel_reader_fit as fit
from scripts.discovery import rel_reader_issue as issue


@pytest.mark.parametrize("n,b", [(3, 4), (9, 3), (70902, 256)])
def test_exact_exposures(n, b):
    ids, mask, rates = fit.schedule(n, 3, b)
    assert mask.shape == ids.shape[1:] and rates.shape == ids.shape[:2]
    assert np.all(np.sort(ids[:, mask], axis=1) == np.arange(n)) and (rates > 0).all()


def test_objective_identity():
    logits = torch.tensor([[0.0, 1.0, -torch.inf], [3.0, 2.0, 4.0]], requires_grad=True)
    active = logits.isfinite()
    miss = torch.tensor([-0.5, 1.0], requires_grad=True)
    target = torch.tensor([0, 3])
    obj, nll, first, outside, brier = fit.per_owner("joint", logits, miss, active, target)
    expected = posterior_award.posterior_loss(logits, target, miss_logit=miss, available=active)
    torch.testing.assert_close(obj, expected)
    torch.testing.assert_close(nll, fit.per_owner("ce", logits, miss, active, target)[0])
    assert first.sum() == 0
    torch.testing.assert_close(brier, torch.stack([outside[0] ** 2, (1 - outside[1]) ** 2]))
    obj.sum().backward()
    assert logits.grad[0, 2] == 0 and miss.grad[1] < 0 and miss.grad[0] > 0


def test_issued_tape_padding_finiteness_and_provenance():
    live = np.array([[True, False, True], [True, True, False]])
    miss = np.zeros((len(issue.ARMS), 2), np.float32)
    z = np.zeros((*miss.shape, 3), np.float32)
    z[:, ~live] = -np.inf
    issue.check(z, miss, live)
    for replacement, slot in ((0.0, 1), (np.nan, 0), (np.inf, 0)):
        broken = z.copy()
        broken[0, 0, slot] = replacement
        with pytest.raises(ValueError):
            issue.check(broken, miss, live)


def test_source_and_gather_guards(monkeypatch):
    monkeypatch.setattr(obs, "binding", lambda role: dict(role=role, ions="i", menu="m", sites="s"))
    owners = np.array([4, 3])
    valid = np.array([[True, False], [True, True]])
    menu = SimpleNamespace(role="fit", sha256="m", owners=owners, scores=np.ones_like(valid), valid=valid)
    ions = SimpleNamespace(sha256="i", owners=owners.copy(), valid=valid)
    sites = SimpleNamespace(sha256="s", menu="m", index=np.array([[1, 0], [3, 2]]), unique=range(4))
    obs.check("fit", menu, ions, sites)
    for attr, value in (
        ("menu", "wrong"),
        ("index", np.array([[4, 0], [3, 2]])),
        ("index", np.array([[0, 1], [2, 3]])),
    ):
        with monkeypatch.context() as m:
            m.setattr(sites, attr, value)
            with pytest.raises(ValueError):
                obs.check("fit", menu, ions, sites)
    with pytest.raises(ValueError):
        obs.check("receiver", menu, ions, sites)
    ions.owners = ions.owners[::-1]
    with pytest.raises(ValueError):
        obs.check("fit", menu, ions, sites)


def test_unobserved_and_padded_vocabulary_rows():
    ions = torch.zeros(1, 3, 16)
    ions[0, :, :2] = torch.tensor([[4.5, -0.7], [81.01, 74.16], [51.3, 26.7]])
    ions[0, :, 6] = torch.tensor([3, 5, 7])
    chem, adduct = fit.input_support(ions, torch.tensor([[True, True, False]]))
    assert chem.nonzero().flatten().tolist() == [4, 81, 2048 + 74, 4095]
    assert adduct.nonzero().flatten().tolist() == [3, 5]
