from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.chem import ELEMENT_INDEX, PROTON, parse_adduct
from casmi.forward.isotopes import NUCLIDES
from casmi.neuralms.data import acquisition, collate_graphs, graph_from_smiles
from casmi.neuralms.model import (
    NeuralMS,
    alignment_loss,
    breakdown_distribution,
    exact_counts,
    scan_likelihood,
)
from scripts.neuralms.fitdata import E180_ID, FitBatch, FitData, check_roles, matched_controls
from scripts.neuralms.train import Objective, compact_roles


@pytest.fixture
def model():
    torch.manual_seed(42)
    return NeuralMS(d=16, layers=1, heads=2, slots=8)


def condition(name):
    family, charge, carrier = acquisition(name)
    return torch.tensor([family]), torch.tensor([charge]), torch.from_numpy(carrier[None])


def test_exact_counts_and_mass(model):
    soft = torch.tensor([-.5, 1.4, 2.7, 4.], requires_grad=True)
    hard = exact_counts(soft, torch.tensor([2, 2, 2, 2]))
    assert hard.tolist() == [0, 1, 2, 2]
    hard.sum().backward()
    torch.testing.assert_close(soft.grad, torch.ones_like(soft))

    graph = tuple(map(torch.from_numpy, collate_graphs([graph_from_smiles("CCl")])))
    ions = model(*graph, *condition("[M+Na]+"))
    assert ions.valid[0, -1, :, 3].all()
    neutral = 12. + 3 * NUCLIDES["H"][0][0] + NUCLIDES["Cl"][0][0]
    assert ions.mz[0, -1, 0, 3].item() == pytest.approx(neutral + PROTON, abs=1e-5)
    assert ions.mz[0, -1, 1, 3].item() == pytest.approx(parse_adduct("[M+Na]+").ion_mz(neutral), abs=1e-5)


def test_exact_isotope_sticks_including_retained_chloride(model):
    graph = tuple(map(torch.from_numpy, collate_graphs([graph_from_smiles("CBr")])))
    ions = model(*graph, *condition("[M+Cl]-"))
    shifts = model.isotopes.shift.detach().numpy()
    probs = ions.isotope[0, -1, 1].detach().numpy()
    for element in ("C", "Cl", "Br"):
        (m0, light), (m1, heavy) = NUCLIDES[element]
        i = np.flatnonzero(np.isclose(shifts, m1 - m0, rtol=0., atol=1e-6)).item()
        assert probs[i] / probs[0] == pytest.approx(heavy / light)
    sulphur = torch.zeros(len(ELEMENT_INDEX))
    sulphur[ELEMENT_INDEX["S"]] = 2
    (m0, light), _, (m2, heavy) = NUCLIDES["S"]
    i = np.flatnonzero(np.isclose(shifts, m2 - m0, rtol=0., atol=1e-6)).item()
    prob = model.isotopes(sulphur)
    assert (prob[i] / prob[0]).item() == pytest.approx(2 * heavy / light)


def test_alignment_backpropagates_to_membership_without_exact_matches(model):
    graph = tuple(map(torch.from_numpy, collate_graphs([graph_from_smiles("CC(=O)Oc1ccccc1")])))
    adduct, charge, carrier = condition("[M+Na]+")
    ions = model(*graph, adduct, charge, carrier)
    mz = torch.tensor([[33.531, 59.673, 100.787, float("inf")]])
    weight = torch.tensor([[.2, .6, .2, 0.]])
    assert torch.isfinite(alignment_loss(ions, mz, weight)).all()
    alignment_loss(ions, mz, weight).sum().backward()
    grad = model.membership.weight.grad
    assert grad.isfinite().all() and grad.norm() > 1e-3


def test_ramp_is_probability_mixture_and_missing_marginalizes_scan(model):
    graph = tuple(map(torch.from_numpy, collate_graphs([graph_from_smiles("CCO")])))
    ions = model(*graph, *condition("[M+H]+"))
    mz = ions.mz[0, -2:, 0, 3].sort().values[None].detach()
    weight = torch.tensor([[.3, .7]])
    noise = torch.full_like(weight, .0001)
    ce = torch.tensor([[20., 40., 60., float("nan")]])
    p, known = model.peak_probabilities(ions, mz, ce, noise)
    assert known.tolist() == [[True, True, True, False]]
    expected = (p[:, :3].mean(1).log() * weight).sum(-1)
    torch.testing.assert_close(model.score(ions, mz, weight, ce, noise), expected)
    scalar = model.score(ions, mz, weight, ce[:, 1:2], noise)
    assert (expected - scalar).abs().item() > 1e-5
    expected = ((p[:, -4:].log() * weight[:, None]).sum(-1).exp().mean(-1)).log()
    torch.testing.assert_close(model.score(ions, mz, weight, ce * torch.nan, noise), expected)

    # Correlated peaks distinguish scan-level integration from a per-peak energy mixture.
    probabilities = torch.tensor([[[.1, .9], [.9, .1], [.3, .7], [.7, .3], [.3, .7], [.7, .3]]])
    ramp = scan_likelihood(probabilities, torch.full((1, 2), .5), torch.tensor([[True, True]]), 4)
    latent = scan_likelihood(probabilities, torch.full((1, 2), .5), torch.tensor([[False, False]]), 4)
    assert ramp.item() == pytest.approx(np.log(.5))
    assert latent.item() == pytest.approx(np.log(np.sqrt(.21)))


def test_absent_ions_consume_probability(model):
    graph = tuple(map(torch.from_numpy, collate_graphs([graph_from_smiles("CCCCC")])))
    ions = model(*graph, *condition("[M+H]+"))
    mz = ions.mz[0, -1:, 0, 3][None].detach()
    weight = torch.ones_like(mz)
    ce = torch.tensor([[30.]])
    noise = torch.full_like(mz, .00001)
    nearer = ions.curve.clone()
    nearer[:, -1, 0] += 2
    absent = ions.mz.clone()
    absent[:, :-1] += 1000.
    miss = ions._replace(mz=absent)
    score = model.score(miss, mz, weight, ce, noise)
    assert (model.score(miss._replace(curve=nearer), mz, weight, ce, noise) > score).all()
    shifted = absent.clone()
    shifted[:, :-1] -= 1000.
    shifted[:, :-1, :, 3] = mz[0, 0]
    assert (model.score(ions._replace(mz=shifted), mz, weight, ce, noise) > score).all()

    prob = breakdown_distribution(ions.curve, ions.noise_logit, ions.valid.flatten(2).any(-1), ce)
    torch.testing.assert_close(prob.sum(-1), torch.ones_like(ce))


def test_atom_permutation_invariance(model):
    graph = graph_from_smiles("CC(=O)Oc1ccccc1")
    permutation = np.random.default_rng(27).permutation(len(graph[0]))
    shuffled = graph[0][permutation], graph[1][np.ix_(permutation, permutation)]
    inputs = tuple(map(torch.from_numpy, collate_graphs([graph, shuffled])))
    adduct = tuple(value.expand(2, *value.shape[1:]) for value in condition("[M+Na]+"))
    ions = model(*inputs, *adduct)
    for field in ions:
        torch.testing.assert_close(field[0], field[1], atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize(("argument", "role", "blocked"), [
    (0, "owner", 8), (1, "positive key", "A" * 14), (2, "rival key", "A" * 14), (3, "scan copy", 27),
])
def test_v4_embargo_rejects_each_training_role(argument, role, blocked):
    inputs = [[1], ["B" * 14], ["C" * 14], [6]]
    veto = [[8], ["A" * 14], [27]]
    check_roles(*inputs, *veto)
    inputs[argument] = [blocked]
    with pytest.raises(ValueError, match=role):
        check_roles(*inputs, *veto)


class RawAcquisitions(SimpleNamespace):
    def __len__(self):
        return len(self.lib_id)


def test_wrong_control_requires_signed_physical_roles_and_matching_acquisition():
    raw = RawAcquisitions(
        adduct_id=np.array([1, 1, 1, 1, 2, 1, 1, 1]),
        domain_id=np.array([0, 0, 0, 0, 0, 1, 0, 0]),
        lib_id=np.array([3, 4, 4, 4, 4, 4, E180_ID, 4]),
    )
    scan_member = np.array([0, 1, -1, 2, 3, 4, 5, 6])
    owners = np.arange(10, 17)
    keys = np.array(list("ABCDEFG"))
    formulas = np.array(["C2H6O"] * 6 + ["C3H8O"])
    pairs = {
        "scan": np.array([(0, b) for b in (2, 3, 4, 5, 6, 7, 1)]),
        "owner": np.array([(10, b) for b in (17, 11, 13, 14, 15, 16, 11)]),
    }
    want = np.array([1, 0, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(matched_controls(pairs, scan_member, owners, keys, formulas, raw), want)


def test_wrong_donor_key_is_masked_without_removing_the_real_rival():
    fit = FitData.__new__(FitData)
    fit.rows = np.array([20, 21])
    fit.owners = np.array([12, 13])
    fit.groups = np.array([1, 1])
    fit.formulas = np.array(["C2H6O", "C2H6O"])
    fit.keys = np.array(["A" * 14, "B" * 14])
    fit.scan_member = np.array([0, 1])
    fit.wrong_scan = np.array([1, -1])
    fit.candidates = {
        (1, "C2H6O"): [(21, "B" * 14), (30, "C" * 14)],
        (1, "C3H8O"): [(42, "D" * 14)],
    }
    fit.nearest = {(1, "C2H6O", 12): [(21, "B" * 14)]}

    rows, scans, rank, wrong = fit._batch_roles(np.array([0, 1]), np.array([0, 1]), 2)
    np.testing.assert_array_equal(rows, [[20, 21, 30], [21, 30, 21]])
    np.testing.assert_array_equal(scans, [[0, 1], [1, 1]])
    np.testing.assert_array_equal(rank, [[True, True, True], [True, True, False]])
    np.testing.assert_array_equal(wrong, [[True, False, True], [False, False, False]])


def test_objective_uses_only_live_candidate_scan_occurrences(model):
    graph = collate_graphs([graph_from_smiles(s) for s in ("CCO", "COC", "CCCO")])
    family, charge, carrier = acquisition("[M+H]+")
    batch = FitBatch(
        *graph,
        np.array([[0, 1, 0], [2, 2, 2]]),
        np.array([[0, 1], [1, 1]]),
        np.array([[True, True, False], [True, False, False]]),
        np.array([[True, True, False], [False, False, False]]),
        np.array([[25., 40.], [31., 51.]], np.float32),
        np.full((2, 2), .5, np.float32),
        np.array([[20., 60.], [float("nan"), float("nan")]], np.float32),
        np.full((2, 2), .0001, np.float32),
        np.array([family] * 2),
        np.array([charge] * 2),
        np.tile(carrier, (2, 1)),
    )
    positions, scores, ions, scans, truths = compact_roles(batch)
    np.testing.assert_array_equal(positions, [0, 1, 3])
    np.testing.assert_array_equal(scores, [0, 1, 3, 6, 7])
    np.testing.assert_array_equal(ions, [0, 1, 2, 0, 1])
    np.testing.assert_array_equal(scans, [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(truths, [0, 2])
    inputs = tuple(map(torch.from_numpy, (*batch[:7], positions, scores, ions, scans, truths, *batch[7:])))
    loss, metrics = Objective(model, .5)(*inputs, torch.zeros((2, 1), dtype=torch.bool))
    assert loss.isfinite()
    assert metrics[-1].item() == .5
    loss.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
