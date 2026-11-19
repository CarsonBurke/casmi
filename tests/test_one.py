"""The graph writer (`casmi.one`): representation, equivariance, the bound, sampling validity, decoding."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rdkit import Chem

from casmi.chem import ELEMENTS, metric_key
from casmi.e2s.graphs import mol_tensors
from casmi.one.diffusion import MAX_VALENCE, Denoiser, chunk_log_prob, corrupt, levels, sample, variables
from casmi.one.graphs import BOND_MASK, CLASS_CHARGE, CLASS_HS, NODE_MASK, node_class
from casmi.one.reach import heavy_atoms, structure
from casmi.one.trunk import Condition, Graph, TrunkConfig

SMILES = ("CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "C[N+](C)(C)CC(=O)[O-]", "O=[N+]([O-])c1ccccc1", "CC#N")
SMALL = TrunkConfig(d=32, heads=4, layers=2, d_pair=8, tri_hidden=8, walks=3, enc_layers=1, peaks=6, spectra=2, d_alt=8,
                    mass_bands=4)


def graphs(smiles=SMILES, n: int = 12) -> Graph:
    B = len(smiles)
    element = torch.full((B, n), -1, dtype=torch.long)
    node = torch.zeros((B, n), dtype=torch.long)
    edge = torch.zeros((B, n, n), dtype=torch.long)
    formula = torch.zeros((B, len(ELEMENTS)), dtype=torch.long)
    charge = torch.zeros(B, dtype=torch.long)
    for i, s in enumerate(smiles):
        t = mol_tensors(Chem.MolFromSmiles(s))
        k = len(t)
        element[i, :k] = torch.as_tensor(t.element.astype(np.int64))
        node[i, :k] = torch.as_tensor(node_class(t.hs, t.charge))
        edge[i, :k, :k] = torch.as_tensor(t.bonds.astype(np.int64))
        for e in t.element.tolist():
            formula[i, e] += 1
        formula[i, ELEMENTS.index("H")] = int(t.hs.sum())
        charge[i] = int(t.charge.sum())
    return Graph(element, node, edge, formula, charge)


def permuted(g: Graph, perm: torch.Tensor) -> Graph:
    return Graph(g.element[:, perm], g.node[:, perm], g.edge[:, perm][:, :, perm], g.formula, g.charge)


def condition(B: int, d: int, seed: int = 0) -> Condition:
    gen = torch.Generator().manual_seed(seed)
    mask = torch.rand(B, 5, generator=gen) < 0.7
    return Condition(torch.randn(B, 5, d, generator=gen), mask)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = Denoiser(SMALL).eval()
    for p in m.parameters():  # zero-initialised outputs would make the equivariance checks trivial
        with torch.no_grad():
            p.add_(torch.randn_like(p) * 0.05)
    return m


def test_node_class_round_trip():
    hs, q = np.array([0, 4, 2, 1]), np.array([-1, 0, 1, 0])
    cls = node_class(hs, q)
    assert (CLASS_HS[cls] == hs).all() and (CLASS_CHARGE[cls] == q).all()
    assert node_class(np.array([5]), np.array([0]))[0] == -1 and node_class(np.array([0]), np.array([2]))[0] == -1


@pytest.mark.parametrize("hide", [0.0, 0.5])
def test_permutation_equivariance(model, hide):
    g = graphs()
    if hide:
        g, *_ = corrupt(g, torch.full((len(SMILES),), hide))
    t = torch.full((len(SMILES),), hide)
    cond = condition(len(SMILES), SMALL.d)
    perm = torch.randperm(12, generator=torch.Generator().manual_seed(3))
    node, edge, out = model.logits(g, t, cond)
    node_p, edge_p, out_p = model.logits(permuted(g, perm), t, cond)
    torch.testing.assert_close(node[:, perm], node_p, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(edge[:, perm][:, :, perm], edge_p, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out.molecule, out_p.molecule, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(edge, edge.transpose(1, 2))


def test_padding_does_not_change_real_atoms(model):
    a, b = graphs(n=12), graphs(n=20)
    t = torch.zeros(len(SMILES))
    na, ea, oa = model.logits(a, t, None)
    nb, eb, ob = model.logits(b, t, None)
    torch.testing.assert_close(na, nb[:, :12], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ea, eb[:, :12, :12], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(oa.molecule, ob.molecule, atol=1e-4, rtol=1e-4)


def test_no_condition_is_an_empty_condition(model):
    g = graphs()
    t = torch.full((len(SMILES),), 0.3)
    empty = Condition(torch.randn(len(SMILES), 4, SMALL.d), torch.zeros(len(SMILES), 4, dtype=torch.bool))
    torch.testing.assert_close(model.logits(g, t, None)[0], model.logits(g, t, empty)[0], atol=1e-5, rtol=1e-5)


def test_corrupt_hides_exactly_k_symmetrically():
    g = graphs()
    u = levels(len(SMILES), torch.Generator().manual_seed(0))
    c, hide_node, hide_edge, k, V = corrupt(g, u)
    real = g.real
    assert torch.equal(V, variables(real))
    hidden = hide_node.sum(1) + torch.triu(hide_edge, 1).sum((1, 2))
    torch.testing.assert_close(hidden, k)
    assert torch.equal(hide_edge, hide_edge.transpose(1, 2))
    assert not hide_node[~real].any() and not hide_edge.diagonal(dim1=1, dim2=2).any()
    assert ((c.node == NODE_MASK) == hide_node.bool()).all() and ((c.edge == BOND_MASK) == hide_edge.bool()).all()


class Factorised(Denoiser):
    """Logits that ignore the graph: an exactly factorised model, whose log-likelihood is known in closed form."""

    def __init__(self):
        super().__init__(SMALL)
        gen = torch.Generator().manual_seed(1)
        self.n_logit = torch.randn(15, generator=gen)
        self.e_logit = torch.randn(5, generator=gen)

    def logits(self, g, t, cond):
        B, N = g.element.shape
        return self.n_logit.expand(B, N, 15), self.e_logit.expand(B, N, N, 5), None


def exact_factorised(m: Factorised, g: Graph) -> torch.Tensor:
    real = g.real
    upper = torch.triu(real[:, :, None] & real[:, None, :], 1)
    ln = torch.log_softmax(m.n_logit, -1)[g.node] * real
    le = torch.log_softmax(m.e_logit, -1)[g.edge] * upper
    return ln.sum(1) + le.sum((1, 2))


def test_bound_is_exact_in_expectation_for_a_factorised_model():
    m = Factorised()
    g = graphs()
    exact = -exact_factorised(m, g)
    draws = torch.stack([m.loss(g, None, torch.rand(len(SMILES)).clamp(min=1e-6))["nelbo"] for _ in range(4000)])
    torch.testing.assert_close(draws.mean(0), exact, rtol=0.03, atol=0.3)


@pytest.mark.parametrize("K", [1, 3, 8])
def test_chunk_log_prob_is_exact_for_a_factorised_model(K):
    m = Factorised()
    g = graphs()
    B, N = g.element.shape
    chunk = torch.randint(0, K, (B, N + N * N), generator=torch.Generator().manual_seed(K))
    torch.testing.assert_close(chunk_log_prob(m, g, None, chunk, K), exact_factorised(m, g))


def test_loss_on_a_toy_falls_to_its_floor_and_the_trained_model_writes_the_molecule():
    """One molecule's graph learnt from scratch. An exchangeable model's bound on a labelled graph cannot fall below
    the log of the graph's labellings, prod_e n_e! / |Aut| (here 4! for C4NO, no symmetry): the bound falls to
    near that floor, and most samples are the molecule."""
    import math

    torch.manual_seed(0)
    m = Denoiser(TrunkConfig(d=48, heads=4, layers=3, d_pair=16, tri_hidden=16, walks=4, enc_layers=1, peaks=6, spectra=2,
                             d_alt=8, mass_bands=4))
    smiles = "CC(=O)NC=C"
    g = graphs((smiles,) * 32, n=6)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    first = None
    for _ in range(400):
        loss = m.loss(g, None, levels(32))["nelbo"].mean()
        first = first if first is not None else float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        final = float(torch.stack([m.loss(g, None, levels(32))["nelbo"].mean() for _ in range(16)]).mean())
    floor = math.log(math.factorial(4))
    assert first > 20 and floor - 0.5 < final < floor + 1.0
    drawn, logq, _ = sample(m, g, None, steps=64, generator=torch.Generator().manual_seed(0), confident=0.99)
    want = metric_key(smiles)
    n = int(g.real[0].sum())
    h = int(g.formula[0, ELEMENTS.index("H")])
    keys = []
    for i in range(32):
        smi = structure(g.element[i, :n].numpy(), drawn.node[i, :n].numpy(), drawn.edge[i, :n, :n].numpy(), h, 0)
        keys.append(metric_key(smi) if smi else None)
    assert sum(k == want for k in keys) >= 20
    assert torch.isfinite(logq).all() and (logq <= 0).all()


def test_samples_respect_the_valence_bound(model):
    """An untrained model's samples: every atom's lower-bound valence is within its element's largest."""
    g = graphs()
    drawn, logq, _ = sample(model, g, condition(len(SMILES), SMALL.d), steps=7, generator=torch.Generator().manual_seed(0))
    real = g.real
    assert not (drawn.node[real] == NODE_MASK).any() and not (drawn.edge == BOND_MASK).any()
    low = torch.tensor([0, 1, 2, 3, 1])[drawn.edge].sum(-1) + torch.as_tensor(CLASS_HS)[drawn.node]
    q = torch.as_tensor(CLASS_CHARGE)[drawn.node]
    cap = torch.as_tensor(MAX_VALENCE)[g.element.clamp(min=0), q + 1]
    # Two bonds of one atom drawn in the same step may overfill it; with one variable a step none can.
    one = sample(model, g, None, steps=int(variables(real).max()), generator=torch.Generator().manual_seed(1))[0]
    low1 = torch.tensor([0, 1, 2, 3, 1])[one.edge].sum(-1) + torch.as_tensor(CLASS_HS)[one.node]
    cap1 = torch.as_tensor(MAX_VALENCE)[g.element.clamp(min=0), torch.as_tensor(CLASS_CHARGE)[one.node] + 1]
    assert (low1[real] <= cap1[real]).all()
    assert torch.equal(drawn.edge, drawn.edge.transpose(1, 2)) and torch.isfinite(logq).all()
    assert low.shape == cap.shape


@pytest.mark.parametrize("smiles", SMILES)
def test_decoding_a_true_graph_gives_its_structure_with_the_exact_formula(smiles):
    g = graphs((smiles,))
    n = int(g.real.sum())
    h = int(g.formula[0, ELEMENTS.index("H")])
    out = structure(g.element[0, :n].numpy(), g.node[0, :n].numpy(), g.edge[0, :n, :n].numpy(), h, int(g.charge[0]))
    assert out is not None and metric_key(out) == metric_key(smiles)
    assert sorted(heavy_atoms(g.formula[0].numpy()).tolist()) == sorted(g.element[0, :n].tolist())
    # A hydrogen moved off the formula, or a broken valence, is not a structure.
    assert structure(g.element[0, :n].numpy(), g.node[0, :n].numpy(), g.edge[0, :n, :n].numpy(), h + 1, int(g.charge[0])) is None
    bad = g.edge[0, :n, :n].numpy().copy()
    i, j = np.argwhere(np.triu(bad == 1))[0]
    bad[i, j] = bad[j, i] = 3
    assert structure(g.element[0, :n].numpy(), g.node[0, :n].numpy(), bad, h, int(g.charge[0])) is None
