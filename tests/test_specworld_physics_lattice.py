"""Verify lattice normalization and the sparse likelihood on exact small graphs."""

import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward.data import (
    MATCH_ABS,
    MATCH_PPM,
    N_BOND_CODES,
    N_PEAK_FEATURES,
    NO_BOND,
    SPD_GLOBAL_IN,
    SPD_GLOBAL_OUT,
    SPD_SELF,
)
from casmi.forward.model import ATOM_VOCAB, ForwardConfig
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.physics_lattice import N_ELEM, H, LatticePhysics, _accumulate_prefix, count_log_prob

C = ELEMENT_INDEX["C"]


def _model():
    cfg = ForwardConfig(d_model=16, n_layers=1, n_heads=2, library=False, noise_gate="peak", noise_dim=8)
    return LatticePhysics(cfg, n_carriers=2, width=8, slots=3)


def _case():
    # A graph with two carbons and one bond. The count lattice is much bigger than this graph's cut menu.
    n_elem = len(ELEMENTS)
    formula = torch.zeros(1, n_elem, dtype=torch.long)
    formula[0, [C, H]] = torch.tensor([2, 3])
    lower = torch.zeros((1, 2, n_elem), dtype=torch.long)
    lower[0, 0, H] = 1
    prefixes, elements, carriers = [], [], []
    previous, parent_count, terminal, node_count, node_carriers = [], [], [], [], []
    for ca in range(2):
        base = len(prefixes)
        prefixes.append(torch.zeros(n_elem, dtype=torch.long))
        elements.append(C)
        carriers.append(ca)
        previous.append(-1)
        parent_count.append(0)
        for carbon in range(3):
            prefix = torch.zeros(n_elem, dtype=torch.long)
            prefix[C] = carbon
            prefixes.append(prefix)
            elements.append(H)
            carriers.append(ca)
            previous.append(base)
            parent_count.append(carbon)
            for hydrogen in range(int(lower[0, ca, H]), 4):
                terminal.append(base + 1 + carbon)
                node_count.append(hydrogen)
                node_carriers.append(ca)
    diagonal = SPD_SELF * N_BOND_CODES + NO_BOND
    outer = SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND
    inner = SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND
    ce = torch.full((1, MAX_CE_VALUES), torch.nan)
    ce[0, :2] = torch.tensor([20., 60.])
    return {
        "tok_feat": torch.zeros(3, len(ATOM_VOCAB), dtype=torch.long),
        "tok_kind": torch.tensor([1, 2, 2]),
        "tok_mol": torch.zeros(3, dtype=torch.long),
        "pair_code": torch.tensor([[[diagonal, outer, outer], [inner, diagonal, N_BOND_CODES],
                                    [inner, N_BOND_CODES, diagonal]]]),
        "mol_tok": torch.tensor([0]),
        "bond_src": torch.tensor([1]),
        "bond_dst": torch.tensor([2]),
        "bond_type": torch.tensor([0]),
        "bond_mol": torch.tensor([0]),
        "bond_valid": torch.tensor([True]),
        "p_spec": torch.tensor([0, 0]),
        "p_w": torch.tensor([.7, .3]),
        "p_mz": torch.tensor([25.001, 29.]),
        "p_feat": torch.rand(2, N_PEAK_FEATURES),
        "s_ce": ce,
        "ce_visible": torch.tensor([False]),
        "s_adduct": torch.tensor([0]),
        "s_domain": torch.tensor([0]),
        "s_mode": torch.tensor([1]),
        "s_pmz": torch.tensor([50.]),
        "s_multiplicity": torch.tensor([1]),
        "lattice_formula": formula,
        "carrier_valid": torch.tensor([[True, True]]),
        "carrier_lower": lower,
        "i_mol": torch.tensor([0]),
        "i_spec": torch.tensor([0]),
        "i_peaks": torch.tensor([2]),
        "inst_valid": torch.tensor([True]),
        "lattice_inst": torch.zeros(len(node_carriers), dtype=torch.long),
        "lattice_carrier": torch.tensor(node_carriers),
        "prefix_counts": torch.stack(prefixes),
        "prefix_inst": torch.zeros(len(prefixes), dtype=torch.long),
        "prefix_element": torch.tensor(elements),
        "prefix_carrier": torch.tensor(carriers),
        "prefix_parent": torch.tensor(previous),
        "prefix_count": torch.tensor(parent_count),
        "node_prefix": torch.tensor(terminal),
        "node_count": torch.tensor(node_count),
        "edge_peak": torch.tensor([0, 1]),
        "edge_obs": torch.tensor([0, 1]),
        "edge_node": torch.tensor([4, 0]),
        "edge_mz": torch.tensor([25.0, 29.]),
        "edge_dmz": torch.tensor([.001, 0.]),
        "edge_log_isotope": torch.tensor([-.03, 0.]),
        "edge_valid": torch.tensor([True, False]),
        "obs_inst": torch.tensor([0, 0]),
        "obs_peak": torch.tensor([0, 1]),
        "obs_valid": torch.tensor([True, True]),
    }


def test_count_law_includes_endpoint_tails_and_singletons():
    c = torch.arange(13)
    loc = torch.tensor([-50., 2., 60.]).expand(13, -1)
    logit = torch.tensor([.1, -.4, 3.]).expand_as(loc)
    scale = torch.tensor([.1, 1., 5.]).expand_as(loc)
    lp = count_log_prob(c, torch.full_like(c, 2), torch.full_like(c, 10), logit, loc, scale)
    torch.testing.assert_close(lp.logsumexp(0), torch.tensor(0.))
    fixed = count_log_prob(c, c, c, logit, loc, scale)
    torch.testing.assert_close(fixed, torch.zeros_like(c, dtype=torch.float32))


def test_exact_normalization_includes_nodes_not_observed():
    model, b = _model(), _case()
    cond = model.encode_scans(b)[0]
    graph = model.encode_graph(b)
    all_lp = model.node_log_prob(b, graph, cond)
    torch.testing.assert_close(all_lp.exp().sum(), torch.tensor(1.))
    b["carrier_valid"] = torch.tensor([[False, True]])
    after = model.node_log_prob(b, graph, cond)
    torch.testing.assert_close(after.exp().sum(), torch.tensor(1.))
    assert (after[b["lattice_carrier"] == 0].exp() == 0).all()
    assert all_lp[4].exp() < 1  # One observed edge leaves the other nodes in the denominator.


def test_graph_bonds_receive_gradient_and_scan_inference_is_candidate_blind():
    model, b = _model(), _case()
    output = model(b)
    (output["ce_loss"] - output["spec_ll"].mean()).backward()
    for param in (model.bond_kv.weight, model.atom_kv.weight, model.count_head[-1].weight, model.peak_proj[0].weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().max() > 0
    changed = dict(b, bond_valid=torch.tensor([False]))
    altered = model(changed)
    torch.testing.assert_close(altered["scan_gate"], output["scan_gate"], rtol=0, atol=0)
    torch.testing.assert_close(altered["latent_ce"], output["latent_ce"], rtol=0, atol=0)
    assert (altered["spec_ll"] - output["spec_ll"]).abs().max() > 1e-6


def test_no_match_is_finite_and_removes_candidate_dependence():
    model, b = _model(), _case()
    b["edge_valid"] = torch.zeros_like(b["edge_valid"])
    output = model(b)
    changed = model(dict(b, bond_valid=torch.tensor([False])))
    assert output["spec_ll"].isfinite().all()
    assert output["signal_tic"].max() == 0
    torch.testing.assert_close(changed["spec_ll"], output["spec_ll"], rtol=0, atol=0)


def test_unmatched_observations_need_no_sparse_rows():
    model, b = _model(), _case()
    full = model(b)["spec_ll"]
    for key in ("obs_inst", "obs_peak", "obs_valid"):
        b[key] = b[key][:1]
    b["edge_obs"][1] = 0
    sparse = model(b)["spec_ll"]
    torch.testing.assert_close(sparse, full, rtol=0, atol=0)
    a = model(dict(b, edge_valid=torch.zeros_like(b["edge_valid"]), obs_valid=torch.zeros_like(b["obs_valid"])))
    assert a["spec_ll"].item() < sparse.item()


def test_mass_density_integrates_over_calibrated_observation_window():
    model = _model()
    theoretical = torch.tensor([125., 1010.])[:, None]
    model.offset_ppm.data.fill_(.3)
    ppm = MATCH_PPM * 1.e-6
    low = -torch.maximum(theoretical * (ppm / (1 + ppm)), theoretical.new_full((), MATCH_ABS))
    high = torch.maximum(theoretical * (ppm / (1 - ppm)), theoretical.new_full((), MATCH_ABS))
    delta = low + torch.linspace(0., 1., 1025)[None] * (high - low)
    density = model._gaussian(delta, theoretical).exp()
    torch.testing.assert_close(torch.trapezoid(density, delta), torch.ones(2), atol=2.e-6, rtol=0)


def test_prefix_doubling_accumulates_the_longest_possible_path_and_gradients():
    edges = torch.cat((torch.zeros(1), torch.ones(N_ELEM - 1))).requires_grad_()
    parents = torch.arange(-1, N_ELEM - 1)
    result = _accumulate_prefix(edges, parents)
    torch.testing.assert_close(result, edges.cumsum(0))
    result[-1].backward()
    torch.testing.assert_close(edges.grad, torch.ones_like(edges))
