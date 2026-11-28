import itertools

import numpy as np
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.specworld.lattice_reachability import cut_distribution, mix_reachability


def test_cut_distribution_normalizes_over_compositions_and_carriers():
    carb, hydrogen = map(ELEMENT_INDEX.__getitem__, ("C", "H"))
    upper = np.zeros(len(ELEMENTS), np.int16)
    upper[[carb, hydrogen]] = [3, 5]
    fragments = np.stack([upper, upper // 3])
    lower = np.zeros_like(fragments)
    lower[1, hydrogen] = 1
    distribution = cut_distribution(fragments, np.array([0, 1, 1]), np.array([0, 2, 3]), upper, lower)
    grid = np.zeros((48, len(ELEMENTS)), np.int16)
    grid[:, [carb, hydrogen]] = list(itertools.product(range(4), range(6))) * 2
    carrier = np.repeat([0, 1], 24)
    cut = torch.from_numpy(distribution.lookup(grid, carrier))
    torch.testing.assert_close(cut.exp().sum(), torch.tensor(1.))
    assert torch.isneginf(cut[torch.from_numpy(grid[:, carb] == 2)]).all()
    valid = (grid >= lower[carrier]).all(1)
    escape = torch.full((len(grid),), -torch.inf)
    escape[valid] = -np.log(valid.sum())
    mix = mix_reachability(escape, cut, torch.tensor(0.))
    torch.testing.assert_close(mix.exp().sum(), torch.tensor(1.))
    assert torch.isfinite(mix[valid]).all()


def test_infeasible_node_pays_the_escape_probability():
    escape = torch.tensor([-1., -2.], requires_grad=True)
    gate = torch.tensor(0., requires_grad=True)
    mixed = mix_reachability(escape, torch.tensor([-.3, -torch.inf]), gate)
    torch.testing.assert_close(mixed[1], escape[1] - np.log(2))
    mixed.sum().backward()
    assert gate.grad.isfinite() and (escape.grad > 0).all()


def test_listwise_moves_truth_up_and_excludes_padding_and_singletons():
    from scripts.specworld.train_lattice_reach import listwise

    score = torch.tensor([0., 0., 0., 1000., 0.], requires_grad=True)
    groups = torch.tensor([0, 0, 0, 0, 1])
    valid = torch.tensor([True, True, True, False, True])
    truth = torch.tensor([False, True, False, False, True])
    loss, count = listwise(score, groups, valid, truth, 2)
    torch.testing.assert_close(loss, torch.tensor(np.log(3), dtype=torch.float32))
    assert count.item() == 1
    loss.backward()
    assert score.grad[1] < 0 and (score.grad[[0, 2]] > 0).all()
    assert (score.grad[3:] == 0).all()


def test_cut_tape_reconstructs_exact_leaf_counts_and_preserves_inputs(tmp_path):
    from types import SimpleNamespace

    from scripts.specworld.lattice_batches import LatticeShape, LatticeTape, prefix_paths, write_stage
    from scripts.specworld.lattice_reach_tape import CutCache, ReachTape, write_cut_tape

    carbon, hydrogen, oxygen = map(ELEMENT_INDEX.__getitem__, ("C", "H", "O"))
    counts = np.zeros((3, len(ELEMENTS)), np.int16)
    counts[:, [carbon, hydrogen, oxygen]] = [[1, 2, 1], [2, 2, 1], [3, 3, 1]]
    upper = counts[-1]
    lower = np.zeros((1, len(ELEMENTS)), np.int16)
    lower[:, oxygen] = 1
    carriers = np.zeros(len(counts), np.int32)
    prior = cut_distribution(counts[[0, 2]], np.array([0, 1]), np.array([1, 0]), upper, lower)
    paths = prefix_paths(counts, carriers, upper, lower)
    layout = LatticeShape(1, 8, 1, 3, 0, 9, 1, 1, 1, 1, len(paths["prefix_element"]), len(counts), 0, 0)
    values = paths | {
        "n": np.array([1, 1], np.int64), "lattice_formula": upper[None],
        "carrier_lower": lower[None], "lattice_inst": np.zeros(len(counts), np.int32),
        "lattice_carrier": carriers, "i_spec": np.array([0], np.int32),
        "i_mol": np.array([0], np.int32), "s_adduct": np.array([0], np.int32),
        "s_multiplicity": np.ones(1, np.int32), "inst_valid": np.ones(1, bool),
    }
    binding = {"role": "test"}

    def stage(_, _cache):
        return layout, values, np.array([31], np.int64)

    write_stage(tmp_path / "base", [0], stage, ("[M+H]+",), binding, 1, buckets=1)
    tape = LatticeTape(tmp_path / "base", binding)

    class FixtureCache:
        def project(self, vals, rows, n_nodes):
            return CutCache.project(SimpleNamespace(lookup=lambda _row, _adduct: prior), vals, rows, n_nodes)

    write_cut_tape(tape, tmp_path / "cut", FixtureCache(), np.array([1]), binding, 1, truth=np.ones(1, bool))
    reach = ReachTape(tape, tmp_path / "cut")
    _, bucket, blob = reach.load(0)
    actual = reach.shapes[bucket].views(blob)
    torch.testing.assert_close(actual["cut_log_prob"][:len(counts)], torch.from_numpy(prior.lookup(counts, carriers)))
    assert actual["truth_instance"].sum() == 1
    assert actual["inst_valid"].sum() == 1
    assert torch.equal(actual["lattice_formula"][0], torch.from_numpy(upper))
