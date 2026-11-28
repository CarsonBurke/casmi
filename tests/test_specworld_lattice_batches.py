"""Exact physical lattice replay input invariants."""

from types import SimpleNamespace

import numpy as np
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward.data import N_PEAK_FEATURES
from casmi.spectra import MAX_CE_VALUES
from scripts.specworld.lattice_batches import (
    LatticeTape,
    MatchCache,
    expand_graph,
    prefix_paths,
    project_native,
    write_stage,
)


def test_prefix_trie_respects_exclusive_history_and_deterministic_counts():
    n = len(ELEMENTS)
    c, h, o = [ELEMENT_INDEX[k] for k in ("C", "H", "O")]
    counts = np.zeros((3, n), np.int16)
    counts[:, c] = [1, 1, 2]
    counts[:, h] = [1, 2, 1]
    counts[:, o] = 1
    lower = np.zeros((1, n), np.int16)
    lower[0, o] = 1
    upper = counts.max(0)
    t = prefix_paths(counts, np.zeros(3, np.int32), upper, lower)
    assert t["prefix_element"].tolist() == [c, h, h]
    assert t["prefix_parent"].tolist() == [-1, 0, 0]
    assert sorted(t["prefix_count"][1:].tolist()) == [1, 2]
    assert not t["prefix_counts"][0, [c, h]].any()
    assert sorted(t["prefix_counts"][1:, c]) == [1, 2]
    assert (t["prefix_counts"][:, h] == 0).all()
    assert (t["prefix_counts"][:, o] == 1).all()
    for e, node in enumerate(t["node_prefix"]):
        same = np.flatnonzero(t["prefix_counts"][node])
        assert np.array_equal(t["prefix_counts"][node, same], counts[e, same])
        assert t["node_count"][e] == counts[e, h]


def test_tape_lifts_only_live_rows_and_sends_padding_to_dummy_scan(tmp_path):
    from casmi.chem import PROTON

    formula = np.zeros((1, len(ELEMENTS)), np.int16)
    formula[0, ELEMENT_INDEX["C"]] = 2
    records = {
        "n": np.array([1, 1]),
        "m_atoms": np.array([2], np.int32), "m_bonds": np.array([1], np.int32),
        "m_formulas": np.array([1], np.int32), "m_tok0": np.array([0], np.int32),
        "formulas": formula, "atom_feat": np.zeros((2, 9), np.int8), "bonds": np.array([[0, 1]], np.int16),
        "bond_feat": np.array([[1, 0, 0]], np.int8), "code": np.zeros(4, np.uint8),
        "s_adduct": np.array([0], np.int32), "s_charge": np.array([1], np.int8),
        "s_domain": np.array([0], np.int32), "s_peaks": np.array([1], np.int32),
        "s_ce": np.full((1, MAX_CE_VALUES), 27, np.float32), "s_pmz": np.array([24 + PROTON]),
        "p_mz": np.array([12 + PROTON]), "p_w": np.ones(1, np.float32),
        "p_feat": np.zeros((1, N_PEAK_FEATURES), np.float32),
        "i_mol": np.array([0], np.int32), "i_spec": np.array([0], np.int32),
    }
    physical = np.array([43], np.int64)
    shape = SimpleNamespace(row_len=8)
    path = tmp_path / "stage"
    binding = {"role": "test"}

    def project(_, cache):
        assert isinstance(cache, MatchCache)
        return project_native(shape, records, physical, None, cache)

    write_stage(path, (0,), project, ("[M+H]+",), binding, 1, buckets=1)
    tape = LatticeTape(path, binding)
    tape.full_order(1)
    assert tape.counts["edges"]["total"] >= 1
    _, bucket, blob = tape.load(0, pin=False)
    cap = tape.shapes[bucket]
    v = cap.views(blob)
    assert torch.equal(v["s_ce"][0], torch.full((MAX_CE_VALUES,), 27.))
    assert torch.isnan(v["s_ce"][1:]).all()
    assert v["p_spec"].tolist()[0] == 0
    assert (v["p_spec"][1:] == cap.scans - 1).all()
    assert (v["p_w"][1:] == 0).all()
    assert v["inst_valid"][0] and v["inst_valid"].sum() == 1
    assert (v["node_prefix"][tape.actual[0].nodes:] == -1).all()
    assert (v["prefix_parent"][tape.actual[0].prefixes:] == -1).all()
    g = expand_graph(v, cap)
    assert g["tok_kind"].tolist()[:3] == [1, 2, 2]
    assert g["bond_src"][0] == 1 and g["bond_dst"][0] == 2
    assert g["bond_valid"].sum() == 1

    from casmi.forward.model import ForwardConfig
    from casmi.specworld.physics_lattice import LatticePhysics
    from scripts.specworld.train_physics_v6 import Objective

    cfg = ForwardConfig(d_model=16, n_layers=1, n_heads=2, n_adducts=1, library=False, noise_gate="peak",
                        noise_dim=16, noise_layers=1)
    fn = Objective(LatticePhysics(cfg, n_carriers=cap.carriers, width=8, slots=2), cap, 1.)
    loss, stats = fn(v)
    assert loss.isfinite() and stats.isfinite().all()
    loss.backward()
    grad = fn.model.count_head[-1].weight.grad
    assert grad.isfinite().all() and grad.abs().sum() > 0
