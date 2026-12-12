"""Supplemental training addresses, forced coverage and elemental identity without real labels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import chem
from scripts.discovery import atom_deployment_build as build
from scripts.discovery import atom_deployment_graphs as extra
from scripts.discovery import atom_deployment_verify as check
from scripts.discovery import atom_menu_deployment as inputs


def supply():
    owners = np.arange(4, dtype=np.uint32)
    old = SimpleNamespace(
        owners=owners,
        sid=np.array([[1, 2], [2, 3], [5, -1], [-1, -1]], np.int32),
        scores=np.array([[2, 1], [1, 0.5], [4, 0], [0, 0]], np.float32),
    )
    y = SimpleNamespace(owners=owners, target=np.array([1, 2, 2, 2]), indexed=np.array([1, 1, 0, 0], bool))
    truth = SimpleNamespace(
        owners=owners,
        alias_offsets=np.array([0, 1, 2, 2, 2]),
        alias_sid=np.array([2, 7]),
        sid=np.array([2, 7, -1, -1]),
        graph=np.array([30, 31, 32, 33]),
        component=np.arange(4),
        formula=np.ones((4, len(chem.ELEMENTS)), np.int16),
    )
    return old, y, truth


def test_measured_positions_and_forced_positives_remain_distinguishable():
    old, y, truth = supply()
    menu, labels = inputs.append(old, y, truth)
    np.testing.assert_array_equal(menu.sid[:, :-1], old.sid)
    np.testing.assert_array_equal(menu.price[:, :-1], old.scores)
    np.testing.assert_array_equal(menu.sid[:, -1], [-1, 7, 32, 33])
    np.testing.assert_array_equal(menu.valid[:, -1], labels.forced)
    np.testing.assert_array_equal(labels.has_rival, [1, 1, 1, 0])
    assert not menu.price[:, -1].any()


def test_reject_duplicate_or_unbound_identity():
    old, y, truth = supply()
    truth.alias_sid[0] = 3
    with pytest.raises(ValueError, match="aliases"):
        inputs.append(old, y, truth)
    truth.alias_sid[0] = 2
    old.sid[1, 0] = 7
    with pytest.raises(ValueError, match="repeated"):
        inputs.append(old, y, truth)


def test_combined_rows_share_existing_graphs_and_preserve_padding():
    catalog = np.array([1, 2, 5, 7], np.int32)
    menu, _ = inputs.append(*supply())
    tail, index = build.dictionary(catalog, menu.sid)
    np.testing.assert_array_equal(tail, [3, 32, 33])
    np.testing.assert_array_equal(np.r_[-1, catalog, tail][index], menu.sid)
    fit = torch.arange(256, dtype=torch.int32)
    more = torch.arange(258, dtype=torch.int32)
    combined = extra.extend_index(fit, more).view(4, 129)
    assert torch.equal(combined[:2, :128].flatten(), fit)
    assert not combined[:2, 128].any()
    assert torch.equal(combined[2:].flatten(), more)


def test_count_hydrogens_and_opposite_charges_independently():
    c, h, o = (chem.ELEMENT_INDEX[k] for k in ("C", "H", "O"))
    table = SimpleNamespace(
        atom=torch.tensor([c + (3 << 7) + (17 << 11), o + (15 << 11), o + (2 << 7) + (16 << 11)]),
        atom_off=torch.tensor([0, 0, 2, 3]),
    )
    counts, charge = check.composition(table, np.array([2, 1]))
    np.testing.assert_array_equal(counts[:, [c, h, o]], [[0, 2, 1], [1, 3, 1]])
    np.testing.assert_array_equal(charge, [0, 0])
