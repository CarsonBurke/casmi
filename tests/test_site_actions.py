import numpy as np
import pytest

from casmi.chem import metric_key
from casmi.generate.site_actions import (
    SWITCH,
    apply_action,
    positive_actions,
    reverse_action,
    sample_switch,
    switch_actions,
)
from casmi.generate.switch import H, from_smiles, skeleton_hash, switches, to_smiles, units


def test_switch_menu_matches_reference_and_inverse_uses_the_canonical_parent_order():
    child = from_smiles("CCCCO")
    actions = switch_actions(child)
    reference = switches(child.bonds, child.hs, units(child.bonds, child.hs))
    np.testing.assert_array_equal(actions[:, 1:], reference[:, 3:])
    assert set(actions[:, 0]) == {SWITCH}
    assert (actions[:, 2] == H).any()
    assert (actions[:, 4] == H).any()
    assert ((actions[:, 2] != H) & (actions[:, 4] != H)).any()
    for action in actions:
        parent = apply_action(child, action)
        inverse = reverse_action(action)
        assert np.any(np.all(switch_actions(parent) == inverse, axis=1))
        recovered = apply_action(parent, inverse)
        np.testing.assert_array_equal(recovered.element, child.element)
        np.testing.assert_array_equal(recovered.bonds, child.bonds)
        np.testing.assert_array_equal(recovered.hs, child.hs)


@pytest.mark.parametrize(("seed", "truth"), [
    ("CCCCO", "CC[C@H](C)O"),
    ("C=CO", "C=CO"),
    ("CC=CCC", "C=CCCC"),
])
def test_positive_actions_are_exact_for_stereo_tautomer_and_same_skeleton_cases(seed, truth):
    parent, target = from_smiles(seed), from_smiles(truth)
    actions = switch_actions(parent)
    target_key = metric_key(truth)
    products = [apply_action(parent, a) for a in actions]
    drawings = [to_smiles(p) for p in products]
    expected = np.array([d is not None and metric_key(d) == target_key for d in drawings], dtype=bool)
    assert expected.any()
    np.testing.assert_array_equal(positive_actions(parent, target, target_key, actions=actions), expected)
    np.testing.assert_array_equal(positive_actions(parent, target, target_key), expected)

    if seed == truth:  # A keto product also matches an enol target.
        assert any(d != truth for d, hit in zip(drawings, expected, strict=True) if hit)
    if seed == "CC=CCC":  # The skeleton hash alone also accepts distinct isomers.
        want = skeleton_hash(target.element, target.hs, target.bonds)
        assert any(skeleton_hash(p.element, p.hs, p.bonds) == want and not hit
                   for p, hit in zip(products, expected, strict=True))


def test_switch_sampling_draws_reference_rows_and_handles_empty_menus():
    seed = from_smiles("CCCCO")
    actions = switch_actions(seed)
    rng = np.random.default_rng(3)
    for _ in range(8):
        action, product = sample_switch(seed, rng)
        assert np.any(np.all(actions == action, axis=1))
        want = apply_action(seed, action)
        np.testing.assert_array_equal(product.bonds, want.bonds)
        np.testing.assert_array_equal(product.hs, want.hs)
    assert sample_switch(from_smiles("CC"), rng) is None
    with pytest.raises(ValueError, match="positive"):
        sample_switch(seed, rng, attempts=0)


@pytest.mark.parametrize("action", [
    [SWITCH, 0, 1, 1, 2],  # overlapping atom indices
    [SWITCH, 0, H, 2, H],  # two hydrogens
    [SWITCH, 0, 2, 1, 3],  # absent old bonds
    [SWITCH, 0, 1, 2, 9],  # out of graph
    np.array([SWITCH, 0, 1, 2, 2**63], dtype=np.uint64),  # out of index representation
    [SWITCH, 0, 1, 2, -2],  # unknown sentinel
    [7, 0, 1, 2, 3],  # unknown operation
    [SWITCH, 0, 1, 2, 3.0],  # non-integral representation
])
def test_invalid_external_actions_are_refused_before_application(action):
    graph = from_smiles("CCCCO")
    assert apply_action(graph, action) is None
