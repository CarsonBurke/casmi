import numpy as np

from scripts.specworld import combined_repair_data as combined


def _rings(size=64):
    elements = np.broadcast_to(np.array([6] * 6 + [0, 0]), (size, 8)).copy()
    charges = np.where(elements > 0, 2, 0).astype(np.uint8)
    hydrogens = charges.copy()
    bonds = np.zeros((size, 8, 8), dtype=np.uint8)
    left, right = np.arange(6), np.roll(np.arange(6), 1)
    bonds[:, left, right] = bonds[:, right, left] = 1
    return elements, bonds, charges, hydrogens


def test_identity_has_every_live_label_and_closed_switch_preserves_valence():
    inputs = _rings()
    elements, bonds, charges, hydrogens = inputs
    doses = np.full(len(elements), 4)
    doses[0] = 0
    switch = [0, 0, 0, 0, .25, 0, 0, 0, .25]
    a = combined.corrupt_seed(*inputs, doses, seed=21, switch=switch)
    b = combined.corrupt_seed(*inputs, doses, seed=21, switch=switch)
    np.testing.assert_array_equal(a.bonds, b.bonds)
    np.testing.assert_array_equal(a.charges, b.charges)
    np.testing.assert_array_equal(a.bonds[0], bonds[0])
    np.testing.assert_array_equal(a.charges[0], charges[0])
    np.testing.assert_array_equal(a.hydrogens[0], hydrogens[0])
    assert a.case[0] == a.distance[0] == 0
    assert a.observed_pairs[0].sum() == 30
    switched = a.case == combined.prior.SWITCHED
    assert switched.any()
    assert (a.distance[switched] == 4).all()
    assert (a.observed_pairs[switched].sum(axis=(1, 2)) == 30).all()
    np.testing.assert_array_equal(a.bonds[switched].sum(axis=-1), bonds[switched].sum(axis=-1))
    assert all(combined._closed_switch(original, corrupt, 4) for original, corrupt in zip(
        bonds[switched], a.bonds[switched], strict=True,
    ))


def test_visible_errors_change_only_requested_labels_even_in_padded_batches():
    elements, bonds, charges, hydrogens = _rings(4)
    charges[:2, 0] = [0, 4]
    for op, case in enumerate((combined.ORDER, combined.REMOVE, combined.ADD, combined.CHARGE)):
        mix = np.broadcast_to(np.eye(4)[op], (9, 4))
        a = combined.corrupt_seed(elements, bonds, charges, hydrogens, [1, 2, 1, 2], seed=39, mix=mix, mask=False)
        np.testing.assert_array_equal(a.case, [case] * 4)
        np.testing.assert_array_equal(a.distance, [1, 2, 1, 2])
        np.testing.assert_array_equal(a.hydrogens, hydrogens)
        assert a.charges.min() >= 0 and a.charges.max() <= 4
        assert (a.observed_pairs.sum(axis=(1, 2)) == 30).all()
        changed = np.stack([combined.observed_signature(
            bonds[q], charges[q], hydrogens[q], a.bonds[q], a.charges[q], a.hydrogens[q],
            a.observed_pairs[q], a.observed_atoms[q],
        ) for q in range(len(elements))])
        np.testing.assert_array_equal(changed[:, op], a.distance)
        np.testing.assert_array_equal(changed.sum(axis=1), a.distance)


def test_mix_is_weighted_per_nonempty_real_seed_and_remains_finite_at_unseen_doses():
    patterns = [[] for _ in range(9)]
    patterns[4] = [{"counts": [1, 0, 0, 0, 3], "pairs": 3}, {"counts": [0, 1, 3, 0, 0], "pairs": 1}]
    mix = np.asarray(combined._synthetic_mix({"a": {"patterns_by_dose": patterns}}))
    np.testing.assert_allclose(mix[4], .9 * np.array([.75, .0625, .1875, 0]) + .025)
    np.testing.assert_allclose(mix[0], mix[4])
    np.testing.assert_allclose(mix.sum(axis=1), 1)
