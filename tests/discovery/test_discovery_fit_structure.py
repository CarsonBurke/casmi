"""Scope, parity and exposure invariants of the donor-only FIT Structure producer."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import fit_structure_bank as support
from scripts.discovery import isomer_support_issue as first
from scripts.discovery import rotation_plan, rotation_support


def inventory():
    off = np.r_[0, np.cumsum([6, 33, 67, 1, 1641, 3])]
    formula = np.zeros((len(off) - 1, 16), np.int16)
    formula[:, 0] = [3, 6, 2, 5, 1, 4]
    owners = np.arange(101, 111, dtype="<u4")
    bank = SimpleNamespace(
        owners=owners,
        group=np.array([0, 0, 1, 2, 3, 4, 4, 4, 0, 5]),
        off=off,
        formula=formula,
        rep_start=2 * off[:-1] + 30,
    )
    donors = owners[:8]
    slots = np.r_[0, -1, off[1], off[2], off[3], off[4], off[4] + 10, -1]
    return bank, donors, slots


def test_donor_membership_is_the_only_exclusion():
    bank, donors, slots = inventory()
    x = support.draw(bank, donors, slots)
    np.testing.assert_array_equal(np.diff(x.off), [32, 32, 5, 0, 0, 32])
    np.testing.assert_array_equal(x.maps[:, -1], len(x.slots))
    np.testing.assert_array_equal(x.slots[x.maps[0, x.off[2] : x.off[3]]], [1, 2, 3, 4, 5])
    assert not np.intersect1d(x.slots, slots).size
    assert np.all(x.slots < bank.off[-2])
    np.testing.assert_array_equal(
        x.family[x.maps[:, :-1]], np.tile(np.repeat(np.arange(6), np.diff(x.off)), (24, 1))
    )
    np.testing.assert_allclose(x.log_weight, np.log([1639 / 32, 66 / 32, 1, 1, 1, 1]))
    bank.group[-2:] = [4, 2]
    y = support.draw(bank, donors, slots)
    for k in support.TYPES:
        np.testing.assert_array_equal(getattr(x, k), getattr(y, k))


def test_every_ordered_physical_draw_matches_old_policy_when_witnesses_unchanged():
    bank, donors, slots = inventory()
    lex = np.argsort(bank.formula[:, 0])
    # Original scheme with an additional held witness in the first group
    # and one unsupported group. Check all unchanged groups including wraps.
    held_slots = np.r_[slots, 2, bank.off[-2] + 1]
    hit = held_slots >= 0
    native = np.diff(bank.off)[lex]
    g = bank.group[hit]
    holes = np.sort(held_slots[hit] - bank.off[g] + np.r_[0, native.cumsum()][np.argsort(lex)[g]])
    old = SimpleNamespace(
        formula=bank.formula[lex], **first.sample(bank.formula[lex], bank.rep_start[lex], native, holes)
    )
    order, extra = rotation_plan.sample(old, holes)
    maps, _ = rotation_support.address_maps(old, order)
    old_physical = np.r_[old.address, extra]
    x = support.draw(bank, donors, slots)
    for j, group in enumerate(lex):
        if group in (0, 5):
            continue
        expected = old_physical[maps[:, old.off[j] : old.off[j + 1]]]
        actual = x.slots[x.maps[:, x.off[j] : x.off[j + 1]]] - bank.off[group] + bank.rep_start[group]
        np.testing.assert_array_equal(actual, expected)
        assert x.log_weight[j] == old.log_weight[j]


@pytest.mark.parametrize("bad", [-2, 6, 100000])
def test_incorrect_witness_or_shifted_role_fails(bad):
    bank, donors, slots = inventory()
    slots[0] = bad
    with pytest.raises(ValueError, match="foreign donor"):
        support.draw(bank, donors, slots)


def test_duplicate_witness_and_missing_owner_fail():
    bank, donors, slots = inventory()
    slots[1] = 0
    with pytest.raises(ValueError, match="duplicate donor"):
        support.draw(bank, donors, slots)
    for axis in (donors[::-1], bank.owners, donors + 1_000, np.repeat(donors[:1], len(donors))):
        with pytest.raises(ValueError, match="donor axis"):
            support.draw(bank, axis, slots)


def test_private_table_is_identical_when_other_route_cache_contents_change():
    import torch

    from scripts.discovery import fit_structure_train as train

    bank, donors, slots = inventory()
    proposal = support.draw(bank, donors, slots)
    active = np.zeros(bank.off[-1], dtype=bool)
    active[proposal.slots] = True
    for mask in (active, np.ones_like(active)):
        keys, index = train._addresses(mask)
        bits = torch.from_numpy(np.r_[keys, -1])
        private = train._private(proposal, bits, index, "synthetic")
        np.testing.assert_array_equal(bits[private.maps[:, :-1]], proposal.slots[proposal.maps[:, :-1]])
        np.testing.assert_array_equal(private.maps[:, -1], len(bits) - 1)
        family = private.family[private.maps].numpy()
        expected = np.r_[np.repeat(np.arange(len(proposal.off) - 1), np.diff(proposal.off)), -1]
        np.testing.assert_array_equal(family, np.tile(expected, (24, 1)))
        np.testing.assert_array_equal(
            private.importance[private.maps[:, :-1]], proposal.log_weight[family[:, :-1]]
        )
        assert private.importance[-1] == 0
        missing = np.isin(keys, proposal.slots, invert=True)
        assert (private.family[:-1][missing] == -1).all()
        assert (private.importance[:-1][missing] == 0).all()
    index[proposal.slots[0]] = -1
    with pytest.raises(ValueError, match="incomplete physical"):
        train._private(proposal, bits, index, "synthetic")


def test_training_receipt_rejects_substituted_role_weight_map_or_prior(monkeypatch):
    from scripts.discovery import fit_structure as producer

    role = np.array([[15, 7], [30, 9]], np.uint32)
    digest = producer.data.sha(role)
    proof = dict(route=0, pairs=digest, files=dict(owners="owners", groups="groups", maps="m"), drawn=27)
    monkeypatch.setattr(support, "receipt", lambda pin: dict(draws=[proof]))
    binding = dict(pairs=digest, owners="owners", groups="groups")
    schedule = dict(
        support=proof,
        route=0,
        without_sharing=27,
        rotation=producer.BANK,
        rotation_schedule="m",
        prior=producer.PRIOR[0],
        rows=producer.BATCHES[0],
    )
    producer._scope(dict(binding=binding, schedule=schedule), role)
    for k, value in (
        ("rotation", "foreign"),
        ("rotation_schedule", "other donor"),
        ("prior", producer.PRIOR[1]),
        ("rows", producer.BATCHES[1]),
        ("support", dict(proof, drawn=26)),
        ("without_sharing", 26),
    ):
        with pytest.raises(ValueError, match="donor training"):
            producer._scope(dict(binding=binding, schedule=dict(schedule, **{k: value})), role)
    with pytest.raises(ValueError, match="donor training"):
        producer._scope(dict(binding=binding, schedule=schedule), role[::-1])


@pytest.mark.parametrize("n", [17, 18, 19, 20, 30])
def test_compact_stream_keeps_exact_packed_ranges(n):
    from scripts.discovery import fit_structure_train as train

    slots = np.array([0, 4, 5, 6, 9, 10, 12, 13, 15, n - 1], np.int32)
    cuts = train._cuts(slots, n, 5)
    np.testing.assert_array_equal(cuts, [slots.searchsorted(min(lo + 5, n)) for lo in range(0, n, 5)])
