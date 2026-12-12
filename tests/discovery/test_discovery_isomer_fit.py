from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import isomer_fit as fit


def support():
    groups = np.array([1, 3, 2, 0, 1, 1, 2, 3], dtype=np.int64)
    owners = np.array([2, 3, 5, 9, 13, 15, 17, 19], dtype=np.uint32)
    counts = np.array([0, 1, 59, 99])
    sampled = np.minimum(counts, 32)
    off = np.r_[0, sampled.cumsum()]
    basis = {"keys": "a", "pairs": "b", "owners": "c"}
    bank = SimpleNamespace(
        binding={**basis, "groups": fit.data.sha(groups)},
        owners=owners.copy(),
        group=groups.astype(np.int32),
        off=off,
        bits=np.zeros((off[-1], 1152), dtype=np.uint8),
        population=counts,
        log_weight=np.log(np.maximum(counts, 1) / np.maximum(sampled, 1)).astype(np.float32),
    )
    return SimpleNamespace(groups=groups, binding=basis, spectra=SimpleNamespace(owners=owners)), bank


def test_unequal_groups_and_padding_covered_once_without_replacement():
    inputs, bank = support()
    fit.check_support(inputs, bank)
    groups = inputs.groups
    ids, live = fit.data.grouped_batches(groups, 23, size=3, chunk=2)
    # A padded row referencing another formula must never insert its alternatives.
    ids[:, -1, -1] = 1
    negative, stats = fit.alternative_schedule(groups, ids, live, bank.off)
    count = 0
    for scheduled, expanded in zip(ids, negative, strict=True):
        for b, active, numbers in zip(scheduled, live, expanded, strict=True):
            formula = np.unique(groups[b[active]])
            expected = np.concatenate([np.arange(bank.off[g], bank.off[g + 1]) for g in formula])
            np.testing.assert_array_equal(numbers[: len(expected)], expected)
            assert np.all(numbers[len(expected) :] == len(bank.bits))
            count += len(expected)
    assert stats["real_owners"] == 8 * 23
    assert stats["alternatives"] == count
    assert count < stats["without_sharing"] == np.diff(bank.off)[groups].sum() * 23


@pytest.mark.parametrize("fault", ["axis", "population", "correction", "owner", "size", "keys", "groups"])
def test_misaligned_catalogue_cannot_train(fault):
    inputs, bank = support()
    if fault in ("keys", "groups"):
        bank.binding[fault] = "changed"
    if fault == "axis":
        bank.group = bank.group[::-1]
    if fault == "population":
        bank.population[3] = 12
    if fault == "correction":
        bank.log_weight[3] = 0
    if fault == "owner":
        bank.owners[-1] = 22
    if fault == "size":
        bank.bits = bank.bits[:, :-1]
    with pytest.raises(ValueError, match="support|likelihood"):
        fit.check_support(inputs, bank)


def test_release_does_not_declare_a_receiver_and_digest_binds_controls():
    fit_root = fit.ROOT / "fit"
    declaration = fit.declaration(fit_root)
    assert declaration["roles"] == {"fit": fit_root / "fit.u32"}
    assert declaration["schedule"] == ("fit",)
    assert declaration["parents"] == {}
    assert declaration["producer"] == fit.DRIVER
    a = fit.contract_digest({"a": "b", "support": "v1"})
    assert fit.contract_digest({"support": "v1", "a": "b"}) == a
    assert fit.contract_digest({"a": "b", "support": "v2"}) != a


def test_widths_preserve_all_draws_and_minimize_sum_padding():
    from itertools import combinations

    sizes = np.array([[4, 5, 6, 7], [1, 11, 8, 9], [12, 1, 2, 7]])
    choices = np.unique(sizes)
    for graphs in (1, 2, 4, 8, 16):
        result = fit.widths(sizes, graphs=graphs, align=1)
        candidates = [
            np.array((*s, choices[-1])) for s in combinations(choices[:-1], min(graphs, len(choices)) - 1)
        ]
        optimum = min(c[np.searchsorted(c, sizes)].sum() for c in candidates)
        assert (result >= sizes).all() and len(np.unique(result)) <= graphs
        assert result.sum() == optimum
    assert np.array_equal(fit.widths(np.array([0, 1, 128, 129])), [128, 128, 128, 256])
