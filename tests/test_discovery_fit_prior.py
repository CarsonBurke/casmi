from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import fit_prior_fit as fit
from scripts.discovery import fit_prior_train as train


def test_only_other_excluded_structure_fold_is_eligible():
    folds = np.array([1, 2, 3, 4, 3, 2])
    families = np.array([5, 2, 3, 8, 3, 2])
    for i in fit.FOLDS:
        teacher = fit.rel_oof.TEACHERS[(i - 1) // 2]
        take = fit.route(i, folds, families, teacher)
        assert np.all(folds[take] == fit.DONOR[i])
        assert set(families[folds == i]).isdisjoint(families[take])
        with pytest.raises(ValueError, match="upstream"):
            fit.route(i, folds, families, fit.rel_oof.TEACHERS[1 - (i - 1) // 2])
    families[0] = families[-1]
    with pytest.raises(ValueError, match="crossed"):
        fit.route(1, folds, families, (0, 1, 2))
    with pytest.raises(ValueError):
        fit.route(0, folds, families, (0, 1, 2))


def test_family_balance_independent_of_physical_owner_order():
    family = np.array([1, 7, 2, 5, 5, 6, 7, 7, 7, 9, 9, 3, 2, 4, 6])
    part = train.partition(family)
    np.testing.assert_array_equal(part, train.partition(family[::-1])[::-1])
    assert abs(int(part.sum()) * 2 - len(family)) <= 1
    assert set(family[part == 0]).isdisjoint(family[part == 1])
    with pytest.raises(ValueError):
        train.partition(np.array([1, 1]))


def test_donor_projection_is_bound_to_physical_role_and_families():
    owners = np.array([1, 4, 8, 9], np.uint32)
    pairs = np.array([[5, 1], [7, 8], [10, 1]], np.uint32)
    family = np.array([0, 4])
    sha = train.data.sha
    d = dict(
        owners=sha(owners[[0, 2]]),
        n=2,
        family=sha(family),
        pairs=sha(pairs),
        partition=sha(train.partition(family)),
    )
    idx, _ = train.select(owners, pairs, family, d)
    np.testing.assert_array_equal(idx, [0, 2])
    with pytest.raises(ValueError):
        train.select(owners, pairs[:-1], family, d)
    with pytest.raises(ValueError):
        train.select(owners, pairs, family[::-1], d)


def table():
    # All four owners see both drawings. The two halves share one ion and
    # one complementary-loss cell and have one additional cell each.
    codes = torch.zeros(3, 48, 4, dtype=torch.int16)
    codes[1:, 0, 0] = torch.tensor([8, 9])
    ions = torch.zeros(4, 2, 16)
    ions[:, 0, :2] = torch.tensor([39.0, 100.0])
    ions[:2, 1, :2] = torch.tensor([51.0, 80.0])
    ions[2:, 1, :2] = torch.tensor([63.0, 60.0])
    ions[:, :, 3] = 0.5
    return SimpleNamespace(
        ions=ions,
        valid=torch.ones(4, 2, dtype=torch.bool),
        codes=codes,
        index=torch.tensor([[1, 2]] * 4),
        scores=torch.zeros(4, 2),
        live=torch.ones(4, 2, dtype=torch.bool),
    )


def test_no_self_target_or_vocabulary_enters_inner_representation():
    x = table()
    part = torch.tensor([0, 0, 1, 1])
    target = torch.tensor([0, 0, 1, 0])
    memory, active, feature, _ = train.crossfit(x, target, part)
    cells = train.model.ion_cells(x.ions, x.valid)
    whole = train.transfer_fit.accumulate(x, torch.arange(4), cells[:, active], target)
    merged = train.model.memory(whole)
    torch.testing.assert_close(merged.graph, memory.graph)
    torch.testing.assert_close(merged.interaction, memory.interaction)
    target[:2] = 1
    x.ions[:2, 1, 3] = 0.99
    _, _, changed, _ = train.crossfit(x, target, part)
    torch.testing.assert_close(feature[:2], changed[:2], atol=0, rtol=0)
    assert (feature[2:] != changed[2:]).any()


def test_invalid_or_single_sided_partition_rejected():
    x = table()
    for part in (torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1]), torch.zeros(4)):
        with pytest.raises(ValueError):
            train.crossfit(x, torch.zeros(4, dtype=torch.long), part)


def state_and_stats(k):
    from scripts.discovery import fit_prior as prior

    state = {}
    for a, width in (("transfer", 33), ("joint", 45)):
        state[a] = dict(
            coeff=torch.arange(width, dtype=torch.float32) * (10.0 * k + width),
            outside=torch.full((11,), k + width, dtype=torch.float32),
        )
    models = {arm: {name: v.tolist() for name, v in group.items()} for arm, group in state.items()}
    size = prior.early.VOCAB
    state["memory"] = dict(
        active=torch.tensor([1, 2050]),
        graph=torch.full((size, 5), k * 0.25),
        interaction=torch.full((2, 3 * size), -k * 0.125, dtype=torch.bfloat16),
    )
    return state, dict(models=models, active=2)


def tiny_bank():
    from scripts.discovery import fit_prior as prior

    folds = np.array([3, 2, 4, 1], np.uint8)
    models = {k: prior.unpack(*state_and_stats(k), "cpu") for k in fit.FOLDS}
    ions = np.zeros((4, 96, 16), np.float32)
    ions[:, 0, :4] = [1.0, 2.0, 3.0, 0.25]
    ions[1, 0, 0] = 3.0
    ions.flags.writeable = False
    params = {
        (a, key): np.stack([groups[2][a][key].numpy() for groups in models.values()])
        for a in train.ARMS
        for key in ("coeff", "outside")
    }
    return prior.Bank("example", folds, np.arange(4), models, params, ions)


@pytest.mark.parametrize("arm", train.ARMS)
def test_ordered_sparse_routing_has_exact_scores_and_parameters(arm):
    from scripts.discovery import fit_prior as prior

    bank = tiny_bank()
    rows = np.array([0, 1, 3, 2, 1, 0])
    assert not bank.ions.flags.writeable
    tables = prior.scalar_tables(bank, rows, bank.ions[rows], arm, tensor=True).numpy()
    assert not tables[:, 0].any()
    np.testing.assert_array_equal(tables[1:4], prior.scalar_tables(bank, rows[1:4], arm=arm))
    for k in fit.FOLDS:
        mask = bank.folds[rows] == k
        memory, active, params = bank.models[k]
        for key, fn in (("coeff", bank.coefficients), ("outside", bank.outside)):
            expected = params[arm][key].expand(mask.sum(), -1).numpy()
            np.testing.assert_array_equal(fn(rows, arm)[mask], expected)
        w = params[arm]["coeff"]
        reference = (memory, active, {"joint": {"coeff": torch.nn.functional.pad(w, (0, 45 - len(w)))}})
        expected = prior.early.scalar_table(reference, bank.ions[rows[mask]])
        np.testing.assert_array_equal(tables[mask], expected)


def test_wrong_rows_inputs_and_models_rejected():
    from scripts.discovery import fit_prior as prior

    bank = tiny_bank()
    rows = np.arange(4)
    with pytest.raises(ValueError, match="order"):
        prior.scalar_tables(bank, rows, bank.ions[::-1])
    for bad in ([-1], [4], [1.0], [True]):
        with pytest.raises(ValueError):
            bank.coefficients(np.asarray(bad))
    with pytest.raises(ValueError):
        bank.outside(rows, "provenance")
    bank.folds[0] = 0
    with pytest.raises(ValueError, match="unassigned"):
        prior.scalar_tables(bank, rows)
    state, stats = state_and_stats(1)
    state["joint"]["coeff"][2] += 0.25
    with pytest.raises(ValueError, match="parameter"):
        prior.unpack(state, stats, "cpu")
    for active in (torch.tensor([1, 1]), torch.tensor([1, 2]).float(), torch.tensor([-1, 10])):
        state["memory"]["active"] = active
        with pytest.raises(ValueError, match="layout"):
            prior.unpack(state, stats, "cpu")
