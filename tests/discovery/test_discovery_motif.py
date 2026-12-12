"""Tiny exact checks for conditioning the FIT reader on its own composition."""

import numpy as np
import pytest

from scripts.discovery import motif_bank


@pytest.mark.parametrize("block", [1, 3, 16, 200])
def test_intervals_exhaust_all_groups(block):
    off = np.array([0, 1, 10, 11, 14, 40, 120])
    spans = list(motif_bank.cuts(off, block))
    groups = [i for lo, hi in spans for i in range(lo, hi)]
    assert groups == list(range(len(off) - 1))
    assert all(off[b] - off[a] <= block + np.diff(off).max() for a, b in spans)


def test_certificate_alias_requires_both_physical_rows(monkeypatch):
    from types import SimpleNamespace

    bank = SimpleNamespace(off=np.array([0, 3, 7]), rep_start=np.array([222, 360]))
    monkeypatch.setattr(motif_bank, "ALIASES", ((222, 224), (360, 361)))
    np.testing.assert_array_equal(motif_bank.exceptions(bank), [2, 4])
    monkeypatch.setattr(motif_bank, "ALIASES", ((222, 225),))
    with pytest.raises(ValueError):
        motif_bank.exceptions(bank)


def test_conditional_gradient_matches_inventory_mean_and_ignores_constant_bits():
    import torch

    from casmi.inverse import motif

    prior = torch.tensor([-2.0, 1.0, 0.0, -0.4, 0.7])
    z = prior.repeat(3, 1).requires_grad_()
    y = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    k = torch.tensor([[0.0, 0.0, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 0.0, 0.0], [3.0, 2.0, 1.0, 0.0, 4.0]])
    n = torch.tensor([4.0, 1.0, 4.0])
    live = torch.tensor([True, True, False])
    result = motif.reference(z, y, prior, k, n, live, balanced=False)
    grad = torch.autograd.grad(result, z)[0]
    expected = torch.zeros_like(grad)
    expected[0, 2:4] = torch.tensor([0.50, -0.25]) / 5
    torch.testing.assert_close(grad, expected)
    assert result.item() == pytest.approx((-np.log(0.5) - np.log(0.75)) / 5)


def test_balanced_keeps_global_supervision_and_normalizes_fisher_budget():
    import torch

    from casmi.inverse import motif

    prior = torch.zeros(4)
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    k = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    n = torch.tensor([2.0, 1.0])
    z = prior.repeat(2, 1).requires_grad_()
    live = torch.ones(2, dtype=torch.bool)
    scale = motif.weights(k, n, prior, (2, 2))
    expected = 0.5 * torch.sqrt(0.5 / torch.tensor([1.5, 1.25]))
    torch.testing.assert_close(scale[0], expected)
    assert not scale[1].any()
    loss = motif.reference(z, y, prior, k, n, live, balanced=True, channels=(2, 2))
    grad = torch.autograd.grad(loss, z)[0]
    baseline = (0.5 - y) / 8.0
    baseline[0, :3] *= 1 + expected[[0, 0, 1]]
    torch.testing.assert_close(grad, baseline)


def test_composition_controls_are_independent_of_molecular_membership():
    from casmi.chem import ELEMENT_INDEX
    from scripts.discovery import motif_grade as grade

    formula = np.zeros((4, len(ELEMENT_INDEX)), np.int16)
    formula[:, ELEMENT_INDEX["N"]] = [1, 0, 1, 0]
    formula[:, ELEMENT_INDEX["O"]] = [3, 3, 4, 5]
    masks = grade.chemistry(formula)
    np.testing.assert_array_equal(masks["oxygen_rich"], [0, 0, 1, 1])
    np.testing.assert_array_equal(masks["no_nitrogen"], [0, 1, 0, 1])
    np.testing.assert_array_equal(masks["both"], [0, 0, 0, 1])


def test_matched_three_contrasts_keep_missing_owners():
    from scripts.discovery import motif_grade as grade

    family = np.array([3, 3, 6, 8, 18, 18])
    credits = np.zeros((6, 3, 3))
    credits[0, 1] = 1
    credits[1, 2] = 1
    credits[2, 2] = 1
    row = grade.summarize(family, credits)
    assert row["owners"] == 6 and row["families"] == 4
    assert set(row["matched"]) == {
        "conditional - structure",
        "balanced - structure",
        "balanced - conditional",
    }
    for a, b in grade.PAIRS:
        delta = (credits[:, grade.ARMS.index(a)] - credits[:, grade.ARMS.index(b)]).mean(0)
        assert row["matched"][f"{a} - {b}"]["rr25"]["delta"] == pytest.approx(delta[0])


def _raw_fixture():
    from types import SimpleNamespace

    ids = np.array(["w", "x", "y"])
    routes = SimpleNamespace(
        owner=np.array([0, 0, 1]),
        group=np.array([1, 3, 1]),
        visible=np.array([2, 2, 2]),
        active=np.ones(3, bool),
        probability=np.array([0.7, 0.3, 1.0]),
    )
    return SimpleNamespace(
        ids=ids,
        selected=routes.active,
        search=SimpleNamespace(ids=ids, routes=routes),
        group=np.array([1, 3]),
        off=np.array([0, 2, 4]),
        sid=np.array([1, 5, 8, 10], np.int32),
        bits=np.zeros((4, 3)),
    )


def test_raw_pair_deduplication_empty_owners_and_policy():
    from scripts.discovery import motif_raw_order as rank

    bank = _raw_fixture()
    layout = rank.raw.original.Layout(bank)
    score = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [4.0, 2.0, 9.0, 10.0, 0.0, 0.0]], np.float32)
    skels = np.arange(11)
    skels[8] = skels[5]

    def resolve(ids):
        return skels[ids].astype("S8")

    actual, audit = rank.order(bank, layout, score, skels, depth=4, resolve=resolve)
    for j, z in enumerate(score):
        literal, _ = rank.rank.order(bank, layout, np.stack((z, z, z * 0)), skels, depth=4, resolve=resolve)
        for k in rank.FIELDS:
            np.testing.assert_array_equal(actual[k][j], literal[k][1])
    assert audit["removed"] == 2
    assert (actual["sid"][:, 2] == -1).all()


def test_raw_query_mapping_reuses_physical_projection():
    import torch

    from scripts.discovery import motif_raw as raw

    layout = raw.original.Layout(_raw_fixture())
    q = torch.tensor([[1.0, 3.0], [4.0, 2.0], [0.0, 1.0]])
    test = raw.routed((q, -q), layout, [(0, 4)])
    a, b, span = layout.tiles(0, 4)[0]
    features = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    scores = torch.stack([v[span] @ features.T for v in test], dim=1)
    out = torch.full((2, 6), torch.nan)
    raw.store(out, scores, a, b, span)
    direct = torch.cat([q[0] @ features.T, q[1] @ features[:2].T])
    torch.testing.assert_close(out, torch.stack((direct, -direct)))


def test_displacement_separates_membership_and_missed_prefix():
    from types import SimpleNamespace

    from scripts.discovery import motif_raw_grade

    target = SimpleNamespace(cells=dict(all=np.ones(3, bool), absent=np.array([False, False, True])))
    arms = []
    for rr, rank in (
        ([0.5, 0.0, 0.0], [2, 0, 0]),
        ([0.0, 1.0, 0.0], [0, 1, 0]),
        ([1.0, 0.25, 0.0], [1, 4, 0]),
    ):
        arms.append(
            (
                dict(evidence=np.array(rr), within=np.array([1.0, 1.0, 0.0])),
                dict(evidence=np.array(rank), within=np.array([1, 1, 0])),
            )
        )
    rows, loss = motif_raw_grade.individual(target, arms)
    assert loss["all"]["displaced"]["1"] == [2, 1, 1]
    assert loss["all"]["promotions"]["25"] == [0, 1, 1]
    assert loss["all"]["demotions"]["128"] == [0, 1, 0]
    assert loss["absent"]["displaced"]["25"] == [0, 0, 0]
    assert rows["raw_rank"].shape == (3, 3)


def test_fingerprint_moment_reuse_rejects_holes_and_aliases():
    from types import SimpleNamespace

    from scripts.discovery import motif_forensic

    coords = np.array([1, 2, 10, 12, 20, 21, 31, 32, 40])
    off = np.array([0, 2, 4, 6, 8, 9])
    bank = SimpleNamespace(rep_start=np.array([1, 10, 20, 30]), off=np.array([0, 2, 4, 7, 9]))
    support = SimpleNamespace(sizes=np.array([2, 2, 2, 2]))
    _, known = motif_forensic.sources(coords, off, bank, support)
    np.testing.assert_array_equal(known, [True, False, False, False, False])
    coords[1] = 1
    with pytest.raises(ValueError):
        motif_forensic.sources(coords, off, bank, support)


def test_conditional_slope_direction_is_invariant_to_query_scale():
    from scripts.discovery import motif_forensic

    x = np.zeros((1, 9216))
    x[:, :3] = [3.0, 4.0, 0.0]
    y = np.zeros_like(x, dtype=bool)
    y[:, :2] = True
    p = np.zeros_like(x)
    p[:, :2] = [1.0, 0.5]
    prior = np.zeros(9216)
    a, b = (motif_forensic.measure(c * x, y, p, prior)["all"] for c in (1, 2))
    assert a["fixed_power"][0] == pytest.approx(9 / 25)
    assert a["d"][0] == pytest.approx(2.0)
    assert a["direction"][0] == pytest.approx(40 * 2 / (5 * np.sqrt(2)))
    assert b["direction"][0] == pytest.approx(a["direction"][0])
    assert b["d"][0] == pytest.approx(2.0 * a["d"][0])


@pytest.mark.parametrize("delta", [0.0, 1e3])
def test_full_catalogue_categorical_loss_has_correct_native_gradient(delta):
    from scipy.special import logsumexp

    from scripts.discovery import motif_categorical as categorical

    z = np.array([2.0, 6.0, 1.7, 2.7, 4.0])
    shift = np.array([delta, delta, 0, 0, 0])
    first = np.array([0, 2])
    actual = categorical.decompose(z, shift, first, 3, 1)

    def loss(scale):
        total = logsumexp(scale * z + shift) - scale * z[3]
        structure = logsumexp(scale * z[2:]) - scale * z[3]
        return np.array([structure, total - structure, total])

    np.testing.assert_allclose(actual[:3], loss(1.0))
    numeric = (loss(1.0 - 1e-5) - loss(1.0 + 1e-5)) / 2e-5
    np.testing.assert_allclose(actual[3:], numeric, atol=1e-7)
