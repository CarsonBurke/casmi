import numpy as np
import pytest

from scripts.discovery import measurement_assignment as exchange
from scripts.discovery import measurement_capacity as survey


def synthetic():
    # Two actual assignments get perfect component matching even though the
    # first drawing is mistakenly preferred by both. The final owner is absent.
    return survey.Cells(
        offsets=np.array([0, 3, 6, 9]),
        identity=np.array([13, 14, 15, -1]),
        positions=np.array([0, 1, 2, -1]),
        starts=np.array([70, 70, 70, 70]),
        prices=np.array([20, 0, 1, 11, 10, 1, 9, 7, 12, 1, 1, 1]),
        winners=np.array([13, 13, 15, 13]),
        active=np.array([True, True, False, False]),
        retained=np.array([True, True, False, False]),
        rich=np.ones(4, bool),
        free=np.ones(4, bool),
    )


def test_different_neighbor_components_and_missing_addresses():
    a, b = np.array([0, 0, 0, 1]), np.array([1, 2, 3, 3])
    components = np.array([0, 1, 1, 2])
    keep = {"all": np.ones(4, bool)}
    cells = synthetic()
    report = survey.capacity(a, b, components, cells, keep)["all"]["no_n_o4"]
    assert report["all"] == [4, 4, 3]
    assert report["missing"] == [1, 1, 1]
    assert report["inactive"] == [2, 2, 1]
    assert report["winner_is_peer"] == 1
    assert report["first_wrong"] == [1, 1, 1]
    with pytest.raises(ValueError):
        cells.score(np.array([3]), np.array([3]))
    with pytest.raises(ValueError):
        survey.peers(np.array([1]), np.array([2]), components)


def test_balance_census_includes_only_complete_disjoint_observed_sets():
    cells = synthetic()
    n = len(cells.positions)
    contact = np.arange(n)
    table = np.ones((n, 2), int)
    incomplete = np.zeros(n, int)
    assert survey.cycles(table, contact, incomplete, cells)["no_n"]["absent"] == 1
    group = np.array([1, 1, 1, -1])
    result = survey.cycles(table, contact, group, cells)["no_n"]
    assert result["compared"] == 1
    scores = cells.prices[:9].reshape(3, 3)
    expected = np.logaddexp.reduce(scores, axis=1) - np.diag(scores)
    assert result["by_n"][3]["individual"] == pytest.approx(expected.mean())
    contact[1] = 0
    assert survey.cycles(table, contact, group, cells)["no_n"]["repeated"] == 1


def test_pairwise_closed_form_ranges_and_counts():
    cells = synthetic()
    x, y = exchange.pairs(np.ones((4, 1), int), np.arange(4))
    all_pairs = np.ones(len(x), bool)
    masks = dict.fromkeys(("composition", "complete", "energy", "close"), all_pairs)
    summary = survey.margins(x, y, cells, masks)
    assert summary["composition"]["no_n"]["pairs"] == 3
    first = summary["first"]["no_n_o4"]
    assert first["pairs"] == 1 and first["simultaneous"] == 0
    assert first["assignment"] == 1 and first["conditional_only"] == 1
    assert first["conditional"] + first["distinct"] == pytest.approx(first["individual"])
    assert first["conditional"] < 1e-6
    assert survey.paired(np.array([0.0]), np.array([0.0])).assignment[0] == 0.5


def test_chemistry_threshold_and_empty_rows():
    fp = np.zeros((4, 3), np.uint8)
    fp[0] = [255, 255, 15]
    fp[1] = [255, 31, 0]
    fp[2] = [255, 15, 0]
    close = survey.chemistry(np.array([0, 0, 3]), np.array([1, 2, 3]), fp)
    assert close.tolist() == [True, False, False]
