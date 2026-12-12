import numpy as np

from scripts.discovery import deployment_capacity as cap


def test_contradictory_alias_or_charged_drawing_vetoes_whole_key():
    tokens = np.array(["NO", "ON", "O2", "O2", "C", "O", "Al", "N+", "C8H4O5"])
    charge = np.array([0, 0, 0, -1, 0, 0, 0, 0, 0])
    formula, valid = cap.eligible_formula(tokens, charge)
    group, ok = cap.metric_axis(np.array(list("AABBCCDEF")), formula, valid)
    assert ok.tolist() == [True, True] + [False] * 6 + [True]
    facts = cap.counts(np.array([0, 0, 1, 4, 6, 7, 8]), ok, group, formula)
    assert facts == dict(scans=4, owners=3, keys=2, no_n=1, rich=1)


def test_recording_family_contacts_survive_transitive_alias_bridges():
    family = np.array([0, 1, 2, 1, 4, 4, 6, 7])
    paired = [np.array([[0], [1]]), np.array([[3, 7], [4, 2]]), np.array([[5], [6]])]
    assert cap.merge(family, paired).tolist() == [0, 0, 2, 0, 0, 0, 0, 2]


def test_any_unobserved_sibling_with_another_label_blocks_its_component():
    from scripts.discovery import deployment_census as census

    keys = np.array([35, 21, 12, 21, 21, 35])
    links = np.array([0, 1, 1, 1, 4, 0])
    assert census.unambiguous(keys, links).tolist() == [True, False, False, False, True, True]
