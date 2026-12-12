"""A measured positive must be indistinguishable from the same generated graph."""

import numpy as np
import polars as pl
import pytest

from casmi.molstore import computed_record
from casmi.structure.graph import clipped
from scripts.discovery import generated_competition as competition
from scripts.discovery.assembly_rank_evidence import N_FEATURES, measurements
from scripts.discovery.assembly_rank_graph import projected


def molecule():
    # A branched amide has both easy bonds and a genuine three-cut component.
    atoms = np.zeros((5, 9), dtype=np.int64)
    atoms[:, 0] = [0, 0, 3, 2, 0]
    atoms[:, 2] = [3, 0, 0, 1, 3]
    bonds = np.array([[0, 1], [1, 2], [1, 3], [3, 4]], dtype=np.int64)
    kinds = np.zeros((len(bonds), 3), dtype=np.int64)
    kinds[:, 0] = [1, 2, 1, 1]
    return atoms, bonds, kinds


@pytest.mark.parametrize("status", [0, 1])
def test_same_graph_as_measured_and_generated_has_identical_physical_input(status):
    atoms, bonds, kinds = molecule()
    stored = computed_record(clipped(atoms), bonds, kinds, atoms[:, 2], status)
    assert stored.frag_cuts.max() == 3 - status
    known, p = projected((atoms, bonds, kinds), stored)
    permutation = np.array([4, 3, 1, 0, 2])
    indices = np.argsort(permutation)[bonds]
    candidate, q = projected((atoms[permutation], indices[::-1].copy(), kinds[::-1].copy()))
    assert known and known == candidate
    spectra = pl.DataFrame(
        {
            "precursor_mz": [74.0600, 72.0454],
            "adduct": ["[M+H]+", "[M-H]-"],
            "ms2_mzs": [[16.0308, 32.0494, 46.0651], [13.0084, 28.0193]],
            "ms2_normalized_intensities": [[0.4, 0.8, 1.0], [1.0, 0.2]],
        }
    )
    observation = measurements(spectra)
    graphs = {"injected": (known, p), "generated": (candidate, q)}
    competition.validate_graphs(graphs)
    target, rival = competition.design(["injected", "generated"], graphs, observation)
    assert target.shape == (N_FEATURES,) == (44,)
    assert target[:40].any() and target[40:].all()
    np.testing.assert_array_equal(target, rival)


def test_positive_first_cannot_improve_flat_physical_scores():
    from scripts.discovery.assembly_rank_fit import optimize

    # Two arbitrary chemistry profiles, each tied with all alternatives on its own question.
    first = np.arange(N_FEATURES, dtype=float)
    second = np.arange(N_FEATURES, dtype=float) * 2
    counts = np.array([2, 7])
    rows = np.repeat(np.stack([first, second]), counts, axis=0)
    beta, report = optimize(rows, counts)
    np.testing.assert_array_equal(beta, np.zeros(N_FEATURES))
    assert report["fitted"] == pytest.approx(np.log(counts).mean())


TRUTH = "T" * 14
OTHER = "N" * 14


def test_aliases_ignore_their_scores_and_never_become_negatives():
    x = np.zeros(N_FEATURES)
    candidates = np.repeat(np.arange(1.0, 7.0)[:, None], N_FEATURES, axis=1)
    # The input already follows the training order.
    # None denotes a distinct graph that the upstream veto proved disjoint.
    keys = [TRUTH, OTHER, TRUTH, None, OTHER, None]
    expected = np.vstack((x, candidates[[1, 3, 5]]))
    np.testing.assert_array_equal(competition.training_choices(x, TRUTH, candidates, keys), expected)
    # Alter every excluded row, including the alternative drawing of another key.
    candidates[[0, 2, 4]] *= 1e4
    np.testing.assert_array_equal(competition.training_choices(x, TRUTH, candidates, keys), expected)
    np.testing.assert_array_equal(competition.training_choices(x, TRUTH, candidates[:1], [TRUTH]), x[None, :])
    np.testing.assert_array_equal(competition.training_choices(x, TRUTH, candidates[:0], []), x[None, :])


@pytest.mark.parametrize(
    "truth, keys",
    [
        (TRUTH, [TRUTH.encode()]),
        (TRUTH.encode(), [TRUTH]),
        (None, [OTHER]),
        ("", [OTHER]),
        (TRUTH, [""]),
        (TRUTH, []),
    ],
)
def test_forbid_unbound_keys_and_implicit_bytes_text_mismatch(truth, keys):
    with pytest.raises(ValueError):
        competition.training_choices(np.zeros(N_FEATURES), truth, np.ones((1, N_FEATURES)), keys)


def test_graph_alias_consistency_uses_full_word_multiset():
    # Symmetric propane has two equivalent methyl paths. A set comparison misses
    # a dropped duplicate and changes the structural complexity features.
    atoms = np.zeros((3, 9), dtype=np.int64)
    atoms[:, 2] = [3, 2, 3]
    bonds = np.array([[0, 1], [1, 2]], dtype=np.int64)
    kinds = np.array([[1, 0, 0], [1, 0, 0]], dtype=np.int64)
    cert, pieces = projected((atoms, bonds, kinds))
    paths = np.frombuffer(pieces, np.int64)
    assert set(paths[1:]) == set(paths)
    graphs = {"known": (cert, pieces), "alternative": (cert, paths[::-1].tobytes())}
    competition.validate_graphs(graphs)
    for damaged in [paths[1:].tobytes(), (paths ^ 2).tobytes()]:
        with pytest.raises(ValueError):
            competition.validate_graphs({**graphs, "alias": (cert, damaged)})
    with pytest.raises(ValueError):
        competition.validate_graphs({"refused": (b"", paths.tobytes())})
    with pytest.raises(ValueError):
        competition.validate_graphs({"oversize": ((129).to_bytes(4, "little") + cert[4:], paths.tobytes())})


def test_favored_spelling_cannot_select_a_different_training_tautomer():
    from scripts.discovery.generated_competition_fit import training_menu

    # The enol's spelling digest lies between the two spellings of acetone. Choosing
    # an alias by ballot mass before digest ordering would flip the active negative.
    first, second, enol = "CC(C)=O", "O=C(C)C", "CC(O)=C"
    atoms = np.zeros((4, 9), dtype=np.int64)
    atoms[:, 0] = [0, 0, 0, 3]
    bonds = np.array([[0, 1], [1, 2], [1, 3]], dtype=np.int64)
    kinds = np.zeros((3, 3), dtype=np.int64)
    atoms[:, 2], kinds[:, 0] = [3, 0, 3, 0], [1, 1, 2]
    keto = projected((atoms, bonds, kinds))
    atoms[:, 2], kinds[:, 0] = [3, 0, 2, 1], [1, 2, 1]
    alternate = projected((atoms, bonds, kinds))
    assert keto[0] != alternate[0]
    graphs = {first: keto, second: keto, enol: alternate}
    competition.validate_graphs(graphs)
    answers = []
    for a, b in ((first, second), (second, first)):
        rows = [[a, b, enol] + [None] * 22, [None] * 25, [None] * 25]
        names = training_menu(rows, graphs)
        assert len(names) == 2 and {graphs[name][0] for name in names} == {keto[0], alternate[0]}
        answers.append(names)
    assert answers[0] == answers[1]
