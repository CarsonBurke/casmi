"""Synthetic legality witnesses. No chemistry lookups or query data."""

import numpy as np
import pytest

from casmi.denovo.tokens import Vocab
from scripts.discovery.writer_grammar import (
    COLUMNS,
    Law,
    charge,
    classify,
    counts,
    inspect_owner,
    native_masks,
    packed,
)


@pytest.fixture
def law():
    return Law.build(Vocab.build({"C", "N", "O", "[NH4+]", "=", "(", ")", "1"}), 8)


def test_ordered_precedence_and_hydrogen(law):
    path = law.literal("CCO")
    actual = counts("C2H6O")
    assert classify(path, actual, []) == "no_menu"
    menu = []
    for candidate, expected in [
        ("C3H8", "overdraw"),  # enough total atoms, no oxygen
        ("C3H8O", "eos"),  # an unused carbon
        ("C2H4O", "hydrogen"),  # legal sampling, wrong physical outcome
        ("C2H6O", "legal"),
    ]:
        menu.append(counts(candidate))
        assert classify(path, actual, np.stack(menu)) == expected


def test_lexical_boundaries(law):
    assert law.literal("C1CCC1")[0] == "ready"
    assert law.literal("C1CCCC1")[0] == "length"
    assert law.literal("C[C@@H](O)N")[0] == "vocabulary"
    assert law.literal("C[")[0] == "syntax"


@pytest.mark.parametrize("ids", [[1, 2], [1, 3, 0, 2], [1, 3, 2, 3, 2], [1, 99, 2], [0, 3, 2]])
def test_interior_and_boundary_tokens_fail_closed(law, ids):
    with pytest.raises(ValueError, match="malformed"):
        law.sequence(np.array(ids))


def test_charge_and_special_characters(law):
    assert charge("H4N+") == 1
    assert charge("O4S-2") == -2
    assert classify(law.literal("[NH4+]"), counts("H4N+"), np.stack([counts("H4N")])) == "legal"
    # An unmatched ring marker survives V5's heavy mask even after all atoms.
    # Real issuance still requires a valid molecule from the chemical resolver.
    traces = [
        (law.vocab.encode("C1"), counts("CH4")[COLUMNS]),
        (law.vocab.encode("[NH4+]"), counts("H4N")[COLUMNS]),
    ]
    assert native_masks(law, traces) == 5


@pytest.mark.parametrize("formula", ["CH4", "C2H6O"])
def test_reduced_gate_rejects_exactly_like_the_native_mask(law, formula):
    ids = law.vocab.encode("CC")
    actual = counts("C2H6")
    given = counts(formula)
    assert classify(law.sequence(ids), actual, np.stack([given])) in {"overdraw", "eos"}
    with pytest.raises(ValueError, match="masked native prefix"):
        native_masks(law, [(ids, given[COLUMNS])])


def test_genuine_owner_needed_and_repeated_routes_do_not_multiply_support(law):
    ids = law.vocab.encode("CC(O)N")
    formula = "C2H7NO"
    row = dict(
        owner=0,
        spellings=1,
        canonical=True,
        formula=formula,
        packed_formula=formula,
        smiles="C[C@@H](O)N",
        source_smiles="C[C@@H](O)N",
        offer=None,
        pool="other",
        truth_key="exact",
        corrected="exact",
        pack_key="old",
        v32_post=False,
    )
    teacher = dict(m_sp=[0, 1], sp_off=[0, len(ids)], sp_tok=ids, m_formula=[counts(formula)])
    graph = (counts(formula), 0, False)
    result = inspect_owner(row, ["CH4", formula, formula], graph, law, teacher, [])
    assert result["first"] == 2 and result["draws"] == 192
    assert result["literal"] == "vocabulary"
    assert result["witness"] and result["statuses"] == {"legal": 1}
    assert packed(dict(row, corrected="wrong"), teacher) == ("unbound", [])
    with pytest.raises(ValueError, match="index drift"):
        packed(dict(row, spellings=2), teacher)
