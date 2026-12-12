"""The auditor must not silently convert a drawing discrepancy into a canonical miss."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_reach as reach


def fixture():
    ids = ["a", "b", "c", "d"]
    truths = [x.upper() * 14 for x in ids]
    target = pl.DataFrame(
        dict(
            molecule_id=ids,
            smiles=["CO", "CCC", "COF", "FF"],
            truth_key=truths,
            key=truths,
            direct=[True, False, False, False],
            retained=[True, True, False, False],
            offered=[True, True, True, False],
            prefix=[True, False, False, False],
            masked_c3=[False] * 4,
        )
    )
    ranked = pl.DataFrame(
        dict(
            molecule_id=["a", "b", "b", "c"],
            smiles=["OC", "CC", "OCC", "FF"],
            rank=pl.Series([1, 26, 27, 26], dtype=pl.Int32),
            certificate_sha256=["01", "02", "03", "04"],
        )
    )
    inventory = pl.DataFrame(
        dict(
            smiles=["CO", "CCC", "COF", "FF", "OC", "CC", "OCC"],
            atoms=[2, 3, 3, 2, 2, 2, 3],
            bonds=[1, 2, 2, 1, 1, 1, 2],
            skeleton=[1, 2, 3, 4, 1, 0, 0],
            identity=[11, 21, 31, 41, 12, 0, 21],
            cached_key=[*truths, truths[0], None, None],
            ordinary=[True] * 7,
        )
    )
    return reach.positions(target, ranked, inventory)


def test_unresolved_drawings_stay_in_upper_bound_while_empty_owners_are_charged():
    target, offered = fixture()
    signals = reach.assess(target, offered)
    assert signals["match"].tolist() == [True, False, False, False]
    assert signals["survivor"].tolist() == [False, False, True, False]
    assert signals["identity"].tolist() == [False, False, True, False]
    result = reach.summarize(target, offered, signals)
    assert result["development"]["lower"] == 1
    assert result["development"]["upper"] == 2
    assert result["direct_miss"]["n"] == 3 and result["outside_retained"]["n"] == 2
    assert result["unproposed"]["n"] == 1 and result["unproposed"]["upper"] == 0
    assert result["unproposed"]["existing_cert"] == 1 and result["unproposed"]["cert_hit"] == 0


def test_skeleton_disagreement_never_changes_strict_interval():
    target, offered = fixture()
    offered = offered.with_columns(skeleton=pl.Series([1, 0, 99, 4]))
    result = reach.summarize(target, offered, reach.assess(target, offered))
    assert result["direct_miss"]["upper"] == 1
    assert result["direct_miss"]["conditional_upper"] == 0
    assert result["direct_miss"]["reject_skeleton_only"] == 1


def test_unsafe_atom_count_and_unknown_reference_key_are_never_exclusions():
    target, offered = fixture()
    target = target.with_columns(
        key=pl.Series(["A" * 14, "E" * 14, "C" * 14, "D" * 14]),
        cached_key=pl.Series(["A" * 14, None, "C" * 14, "D" * 14]),
    )
    assert reach.assess(target, offered)["survivor"][1]
    raw = pl.DataFrame(
        {
            "smiles": ["[2H]C(=O)O", "CC(=O)O[Na]", "CC(=O)[O-].[Na+]", "[NH4+]", "K", "[H]N", "CO", "CC"],
            "atoms": [4, 5, 5, 1, 1, 2, 2, 0],
        }
    )
    assert reach.ordinary(raw).to_list() == [False] * 6 + [True, False]


def test_explicit_failed_key_is_resolved_and_known_hits_challenge_gate():
    target, offered = fixture()
    empty = offered.with_columns(cached_key=pl.Series(["A" * 14, None, "", "D" * 14]))
    assert not reach.assess(target, empty)["unknown"][2]
    conflict = offered.with_columns(atoms=pl.Series([3, 2, 3, 2]))
    with pytest.raises(ValueError, match="known answer"):
        reach.assess(target, conflict)
    assert np.array_equal(reach.assess(target, offered)["literal"], np.zeros(4, bool))


def test_sharing_a_skeleton_never_implies_answer_identity():
    target, offered = fixture()
    decoy = offered.with_columns(
        skeleton=pl.Series([1, 0, 2, 4]), cached_key=pl.Series(["A" * 14, None, "X" * 14, "D" * 14])
    )
    result = reach.summarize(target, decoy, reach.assess(target, decoy))
    assert result["direct_miss"]["lower"] == 0
    assert result["direct_miss"]["conditional_upper"] == 0
