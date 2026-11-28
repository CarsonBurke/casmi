from types import SimpleNamespace

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from scripts.specworld.seed_analog_roles import NearAlignment
from scripts.specworld.seed_engine_roles import (
    EngineNearRoles,
    _cached_seed,
    _certify,
    _issued_draws,
    _signed_roster,
    fit_draws,
)


def test_fit_row_groups_keep_outer_chemistry_unread(tmp_path):
    path = tmp_path / "draws.parquet"
    with pq.ParquetWriter(path, pa.schema([("split", pa.string()), ("qid", pa.int64())])) as writer:
        for split in (["np500", "w1"], ["fit", "fit"], ["source-calibration"]):
            writer.write_table(pa.table({"split": split, "qid": list(range(len(split)))}))
    assert fit_draws(path, 2)["qid"].to_list() == [0, 1]
    with pytest.raises(ValueError, match="every signed fit attempt"):
        fit_draws(path, 3)


def test_shared_fit_and_held_group_fails_closed(tmp_path):
    path = tmp_path / "draws.parquet"
    pq.write_table(pa.table({"split": ["fit", "source-calibration"]}), path)
    with pytest.raises(ValueError, match="share a row group"):
        fit_draws(path, 1)


def test_signed_scan_order_and_selection_are_enforced():
    members = pl.DataFrame({
        "mol_id": [12, 13], "spectra": [[1, 5, 6], [2, 8]], "formula": ["H2O", "H2O"],
        "key": ["A" * 14, "B" * 14],
    })
    flow = SimpleNamespace(
        max_scans=2, selection=np.array([1]),
        graph_data=SimpleNamespace(source=SimpleNamespace(members=members)),
    )
    roster = members.select(qid="mol_id", owner="mol_id", scans=pl.col("spectra").list.head(2),
                            formula="formula", key="key").with_columns(
        split=pl.Series(["fit", "source-calibration"]),
    )
    assert _signed_roster(roster, flow, np.array([0]))["member"].to_list() == [0]
    with pytest.raises(ValueError, match="signed owner/acquisition"):
        _signed_roster(roster.with_columns(scans=pl.col("scans").list.reverse()), flow, np.array([0]))
    with pytest.raises(ValueError, match="live fit and held partition"):
        _signed_roster(roster, flow, np.array([1]))


def test_issued_draws_drop_held_keys_and_preserve_generation_order():
    keys = ["A" * 14, "B" * 14, "C" * 14]
    draws = pl.DataFrame({
        "split": ["fit"] * 3, "qid": [17] * 3, "draw": [0, 1, 2], "valid": [True] * 3,
        "issued": [True, True, False], "formula": ["C2H6"] * 3,
        "key": keys, "ik14": keys, "smiles": ["CC"] * 3,
    })
    queries = pl.DataFrame({"split": ["fit"], "qid": [17], "truth_formula": ["C2H6"]})
    eligible, n_issued = _issued_draws(draws, queries, 3, 2, [], keys[0:1])
    assert n_issued == 2
    assert eligible["draw"].to_list() == [1]
    wrong_formula = draws.with_columns(formula=pl.lit("C2H4"))
    with pytest.raises(ValueError, match="wrong-formula"):
        _issued_draws(wrong_formula, queries, 3, 2, [], [])
    with pytest.raises(ValueError, match="native query or draw order"):
        _issued_draws(draws.reverse(), queries, 3, 2, [], [])


def test_cache_drawing_hydrogens_and_certified_mapping():
    c, n, h = (ELEMENT_INDEX[x] for x in ("C", "N", "H"))
    atom = np.array([[n, 2, -1], [c, 3, 0]], np.int8)
    edge = np.array([[0, 1, 1]], np.uint8)
    columns = {"atom": atom, "bond": edge, "atom_off": np.array([0, 2]), "bond_off": np.array([0, 1])}
    formula = np.zeros(len(ELEMENTS), np.int16)
    formula[[c, n, h]] = [1, 1, 5]
    seed = _cached_seed(columns, 0, formula)
    assert seed is not None
    np.testing.assert_array_equal(seed.charge, [-1, 0])
    wrong = formula.copy()
    wrong[h] -= 1
    assert _cached_seed(columns, 0, wrong) is None
    witness = NearAlignment(0, 0, np.array([0, 1], np.int16))
    np.testing.assert_array_equal(_certify(seed, seed, witness), [0, 1])
    with pytest.raises(ValueError, match="element-preserving"):
        _certify(seed, seed, NearAlignment(0, 0, np.array([1, 0], np.int16)))
    with pytest.raises(ValueError, match="distance disagrees"):
        _certify(seed, seed, NearAlignment(0, 1, witness.target_to_donor))
    roles = EngineNearRoles(np.array([0, 0, 1]), columns["atom_off"], columns["bond_off"],
                            atom, edge, witness.target_to_donor, np.array([[0, 0]]), {})
    assert roles.for_target(1) == slice(0, 1)
    np.testing.assert_array_equal(roles.alignment(0), [0, 1])
    np.testing.assert_array_equal(roles.seed(0).bonds, seed.bonds)
