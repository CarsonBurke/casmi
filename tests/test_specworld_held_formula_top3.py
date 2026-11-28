import polars as pl
import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld import held_formula_top3 as held
from scripts.specworld.held_formula_top3 import (
    _reserve_guard,
    held_requests,
    reserve_primary_roles,
    scored_slate,
)

A, B, C = (c * 14 for c in "ABC")


def _selector_fixture(tmp_path, monkeypatch, *, change_geometry=False, add_label=False):
    lane = "w1-legacy-mass"
    mass = tmp_path / held.SELECTOR_MASS
    features = tmp_path / "features" / lane
    read = tmp_path / "reads" / lane
    for path in (mass / lane, features, read):
        path.mkdir(parents=True)
    roster = pl.DataFrame({"qid": [2, 3], "bag_id": [64, 65], "spectra": [[20, 21], [30]]})
    masses = roster.with_columns(query_mass=pl.Series([99.99, None], dtype=pl.Float64))
    query_path = mass / lane / "queries.parquet"
    masses.write_parquet(query_path)
    authority = mass / "manifest.json"
    role = {"raw_store": str(tmp_path / "raw"), "physical": {}, "outputs": {"queries.parquet": receipt.file_digest(query_path)}}
    receipt.write(authority, {"panels": {lane: role}})
    monkeypatch.setattr(held, "SELECTOR_MASS_SHA", receipt.file_digest(authority)["sha256"])
    observations = masses.with_columns(spectra=pl.col("spectra").list.reverse()) if change_geometry else masses
    observations.write_parquet(features / "queries.parquet")
    feature_manifest = features / "manifest.json"
    source_inputs = {str(path): receipt.file_digest(path) for path in (authority, query_path)}
    receipt.write(feature_manifest, {
        "format": held.SELECTOR_FEATURE_FORMAT, "lane": lane, "feature_scope": "label-free-deterministic",
        "neutral_window": "signed_query_mass", "ppm": 20., "queries": 2, "query_roster": str(query_path),
        "role_receipt": str(authority), "physical_source": {"raw": role["raw_store"], "files": {}},
        "inputs": source_inputs, "outputs": {"queries.parquet": receipt.file_digest(features / "queries.parquet")},
    })
    ranks = pl.DataFrame({"qid": [2], "formula": ["C2H4"], "rank": [1], "posterior": [.7], "score": [1.]})
    if add_label:
        ranks = ranks.with_columns(truth_formula=pl.lit("C2H4"))
    ranks.write_parquet(read / "ranks.parquet")
    roster.select("qid").write_parquet(read / "queries.parquet")
    score = read / "manifest.json"
    feature_digest = receipt.file_digest(feature_manifest)
    receipt.write(score, {
        "format": held.SELECTOR_READ_FORMAT, "lane": lane,
        "feature_lane": {"path": str(feature_manifest), "manifest": feature_digest},
        "inputs": source_inputs | {str(feature_manifest): feature_digest},
        "outputs": {name: receipt.file_digest(read / name) for name in ("queries.parquet", "ranks.parquet")},
    })
    return score, roster, role


def test_selector_ingress_keeps_empty_owner_and_rejects_wrong_panel(tmp_path, monkeypatch):
    score, roster, role = _selector_fixture(tmp_path, monkeypatch)
    ranks, source = held._selector_ranks(tmp_path, score, "w1", roster, role, Inputs())
    active, lanes = held_requests(roster.with_columns(panel=pl.lit("w1")), ranks)
    assert active["qid"].to_list() == [2]
    assert lanes.select("formula", "formula_posterior").rows() == [("C2H4", .7)]
    assert source["lane"] == "w1-legacy-mass"
    with pytest.raises(ValueError, match="requested held panel"):
        held._selector_ranks(tmp_path, score, "h1-k128", roster, role, Inputs())


@pytest.mark.parametrize(("options", "message"), [
    ({"change_geometry": True}, "changed the ordered physical scans"),
    ({"add_label": True}, "outside the blind formula contract"),
])
def test_selector_ingress_rejects_resealed_geometry_or_target_columns(tmp_path, monkeypatch, options, message):
    score, roster, role = _selector_fixture(tmp_path, monkeypatch, **options)
    with pytest.raises(ValueError, match=message):
        held._selector_ranks(tmp_path, score, "w1", roster, role, Inputs())


def test_top3_retains_full_roster_but_encodes_each_available_query_once():
    physical = pl.DataFrame({"panel": ["w1"] * 3, "qid": [8, 2, 3], "bag_id": [66, 64, 65],
                             "spectra": [[80], [20], [30]]})
    ranks = pl.DataFrame({"qid": [2, 2, 2, 2, 8], "formula": ["A", "B", "C", "D", "E"],
                          "rank": [1, 2, 3, 4, 1], "posterior": [0.4, 0.3, 0.2, 0.1, 1.0]})
    active, lanes = held_requests(physical, ranks)
    assert physical.height == 3
    assert active.select("qid", "bag_id", "query_row").rows() == [(2, 64, 0), (8, 66, 1)]
    assert lanes.select("qid", "query_row", "formula").rows() == [(2, 0, "A"), (2, 0, "B"), (2, 0, "C"), (8, 1, "E")]
    extra = ranks.head(1).with_columns(formula=pl.lit("F"), rank=pl.lit(5, dtype=pl.Int64), posterior=pl.lit(.01))
    full = ranks.with_columns(pl.when(pl.col("qid") == 2).then(pl.col("posterior") * .9)
                              .otherwise(pl.col("posterior")).alias("posterior")).vstack(extra)
    active5, lanes5 = held_requests(physical, full, formula_limit=5)
    assert active5.equals(active)
    assert lanes5.select("qid", "formula", "formula_rank").rows() == [
        (2, "A", 1), (2, "B", 2), (2, "C", 3), (2, "D", 4), (2, "F", 5), (8, "E", 1),
    ]
    assert lanes5.filter(pl.col("formula") == "F")["formula_posterior"].item() == .01
    invalid = ranks.with_columns(pl.when(pl.col("formula") == "B").then(3).otherwise(pl.col("rank")).alias("rank"))
    with pytest.raises(ValueError, match="invalid frozen formula prefix"):
        held_requests(physical, invalid)


def test_shared_global_budget_rejects_masked_or_extra_lane_offers():
    lanes = pl.DataFrame({"panel": ["w1", "w1"], "qid": [2, 2], "bag_id": [64, 64], "formula": ["A", "B"],
                          "formula_rank": [1, 2], "formula_posterior": [0.8, 0.2]})
    offers = pl.DataFrame({"panel": ["w1"] * 4, "qid": [2] * 4, "bag_id": [64] * 4, "formula": ["A", "A", "B", "B"],
                           "metric_key": [A, B, A, C], "source_rank": [1, 2, 1, 2], "isomer_row": [10, 20, 30, 40],
                           "substructure_score": [0.2, 0.1, 10., 9.], "substructure_ll": [0.1, 0., 11., 10.]})
    empty = offers.select("panel", "qid", "bag_id", "metric_key").head(0)
    result = scored_slate(lanes, offers, empty, 2)
    assert result.select("metric_key", "source_rank", "isomer_row").rows() == [(A, 1, 10), (B, 2, 20)]
    with pytest.raises(ValueError, match="masked key"):
        scored_slate(lanes, offers, empty.vstack(offers.select(empty.columns).head(1)), 2)
    with pytest.raises(ValueError, match="fixed lane law"):
        scored_slate(lanes, offers, empty, 1)


def test_reserve_roles_keep_only_measured_primary_and_guard_model_selection():
    reserve = pl.DataFrame({"qid": [991], "reserve_qid": [7], "spectra": [[123, 124]], "spec_ids": [[4, 5]]})
    native = pl.DataFrame({"qid": [7, 7], "bag_id": [14, 15], "mol_id": [991, 991],
                           "spectra": [[123, 124], [123, 124]], "lane": ["selection"] * 2,
                           "variant": ["primary", "matched"], "truth_key": ["unused"] * 2})
    roles = reserve_primary_roles(reserve, native)
    assert roles.select("qid", "bag_id", "spectra").rows() == [(991, 14, [123, 124])]
    assert "truth_key" not in roles.columns
    with pytest.raises(ValueError, match="primary physical scans"):
        reserve_primary_roles(reserve.with_columns(spectra=pl.lit([123])), native)
    families = pl.DataFrame({"qid": [991], "family": ["murcko:ABC"]})
    fits = pl.DataFrame({"qid": [11, 22]})
    scaffold = pl.DataFrame({"qid": [11, 22], "scaffold": ["", "DEF"]})
    _reserve_guard(roles, families, fits, pl.Series([10, 20]), scaffold)
    with pytest.raises(ValueError, match="early selection overlaps"):
        _reserve_guard(roles, families, fits, pl.Series([10, 123]), scaffold)
    with pytest.raises(ValueError, match="early selection overlaps"):
        _reserve_guard(roles, families, fits, pl.Series([10, 20]), scaffold.with_columns(scaffold=pl.lit("ABC")))
