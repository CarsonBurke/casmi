import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld import formula_selector_fit as selector


def _roles():
    roles = pl.DataFrame({
        "qid": range(5), "metric_key": list("ABCDE"), "group": list("abcde"),
        "family": list("vwxyz"), "fold": range(5),
    })
    return roles.head(4), roles.tail(1)


def test_signed_family_and_copy_roles_are_disjoint():
    routes, select = _roles()
    fit, reserve, held = selector.split_roles(routes, select, "fold2")
    assert fit["qid"].to_list() == [0, 1, 3]
    assert reserve["qid"].to_list() == [4]
    assert held["qid"].to_list() == [2]
    with pytest.raises(ValueError, match="share family"):
        selector.split_roles(routes, select.with_columns(pl.lit("v").alias("family")), "fold2")
    with pytest.raises(ValueError, match="share group"):
        selector.split_roles(routes, select.with_columns(pl.lit("b").alias("group")), None)


def test_exact_formula_read_keeps_misses_and_empty_menus():
    q = pl.DataFrame({"qid": [4, 3, 2, 1], "family": ["a", "a", "b", "c"], "truth_formula": ["C"] * 4})
    ranks = pl.DataFrame({"qid": [2, 2, 2, 3, 4], "formula": ["CH2", "CH4", "C", "CH2", "C"],
                          "rank": [1, 2, 3, 1, 1]})
    prior = ranks.with_columns(pl.when(pl.col("qid") == 2).then(4 - pl.col("rank")).otherwise("rank").alias("rank"))
    report, per_query = selector.read_metrics(q, {"selector": ranks, "precursor": prior}, draws=20)
    assert report["counts"]["selector"] == {"covered": 2, "top1": 1, "top3": 2}
    assert report["rates"]["selector"] == {"covered": .5, "top1": .25, "top3": .5}
    assert report["paired"]["plain"]["precursor_delta_top1"]["estimate"] == -.25
    assert per_query["selector_rank"].to_list() == [None, 3, None, 1]
    with pytest.raises(ValueError, match="issued formula ranks"):
        selector.formula_outcomes(q, ranks.with_columns(pl.lit(1).alias("rank")))


def test_selection_loss_uses_top1_top3_ties_and_total_denominator():
    metric = selector.selection_metrics(np.array([2, 3]), np.array([1, 0, 0, 1, 0]), 3)
    loss, top1, top3 = metric(np.zeros(5), None)
    assert loss[1] == pytest.approx(np.log(6) / 2)
    assert top1[1] == pytest.approx(1 / 3)
    assert top3[1] == pytest.approx(2 / 3)


def test_real_lightgbm_fit_records_selection_loss_and_issued_accuracy():
    rows = pl.DataFrame({"qid": np.repeat(np.arange(160), 2), "label": np.tile([1, 0], 160),
                         "abs_ppm": np.tile([.5, 2.], 160)})
    select = rows.head(8)
    _, report = selector._fit_model(rows.tail(312), select, ("abs_ppm",), 5, 1)
    assert 0 < report["rounds"] <= selector.MAX_ROUNDS - selector.PATIENCE
    assert report["formula_recall_at_1"] == report["formula_recall_at_3"] == .8
    assert report["formula_listwise_nll"] < np.log(2.)


@pytest.mark.parametrize("lane", ["fold2", "stock"])
def test_fit_passes_only_admitted_complement_and_independent_selection(monkeypatch, tmp_path, lane):
    routes, reserve = _roles()
    labels = pl.DataFrame({"qid": range(5), "truth_formula": ["C"] * 5})
    touches = []
    trained = False

    def feature_rows(data, features, name, owners, inputs):
        qid = 4 if name == "select" else selector.FOLDS.index(name)
        assert owners["qid"].to_list() == [qid]
        if name == lane:
            assert trained
        touches.append(name)
        rows = pl.DataFrame({"qid": [qid, qid], "formula": ["C", "CH2"], "abs_ppm": [1., 2.],
                             **{f: [float("nan"), .5] for f in selector.FEATURE_NAMES if f != "abs_ppm"}})
        return rows, owners.select("qid"), selector.FEATURE_NAMES, {"lane": name}

    class Model:
        def predict(self, rows, num_threads):
            return -rows[:, 0].astype(np.float64)

        def save_model(self, path):
            with open(path, "w") as file:
                file.write("example")

    def learn(train, select, names, n_select, threads):
        nonlocal trained
        expected = [0, 1, 3] if lane == "fold2" else [0, 1, 2, 3]
        assert train["qid"].unique().sort().to_list() == expected
        assert train["label"].to_list() == [1, 0] * len(expected)
        assert select["qid"].to_list() == [4, 4] and n_select == 1
        assert names == selector.FEATURE_NAMES
        trained = True
        return Model(), {"temperature": 1.0}

    monkeypatch.setattr(selector, "_internal_roles", lambda *_: (routes, reserve))
    monkeypatch.setattr(selector, "_internal_labels", lambda *_: labels)
    monkeypatch.setattr(selector, "_feature_lane", feature_rows)
    monkeypatch.setattr(selector, "_fit_model", learn)
    result = selector.fit(tmp_path, tmp_path, tmp_path / "out", lane)
    if lane == "fold2":
        assert touches == ["fold0", "fold1", "fold3", "select", "fold2"]
        assert result["held"]["counts"]["selector"] == {"covered": 1, "top1": 1, "top3": 1}
    else:
        assert touches == ["fold0", "fold1", "fold2", "fold3", "select"]
        assert "held" not in result


def test_oof_read_requires_one_complete_same_source_held_tape_per_fold(monkeypatch, tmp_path):
    routes, reserve = _roles()
    labels = pl.DataFrame({"qid": range(5), "truth_formula": ["C"] * 5})
    monkeypatch.setattr(selector, "_internal_roles", lambda *_: (routes, reserve))
    monkeypatch.setattr(selector, "_internal_labels", lambda *_: labels)
    monkeypatch.setattr(selector, "_feature_provenance", lambda _, lane, stamp, __: {"source": stamp["source"]})
    fits = tmp_path / "fits"
    refs = {}
    for name in (*selector.FOLDS, "select"):
        path = tmp_path / "features" / ("fold4" if name == "select" else name) / "manifest.json"
        path.parent.mkdir(parents=True)
        receipt.write(path, {"source": name})
        refs[name] = {"path": str(path), "manifest": receipt.file_digest(path), "source": name}
    for lane in selector.FOLDS:
        path = fits / lane
        path.mkdir(parents=True)
        train, select, held = selector.split_roles(routes, reserve, lane)
        selector._ancestry(train, select).write_parquet(path / "ancestry.parquet")
        held = held.join(labels, on="qid").select("qid", "family", "truth_formula").with_columns(
            selector_rank=pl.lit(1), precursor_rank=pl.lit(4), tic_only_rank=pl.lit(None, pl.Int32),
        )
        held.write_parquet(path / "held-query-ranks.parquet")
        receipt.write(path / "manifest.json", {
            "format": selector.FIT_FORMAT, "lane": lane, "held_lane": lane, "initializer": None,
            "fit_lanes": [f for f in selector.FOLDS if f != lane], "fit_owners": len(train),
            "selection_owners": len(select), "feature_lanes": refs, "feature_names": list(selector.FEATURE_NAMES),
            "params": selector.MODEL_PARAMS, "max_rounds": selector.MAX_ROUNDS, "patience": selector.PATIENCE,
            "outputs": selector._outputs(path),
        })
    result = selector.read_oof(tmp_path, fits, tmp_path / "read")
    assert result["overall"]["queries"] == 4
    assert result["overall"]["counts"]["selector"] == {"covered": 4, "top1": 4, "top3": 4}
    assert result["overall"]["counts"]["precursor"] == {"covered": 4, "top1": 0, "top3": 0}
    path = fits / "fold0"
    invalid = path / "ancestry.parquet"
    pl.read_parquet(invalid).drop("metric_key").write_parquet(invalid)
    stamp = selector._read(Inputs(), path / "manifest.json")
    stamp["outputs"][invalid.name] = receipt.file_digest(invalid)
    receipt.write(path / "manifest.json", stamp)
    with pytest.raises(ValueError, match="canonical independent"):
        selector.read_oof(tmp_path, fits, tmp_path / "invalid-read")


def test_w1_legacy_mass_empty_owner_and_physical_digest_are_enforced(monkeypatch, tmp_path):
    lane = "w1-legacy-mass"
    folder = tmp_path / lane
    folder.mkdir()
    q = pl.DataFrame({"qid": [909, 910], "spectra": [[2], [3]], "query_mass": [100., None]})
    proof = {"sha256": "physical-roster"}
    monkeypatch.setattr(selector, "_physical", lambda *_: (q, proof))
    role = tmp_path / "physical-role.json"
    source = tmp_path / "signed-queries.parquet"
    q.write_parquet(source)
    receipt.write(role, {"queries": receipt.file_digest(source)})
    proof = receipt.file_digest(source)

    def authority(_, __, inputs):
        inputs.bind(role)
        return role, source, proof, q.columns

    monkeypatch.setattr(selector, "_authority", authority)
    index = {key: {"sha256": key} for key in selector.INDEX_FILES}
    source_hash = {name: f"digest-{name}" for name in selector.SOURCE_MODULES}
    monkeypatch.setattr(selector, "_source_fingerprints", lambda: source_hash)
    stock = tmp_path / selector.STOCK_FEATURE_ARCHIVE.relative_to("data")
    stock.parent.mkdir(parents=True)
    receipt.write(stock, {"inputs": index})
    stock_proof = receipt.file_digest(stock)
    monkeypatch.setattr(selector, "STOCK_FEATURE_SHA", stock_proof["sha256"])
    q.write_parquet(folder / "queries.parquet")
    rows = pl.DataFrame({"qid": [909, 910], "formula": ["C", "CH2"],
                         **{name: [.5, .7] for name in selector.FEATURE_NAMES}})
    rows.write_parquet(folder / "features.parquet")
    seen = {str(source): proof, str(role): receipt.file_digest(role), str(stock): stock_proof,
            **{str(tmp_path / "e2s/isomers" / path): index[key] for key, path in selector.INDEX_FILES.items()}}
    meta = {"format": selector.FEATURE_FORMAT, "lane": lane, "feature_scope": "label-free-deterministic",
            "feature_names": list(selector.FEATURE_NAMES), "query_roster": str(source), "role_receipt": str(role),
            "inputs": seen, "source": source_hash, "ppm": 20.0, "neutral_window": "signed_query_mass",
            "outputs": selector._outputs(folder)}
    path = folder / "manifest.json"
    receipt.write(path, meta)
    with pytest.raises(ValueError, match="empty menu"):
        selector._feature_lane(tmp_path, tmp_path, lane, None, Inputs())
    receipt.write(path, meta | {"inputs": seen | {str(source): {"sha256": "wrong-roster"}}})
    with pytest.raises(ValueError, match="exact source, role, index"):
        selector._feature_lane(tmp_path, tmp_path, lane, None, Inputs())


def test_tic_diagnostic_preserves_missingness_and_posterior_underflow_is_positive():
    rows = pl.DataFrame({"qid": [0, 0, 0], "formula": ["C", "H2", "O"],
                         "abs_ppm": [0.1, .2, .3], "fragment_tic": [float("nan"), 0.0, .3]})
    assert selector._tic_only(rows)["formula"].to_list() == ["O", "H2", "C"]

    class Booster:
        def predict(self, values, num_threads):
            return np.array([100., 0., -100.])

    ranks = selector._predict(rows, Booster(), ("abs_ppm",), .01, 1)
    assert (ranks["posterior"] > 0).all() and ranks["posterior"].sum() == pytest.approx(1.)
