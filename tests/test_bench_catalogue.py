from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.bench.catalogue import PRIORS, clustered_delta, evaluate, query_rr
from casmi.e2s.isomers import IsomerStore


def test_formula_read_collapses_aliases_and_keeps_unscored_truth():
    identities = np.array([50, 51, 50, 53])
    assert query_rr(np.array([.1, .8, .8, .2]), identities, 50) == (.75, True)
    assert query_rr(np.array([np.nan, .8, np.nan, .2]), identities, 50) == (0.0, False)
    with pytest.raises(ValueError, match="one finite score or NaN"):
        query_rr(np.array([.1, .2]), identities, 50)


def test_cluster_bootstrap_uses_mass_from_whole_clusters():
    values = np.array([[0.0, 2.0], [1.0, 2.0], [.5, 2.0]])
    report = clustered_delta(values, np.array([1.0, 1.0, 2.0]), np.array([7, 7, 9]), 64)
    assert report == {"clusters": 2, "cluster_ess": 2.0, "delta": [.5, 2.0], "ci95": [[.5, .5], [2.0, 2.0]]}


def test_fresh_scorer_receives_blind_bags_and_arm_local_weights(tmp_path, monkeypatch):
    arm = "enveda-series"
    root = tmp_path / "bench"
    panel = root / arm
    for folder in (panel / "v1", panel / "input-v1", panel / "prior-v1", panel / "catalogue-v1",
                   root / "series-guard/weights-v3"):
        folder.mkdir(parents=True)
    member = panel / "v1/manifest.json"
    inputs = panel / "input-v1/manifest.json"
    blind = inputs.with_name("blind.parquet")
    prior = panel / "prior-v1/report.json"
    roster = panel / "catalogue-v1/rosters.parquet"
    weight = root / "series-guard/weights-v3/report.json"
    receipt.write(member, {})
    receipt.write(inputs, {})
    pl.DataFrame({"molecule_id": ["bag", "bag"], "ms2_mzs": [[71.], [53.]]}).write_parquet(blind)
    pl.DataFrame({"qid": [3], **{name: [0.5] for name in PRIORS}}).write_parquet(prior.with_name("per-query.parquet"))
    receipt.write(prior, {"per_query": receipt.file_digest(prior.with_name("per-query.parquet"))})
    pl.DataFrame({"qid": [3], "key": ["held"], "molecule_id": ["bag"], "formula": ["C2H6O"], "catalogue_row": [1],
                  "isomer_start": [0], "isomer_stop": [2]}).write_parquet(roster)
    pl.DataFrame({"qid": [3, 3], "key": ["held", "held"], "cluster": [13, 14], "weight": [2., 200.],
                  "domain": ["timsTOF", "QTOF"], "np_db": [False, True], "panel": [arm, "np-series"]}).write_parquet(
                      weight.with_name("per-query.parquet"))
    receipt.write(weight, {"outputs": {"per-query.parquet": receipt.file_digest(weight.with_name("per-query.parquet"))}})
    receipt.write(roster.with_name("manifest.json"), {
        "panel": receipt.file_digest(member), "inputs": receipt.file_digest(inputs), "prior": receipt.file_digest(prior),
        "outputs": {"rosters.parquet": receipt.file_digest(roster)}, "blind_full_peaks": receipt.file_digest(blind),
        "isomer_store": "fixture",
    })
    monkeypatch.setattr(IsomerStore, "open", lambda *xs, **kwargs: SimpleNamespace(
        meta={"build": "fixture"}, ident=np.array([0, 1]),
    ))

    def scorer(bag):
        assert bag.qid == 3 and bag.candidates == slice(0, 2)
        assert bag.scans["ms2_mzs"].to_list() == [[71.], [53.]]
        return np.array([0.0, 1.0])

    rows, result = evaluate(tmp_path, arm, scorer, 4, None)
    assert rows.select("qid", "cluster", "weight", "scorer_rr").row(0) == (3, 13, 2., 1.)
    assert result["cells"][0]["unweighted"]["delta"] == [0.5, 0.5, 0.5]

    overlap = root / "series-guard/formula-overlap-v1"
    overlap.mkdir()
    ledger = overlap / "per-query.parquet"
    pl.DataFrame({"arm": [arm, "np-series"], "qid": [3, 3], "formula_shared": [True, False]}).write_parquet(ledger)
    binding = overlap / "manifest.json"
    receipt.write(binding, {"inputs": {f"bench/{arm}/v1/manifest.json": receipt.file_digest(member)},
                            "outputs": {ledger.name: receipt.file_digest(ledger)}})
    rows, result = evaluate(tmp_path, arm, scorer, 4, None)
    assert rows["formula_shared"].to_list() == [True]
    assert result["formula_overlap"] == receipt.file_digest(binding)
    cells = [cell for cell in result["cells"] if cell["field"] == "formula_shared"]
    assert [(cell["stratum"], cell["queries"], cell["unweighted"]["delta"]) for cell in cells] == [
        (True, 1, [0.5, 0.5, 0.5]),
    ]
