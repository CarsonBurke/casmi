"""Owner aliases, sparse strata and source-order diagnostics."""

import numpy as np

from scripts.posterior import route_audit as replay
from scripts.posterior import route_audit_inputs as census


def test_unresolved_alias_never_links_two_unrelated_keys():
    a, b, c, d, e = [letter * 14 for letter in "ABCDE"]
    graph = census.alias_graph(([a, b, c, d, e], [b, c, "", "", None]))
    assert census.expand(graph, [a]) == {a, b, c}
    assert census.expand(graph, [d]) == {d}


def test_rare_cells_report_observed_means_without_false_precision():
    x = np.array([0.4, 0.6, 0.2])
    fam = np.array([1, 1, 2])
    result = replay.sample_summary({"rr": x}, fam, np.array([True, True, False]))
    assert result == {"n": 2, "n_families": 1, "mean": {"rr": 0.5}}
    assert replay.sample_summary({"rr": x}, fam, x < 0) == {"n": 0, "n_families": 0}


def test_conditional_scores_distinguish_source_and_within_source_order():
    logits = np.log([0.5, 0.2, 0.3, 0.4, 0.6])
    owner = np.array([0, 0, 0, 1, 1])
    generated = np.array([0, 1, 1, 0, 0], bool)
    truth = np.array([0, 0, 1, 0, 0], bool)
    result = replay.metrics(logits, np.array([0.1, 0.4]), owner, generated, truth, np.array([0, 3]))
    np.testing.assert_allclose(result["rr"], [0.5, 0])
    np.testing.assert_allclose(result["generated_rr"], [1, 0])
    assert result["both"].tolist() == [True, False]
    np.testing.assert_allclose(result["pgen"], [0.45, 0])
    np.testing.assert_allclose(result["odds"][0], 0, atol=1e-12)
    np.testing.assert_allclose(result["conditional"][0], 0.6)


def test_sensitivity_preserves_common_owner_and_both_mixture_denominators(monkeypatch):
    monkeypatch.setattr(replay, "DRAWS", 256)
    m = np.arange(120) < 60
    c = {"v13_C1C2": m, "c3": ~m, "v13_C3": ~m}
    remove = (np.arange(120) % 3 == 0) & m
    out = replay.sensitivity(np.arange(120), c, {"source_open": np.zeros(120), "support": 0.2 * m}, remove)
    assert out["counts"]["v13_C1C2"] == 40 and out["counts"]["c3"] == 60
    np.testing.assert_allclose(out["contrasts"]["support - source_open"]["exact"]["delta"], 0.17)


def test_synthetic_audit_reports_only_counts_on_true_metric_aliases(tmp_path, monkeypatch):
    import polars as pl

    monkeypatch.setattr(census, "DISTILL", tmp_path)
    f = tmp_path / "meta.parquet"
    pl.DataFrame({"smiles": ["s", "t"], "ik14": ["A", "B"], "formula_group_id": [0, 1]}).write_parquet(f)
    monkeypatch.setitem(census.PINS, str(f), replay.prepare.digest(f))
    monkeypatch.setattr(replay.chem, "keys_sharing", lambda *args, **kwargs: np.array([b"K", b"L"]))
    truth = pl.DataFrame({"uid": ["u"], "smiles": ["z"], "truth_key": ["K"], "truth_ik14": ["K"]})
    assert replay.synthetic_matches(truth).to_dicts() == [
        {"uid": "u", "raw_truth": False, "raw_ik": False, "canonical": True, "canonical_with_rival": False}
    ]
