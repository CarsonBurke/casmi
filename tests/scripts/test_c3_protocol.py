from pathlib import Path

import polars as pl

from casmi.chem import metric_key


def _scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/editsearch"))


def test_two_step_path_requires_same_intermediate(monkeypatch):
    _scripts(monkeypatch)
    from c3_audit import _audit

    truth = {"panel": "clean_z", "qid": 1, "smiles": "CCO", "mkey": metric_key("CCO")}
    donor = {"source": "analog_delta", "rank": 1, "smiles": "C=C", "mkey": metric_key("C=C")}
    rows, _ = _audit((truth, [donor]))
    assert rows[0]["distance"] == 2


def test_read_distinguishes_new_truths_and_costs_in_same_frozen_scores(monkeypatch):
    _scripts(monkeypatch)
    from c3_read import read

    truths = pl.DataFrame({
        "panel": ["clean_z", "np500", "np500"], "qid": [1, 1, 2],
        "pool": ["z_np", "np500", "np500"], "mkey": ["t", "u", "v"],
    })
    seeds = pl.DataFrame({
        "panel": ["clean_z", "np500"], "qid": [1, 1], "mkey": ["t", "x"], "source": ["writer", "db"],
    })
    proposals = pl.DataFrame({
        "panel": ["clean_z", "np500"], "qid": [1, 1], "ik14": ["y", "u"], "depth": [1, 2],
    })
    scores = pl.DataFrame({
        "panel": ["clean_z", "clean_z", "np500", "np500"], "qid": [1, 1, 1, 1],
        "ik14": ["t", "y", "x", "u"], "joint_mean": [1.0, 1.0, 1.0, 2.0],
    })
    readout = read(truths, seeds, proposals, [scores], ("joint_mean",))
    assert readout.filter(arm="base")["rr"].to_list() == [1.0, 0.0, 0.0]
    assert readout.filter(arm="beam")["rr"].to_list() == [.75, 1.0, 0.0]


def test_formula_group_maps_real_formula_to_the_correct_owner_slot(monkeypatch):
    _scripts(monkeypatch)
    from c3_inputs import _group_formulas

    formula = pl.DataFrame({"formula": ["H2O", "C2H6", "H2O", None], "mol_id": [1, 7, 3, 5]})
    ids, groups = _group_formulas(formula)
    assert int(groups[1]) == int(groups[3]) == ids["H2O"]
    assert int(groups[7]) == ids["C2H6"]
    assert int(groups[5]) == -1


def test_rewrite_sampling_never_crosses_query_identity(monkeypatch):
    _scripts(monkeypatch)
    from c3_read import choose_rewrites

    candidates = pl.DataFrame({"panel": ["clean_z", "np500", "np500"], "qid": [1, 1, 1], "ik14": ["A", "B", "C"]})
    writer = candidates.with_columns(
        writer_canon=pl.Series([-1., -2., -100.]), writer_prior=pl.Series([-1., -2., -2.]))
    actual = choose_rewrites(candidates, writer, draws=1)
    assert actual["ik14"].to_list() == ["A", "B"]


def test_selective_identity_certification_and_truth_credit_are_exact(monkeypatch):
    _scripts(monkeypatch)
    from c3_beam import _certify
    from c3_read import truth_aliases

    lactam, lactim = "O=c1cccc[nH]1", "Oc1ccccn1"
    key = metric_key(lactam)
    assert key is not None and metric_key(lactim) == key
    candidates = pl.DataFrame({"panel": ["clean_z", "np500", "np500"], "qid": [7, 7, 7],
                               "smiles": [lactim, lactim, "CCO"]})
    seen = pl.DataFrame({"panel": ["clean_z"], "qid": [7], "smiles": [lactam]})
    guided = pl.DataFrame({"panel": ["np500"], "qid": [7], "smiles": [lactam]})
    emitted = _certify(candidates, seen, guided, workers=1)
    assert emitted["ik14"].to_list() == [key, "@CCO"]
    facts = pl.DataFrame({"panel": ["clean_z", "np500"], "qid": [7, 7],
                          "smiles": ["CCO", "CCO"], "mkey": [metric_key("CCO")] * 2})
    matches = truth_aliases(emitted, facts)
    assert matches.select("panel", "qid", "ik14").rows() == [("np500", 7, "@CCO")]


def test_continuation_keys_lazily_veto_held_candidate_and_refill(monkeypatch):
    _scripts(monkeypatch)
    from c3_beam import _top_parents

    q = pl.DataFrame({"panel": ["np500"], "qid": [1], "formula": ["C2H6O"]})
    p = pl.DataFrame({
        "panel": ["np500", "np500"], "qid": [1, 1], "ik14": ["@CCO", "@COC"], "smiles": ["CCO", "COC"],
        "formula": ["C2H6O", "C2H6O"],
    })
    scores = p.select("panel", "qid", "ik14").with_columns(joint_mean=pl.Series([2., 1.]), inv_mean=pl.Series([2., 1.]))
    guard = pl.DataFrame({"mkey": [metric_key("CCO")]})
    assert _top_parents(p, scores, 1, guard, q)["smiles"].to_list() == ["COC"]
