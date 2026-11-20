"""Submission orchestration with deterministic evidence fixtures; no neural CPU execution."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import submit


def pool():
    return pl.DataFrame({
        "qid": [7] * 30,
        "ik14": [f"key{i:02}" for i in range(30)],
        "smiles": ["CC"] * 30,
        "formula": ["C2H6"] * 30,
        "mono": [30.0] * 30,
        "query_mass": [30.0] * 30,
        "inv_mean": [float(i) for i in range(30)],
        "score": [float(i) for i in range(30)],
    })


class Ranker:
    required_columns = ["qid", "ik14", "inv_mean", "fwd_ll"]

    def validate_candidates(self, rows, *, pending_columns=()):
        assert set(self.required_columns) <= set(rows.columns) | set(pending_columns)

    def score_candidates(self, rows):
        assert set(self.required_columns) <= set(rows.columns)
        # Deliberately reorder the keyed output to expose positional joins.
        return rows.select("qid", "ik14", (-pl.col("inv_mean")).alias("poe_score")).reverse()


def forward_scores(_model, rows, spectra, _store, workers):
    assert spectra == {7: [3, 4]} and workers == 1
    return rows.select("qid", "ik14").with_columns(fwd_ll=pl.lit(-2.0), fwd_explained=pl.lit(.8))


def test_poe_rerank_aligns_keys_and_preserves_unshortlisted_tail(monkeypatch):
    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    monkeypatch.setattr(submit, "predict", lambda *args: pytest.fail("used LightGBM in the PoE branch"))
    source = pool()
    result = submit.rerank(source, pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                           Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=Ranker())
    assert result.drop("score").equals(source.drop("score"))
    assert result.tail(25)["score"].min() > result.head(5)["score"].max()
    assert result.sort("score", descending=True)["ik14"][0] == "key05"
    assert result.head(5)["score"].rank().equals(source.head(5)["score"].rank())


def test_lightgbm_benchmark_still_uses_its_predictor(monkeypatch):
    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    calls = []

    def predict(path, rows, held_out, *, num_threads):
        assert held_out is None
        assert num_threads == 1
        calls.append(path)
        return rows["inv_mean"].to_numpy()

    monkeypatch.setattr(submit, "predict", predict)
    result = submit.rerank(pool(), pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                           Path("forward.pt"), Path("benchmark"), 25, 1)
    assert calls == [Path("benchmark")]
    assert result.sort("score", descending=True)["ik14"][0] == "key29"


def test_interleaved_queries_preserve_rows_and_nullable_forward_support(monkeypatch):
    source = pl.concat([pool(), pool().with_columns(qid=pl.lit(9, pl.Int64))]).sort("ik14", "qid")

    def scored(_model, rows, *args):
        return rows.select("qid", "ik14").with_columns(
            fwd_ll=pl.when(pl.col("ik14") == "key10").then(None).otherwise(-2.0),
            fwd_explained=pl.lit(.8),
        ).reverse()

    monkeypatch.setattr("casmi.forward.score.forward_scores", scored)
    result = submit.rerank(source, pl.DataFrame({"qid": [9, 7], "spectra": [[4], [3]]}), None,
                           Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=Ranker())
    assert result.drop("score").equals(source.drop("score"))
    for qid in [7, 9]:
        rows = result.filter(pl.col("qid") == qid)
        assert rows.tail(25)["score"].min() > rows.head(5)["score"].max()
        assert rows.sort("score", descending=True)["ik14"][0] == "key05"


def test_nonfinite_combiner_output_is_rejected(monkeypatch):
    class Nonfinite(Ranker):
        def score_candidates(self, rows):
            return rows.select("qid", "ik14").with_columns(poe_score=pl.lit(float("nan")))

    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    with pytest.raises(ValueError, match="nonfinite"):
        submit.rerank(pool(), pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                      Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=Nonfinite())


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unknown", "null", "collision"])
def test_keyed_evidence_requires_exact_coverage(kind):
    candidates = pool()
    evidence = candidates.select("qid", "ik14").with_columns(fwd_ll=pl.lit(-1.0))
    if kind == "missing":
        evidence = evidence.head(29)
    elif kind == "duplicate":
        evidence = pl.concat([evidence.head(29), evidence.head(1)])
    elif kind == "unknown":
        evidence = evidence.with_columns(pl.when(pl.col("ik14") == "key00").then(pl.lit("other"))
                                        .otherwise(pl.col("ik14")).alias("ik14"))
    elif kind == "null":
        evidence = evidence.with_columns(qid=pl.lit(None, pl.Int64))
    else:
        evidence = evidence.rename({"fwd_ll": "score"})
    with pytest.raises(ValueError):
        submit.join_stage2_evidence(candidates, evidence)


@pytest.mark.parametrize("requirement,asset", [("fwd_readout", "readout"), ("env_np", "envprior")])
def test_required_asset_is_admitted_before_neural_work(tmp_path, monkeypatch, requirement, asset):
    model = Ranker()
    model.required_columns = [*model.required_columns, requirement]
    monkeypatch.setattr("casmi.poe.load_ranker", lambda path: model)
    forward = tmp_path / "forward.pt"
    forward.touch()
    with pytest.raises(ValueError, match=f"--{asset}"):
        submit.stage2_model("poe", tmp_path / "model", forward, None, None)


def test_missing_extra_producer_fails_before_forward(monkeypatch):
    model = Ranker()
    model.required_columns = [*model.required_columns, "v3_ll"]
    monkeypatch.setattr("casmi.forward.score.forward_scores", lambda *args: pytest.fail("ran before admission"))
    with pytest.raises(ValueError, match="v3_ll"):
        submit.rerank(pool(), pl.DataFrame({"qid": [7], "spectra": [[3]]}), None,
                      Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=model)


def test_study_only_extra_is_rejected_at_startup(tmp_path, monkeypatch):
    model = Ranker()
    model.required_columns = [*model.required_columns, "v3_ll"]
    monkeypatch.setattr("casmi.poe.load_ranker", lambda path: model)
    forward = tmp_path / "forward.pt"
    forward.touch()
    with pytest.raises(ValueError, match="v3_ll"):
        submit.stage2_model("poe", tmp_path / "poe", forward, None, None)


@pytest.mark.parametrize("configured", [False, True])
def test_named_inverse_dependency_requires_its_configured_producer(tmp_path, monkeypatch, configured):
    model = Ranker()
    model.required_columns = ["qid", "ik14", "other.inv_mean", "fwd_ll"]
    monkeypatch.setattr("casmi.poe.load_ranker", lambda path: model)
    forward = tmp_path / "forward.pt"
    forward.touch()
    if configured:
        assert submit.stage2_model("poe", tmp_path / "poe", forward, None, None,
                                    inverse_names=[None, "other"]) is model
    else:
        with pytest.raises(ValueError, match="other.inv_mean"):
            submit.stage2_model("poe", tmp_path / "poe", forward, None, None)


def test_real_poe_rejects_bad_dtype_before_evidence_producers(monkeypatch):
    from test_poe_inference import fixture, manifest_for

    from casmi.poe import PoERanker

    rows, kinds, feats, _, _ = fixture()
    model = PoERanker(manifest_for(rows, kinds, feats, ["inv_mean.z", "fwd_ll.z"], []))
    monkeypatch.setattr("casmi.forward.score.forward_scores", lambda *args:
                        pytest.fail("ran forward before dtype admission"))
    with pytest.raises(ValueError, match="incompatible dtype: inv_mean"):
        submit.rerank(pool().with_columns(pl.col("inv_mean").cast(pl.String)),
                      pl.DataFrame({"qid": [7], "spectra": [[3]]}), None,
                      Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=model)


def test_readout_and_environment_are_actual_producers(monkeypatch, tmp_path):
    from casmi.envprior import EnvCounts

    calls = []
    model = Ranker()
    model.required_columns = [*model.required_columns, "fwd_readout", "env_np"]
    monkeypatch.setattr(EnvCounts, "load", lambda path: object())
    monkeypatch.setattr("casmi.envprior.env_scores", lambda rows, counts, workers:
                        rows.select("qid", "ik14").with_columns(env_np=pl.lit(.3)))

    def exported(ckpt, rows, spectra, store, workers, *, peaks):
        calls.append(("forward", peaks))
        return forward_scores(ckpt, rows, spectra, store, workers)

    monkeypatch.setitem(sys.modules, "casmi.forward.predict",
                        types.SimpleNamespace(forward_scores_with_peaks=exported))

    def readout(ckpt, peaks, fwd, *, held_out):
        assert held_out is None
        calls.append(("readout", peaks))
        return fwd.select("qid", "ik14").with_columns(fwd_readout=pl.lit(.9))

    monkeypatch.setattr("casmi.forward.readout.readout_scores", readout)
    result = submit.rerank(pool(), pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                           Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=model,
                           envprior=Path("env.npz"), readout=Path("readout.pt"), work=tmp_path)
    assert calls == [("forward", tmp_path / "forward_peaks"), ("readout", tmp_path / "forward_peaks")]
    assert result.height == 30


def test_curated_membership_is_joined_by_structure_key(monkeypatch, tmp_path):
    from casmi.data import curated

    table = tmp_path / "curated.parquet"
    pl.DataFrame({"ik14": ["key29", "key10"], "in_hmdb": [True, False], "in_chebi": [False, True],
                  "in_lipidmaps": [False, False], "in_npatlas": [True, False]}).write_parquet(table)
    monkeypatch.setattr(curated, "TABLE", table)
    seen = {}
    model = Ranker()
    model.required_columns = [*model.required_columns, "in_hmdb", "in_chebi"]

    def score(rows):
        seen["rows"] = rows
        return Ranker.score_candidates(model, rows)

    model.score_candidates = score
    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    submit.rerank(pool(), pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                  Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=model)
    rows = seen["rows"]
    assert "in_lipidmaps" not in rows.columns and "in_npatlas" not in rows.columns
    flagged = rows.filter(pl.col("in_hmdb") | pl.col("in_chebi")).sort("ik14")
    assert flagged.select("ik14", "in_hmdb", "in_chebi").rows() == [("key10", False, True), ("key29", True, False)]
    assert rows["in_hmdb"].null_count() == rows["in_chebi"].null_count() == 0


def test_absent_structure_is_a_member_of_no_curated_database_and_its_fold_scores_it(monkeypatch, tmp_path):
    from casmi.chem import metric_key
    from casmi.data import curated
    from casmi.exclusions import SCHEMA, Exclusions

    table = tmp_path / "curated.parquet"
    pl.DataFrame({"ik14": ["key29", "key10"], "in_hmdb": [True, True], "in_chebi": [False, True],
                  "in_lipidmaps": [False, False], "in_npatlas": [False, False]}).write_parquet(table)
    monkeypatch.setattr(curated, "TABLE", table)
    seen = {}
    model = Ranker()
    model.required_columns = [*model.required_columns, "in_hmdb", "in_chebi"]

    def score(rows, fold):
        seen["rows"], seen["fold"] = rows, fold
        return Ranker.score_candidates(model, rows)

    model.score_candidates = score
    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    # key10 is ethanol, absent from every database for this query; key29 stays a member.
    rows = pool().with_columns(smiles=pl.when(pl.col("ik14") == "key10").then(pl.lit("CCO")).otherwise(pl.col("smiles")),
                               formula=pl.when(pl.col("ik14") == "key10").then(pl.lit("C2H6O")).otherwise(pl.col("formula")))
    excl = Exclusions.from_table(pl.DataFrame({"molecule_id": ["m7"], "withheld_spectra": [[]], "withheld_mols": [[]],
                                               "absent": [[{"key": metric_key("CCO"), "smiles": "CCO", "formula": "C2H6O"}]],
                                               "fold": [3]},
                                              schema=SCHEMA), pl.DataFrame({"qid": [7], "molecule_id": ["m7"]}))
    submit.rerank(rows, pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None, Path("forward.pt"), Path("poe"), 25, 1,
                  backend="poe", poe_ranker=model, exclusions=excl)
    flagged = seen["rows"].filter(pl.col("in_hmdb") | pl.col("in_chebi"))
    assert flagged.select("ik14", "in_hmdb", "in_chebi").rows() == [("key29", True, False)]
    assert seen["fold"] == 3  # scored by the fold that held the query out


def test_curated_requirement_needs_its_table_at_startup(tmp_path, monkeypatch):
    from casmi.data import curated

    model = Ranker()
    model.required_columns = [*model.required_columns, "in_npatlas"]
    monkeypatch.setattr("casmi.poe.load_ranker", lambda path: model)
    monkeypatch.setattr(curated, "TABLE", tmp_path / "absent.parquet")
    forward = tmp_path / "forward.pt"
    forward.touch()
    with pytest.raises(ValueError, match="curated membership table"):
        submit.stage2_model("poe", tmp_path / "poe", forward, None, None)


@pytest.mark.parametrize("bound", [False, True])
def test_curated_table_must_be_the_one_trained_on(tmp_path, monkeypatch, bound):
    from casmi.data import curated
    from casmi.poe import file_hash

    table = tmp_path / "curated.parquet"
    pl.DataFrame({"ik14": ["key00"], **{flag: [True] for flag in curated.SOURCES}}).write_parquet(table)
    monkeypatch.setattr(curated, "TABLE", table)
    model = Ranker()
    model.required_columns = [*model.required_columns, "in_hmdb"]
    model.recipe = {"curated_table_sha256": file_hash(table) if bound else "0" * 64}
    monkeypatch.setattr("casmi.poe.load_ranker", lambda path: model)
    forward = tmp_path / "forward.pt"
    forward.touch()
    if bound:
        assert submit.stage2_model("poe", tmp_path / "poe", forward, None, None) is model
    else:
        with pytest.raises(ValueError, match="differs from the one the PoE artifact was trained on"):
            submit.stage2_model("poe", tmp_path / "poe", forward, None, None)


def test_curated_table_build_marks_every_source(tmp_path):
    from casmi.data import curated

    for name in curated.SOURCES.values():
        pl.DataFrame({"ik14": ["shared", f"only_{name}", None]}).write_parquet(tmp_path / f"{name}.parquet")
    table = curated.build(tmp_path, tmp_path / "flags.parquet")
    assert table.filter(pl.col("ik14") == "shared").row(0)[1:] == (True,) * 4
    assert table.height == 5 and table.null_count().sum_horizontal().item() == 0
    assert table.filter(pl.col("ik14") == "only_hmdb").row(0)[1:] == (True, False, False, False)


def test_optional_guided_stage_scores_only_new_candidates(monkeypatch, tmp_path):
    from casmi.generate import guided

    original = pool().head(2).drop("score")
    grown = pl.concat([original, original.head(1).with_columns(ik14=pl.lit("new"))])
    calls = []
    analogs = object()

    def evidence(rows, queries, store, inverse, unseen, work, workers, done, reuse=None, *, exclusions):
        assert exclusions is None
        calls.append((rows["ik14"].to_list(), reuse))
        return rows.select("qid", "ik14").with_columns(evidence=pl.lit(float(len(calls)))), analogs

    monkeypatch.setattr(submit, "query_masses", lambda *args: pl.DataFrame({"qid": [7], "query_mass": [30.0]}))
    monkeypatch.setattr(submit, "generate", lambda *args, c3_truth: None)
    monkeypatch.setattr(submit, "merge_generated", lambda *args: original.with_columns(generated=pl.lit(False)))
    monkeypatch.setattr(submit, "stage1_evidence", evidence)
    monkeypatch.setattr(guided, "reference_smiles", lambda *args: "refs")
    monkeypatch.setattr(guided, "guided", lambda *args, c3_truth: None)
    monkeypatch.setattr(submit, "merge_guided", lambda *args: grown)

    def ranker(path, rows, held_out, *, num_threads):
        assert held_out is None
        assert num_threads == 1
        if path == Path("guided"):
            assert rows["evidence"].to_list() == [1.0, 1.0, 2.0]
        return np.arange(rows.height, dtype=float)

    monkeypatch.setattr(submit, "predict", ranker)
    store = types.SimpleNamespace(meta=pl.DataFrame({"adduct": ["x"], "precursor_mz": [31.0]}))
    result = submit.ranker_scores(pl.DataFrame({"qid": [7]}), store, original, {}, "unknown",
                                  Path("base"), tmp_path, 1, 10.0, guided_ranker=Path("guided"))
    assert calls == [(["key00", "key01"], None), (["new"], analogs)]
    assert result["ik14"].to_list() == ["key00", "key01", "new"]


def test_guided_existing_rows_update_provenance_without_rescoring(monkeypatch, tmp_path):
    from casmi.generate import guided

    original = pool().head(2).drop("score").with_columns(guided=pl.lit(False), generated=pl.lit(False))
    calls = []

    def evidence(rows, *args, exclusions):
        calls.append(rows.height)
        return rows.select("qid", "ik14").with_columns(evidence=pl.lit(7.0)), object()

    monkeypatch.setattr(submit, "query_masses", lambda *args: pl.DataFrame({"qid": [7], "query_mass": [30.0]}))
    monkeypatch.setattr(submit, "generate", lambda *args, c3_truth: None)
    monkeypatch.setattr(submit, "merge_generated", lambda *args: original)
    monkeypatch.setattr(submit, "stage1_evidence", evidence)
    monkeypatch.setattr(guided, "reference_smiles", lambda *args: None)
    monkeypatch.setattr(guided, "guided", lambda *args, c3_truth: None)
    monkeypatch.setattr(submit, "merge_guided", lambda *args: original.with_columns(guided=pl.lit(True)))
    monkeypatch.setattr(submit, "predict", lambda path, rows, held_out, **kwargs: rows["evidence"].to_numpy())
    store = types.SimpleNamespace(meta=pl.DataFrame({"adduct": ["x"], "precursor_mz": [31.0]}))
    result = submit.ranker_scores(pl.DataFrame({"qid": [7]}), store, original, {}, "unknown",
                                  Path("base"), tmp_path, 1, 10.0, guided_ranker=Path("guided"))
    assert calls == [2]
    assert result["guided"].to_list() == [True, True]
    assert result["evidence"].to_list() == [7.0, 7.0]


@pytest.mark.parametrize("reuse", [False, True])
def test_stage1_analog_search_uses_the_admitted_index_object(monkeypatch, tmp_path, reuse):
    candidates = pool().head(2).with_columns(in_library=pl.lit(True), lib_mol_id=pl.lit(0))
    corpus = [0, 1]
    reference = object()
    analogs = pl.DataFrame({"qid": [7], "mol_id": [0]})
    calls = []
    monkeypatch.setattr(submit, "reference_store", lambda: corpus)
    monkeypatch.setattr("casmi.inverse.score.load_inverse", lambda *args: (object(), {}))
    monkeypatch.setattr("casmi.inverse.score.score_candidates", lambda model, cfg, rows, *args, **kw:
                        rows.select("qid", "ik14").with_columns(inv_mean=pl.lit(1.0)))
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)
    monkeypatch.setattr(submit, "library_features", lambda rows, *args:
                        rows.select("qid", "ik14").with_columns(lib_sim_max=pl.lit(.5)))
    monkeypatch.setattr(pl, "read_parquet", lambda *args, **kwargs:
                        pl.DataFrame({"mol_id": [0], "smiles": ["CC"]}))

    def build(store, mask, directory, workers):
        assert store is corpus and mask.tolist() == [True, True]
        calls.append("build")
        return reference

    def search(queries, store, index, workers, *, rows):
        assert index is reference and rows is True
        calls.append("search")
        return analogs

    monkeypatch.setattr(submit, "build_index", build)
    monkeypatch.setattr(submit, "search_analogs", search)
    monkeypatch.setattr(submit, "analog_features", lambda rows, selected, *args:
                        rows.select("qid", "ik14").with_columns(ana_max=pl.lit(.2)))
    evidence, selected = submit.stage1_evidence(candidates, pl.DataFrame({"qid": [7], "spectra": [[1]]}),
                                               None, {None: Path("inverse.pt")}, "unknown", tmp_path, 1,
                                               lambda message: None, analogs if reuse else None)
    assert selected is analogs
    assert calls == ([] if reuse else ["build", "search"])
    assert evidence["ik14"].to_list() == candidates["ik14"].to_list()
    assert {"inv_mean", "lib_sim_max", "ana_max"} <= set(evidence.columns)


class Shifted:
    """A prior-shift stand-in that reverses the combiner's order and records what it adapted."""
    required_columns = ["in_pubchem"]
    top = None

    def __init__(self):
        self.seen = None

    def adapt(self, rows, scores):
        self.seen = (rows.select("qid", "ik14"), scores.copy())
        return -scores, "fitted"

    def describe(self, shift):
        return {"shift": shift}


def test_prior_shift_adapts_the_combiner_scores_of_the_whole_shortlist(monkeypatch, tmp_path):
    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    adapter = Shifted()
    source = pool().with_columns(in_pubchem=pl.lit(True))
    result = submit.rerank(source, pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                           Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=Ranker(),
                           prior_shift=adapter, work=tmp_path)
    keys, scores = adapter.seen
    assert keys.height == 25 and np.array_equal(scores, -keys.join(source, on=["qid", "ik14"])["inv_mean"].to_numpy())
    # The adapter reversed PoE's order: the best Stage-1 row is first again.
    assert result.sort("score", descending=True)["ik14"][0] == "key29"
    assert (tmp_path / "prior_shift_estimate.json").is_file()


def test_prior_shift_requires_its_candidate_attributes(monkeypatch):
    monkeypatch.setattr("casmi.forward.score.forward_scores", lambda *args: pytest.fail("ran before admission"))
    with pytest.raises(ValueError, match="in_pubchem"):
        submit.rerank(pool(), pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None,
                      Path("forward.pt"), Path("poe"), 25, 1, backend="poe", poe_ranker=Ranker(),
                      prior_shift=Shifted())


def real_prior_shift(factors):
    from casmi.prior_shift import Calibration, Patterns, PriorShift, manifest

    patterns = Patterns(factors)
    cal = Calibration(patterns, 1.0, np.zeros(patterns.dims), -3.0, np.full(patterns.count, 0.95 / patterns.count), .05)
    return PriorShift(manifest(cal, 30.0, {}, 25))


ORIGIN = {"in_pubchem": True, "in_coconut": False, "in_lotus": False, "generated": False}


def test_real_prior_shift_reads_environment_scores_joined_after_admission(monkeypatch, tmp_path):
    from casmi.envprior import EnvCounts

    monkeypatch.setattr("casmi.forward.score.forward_scores", forward_scores)
    monkeypatch.setattr(EnvCounts, "load", lambda path: object())
    monkeypatch.setattr("casmi.envprior.env_scores", lambda rows, counts, workers: rows.select("qid", "ik14").with_columns(
        env_ratio=pl.Series(np.linspace(-1, 1, rows.height))))
    source = pool().with_columns(**{k: pl.lit(v) for k, v in ORIGIN.items()})
    shift = real_prior_shift(("origin", "environment"))
    submit.rerank(source, pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None, Path("forward.pt"), Path("poe"), 25,
                  1, backend="poe", poe_ranker=Ranker(), envprior=Path("env.npz"), prior_shift=shift, work=tmp_path)
    estimate = json.loads((tmp_path / "prior_shift_estimate.json").read_text())
    assert set(estimate["target"]) == {"origin", "environment", "absent"}
    # Without the environment prior the attribute can never exist: refused before any Stage-2 work.
    monkeypatch.setattr("casmi.forward.score.forward_scores", lambda *args: pytest.fail("ran before admission"))
    with pytest.raises(ValueError, match="env_ratio"):
        submit.rerank(source, pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None, Path("forward.pt"),
                      Path("poe"), 25, 1, backend="poe", poe_ranker=Ranker(), prior_shift=shift)


def test_real_prior_shift_never_fills_guided_routes_of_guided_pools(monkeypatch):
    monkeypatch.setattr("casmi.forward.score.forward_scores", lambda *args: pytest.fail("ran before admission"))
    shift = real_prior_shift(("routes",))
    guided = pool().with_columns(guided=pl.lit(False), n_routes=pl.lit(0))
    with pytest.raises(ValueError, match="guided_routes"):
        submit.rerank(guided, pl.DataFrame({"qid": [7], "spectra": [[3, 4]]}), None, Path("forward.pt"),
                      Path("poe"), 25, 1, backend="poe", poe_ranker=Ranker(), prior_shift=shift)
    rows = pool().with_columns(n_routes=pl.lit(0))
    with pytest.raises(ValueError, match="guided_routes"):
        shift.adapt(rows, np.zeros(rows.height))
