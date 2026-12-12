from pathlib import Path

import polars as pl
import pytest

from casmi.pipeline.submit import FALLBACK, inverse_models, write_submission


def tables(tmp_path):
    sample = tmp_path / "sample.csv"
    pl.DataFrame({"molecule_id": ["b", "a", "c"]}).write_csv(sample)
    queries = pl.DataFrame({"qid": [10, 20, 30], "molecule_id": ["a", "b", "c"]})
    answers = pl.DataFrame({"qid": [10, 20], "smiles": [["CC", "CCC"], []]})
    return sample, queries, answers


def test_submission_preserves_sample_order_and_intentional_unanswered_queries(tmp_path):
    sample, queries, answers = tables(tmp_path)
    out = tmp_path / "submission.csv"
    write_submission(answers, queries, sample, out)
    assert pl.read_csv(out).rows() == [("b", FALLBACK), ("a", "CC;CCC"), ("c", FALLBACK)]


@pytest.mark.parametrize("broken", ["sample_duplicate", "unknown_query", "duplicate_qid", "duplicate_molecule",
                                   "duplicate_answer", "unknown_answer", "null_qid"])
def test_submission_rejects_bad_identity_mapping_without_replacing_output(tmp_path, broken):
    sample, queries, answers = tables(tmp_path)
    out = tmp_path / "submission.csv"
    out.write_text("existing release")
    if broken == "sample_duplicate":
        pl.DataFrame({"molecule_id": ["b", "b", "a"]}).write_csv(sample)
    elif broken == "unknown_query":
        queries = queries.with_columns(molecule_id=pl.lit("unknown")).head(1)
    elif broken == "duplicate_qid":
        queries = queries.with_columns(qid=pl.lit(10))
    elif broken == "duplicate_molecule":
        queries = queries.with_columns(molecule_id=pl.lit("a"))
    elif broken == "duplicate_answer":
        answers = pl.concat([answers, answers.head(1)])
    elif broken == "unknown_answer":
        answers = answers.with_columns(qid=pl.lit(99)).head(1)
    else:
        queries = queries.with_columns(qid=pl.lit(None, pl.Int64))
    with pytest.raises(ValueError):
        write_submission(answers, queries, sample, out)
    assert out.read_text() == "existing release"


def test_submission_failed_write_keeps_previous_release_and_removes_partial(tmp_path, monkeypatch):
    sample, queries, answers = tables(tmp_path)
    out = tmp_path / "submission.csv"
    out.write_text("existing release")

    def interrupted(self, stream):
        stream.write(b"partial")
        raise OSError("disk write failed")

    monkeypatch.setattr(pl.DataFrame, "write_csv", interrupted)
    with pytest.raises(OSError, match="disk write failed"):
        write_submission(answers, queries, sample, out)
    assert out.read_text() == "existing release"
    assert not list(tmp_path.glob(".submission.csv.*.tmp"))


def test_molecules_without_readable_spectra_receive_fallback(tmp_path):
    sample, queries, answers = tables(tmp_path)
    out = tmp_path / "submission.csv"
    write_submission(answers, queries.head(2), sample, out)
    assert pl.read_csv(out).rows() == [("b", FALLBACK), ("a", "CC;CCC"), ("c", FALLBACK)]


@pytest.mark.parametrize("specifications", [["one.pt", "two.pt"], ["x=one.pt", "x=two.pt"],
                                          ["../escape=model.pt"], ["a/b=model.pt"], ["a\\b=model.pt"],
                                          [".=model.pt"], ["..=model.pt"], ["=model.pt"], ["x="], [""]])
def test_inverse_specs_reject_ambiguous_names_and_empty_paths(specifications):
    with pytest.raises(ValueError):
        inverse_models(specifications)


def test_inverse_specs_keep_explicit_names_paths_and_aliases_only_ensembles():
    assert inverse_models(["model.pt", "other=second.pt"]) == {None: Path("model.pt"), "other": Path("second.pt")}
    assert inverse_models(["x=model.pt"]) == {"x": Path("model.pt")}
