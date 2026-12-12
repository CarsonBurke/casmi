"""End-to-end scorer fixtures, including missed truths that turn up only in CSV padding."""

import copy
import json

import numpy as np
import polars as pl
import pytest

from scripts.v33 import masked_replay as replay


def fixture():
    a, b, c = (x * 14 for x in "ABC")
    panel = pl.DataFrame(
        dict(
            id=["1", "2", "3"],
            truth_key=[a, b, c],
            truth_ik14=[a, b, c],
            key=[a, b, c],
            masked_c3=[True, False, False],
        )
    )
    support = pl.DataFrame(
        dict(id=["1", "1", "2"], mk=[c, a, c], source_key=[c, a, c], is_c3=[False, True, False])
    )
    emitted = np.array([[s * 14 for s in order] for order in ["CABDEFGHIJKLMNOPQRSTUVWXY"] * 3])
    return panel, support, emitted


def test_score_includes_empty_answers_and_rejects_disguised_padding():
    panel, support, emitted = fixture()
    results = replay.score(panel, support, emitted, ["3"])
    assert results["rr"].tolist() == [0.5, 0.0, 0.0]
    assert results["reach"].tolist() == [1.0, 0.0, 0.0]
    assert results["padding"] == 72
    with pytest.raises(ValueError, match="missing proposal"):
        replay.score(panel, support, emitted, [])
    with pytest.raises(ValueError, match="invalid empty"):
        replay.score(panel, support, emitted, ["3", "3"])
    with pytest.raises(ValueError, match="scored proposals"):
        replay.score(panel, support, emitted[:, ::-1], ["3"])
    emitted[1, 0] = emitted[1, 1]
    with pytest.raises(ValueError, match="repeated"):
        replay.score(panel, support, emitted, ["3"])


@pytest.mark.parametrize("key", ["mk", "source_key"])
def test_global_withheld_key_on_wrong_question_is_a_leak(key):
    panel, support, emitted = fixture()
    support[2, key] = "A" * 14
    with pytest.raises(ValueError, match="database candidate"):
        replay.score(panel, support, emitted, ["3"])


def test_refuse_copied_or_untrained_receipts(monkeypatch):
    policy = dict(
        strict_no_failsafe=True,
        pin_ppm_cal=True,
        no_ema=False,
        max_queries=None,
        max_candidates=608,
        isorefine_max_candidates=32,
    )
    receipt = dict(
        version=1,
        provenance=dict(**replay.PINS, checkpoint_sha256="trained", policy=policy),
        digests={"a": "a" * 64},
        roster=["a"],
        assembly_only=False,
    )
    report = dict(
        n_queries=1,
        n_templates_total=3,
        n_fallbacks=0,
        n_deadline_skips=0,
        n_fp32_fallbacks=0,
        assembly_only=False,
        errors=[],
        checkpoint_meta=dict(used_ema=True, step=8, effective_k_total=640),
    )
    monkeypatch.setattr(replay, "N", 1)
    replay.validate(receipt, report, ["a"], "trained")
    with pytest.raises(ValueError, match="scan selection"):
        replay.validate(receipt, report, ["a"], "trained", scan_selection="coverage-v1")
    policy["scan_selection"] = "coverage-v1"
    opt_report = dict(report, scan_selection="coverage-v1")
    replay.validate(receipt, opt_report, ["a"], "trained", scan_selection="coverage-v1")
    with pytest.raises(ValueError, match="scan selection"):
        replay.validate(receipt, opt_report, ["a"], "trained")
    del policy["scan_selection"]
    policy["disable_alt_hyps"] = True
    off = dict(report, disable_alt_hyps=True, n_alt_pass1=0)
    replay.validate(receipt, off, ["a"], "trained", disable_alt_hyps=True)
    for changed in (dict(report), dict(off, n_alt_pass1=1), dict(off, disable_alt_hyps=1)):
        with pytest.raises(ValueError, match="precursor"):
            replay.validate(receipt, changed, ["a"], "trained", disable_alt_hyps=True)
    with pytest.raises(ValueError, match="precursor"):
        replay.validate(receipt, off, ["a"], "trained")
    del policy["disable_alt_hyps"]
    for field, value in [("step", 0), ("used_ema", False), ("effective_k_total", 128)]:
        toy = copy.deepcopy(report)
        toy["checkpoint_meta"][field] = value
        with pytest.raises(ValueError, match="trained"):
            replay.validate(receipt, toy, ["a"], "trained")
    with pytest.raises(ValueError, match="changed"):
        replay.validate(receipt, report, ["b"], "trained")
    with pytest.raises(ValueError, match="degraded"):
        replay.validate(receipt, dict(report, n_templates_total=0), ["a"], "trained")
    receipt["provenance"]["catalogue_exclusions_sha256"] = "other"
    with pytest.raises(ValueError, match="changed"):
        replay.validate(receipt, report, ["a"], "trained")


def test_support_census_covers_actual_candidates(tmp_path):
    from test_v33_serve_slates import _tiny_inputs

    from casmi.v33 import serve_pipeline as serve

    inputs = _tiny_inputs()
    output = tmp_path / "submission.csv"
    digest = tmp_path / "digests.json"
    report = serve.run_v33_serving(
        **inputs,
        output_csv=output,
        chunk_size=1,
        slate_capture=serve.ServeSlateCapture(digest_path=digest, provenance=replay.PINS),
    )
    binding = json.loads(digest.read_bytes())
    keys = digest.with_suffix(".support.parquet")
    assert binding["support_sha256"] == replay.sha(keys)
    table = pl.read_parquet(keys)
    assert table.height == report["n_cands_total"] == 6
    assert table["id"].to_list() == ["q1"] * 3 + ["q2"] * 3
    assert table["mk"].n_unique() == 3
    assert not table["is_c3"].any()
    assert len(pl.read_csv(output)["smiles"][0].split(";")) == 25


def test_writer_comparisons_change_one_variable_only():
    common = {"policy": "frozen", "writer": None, "checkpoint": "a"}
    replay.verify_pair(common, dict(common, checkpoint="b"), False)
    with pytest.raises(ValueError, match="same checkpoint"):
        replay.verify_pair(common, dict(common, checkpoint="b", writer=replay.WRITER_SHA), True)
    with pytest.raises(ValueError, match="identical proposal"):
        replay.verify_pair(common, dict(common, checkpoint="b", writer=replay.WRITER_SHA), False)
    with pytest.raises(ValueError, match="policies"):
        replay.verify_pair(common, dict(common, policy="changed"), False)


def test_writer_expansion_retains_base_and_matches_exact_issued_keys():
    _, base, _ = fixture()
    added = base[0].with_columns(mk=pl.lit("E" * 14), source_key=pl.lit("E" * 14), is_c3=True)
    offers = pl.concat([base[0], added]).select("id", "mk")
    full = pl.concat([base[:2], added, base[2:]])
    replay.check_expansion(base, full, offers, 1)
    for at in (0, 1):
        with pytest.raises(ValueError, match="displaced"):
            replay.check_expansion(base, pl.concat([base[:at], added, base[at:]]), offers, 1)
    with pytest.raises(ValueError, match="displaced"):
        replay.check_expansion(base, full[1:], offers, 1)
    with pytest.raises(ValueError, match="missing"):
        replay.check_expansion(base, base, offers, 1)
    with pytest.raises(ValueError, match="catalogue"):
        replay.check_expansion(
            base,
            full.with_columns(is_c3=pl.when(pl.col("mk") == "E" * 14).then(False).otherwise(pl.col("is_c3"))),
            offers,
            1,
        )


def test_writer_release_is_disallowed_outside_masked_grading():
    from scripts.kaggle.run_v33_serve import main

    for opts in ([], ["--export-slates", "unused", "--catalogue-exclusions", "mask.json"]):
        with pytest.raises(ValueError, match="Writer offers"):
            main(["--writer-offers", "guess", *opts])
