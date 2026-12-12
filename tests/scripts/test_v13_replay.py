from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.kaggle.v13_replay import attach_treecross, panel, require_scores, score_by_owner


@pytest.fixture
def inputs():
    x = np.arange(67)
    slots = pl.DataFrame(
        {
            "qid": [0] * 67,
            "ik14": [str(i) for i in x],
            "written": x == 66,
            "release": -x.astype(float),
            "s2": np.r_[-x[:64], 10.0, -99.0, 99.0],
            "tc_rag": [3.0] * 67,
        }
    )
    scores = slots.select(pl.col("qid").cast(pl.UInt32), "ik14").with_columns(
        tc_rag=pl.Series(x.astype(float)), tc_rag_stock=pl.Series(-x.astype(float))
    )
    return slots, scores


def test_late_s2_row_retained_while_extra_rows_and_writes_are_outside_union(inputs, tmp_path):
    slots, scores = inputs
    path = tmp_path / "scores.parquet"
    scores.reverse().write_parquet(path)
    out = attach_treecross(slots, path)
    assert out.select(*slots.columns).equals(slots)
    assert out["tc_tta_rag"].to_list() == [float(i) for i in range(65)] + [None, None]
    assert out["tc_tta_stock"].to_list() == [-float(i) for i in range(65)] + [None, None]
    with pytest.raises(ValueError, match="ambiguous"):
        attach_treecross(out, path)


@pytest.mark.parametrize(
    ("corrupt", "reason"),
    [
        (lambda df: df.drop("tc_rag"), "lacks tc_rag"),
        (lambda df: df.rename({"tc_rag_stock": "tc_tta_stock"}), "lacks tc_rag_stock"),
        (lambda df: pl.concat([df, df.head(1)]), "duplicate"),
        (lambda df: df.with_columns(tc_rag_stock=float("nan")), "nonfinite"),
        (lambda df: df.with_columns(qid=7), "no observed"),
        (lambda df: df.with_columns(tc_rag=pl.lit(None, pl.Float64)), "null"),
        (lambda df: df.with_columns(qid=1.5), "invalid TreeCross keys"),
    ],
)
def test_refuse_incomplete_tape(inputs, tmp_path, corrupt, reason):
    slots, scores = inputs
    path = tmp_path / "scores.parquet"
    corrupt(scores).write_parquet(path)
    with pytest.raises(ValueError, match=reason):
        attach_treecross(slots, path)


def test_required_columns_are_observed_and_disallow_arbitrary_panels():
    rows = pl.DataFrame({"present": [1.0, None], "bad": [float("nan"), None]})
    require_scores(rows, ["present"])
    with pytest.raises(ValueError, match="missing"):
        require_scores(rows, ["absent"])
    with pytest.raises(ValueError, match="no finite"):
        require_scores(rows, ["bad"])
    with pytest.raises(ValueError, match="expected H1"):
        panel("other")


def test_interleaved_owner_scoring_matches_individual_calls():
    from casmi.v8_unify import decision

    # One qid has four E2E and two other observations. The second has
    # only other observations. Batch-wide coverage would incorrectly tie.
    other = [-1.0, 1.0, 1.0, 2.0, None, None]
    frame = pl.DataFrame(
        {
            "qid": [81, 2, 81, 2, 81, 81],
            "written": [False] * 6,
            "e2e_score": [-3.0, None, -2.0, None, -1.9, 20.0],
            **{c: other for c in ("e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd5_ll", "fwd6_ll", "fwd45_ll")},
        }
    )
    physics = decision.PurePhysicsModel(
        engine_cols=("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
        weights=(0.2,) * 5,
        align_partial_coverage=True,
    )
    bundle = SimpleNamespace(
        pure_physics=physics,
        arm1_within_formula=SimpleNamespace(score_written_hyp_phys=False, cross_formula_member=False),
    )
    reader = SimpleNamespace(
        add_bilat_forward_column=decision.add_bilat_forward_column,
        validate_required_physics_engines=decision.validate_required_physics_engines,
        score_bundle=lambda rows, model, weights, arm: (model.pure_physics.score(rows), {}),
    )
    isolated, groups = score_by_owner(reader, frame, bundle, None)
    assert groups == 2
    for q in (81, 2):
        mask = frame["qid"] == q
        np.testing.assert_allclose(isolated[mask.to_numpy()], physics.score(frame.filter(mask)))
    assert not np.allclose(isolated, physics.score(frame))
