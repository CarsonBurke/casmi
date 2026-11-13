import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.studies.compact_poe import compact_table, correlation_geometry, fit_command, fold_diagnostics
from casmi.studies.poe import KNOTS
from casmi.studies.refactor_eval import ROUTE_DROP


def tables():
    keys = pl.DataFrame({"qid": [1, 1, 1, 2, 2], "ik14": list("abcde")})
    values = ([1., 2., 6., 4., 4.], [9., 1., 4., 7., 7.], [2., 3., 8., 5., 5.])
    return keys, [keys.with_columns(pl.Series(name, val)).reverse()
                  for name, val in zip(["gf_ll_80", "v3_ll", "inv_csls_top32_scaled"], values, strict=True)]


def test_blend_is_complete_query_relative_and_order_independent():
    keys, sources = tables()
    result = compact_table(keys, sources)
    a, b = np.array([1., 2., 6.]), np.array([9., 1., 4.])
    expected = .6 * (a-a.mean()) / a.std(ddof=1) + .4 * (b-b.mean()) / b.std(ddof=1)
    np.testing.assert_allclose(result["fwd_v3_gf80_blend"][:3], expected)
    assert result["fwd_v3_gf80_blend"][3:].to_list() == [0., 0.]
    assert result.select("qid", "ik14").equals(keys)
    assert result.columns == ["qid", "ik14", "gf_ll_80", "v3_ll", "fwd_v3_gf80_blend", "inv_csls_top32_scaled"]


@pytest.mark.parametrize("defect", ["duplicate", "short", "foreign", "nan", "null"])
def test_rejects_incomplete_nonfinite_or_duplicate_inputs(defect):
    keys, sources = tables()
    x = sources[0]
    if defect == "duplicate":
        x = pl.concat([x.head(4), x.head(1)])
    elif defect == "short":
        x = x.head(4)
    elif defect == "foreign":
        x = x.with_columns(pl.when(pl.col("ik14") == "a").then(pl.lit("foreign")).otherwise(pl.col("ik14")).alias("ik14"))
    else:
        x = x.with_columns(pl.when(pl.col("ik14") == "a").then(float("nan") if defect == "nan" else None)
                           .otherwise(pl.col("gf_ll_80")).alias("gf_ll_80"))
    with pytest.raises(ValueError):
        compact_table(keys, [x, *sources[1:]])


def test_declared_matrix_and_frozen_default_controls():
    out = Path("example")
    for protocol in ("full", "route_free"):
        for ridge in (1e-5, 1e-3, 3e-3):
            command = fit_command(out, "compact", protocol, ridge)
            assert "--resume" in command and command[command.index("--smooth")+1] == "0.03"
            assert command[command.index("--extra")+1] == str(out / "compact_ortho_extra.parquet")
            if protocol == "route_free":
                assert command[command.index("--drop")+1:] == ROUTE_DROP
        with pytest.raises(ValueError, match="frozen"):
            fit_command(out, "baseline", protocol, 1e-5)
        for ridge in (1e-3, 3e-3):
            assert "--extra" not in fit_command(out, "baseline", protocol, ridge)


def test_all_folds_norms_and_unpenalized_train_nll(tmp_path):
    (tmp_path / "toy.json").write_text(json.dumps({"continuous": ["a", "b"], "ridge": .003}))
    u = np.arange(2 * (KNOTS-1) + 1, dtype=float) / 10
    coords = u[:-1].reshape(2, KNOTS-1)
    penalty = .03 * np.square(coords[:, 1:]).sum() + .003 * (u @ u)
    for fold in range(5):
        path = tmp_path / f"toy_resume_f{fold}_p0_0.03.json"
        path.write_text(json.dumps({"u": u.tolist(), "fit": {"loss": 1.25 + penalty}}))
    result = fold_diagnostics(tmp_path, "toy")
    assert [row["fold"] for row in result] == list(range(5))
    for row in result:
        assert row["train_nll"] == pytest.approx(1.25)
        assert row["linear_l2"] == pytest.approx(np.linalg.norm(coords[:, 0]))
        assert row["curvature_l2"] == pytest.approx(np.linalg.norm(coords[:, 1:]))
        assert row["flag_l2"] == u[-1]


def test_geometry_preserves_exact_dependency_and_reports_constants():
    data = pl.DataFrame({"a": [1., 2., 3., 4.], "b": [2., 4., 6., 8.], "c": [1., 1., 1., 1.]})
    result = correlation_geometry(data, np.array([True, True, True, False]), False)
    assert result["rows"] == 3
    assert result["rank"] == 1
    assert result["constant_features"] == ["c"]
    assert result["correlation"][0][1] == pytest.approx(1.)
    assert result["correlation"][2][2] is None
